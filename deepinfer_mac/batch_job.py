"""Offline batch generation on one Mac: many prompts, any number of samples per prompt, decoded
together so that every step streams the experts the whole batch routes to once.

Each prompt is prefilled once; its samples share that state and are swapped into rows as rows
free up (`RaggedBatchState.replace_slot`). A prefill sweep takes prompts up to a token budget,
so most swaps need no sweep of their own. When nothing is left to swap in, finished rows are
dropped (`RaggedBatchState.select_rows`) instead of decoding padding.

  deepinfer-mac batch prompts.jsonl -o answers.jsonl --samples 16 --rows 1024 --max-tokens 1024

Input: one JSON object per line, {"id", "messages" | "prompt"}, optionally "n" (samples),
"max_tokens" and "thinking" overriding the command line. Output: {"id", "sample", "text",
"n_tokens", "finished", "prompt_tokens"} per answer ("reasoning" too in thinking mode), appended
as answers finish; rerunning the same command resumes, skipping answers already written.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mlx.core as mx
import numpy as np

from . import batch as BT
from .engine import EOS_ID, SamplingParams
from .weights import available_memory


@dataclass
class Job:
    """One prompt and the sample indices still to generate for it."""

    id: str
    ids: list[int]
    samples: list[int]
    max_tokens: int
    thinking: bool = False


@dataclass
class Sample:
    job: Job
    sample: int
    tokens: list[int]  # generated ids, the closing EOS included
    finished: bool  # ended with EOS rather than at max_tokens
    t_first: float  # perf_counter when its first token was sampled
    t_done: float = 0.0


@dataclass
class _Pending:
    job: Job
    state: object
    logits: mx.array
    samples: list[int] = field(default_factory=list)


def make_sampler(temperature: float, vocab: int):
    """Logit block [n, vocab] -> ids [n]: greedy at temperature 0, else categorical; the engine's
    never-generated ids (BOS, pad, image specials) are masked."""
    mask = np.zeros(vocab, dtype=np.float32)
    mask[[t for t in SamplingParams().blacklist if t < vocab]] = -np.inf
    add = mx.array(mask)

    def sample(lg, rows=None):
        scores = lg + add
        if temperature <= 0:
            best = mx.argmax(scores, axis=-1)
            return best if rows is None else best[rows]
        scores = scores * (1.0 / temperature)
        if rows is None:
            return mx.random.categorical(scores)
        # Factor p(token) = p(group) p(token | group). Each logical sample
        # draws twice, but only distinct prefixes pay for the full vocabulary.
        width = 256
        if vocab % width:
            scores = mx.pad(scores, [(0, 0), (0, -vocab % width)], constant_values=-float("inf"))
        groups = scores.reshape(scores.shape[0], -1, width)
        masses = mx.logsumexp(groups, axis=-1)
        group = mx.random.categorical(masses[rows])
        offset = mx.random.categorical(groups[rows, group])
        return group * width + offset

    return sample


def _runs(rows: list[int]):
    """Sorted row ids -> (first, count) of each contiguous run."""
    out = []
    for r in sorted(rows):
        if out and out[-1][0] + out[-1][1] == r:
            out[-1][1] += 1
        else:
            out.append([r, 1])
    return out


def physical_gib() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def run_jobs(model, jobs: list[Job], rows: int, temperature: float = 1.0, seed: int = 0,
             prefill_tokens: int = 8192, emit: Callable[[Sample], None] | None = None,
             log: Callable[[str], None] = print, mem_limit_gib: float | None = None, *,
             coalesce: bool = False) -> dict:
    """Generate every (job, sample) with up to `rows` sequences in flight; `emit` gets each Sample
    as it ends. Raises MemoryError before allocating if the rows' KV state would not fit under
    `mem_limit_gib` (default: physical memory - 2 GiB). -> run statistics."""
    queue = deque(j for j in jobs if j.samples)
    total = sum(len(j.samples) for j in queue)
    stats = {"sequences": 0, "gen_tokens": 0, "rows": 0, "prefill_s": 0.0, "prefill_sweeps": 0,
             "prefill_tokens": 0, "decode_s": 0.0, "steps": 0, "compactions": 0}
    if total == 0:
        return stats
    if coalesce and (len(queue) != 1 or total > rows):
        raise ValueError("prefix coalescing needs one prompt with all samples in flight")
    mx.random.seed(seed)
    sampler = make_sampler(temperature, model.a.vocab_size)
    store = model.w.experts
    rows = max(1, min(rows, total))
    cap = max(len(j.ids) + j.max_tokens for j in queue) + 4
    pool: deque[_Pending] = deque()
    slot: list[Sample | None] = [None] * rows
    t0 = time.perf_counter()
    read0 = store.stats["bytes"]

    def finish(s: Sample, now: float):
        s.t_done = now
        stats["sequences"] += 1
        stats["gen_tokens"] += len(s.tokens)
        if emit is not None:
            emit(s)

    def sweep():
        take, n_tok = [], 0
        while queue and (not take or n_tok + len(queue[0].ids) <= prefill_tokens):
            take.append(queue.popleft())
            n_tok += len(take[-1].ids)
        t = time.perf_counter()
        sts, lg, _ = BT.prefill_ragged_prompts(model, [j.ids for j in take], want_logits=True)
        for k, j in enumerate(take):
            pool.append(_Pending(j, sts[k], lg[k], list(j.samples)))
        gc.collect()
        mx.clear_cache()
        dt = time.perf_counter() - t
        stats["prefill_s"] += dt
        stats["prefill_sweeps"] += 1
        stats["prefill_tokens"] += n_tok
        log(f"prefilled {len(take)} prompts ({n_tok} tokens) in {dt:.1f}s, {len(queue)} prompts left")

    def fill(free: list[int]):
        i, placed = 0, []
        while i < len(free):
            if not pool:
                if not queue:
                    break
                sweep()
            p = pool[0]
            k = min(len(p.samples), len(free) - i)
            take, p.samples = p.samples[:k], p.samples[k:]
            if not p.samples:
                pool.popleft()
            if coalesce:
                draws = sampler(p.logits[None], mx.zeros(k, dtype=mx.int32))
            else:
                draws = sampler(mx.broadcast_to(p.logits[None], (k, p.logits.shape[-1])))
            firsts = np.array(draws).tolist()
            now = time.perf_counter()
            mine = []
            for smp, tok in zip(take, firsts):
                s = Sample(p.job, smp, [int(tok)], False, now)
                if tok == EOS_ID or p.job.max_tokens <= 1:
                    s.finished = tok == EOS_ID
                    finish(s, now)
                    continue
                slot[free[i]] = s
                mine.append(free[i])
                i += 1
            placed.append((p.state, mine))
        if coalesce:
            return  # The single root already holds the prefilled state.
        for state, mine in placed:
            for r0, n in _runs(mine):
                bs.replace_slot(r0, state, n)

    sweep()
    probe = BT.RaggedBatchState(model, [pool[0].state], 0, max_pos_cap=cap)
    row_gib = probe.nbytes() / 2**30
    del probe
    limit = mem_limit_gib if mem_limit_gib is not None else physical_gib() - 2.0
    have = mx.get_active_memory() / 2**30
    initial = 1 if coalesce else rows
    if have + initial * row_gib > limit:
        fit = int((limit - have) / row_gib)
        raise MemoryError(f"{rows} rows need {rows * row_gib:.1f} GiB of KV state (prompt + max_tokens up to {cap} "
                          f"positions) on top of {have:.1f} GiB in use, over {limit:.1f} GiB: at most {max(fit, 0)} "
                          "rows fit; lower --rows or --max-tokens, or --cache-gb")
    avail = available_memory() / 2**30
    if initial * row_gib > avail:
        log(f"warning: {rows} rows need {rows * row_gib:.1f} GiB of KV state but only {avail:.1f} GiB is free now; "
            f"macOS will compress or swap other apps, which slows every step (about {int(avail / row_gib)} rows fit)")
    bs = BT.RaggedBatchState(model, [pool[0].state], 0, repeats=[initial], max_pos_cap=cap)
    stats["rows"], stats["kv_gib"] = rows, round(bs.nbytes() / 2**30, 3)
    log(f"{len(jobs)} prompts, {total} samples, {rows} rows: KV state {stats['kv_gib']:.2f} GiB, "
        f"{mx.get_active_memory() / 2**30:.1f} GiB in use")
    fill(list(range(rows)))
    if coalesce:
        parents = [0] * rows
        stats["prefix_rows"] = []
    row_steps = live_steps = 0
    while True:
        live = [r for r, s in enumerate(slot) if s is not None]
        if not live:
            if pool or queue:
                fill(list(range(len(slot))))
                continue
            break
        free = [r for r, s in enumerate(slot) if s is None]
        if free and not coalesce and not pool and not queue:
            near = int(bs.pos[free].max()) + 2 >= bs.max_pos_cap
            if near or len(free) >= max(1, len(slot) // 8):
                bs.select_rows(live)
                slot = [slot[r] for r in live]
                stats["compactions"] += 1
                gc.collect()
                mx.clear_cache()
        feed = [s.tokens[-1] if s is not None else EOS_ID for s in slot]
        t, b = time.perf_counter(), store.stats["bytes"]
        if coalesce:
            # Parent identity encodes the entire history, not just the last token.
            children = {}
            for r in live:
                key = parents[r], feed[r]
                parents[r] = children.setdefault(key, len(children))
            sources = [parent for parent, token in children]
            if have + len(sources) * row_gib > limit:
                raise MemoryError(f"{len(sources)} distinct prefixes exceed KV capacity; lower --samples")
            if sources != list(range(bs.B)):
                bs.select_rows(sources)
            stats["prefix_rows"].append(bs.B)
            stats["kv_gib"] = max(stats["kv_gib"], round(bs.nbytes() / 2**30, 3))
            sampled = BT.step(model, bs, [token for parent, token in children],
                              sampler=sampler, sample_rows=[parents[r] for r in live])
            out = dict(zip(live, np.array(sampled).tolist()))
        else:
            out = np.array(BT.step(model, bs, feed, sampler=sampler)).tolist()
        now = time.perf_counter()
        stats["steps"] += 1
        stats["decode_s"] += now - t
        row_steps += len(slot)
        live_steps += sum(s is not None for s in slot)
        for r, s in enumerate(slot):
            if s is None:
                continue
            tok = int(out[r])
            s.tokens.append(tok)
            if tok == EOS_ID or len(s.tokens) >= s.job.max_tokens:
                s.finished = tok == EOS_ID
                finish(s, now)
                slot[r] = None
        free = [r for r, s in enumerate(slot) if s is None]
        if free and (pool or queue):
            fill(free)
        made = stats["gen_tokens"] + sum(len(s.tokens) for s in slot if s is not None)
        log(f"step {stats['steps']}: {now - t:.1f}s, {(store.stats['bytes'] - b) / 1e9:.1f} GB read, "
            f"{sum(s is not None for s in slot)}/{len(slot)} rows, "
            f"{stats['sequences']}/{total} done, {made / (now - t0):.1f} tok/s overall")
    wall = time.perf_counter() - t0
    stats.update(wall_s=round(wall, 3), tok_s=round(stats["gen_tokens"] / max(wall, 1e-9), 3),
                 prefill_s=round(stats["prefill_s"], 3), decode_s=round(stats["decode_s"], 3),
                 mean_rows=round(row_steps / max(1, stats["steps"]), 1),
                 mean_live_rows=round(live_steps / max(1, stats["steps"]), 1),
                 read_gb=round((store.stats["bytes"] - read0) / 1e9, 3),
                 peak_gib=round(mx.get_peak_memory() / 2**30, 3))
    return stats


# ------------------------------------------------------------------------------ command line


def records(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as fp:
        for n, line in enumerate(fp):
            if line.strip():
                rec = json.loads(line)
                rec.setdefault("id", str(n))
                rec["id"] = str(rec["id"])
                out.append(rec)
    return out


def load_jobs(llm, recs: list[dict], samples: int, max_tokens: int, thinking: bool, done: set) -> list[Job]:
    jobs = []
    for rec in recs:
        msgs = rec.get("messages") or [{"role": "user", "content": rec["prompt"]}]
        think = bool(rec.get("thinking", thinking))
        pending = [s for s in range(int(rec.get("n", samples))) if (rec["id"], s) not in done]
        if pending:
            ids, _ = llm.chat_prompt(msgs, thinking=think)
            jobs.append(Job(rec["id"], list(ids), pending, int(rec.get("max_tokens", max_tokens)), think))
    return jobs


def answer(tokenizer, s: Sample) -> dict:
    body = [t for t in s.tokens if t != EOS_ID]
    row = {"id": s.job.id, "sample": s.sample}
    if s.job.thinking:
        full = tokenizer.decode(body, skip_special_tokens=False)
        reasoning, sep, text = full.partition("</think>")
        row.update({"text": text.strip(), "reasoning": reasoning.strip()} if sep else {"text": full})
    else:
        row["text"] = tokenizer.decode(body, skip_special_tokens=True)
    row.update(n_tokens=len(s.tokens), finished=s.finished, prompt_tokens=len(s.job.ids))
    return row


def main(a) -> dict:
    from .engine import LLM

    out = Path(a.out).expanduser()
    if a.fresh and out.exists():
        out.unlink()
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((str(r["id"]), int(r["sample"])))
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    t = time.perf_counter()
    llm = LLM(a.model, expert_cache_gb=a.cache_gb, moe_topk=a.moe_topk)
    log(f"model loaded in {time.perf_counter() - t:.1f}s")
    recs = records(Path(a.prompts).expanduser())
    jobs = load_jobs(llm, recs, a.samples, a.max_tokens, a.think, done)
    log(f"{len(recs)} prompts, {len(done)} answers already in {out}, {sum(len(j.samples) for j in jobs)} to generate")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fp:
        def emit(s: Sample):
            fp.write(json.dumps(answer(llm.tokenizer, s), ensure_ascii=False) + "\n")
            fp.flush()

        stats = run_jobs(llm.model, jobs, a.rows, a.temperature, a.seed, a.prefill_tokens, emit, log,
                         coalesce=getattr(a, "coalesce", False))
    summ = {"seed": a.seed, "prompts": len(recs), "skipped": len(done), "samples": a.samples, "temperature": a.temperature,
            "max_tokens": a.max_tokens, "cache_gb": a.cache_gb, "host": os.uname().nodename, **stats}
    Path(str(out.with_suffix("")) + ".summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ), flush=True)
    return summ
