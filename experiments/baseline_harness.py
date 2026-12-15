"""E5 baselines: the same prompts through other engines, with the same output budget, timed and graded the
same way as the laptops' runs (analysis/score.py reads the output).

  ours    this repo's single-stream engine (LLM.stream, batch 1): the honest batch-1 number to set against
          the other single-Mac DeepSeek engines                 (.venv)
  ours_batch  `deepinfer-mac batch` (deepinfer_mac/batch_job.py): --rows sequences in flight, finished rows
          refilled, every sample of a prompt sharing its prefill   (.venv)
  mlx     a model that fits in RAM, through mlx-lm (batch_generate, falls back to one prompt at a time),
          e.g. mlx-community/Qwen3-30B-A3B-4bit with thinking off   (.venv-baseline: mlx-lm may pull a
          different mlx than the engine's, so it gets its own environment)
  openai  any OpenAI-compatible server already running (ds4-server, llama-server), streamed so that time
          to first token is measured; --concurrency requests in flight; --extra-body adds engine-specific
          request fields (ds4: {"think": false})
  cmd     any command line: {prompt} is a file with the last user message, {messages} a JSON file with
          the conversation, {max_tokens} the budget; the command's stdout is the answer

  python experiments/baseline_harness.py mlx --model mlx-community/Qwen3-30B-A3B-4bit \
      --prompts experiments/data/eval_mix.jsonl --offset 0 --n 802 --max-tokens 769 --batch 64 --out gen.jsonl

Rows {"id", "sample", "text", "n_tokens", "finished", "prompt_file", "ttft_s", "gen_s"} are appended as
they finish (a rerun skips ids already present); <out>.summary.json gets wall time, generated tokens,
tok/s, median TTFT and board power (PMU accumulators, as batch_single.py reads them). Board power is that
of the Mac the harness runs on: --no-power when the server is another machine.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def load_prompts(path: Path, offset: int, n: int) -> list[dict]:
    with path.open(encoding="utf-8") as fp:
        recs = [json.loads(x) for x in fp if x.strip()]
    return recs[offset : offset + n] if n else recs[offset:]


def messages(rec: dict) -> list[dict]:
    return rec.get("messages") or [{"role": "user", "content": rec["prompt"]}]


class Power:
    """Average board power between start() and stop() from the PMU accumulators (None if unavailable)."""

    def __init__(self, enabled: bool = True):
        self.read = None
        if not enabled:
            return
        try:
            from scripts.bench_energy_efficiency import read_pmu_mw

            self.read = read_pmu_mw
        except Exception:  # noqa: BLE001
            pass

    def start(self):
        self.p0 = self.read("local") if self.read else {}

    def stop(self) -> float | None:
        if not self.read:
            return None
        p1 = self.read("local")
        dt = p1.get("accum_cnt", 0) - self.p0.get("accum_cnt", 0)
        da = p1.get("accum_load", 0) - self.p0.get("accum_load", 0)
        return da / dt / 1000.0 if dt >= 10 and da > 0 else None


class Counter:
    """Token counts for backends that return text only."""

    def __init__(self, tokenizer: str):
        self.tok = None
        p = Path(tokenizer).expanduser()
        if p.exists():
            from tokenizers import Tokenizer

            self.tok = Tokenizer.from_file(str(p))

    def __call__(self, text: str) -> int:
        if self.tok is None:
            return max(1, round(len(text.split()) * 1.3))  # rough; the summary marks it
        return len(self.tok.encode(text, add_special_tokens=False).ids)


# ------------------------------------------------------------------------------ backends


def expired(args) -> bool:
    """--max-wall-s has passed: start no new request (the ones in flight finish)."""
    return args.deadline is not None and time.perf_counter() > args.deadline


def run_ours(jobs, args, emit):
    from deepinfer_mac import SamplingParams

    llm = args.llm
    for rec, sample in jobs:
        if expired(args):
            break
        sp = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens, seed=sample)
        ids, _ = llm.chat_prompt(messages(rec), thinking=False)
        llm.reset()
        t0 = time.perf_counter()
        toks, ttft = [], None
        for out in llm.stream(ids, sp):
            if ttft is None:
                ttft = time.perf_counter() - t0
            toks.append(out.token_id)
        finished = bool(toks) and toks[-1] == 1
        text = llm.tokenizer.decode([t for t in toks if t != 1], skip_special_tokens=True)
        emit(rec, sample, text, len(toks), finished, ttft, time.perf_counter() - t0)


def run_ours_batch(jobs, args, emit):
    from deepinfer_mac.batch_job import Job, run_jobs
    from deepinfer_mac.engine import EOS_ID

    llm = args.llm
    by_id: dict = {}
    for rec, sample in jobs:
        if rec["id"] not in by_id:
            by_id[rec["id"]] = (rec, Job(rec["id"], list(llm.chat_prompt(messages(rec), thinking=False)[0]), [], args.max_tokens))
        by_id[rec["id"]][1].samples.append(sample)
    t0 = time.perf_counter()

    def done(s):
        text = llm.tokenizer.decode([t for t in s.tokens if t != EOS_ID], skip_special_tokens=True)
        emit(by_id[s.job.id][0], s.sample, text, len(s.tokens), s.finished, s.t_first - t0, s.t_done - t0)

    args.batch_stats = run_jobs(llm.model, [j for _, j in by_id.values()], args.rows, args.temperature, args.seed,
                                args.prefill_tokens, done)


def run_mlx(jobs, args, emit):
    from mlx_lm import generate, load

    try:
        from mlx_lm import batch_generate
    except ImportError:
        try:
            from mlx_lm.generate import batch_generate
        except ImportError:
            batch_generate = None
    model, tok = load(args.model)
    kw = {}
    if args.temperature > 0:
        from mlx_lm.sample_utils import make_sampler

        kw["sampler"] = make_sampler(temp=args.temperature)

    def template(rec):
        try:
            return tok.apply_chat_template(messages(rec), add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(messages(rec), add_generation_prompt=True)

    for i in range(0, len(jobs), args.batch):
        chunk = jobs[i : i + args.batch]
        ids = [template(r) for r, _ in chunk]
        t0 = time.perf_counter()
        texts = None
        if batch_generate is not None and len(chunk) > 1:
            try:
                texts = batch_generate(model, tok, ids, max_tokens=args.max_tokens, verbose=False, **kw).texts
            except TypeError:  # an mlx-lm whose batch_generate takes no sampler
                texts = None if kw else batch_generate(model, tok, ids, max_tokens=args.max_tokens, verbose=False).texts
        if texts is not None:
            dt = time.perf_counter() - t0
            for (rec, sample), text in zip(chunk, texts):
                n = len(tok.encode(text, add_special_tokens=False))
                emit(rec, sample, text, n, n < args.max_tokens, None, dt)
        else:
            for (rec, sample), p in zip(chunk, ids):
                t1 = time.perf_counter()
                text = generate(model, tok, prompt=p, max_tokens=args.max_tokens, verbose=False, **kw)
                n = len(tok.encode(text, add_special_tokens=False))
                emit(rec, sample, text, n, n < args.max_tokens, None, time.perf_counter() - t1)


def openai_headers() -> dict:
    headers = {"Content-Type": "application/json"}
    if os.environ.get("BASELINE_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['BASELINE_API_KEY']}"
    return headers


def wait_ready(args):
    """Poll GET <base_url>/models until the server answers (an engine loading a large model takes minutes)."""
    url = args.base_url.rstrip("/") + "/models"
    t0 = time.perf_counter()
    while True:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=openai_headers()), timeout=10) as r:
                if r.status == 200:
                    print(f"server ready after {time.perf_counter() - t0:.0f}s", flush=True)
                    return
        except Exception:  # noqa: BLE001
            pass
        if time.perf_counter() - t0 > args.wait_ready:
            sys.exit(f"{url}: no answer after {args.wait_ready:.0f}s")
        time.sleep(10)


def openai_request(args, rec, sample, max_tokens) -> urllib.request.Request:
    body = {"model": args.model, "messages": messages(rec), "max_tokens": max_tokens,
            "temperature": args.temperature, "stream": True, "stream_options": {"include_usage": True},
            **args.extra_body}
    if args.temperature > 0:
        body["seed"] = sample
    return urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                  headers=openai_headers())


def warmup(args, rec):
    t0 = time.perf_counter()
    with urllib.request.urlopen(openai_request(args, rec, 0, args.warmup_tokens), timeout=args.timeout) as resp:
        for _ in resp:
            pass
    print(f"warm-up request ({args.warmup_tokens} tokens, not counted): {time.perf_counter() - t0:.1f}s", flush=True)


def run_openai(jobs, args, emit, count):
    def one(rec, sample):
        if expired(args):
            return
        req = openai_request(args, rec, sample, args.max_tokens)
        t0 = time.perf_counter()
        ttft, parts, usage, finish = None, [], None, None
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                js = json.loads(data)
                usage = js.get("usage") or usage
                for ch in js.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    if piece and ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(piece)
                    finish = ch.get("finish_reason") or finish
        text = "".join(parts)
        n = int(usage["completion_tokens"]) if usage and usage.get("completion_tokens") else count(text)
        emit(rec, sample, text, n, finish == "stop", ttft, time.perf_counter() - t0)

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for f in [ex.submit(one, r, s) for r, s in jobs]:
            f.result()


def run_cmd(jobs, args, emit, count):
    for rec, sample in jobs:
        if expired(args):
            break
        with tempfile.TemporaryDirectory() as d:
            pf, mf = Path(d) / "prompt.txt", Path(d) / "messages.json"
            pf.write_text(messages(rec)[-1]["content"], encoding="utf-8")
            mf.write_text(json.dumps(messages(rec), ensure_ascii=False), encoding="utf-8")
            cmd = args.cmd.format(prompt=shlex.quote(str(pf)), messages=shlex.quote(str(mf)), max_tokens=args.max_tokens)
            t0 = time.perf_counter()
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=args.timeout)
            if r.returncode != 0:
                print(f"  {rec['id']}: exit {r.returncode}: {r.stderr[-300:]}", file=sys.stderr, flush=True)
            text = r.stdout
            n = count(text)
            emit(rec, sample, text, n, n < args.max_tokens, None, time.perf_counter() - t0)


# ------------------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("backend", nargs="?", choices=["ours", "ours_batch", "mlx", "openai", "cmd"])
    ap.add_argument("--engine-file", type=Path, default=None, help="JSON with an \"engines\" list (e5_engines.json)")
    ap.add_argument("--engine", default="", help="name in --engine-file: its backend, base_url, model, cmd")
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--n", type=int, default=0, help="prompts from --offset (0 = to the end)")
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("QUALITY_STEPS", "768")) + 1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=1, help="samples per prompt (use with --temperature > 0)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fresh", action="store_true", help="start --out over instead of skipping finished ids "
                    "(a resumed run's wall time covers only its own part, so throughput runs use this)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--batch", type=int, default=64, help="mlx: prompts per batch_generate call")
    ap.add_argument("--cache-gb", type=float, default=float(os.environ.get("CACHE_GB", "4")), help="ours: expert cache")
    ap.add_argument("--rows", type=int, default=256, help="ours_batch: sequences in flight")
    ap.add_argument("--prefill-tokens", type=int, default=8192, help="ours_batch: prompt tokens per prefill sweep")
    ap.add_argument("--seed", type=int, default=0, help="ours_batch: sampling seed (openai: each request's seed is its sample)")
    ap.add_argument("--base-url", default=None, help="openai (default http://127.0.0.1:8080/v1)")
    ap.add_argument("--concurrency", type=int, default=None, help="openai: requests in flight (default 1)")
    ap.add_argument("--extra-body", default=None, help="openai: JSON object merged into every request")
    ap.add_argument("--wait-ready", type=float, default=0.0, help="openai: wait up to this many s for the server")
    ap.add_argument("--warmup-tokens", type=int, default=0, help="openai: one uncounted request of this length first")
    ap.add_argument("--max-wall-s", type=float, default=0.0, help="start no new request after this many s (0 = no limit)")
    ap.add_argument("--no-power", action="store_true", help="the server runs on another machine: no board power")
    ap.add_argument("--server-host", default="", help="where the engine runs, for the summary (default: this Mac)")
    ap.add_argument("--cmd", default=None)
    ap.add_argument("--timeout", type=float, default=7200.0)
    ap.add_argument("--tokenizer", default=os.environ.get("TOKENIZER", "~/models/dsv41-mac/tokenizer.json"),
                    help="openai/cmd: counts tokens when the backend does not report them")
    args = ap.parse_args()
    spec = {}
    if args.engine:
        spec = next((e for e in json.loads(args.engine_file.read_text())["engines"] if e["name"] == args.engine), None)
        if spec is None:
            sys.exit(f"no engine {args.engine!r} in {args.engine_file}")
        args.backend = spec["backend"]
        for k in ("base_url", "model", "cmd", "concurrency", "extra_body"):
            if getattr(args, k) is None and k in spec:  # the command line wins over the engine file
                v = spec[k]
                setattr(args, k, v[0] if k == "concurrency" and isinstance(v, list) else v)
        if spec.get("power") is False:
            args.no_power = True
    if args.backend is None:
        sys.exit("give a backend or --engine-file/--engine")
    args.base_url = args.base_url or "http://127.0.0.1:8080/v1"
    args.model = args.model or ""
    args.cmd = args.cmd or ""
    args.concurrency = args.concurrency or 1
    args.extra_body = json.loads(args.extra_body) if isinstance(args.extra_body, str) else (args.extra_body or {})
    args.deadline = None
    if args.backend == "openai" and args.wait_ready > 0:
        wait_ready(args)

    recs = load_prompts(args.prompts, args.offset, args.n)
    have = set()
    if args.fresh and args.out.exists():
        args.out.unlink()
    if args.out.exists():
        for x in args.out.read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                have.add((r["id"], str(r.get("sample", "0"))))
    todo = [(r, s) for s in range(args.samples) for r in recs if (r["id"], str(s)) not in have]
    try:
        prompt_file = str(args.prompts.resolve().relative_to(REPO))
    except ValueError:
        prompt_file = str(args.prompts.resolve())
    print(f"{args.backend}: {len(recs)} prompts x {args.samples}, {len(have)} done, {len(todo)} to run, max_tokens {args.max_tokens}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    fp = args.out.open("a", encoding="utf-8")
    stats = {"tokens": 0, "n": 0, "ttft": [], "rate": [], "decode_rate": []}

    def emit(rec, sample, text, n_tokens, finished, ttft, gen_s):
        row = {"id": rec["id"], "sample": str(sample), "text": text, "n_tokens": int(n_tokens), "finished": bool(finished),
               "prompt_file": prompt_file, "ttft_s": None if ttft is None else round(ttft, 3), "gen_s": round(gen_s, 3)}
        with lock:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            fp.flush()
            stats["tokens"] += int(n_tokens)
            stats["n"] += 1
            stats["rate"].append(n_tokens / max(gen_s, 1e-9))
            if ttft is not None:
                stats["ttft"].append(ttft)
                if n_tokens > 1 and gen_s > ttft:
                    stats["decode_rate"].append((n_tokens - 1) / (gen_s - ttft))
            if stats["n"] % 25 == 0:
                print(f"  {stats['n']}/{len(todo)}", flush=True)

    if args.backend == "openai" and args.warmup_tokens and todo:
        warmup(args, todo[0][0])
    args.batch_stats = None
    if args.backend in ("ours", "ours_batch"):  # loaded before the clock starts, like a server
        from deepinfer_mac import LLM

        args.llm = LLM(expert_cache_gb=args.cache_gb)
    power, count = Power(not args.no_power), Counter(args.tokenizer)
    power.start()
    t0 = time.perf_counter()
    if args.max_wall_s > 0:
        args.deadline = t0 + args.max_wall_s
    if args.backend == "ours":
        run_ours(todo, args, emit)
    elif args.backend == "ours_batch":
        run_ours_batch(todo, args, emit)
    elif args.backend == "mlx":
        run_mlx(todo, args, emit)
    elif args.backend == "openai":
        run_openai(todo, args, emit, count)
    else:
        if not args.cmd:
            sys.exit("cmd backend needs --cmd")
        run_cmd(todo, args, emit, count)
    wall = time.perf_counter() - t0
    watts = power.stop()
    fp.close()
    summ = {"backend": args.backend, "engine": args.engine or args.backend, "model": args.model or None, "sequences": stats["n"], "samples": args.samples,
            "temperature": args.temperature, "max_tokens": args.max_tokens,
            "wall_s": round(wall, 2), "gen_tokens": stats["tokens"], "tok_s": round(stats["tokens"] / max(wall, 1e-9), 3),
            "ttft_median_s": round(float(np.median(stats["ttft"])), 3) if stats["ttft"] else None,
            "request_tok_s_median": round(float(np.median(stats["rate"])), 3)
            if stats["rate"] and args.backend not in ("mlx", "ours_batch") and args.concurrency == 1 else None,
            "decode_tok_s_median": round(float(np.median(stats["decode_rate"])), 3) if stats["decode_rate"] else None,
            "watts": None if watts is None else round(watts, 2),
            "j_per_token": None if not watts or not stats["tokens"] else round(watts * wall / stats["tokens"], 4),
            "token_count": "backend" if args.backend in ("ours", "ours_batch", "mlx") else ("tokenizer" if count.tok else "estimate"),
            "concurrency": {"openai": args.concurrency, "ours_batch": args.rows}.get(args.backend, 1), "host": os.uname().nodename,
            "batch": args.batch_stats,
            "server_host": args.server_host or os.uname().nodename, "not_started": len(todo) - stats["n"],
            "extra_body": args.extra_body or None, "note": spec.get("note")}
    Path(str(args.out.with_suffix("")) + ".summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
