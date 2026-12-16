"""One model owner, FIFO admission, and in-flight slot replacement for text requests."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
from time import perf_counter
from typing import Callable

import numpy as np

from .engine import EOS_ID, LLM, SamplingParams, sample_lp


@dataclass(eq=False)
class Request:
    ids: list[int]
    sp: SamplingParams
    images: list | None
    send: Callable
    cancelled: threading.Event = field(default_factory=threading.Event)
    submitted: float = field(default_factory=perf_counter)
    count: int = 0
    last: int | None = None
    done: bool = False
    wait_ms: float = 0
    ttft_ms: float = 0
    rng: np.random.Generator = field(init=False)

    def ready(self, cached):
        self.rng = np.random.default_rng(self.sp.seq_seed if self.sp.seq_seed is not None else self.sp.seed)
        self.wait_ms = (perf_counter() - self.submitted) * 1000
        self.send("ready", cached)

    def token(self, token, logprob=None, top=None):
        if not self.count:
            self.ttft_ms = (perf_counter() - self.submitted) * 1000
        self.count += 1
        self.last = token
        if token != EOS_ID:
            lps = [(logprob, top)] if getattr(self.sp, "want_logprobs", False) else None
            self.send("tok", (token, lps))

    def finish(self):
        self.done = True
        self.send("end", self.last == EOS_ID or self.count < self.sp.max_tokens)


class Scheduler:
    """Keep single-turn reuse for lone/cached requests. Batch short cold bursts only."""

    def __init__(self, llm: LLM, rows: int):
        if not 1 <= rows <= 8:
            raise ValueError("serve rows must be between 1 and 8")
        self.llm = llm
        self.rows = rows
        self.pending = deque()
        self._greedy = None
        self.store_size = llm.args.n_routed_experts * sum(
            layout.nbytes for key, layout in llm.weights.experts.layouts.items() if key.startswith("L"))
        self.bandwidth = 3e9  # initial M4 estimate; update from completed prefill sweeps
        self.lock = threading.Condition()
        self.running = False
        self.active = 0
        self.stats = {"batches": 0, "refills": 0, "completed": 0, "peak_rows": 0}

    def submit(self, req):
        with self.lock:
            self.pending.append(req)
            if not self.running:
                self.running = True
                threading.Thread(target=self._drain, daemon=True).start()
            self.lock.notify()

    def cancel(self, req):
        req.cancelled.set()
        with self.lock:
            if req in self.pending:
                self.pending.remove(req)

    def snapshot(self):
        with self.lock:
            return dict(self.stats, active=self.active, queued=len(self.pending), max_rows=self.rows,
                        store_bytes=self.llm.weights.experts.stats["bytes"])

    def _eligible(self, req):
        return (not req.images and not req.sp.so_args and not self.llm.dspark
                and 0 < req.sp.max_tokens and len(req.ids) + req.sp.max_tokens <= 4096
                and not self.llm.cached_prefix_len(req.ids))

    def _take(self, limit):
        # Called by the model owner with the lock held. Never jump a serial request.
        result = []
        budget = self.llm.prefill_chunk
        while self.pending and len(result) < limit:
            req = self.pending[0]
            if req.cancelled.is_set():
                self.pending.popleft()
                continue
            if len(req.ids) > budget or not self._eligible(req):
                break
            budget -= len(req.ids)
            result.append(self.pending.popleft())
        return result

    def _gather_budget(self, length):
        # Estimate the expert bytes two similarly sized prompts would read twice.
        # This uniform-routing estimate sets a waiting budget, not a latency forecast.
        a = self.llm.args
        occupancy = 1 - (1 - a.n_activated_experts / a.n_routed_experts) ** length
        duplicate_s = self.store_size * occupancy ** 2 / self.bandwidth
        return min(.1, max(.005, .005 * duplicate_s))

    def _drain(self):
        while True:
            with self.lock:
                self.active = 0
                if not self.pending:
                    self.running = False
                    return
                if self.rows > 1 and len(self.pending) < self.rows and self._eligible(self.pending[0]):
                    head = self.pending[0]
                    budget = self._gather_budget(len(head.ids))
                    self.stats["gather_budget_ms"] = round(1000 * budget, 2)
                    remaining = head.submitted + budget - perf_counter()
                    self.lock.wait_for(lambda: len(self.pending) >= self.rows, timeout=remaining)
                batch = self._take(self.rows) if self.rows > 1 else []
                if not batch:
                    if not self.pending:
                        continue
                    batch = [self.pending.popleft()]
                self.active = len(batch)
                self.stats["peak_rows"] = max(self.active, self.stats["peak_rows"])
            self._start_bytes = self.llm.weights.experts.stats["bytes"]
            try:
                if len(batch) == 1:
                    self._single(batch)
                else:
                    self._batch(batch)
            except Exception as exc:
                for req in batch:
                    if not req.done and not req.cancelled.is_set():
                        req.send("err", repr(exc))

    def _complete(self, req):
        with self.lock:
            self.stats["completed"] += 1
            self.stats["last_queue_ms"] = round(req.wait_ms, 2)
            if req.count:
                self.stats["last_ttft_ms"] = round(req.ttft_ms, 2)
        req.finish()

    def _single(self, batch):
        req = batch[0]
        if req.cancelled.is_set():
            return
        req.ready(0 if req.images else self.llm.cached_prefix_len(req.ids))
        promote = self.rows > 1 and self._eligible(req)
        stream = self.llm._stream(req.ids, req.sp, req.images, req.rng)
        for out in stream:
            if req.cancelled.is_set():
                return
            req.token(out.token_id, out.token_logprobs, out.top_logprobs)
            if promote and not self._finished(req) and self.pending:
                with self.lock:
                    fresh = self._take(self.rows - 1)
                if fresh:
                    # stream yields before feeding the sampled token. Its finally
                    # publishes precisely the state needed by the next batched step.
                    stream.close()
                    batch.extend(fresh)
                    self._batch(batch, self.llm._state)
                    return
        self._complete(req)

    @staticmethod
    def _finished(req):
        return (req.count >= req.sp.max_tokens or req.last in req.sp.stop_token_ids
                or (req.last == EOS_ID and not req.sp.ignore_eos))

    def _sample_rows(self, requests, scores):
        """Transfer only token IDs when the entire batch needs unscored greedy output."""
        greedy = all(r.sp.temperature <= 0 and not getattr(r.sp, "want_logprobs", False)
                     and r.sp.blacklist == SamplingParams.blacklist for r in requests)
        if greedy:
            if self._greedy is None:
                from .batch_job import make_sampler

                self._greedy = make_sampler(0, self.llm.args.vocab_size)
            outputs = self._greedy(scores).tolist()
        else:
            outputs = np.array(scores)

        emitted = 0
        for req, output in zip(requests, outputs):
            if req.cancelled.is_set():
                continue
            if greedy:
                req.token(output)
            else:
                req.token(*sample_lp(output, req.sp, req.rng))
            emitted += 1
            if self._finished(req):
                self._complete(req)
        return emitted

    def _prefill(self, requests):
        from .batch import prefill_ragged_prompts

        for req in requests:
            req.ready(0)
        metrics = self.llm.weights.experts.stats
        start, read = perf_counter(), metrics["bytes"]
        states, scores, _ = prefill_ragged_prompts(self.llm.model, [r.ids for r in requests])
        elapsed = perf_counter() - start
        payload = metrics["bytes"] - read
        if payload:
            self.bandwidth = .75 * self.bandwidth + .25 * payload / elapsed
        with self.lock:
            self.stats["prefill_sweeps"] = self.stats.get("prefill_sweeps", 0) + 1
            self.stats["batch_prefill_bytes"] = self.stats.get("batch_prefill_bytes", 0) + payload
        self._sample_rows(requests, scores)
        return states

    def _batch(self, batch, promoted=None):
        from .batch import RaggedBatchState, step

        with self.lock:
            self.stats["batches"] += 1
            self.active = len(batch)
            self.stats["peak_rows"] = max(self.active, self.stats["peak_rows"])
        model = self.llm.model
        if promoted is None:
            states = self._prefill(batch)
        else:
            states = [promoted, *self._prefill(batch[1:])]
        bs = RaggedBatchState(model, states, 0, max_pos_cap=4100, fp8=False)
        del states
        emitted = sum(r.count for r in batch)
        while batch:
            free = [i for i, r in enumerate(batch) if r.done or r.cancelled.is_set()]
            if free or (len(batch) < self.rows and self.pending):
                with self.lock:
                    fresh = self._take(len(free) + self.rows - len(batch))
                old_size = len(batch)
                extra = len(fresh) - len(free)
                if extra > 0:
                    # Fork only to allocate the new rows. replace_slot overwrites
                    # all of their accessible state before the next decode step.
                    bs.select_rows(list(range(bs.B)) + [0] * extra)
                    batch.extend(fresh[len(free):])
                for i, req in zip(free, fresh):
                    batch[i] = req
                if fresh:
                    with self.lock:
                        self.stats["refills"] += len(fresh)
                    targets = free + list(range(old_size, bs.B))
                    for i, state in zip(targets, self._prefill(fresh)):
                        bs.replace_slot(i, state)
                    emitted += sum(r.count for r in fresh)
                keep = [i for i, r in enumerate(batch) if not r.done and not r.cancelled.is_set()]
                if not keep:
                    break
                if len(keep) < len(batch):
                    bs.select_rows(keep)
                    batch[:] = [batch[i] for i in keep]
                with self.lock:
                    self.active = len(batch)
                    self.stats["peak_rows"] = max(self.active, self.stats["peak_rows"])
            logits = step(model, bs, [r.last for r in batch])
            emitted += self._sample_rows(batch, logits)
        self.llm.last_stats = {"output_tokens": emitted, "reused_tokens": 0,
                               "expert_GB_read": round((model.w.experts.stats["bytes"] - self._start_bytes) / 1e9, 3)}
