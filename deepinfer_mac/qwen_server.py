"""Single-owner Qwen3 greedy chat endpoint for converted Mac slabs."""
import asyncio
from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
import json
from pathlib import Path
from time import perf_counter, time
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from .qwen_pages import PromptPages
from .paged_attention import JointMemoryBudget, PagedWave

_FORK_MIN_CONTEXT = 4096
_PACKED_FORK_CONTEXT = 8192
_MAX_FORK_SUFFIX = 64
_RECLAIM_PREFILL_CONTEXT = 8192
_WIDE_FORK_ROWS = 8
_WIDE_FORK_WAIT_S = 0.012

try:
    import qwen_slab_engine as qwen
except ModuleNotFoundError as exc:
    if exc.name != "qwen_slab_engine":
        raise
    from scripts import qwen_slab_engine as qwen


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class Chat(BaseModel):
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(default=256, gt=0)
    temperature: Literal[0] = 0
    stream: bool = False


def compact_request(chat):
    """Bound the padded KV footprint of extended waves without tokenizing on the event loop."""
    return (chat.max_tokens <= 128 and len(chat.messages) == 1
            and len(chat.messages[0].content.encode("utf-8")) <= 256)


class ReplyQueue(asyncio.Queue):
    cancelled = False
    skips = 0


class LatencyBudgetScheduler:
    """Mixed-length prefill/decode latency budget controller (Roadmap #25).

    Sizes the next prefill chunk from observed recent chunk latency and the oldest
    active decode request's remaining ITL budget; force-admits aged short requests
    to avoid indefinite sharing stalls while capping long-request bypasses.
    """

    def __init__(
        self,
        target_decode_itl_ms: float = 50.0,
        *,
        min_chunk: int = 32,
        max_chunk: int = 512,
        default_chunk: int = 256,
        max_short_wait_ms: float = 100.0,
        max_long_skips: int = 4,
        init_ms_per_token: float = 0.2,
    ):
        self.target_decode_itl_ms = max(1.0, float(target_decode_itl_ms))
        self.min_chunk = max(1, int(min_chunk))
        self.max_chunk = max(self.min_chunk, int(max_chunk))
        self.default_chunk = max(self.min_chunk, min(self.max_chunk, int(default_chunk)))
        self.max_short_wait_ms = max(0.0, float(max_short_wait_ms))
        self.max_long_skips = max(1, int(max_long_skips))
        self.ms_per_token = max(1e-4, float(init_ms_per_token))
        self.chunk_history: list[int] = []
        self.forced_short_admits = 0
        self.long_skip_caps = 0
        self.decode_yields = 0

    def observe_prefill(self, tokens: int, elapsed_s: float) -> None:
        if tokens <= 0 or elapsed_s <= 0:
            return
        sample = (elapsed_s * 1000.0) / tokens
        self.ms_per_token = 0.7 * self.ms_per_token + 0.3 * max(1e-4, sample)

    def next_prefill_chunk(
        self,
        oldest_decode_wait_ms: float,
        remaining_tokens: int,
        *,
        base_chunk: int | None = None,
        yield_on_exhaust: bool = False,
    ) -> int:
        if remaining_tokens <= 0:
            return 0
        cap = min(self.max_chunk, base_chunk) if base_chunk is not None else self.max_chunk
        budget_ms = self.target_decode_itl_ms - max(0.0, oldest_decode_wait_ms)
        if budget_ms <= 0.0:
            if yield_on_exhaust:
                self.decode_yields += 1
                return 0
            chunk = min(self.min_chunk, remaining_tokens)
            self.chunk_history.append(chunk)
            return chunk
        est = int(budget_ms / self.ms_per_token)
        # Align down to 32-token blocks for clean prefill kernel tiling.
        if est >= 32:
            est = (est // 32) * 32
        chunk = max(self.min_chunk, min(cap, est))
        chunk = min(chunk, remaining_tokens)
        self.chunk_history.append(chunk)
        return chunk

    def choose_admission_index(
        self,
        ages_ms: list[float],
        is_short: list[bool],
        skip_counts: list[int],
        *,
        share_scores: list[float] | None = None,
    ) -> int:
        if len(ages_ms) <= 1:
            return 0
        # Never starve a long request past `max_long_skips`.
        if skip_counts[0] >= self.max_long_skips:
            self.long_skip_caps += 1
            return 0
        # Force-admit aged short requests before chasing prefix sharing.
        aged_shorts = [i for i, (age, sh) in enumerate(zip(ages_ms, is_short)) if sh and age >= self.max_short_wait_ms]
        if aged_shorts:
            pick = max(aged_shorts, key=lambda i: ages_ms[i])
            if pick != 0:
                self.forced_short_admits += 1
            return pick
        if share_scores is not None:
            best = max(range(len(share_scores)), key=lambda i: share_scores[i])
            if share_scores[best] > share_scores[0]:
                return best
        return 0

    def stats(self) -> dict:
        return {
            "target_decode_itl_ms": self.target_decode_itl_ms,
            "ms_per_token": self.ms_per_token,
            "chunks_scheduled": len(self.chunk_history),
            "last_chunk": self.chunk_history[-1] if self.chunk_history else None,
            "forced_short_admits": self.forced_short_admits,
            "long_skip_caps": self.long_skip_caps,
            "decode_yields": self.decode_yields,
        }


class Backend:
    def __init__(self, root, cache_gb, draft_tokens, draft_root, paged=False, *, prefill_chunk=None, kv_bits=16,
                 q8_prefill_mode: str | None = None, q8_q_tile: int = 8, cascade: bool = False,
                 adaptive_split: bool = False, allow_split_64: bool = False,
                 fused_slot_write: bool = False, qgroup_override: int | None = None,
                 simds_override: int | None = None, chip: str | None = None,
                 on_demand_growth: bool = False, memory_budget: JointMemoryBudget | None = None,
                 latency_budget_ms: float | None = None):
        self.paged = paged
        self.kv_bits = kv_bits
        if kv_bits not in (8, 16):
            raise ValueError("Qwen KV precision is 8 or 16 bits")
        if q8_prefill_mode not in (None, "legacy", "paged_write", "direct_read"):
            raise ValueError(f"Unsupported q8_prefill_mode: {q8_prefill_mode}")
        self.q8_prefill_mode = q8_prefill_mode
        self.q8_q_tile = q8_q_tile
        self.cascade = cascade
        self.adaptive_split = adaptive_split
        self.allow_split_64 = allow_split_64
        self.fused_slot_write = fused_slot_write
        self.qgroup_override = qgroup_override
        self.simds_override = simds_override
        self.chip = chip
        self.on_demand_growth = on_demand_growth
        self.memory_budget = memory_budget
        self.latency_scheduler = (
            LatencyBudgetScheduler(target_decode_itl_ms=latency_budget_ms, default_chunk=prefill_chunk or 256)
            if latency_budget_ms is not None
            else None
        )
        self.prefill_chunk = prefill_chunk
        self.peak_shared_pages = 0
        self.peak_borrowed_pages = 0
        self.mixed_steps = 0
        self.peak_contiguous_kv_bytes = 0
        self.contiguous_kv_copy_bytes = 0
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.eos = self.tokenizer.token_to_id("<|im_end|>")
        self.draft_tokens = draft_tokens
        if not 0 <= draft_tokens <= 255:
            raise ValueError("Qwen lookup supports 0 to 255 draft tokens")
        self.lookup_stats = qwen.StreamLookupStats()
        self.session = None
        self.history = OrderedDict()
        self.pages = PromptPages()
        self.draft = None
        self.reused = 0
        if draft_root:
            from mlx_lm.utils import load_model
            draft_root = Path(draft_root)
            if Tokenizer.from_file(str(draft_root / "tokenizer.json")).get_vocab() != self.tokenizer.get_vocab():
                raise ValueError("draft and target vocabularies differ")
            self.draft, _ = load_model(draft_root)
        self.model = qwen.QwenSlabModel(root, cache_gb=cache_gb, cold_start=False)
        self.resident = self.model.a.is_moe and (
            self.model.store.slabs["L00"].slots >= len(self.model.layers) * self.model.a.n_experts)
        if paged and (draft_tokens or not self.resident or self.model.a.head_dim not in (32, 64, 128)):
            self.model.close()
            raise ValueError("paged attention requires resident greedy Qwen with head dimension 32, 64 or 128")
        if kv_bits == 8 and (draft_tokens or not self.model.a.is_moe or self.model.a.head_dim not in (32, 64, 128)):
            self.model.close()
            raise ValueError("8-bit KV requires greedy Qwen MoE with head dimension 32, 64 or 128")

    def encode(self, chat):
        turns = [f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in chat.messages]
        text = "".join(turns) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        system = turns[0] if chat.messages[0].role == "system" else None
        return system, self.tokenizer.encode(text).ids

    def fork_prefix(self, encoded, minimum):
        session = self.session
        if session is None or session.kv is None or session.kv.length < minimum:
            return 0
        common = len(session.prefix)
        for system, ids in encoded.values():
            if system != self.system:
                return 0
            common = min(common, len(ids) - 1)
            for i in range(common):
                if session.prefix[i] != ids[i]:
                    common = i
                    break
            if common < minimum:
                return 0
        return common if max(len(ids) for _, ids in encoded.values()) - common <= _MAX_FORK_SUFFIX else 0

    def has_long_prefix(self):
        session = self.session
        return (self.paged and session is not None and session.kv is not None
                and session.kv.length >= _PACKED_FORK_CONTEXT)

    def wide_fork(self, chats):
        if not self.has_long_prefix() or any(chat.max_tokens > 128 for chat in chats):
            return None
        encoded = {row: self.encode(chat) for row, chat in enumerate(chats)}
        common = self.fork_prefix(encoded, _PACKED_FORK_CONTEXT)
        if common:
            return encoded, common

    def fresh_batch(self, rows, width):
        encoded = {row: self.encode(chat) for row, chat in rows}
        limit = self.prefill_chunk or (1024 if width > 16 else 512)
        if sum(len(ids) for _, ids in encoded.values()) <= limit:
            return encoded

    def prepare(self, chat, *, encoded=None):
        system, ids = self.encode(chat) if encoded is None else encoded
        self.reused = 0
        if self.resident:
            if self.session is None:
                self.pages = PromptPages()
            if self.session is None or self.system != system:
                self.session = qwen.QwenSession(self.model, [], prefill_chunk=self.prefill_chunk or 256)
                self.system = system
            self.reused = self.session.reuse_prompt(ids)
            pages = self.pages.lookup(system, ids)
            if len(pages) * self.pages.size > self.reused:
                self.session.kv = self.pages.restore(pages)
                self.reused = self.session.kv.length
                self.session.prefix = ids[:self.reused]
        return ids[self.reused:]

    def restore_complete_prompt(self, encoded):
        # Exact terminal replay uses a contiguous KV snapshot. The opt-in
        # paged path keeps its shared prefixes and private suffix prefill.
        if self.paged:
            return None
        system, ids = encoded
        session = self.session
        if (session is not None and self.system == system and session.first_token is not None
                and session.prefix == ids):
            # The live document already owns the full prompt KV, even when
            # it exceeds the shared page-cache budget.
            self.reused = len(ids)
            return session.first_token
        hit = self.pages.lookup_complete(system, ids)
        if hit is None:
            return None
        first, pages = hit
        if self.session is None or self.system != system:
            self.session = qwen.QwenSession(self.model, [], prefill_chunk=self.prefill_chunk or 256)
        self.system = system
        self.session.prefix = list(ids)
        self.session.kv = self.pages.restore(pages)
        self.session.first_token = first
        self.reused = len(ids)
        return first

    def save_prompt(self, first=None):
        if first is not None:
            self.session.first_token = first
        return self.pages.store(self.system, self.session.prefix, self.session.kv,
                                None if self.paged else self.session.first_token)

    @staticmethod
    def family(chat):
        # Templates often share an instruction and vary in the data that follows.
        return (chat.messages[0].content[:64], chat.messages[-1].content[:64])

    def remember(self, chat, signature):
        key = self.family(chat)
        self.history[key] = signature
        self.history.move_to_end(key)
        if len(self.history) > 256:
            self.history.popitem(last=False)

    def generate(self, chat):
        if self.kv_bits == 8:
            for events in self.batch([chat]):
                for _, text, finish in events:
                    yield text, finish
            return
        encoded = self.encode(chat)
        first = self.restore_complete_prompt(encoded) if self.resident and not self.draft_tokens else None
        if first is not None:
            stream = self.session.replay_prompt(first, chat.max_tokens)
        elif self.resident:
            suffix = self.prepare(chat, encoded=encoded)
            stream = self.session.steps(suffix, chat.max_tokens, retain_prompt=True,
                                        draft_tokens=self.draft_tokens, draft_model=self.draft)
        else:
            suffix = self.prepare(chat, encoded=encoded)
            if self.draft_tokens:
                steps = qwen.slab_lookup_steps(self.model, suffix, chat.max_tokens, self.draft_tokens,
                                                prefill_chunk=self.prefill_chunk, stats=self.lookup_stats,
                                                draft_model=self.draft)
            else:
                steps = qwen.slab_greedy_steps(self.model, suffix, chat.max_tokens)
            stream = (token for token, _ in steps)
        decoder = DecodeStream(skip_special_tokens=True)
        try:
            for i, token in enumerate(stream):
                if self.resident and i == 0 and first is None:
                    self.save_prompt(token)
                if token == self.eos:
                    yield "", "stop"
                    return
                piece = decoder.step(self.tokenizer, token)
                if piece:
                    yield piece, None
            yield "", "length"
        finally:
            stream.close()

    def batch(self, chats):
        """Offline entry point using the same worker as the HTTP scheduler."""
        if self.draft_tokens or (len(chats) == 1 and self.kv_bits == 16):
            for row, chat in enumerate(chats):
                for text, finish in self.generate(chat):
                    yield [(row, text, finish)]
            return
        batch = RollingBatch(self, isolated=len(chats) == 1)
        additions = list(enumerate(chats))
        fork = self.wide_fork(chats) if len(chats) == _WIDE_FORK_ROWS else None
        fresh = (self.fresh_batch(additions, len(chats))
                 if fork is None and self.resident and not self.paged and len(chats) >= 8
                 and all(compact_request(c) for c in chats) else None)
        try:
            while additions or batch.rows or batch.prefills:
                events = batch.advance(additions, [], fork, fresh)
                additions = []
                fork = fresh = None
                if events:
                    yield events
        finally:
            batch.close()


class RollingBatch:
    """Worker-owned state. Only committed positions survive a change of membership."""

    def __init__(self, backend, expert_affinity=False, *, streamed_prefill_limit=2048, isolated=False):
        self.expert_affinity = expert_affinity
        self.backend = backend
        self.streamed_prefill_limit = streamed_prefill_limit
        # One synchronous request (Backend.batch with a single chat): nothing else can arrive.
        self.isolated = isolated
        self.slots = None
        self.wave = self.stream = None
        self.rows = {}
        self.prefills = {}

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def start_decode(self):
        from mlx import core as mx

        model = self.backend.model

        if self.backend.paged:
            old_session_kv = self.backend.session.kv if self.backend.session is not None else None
            if self.wave is None:
                self.wave = PagedWave(
                    model,
                    kv_bits=self.backend.kv_bits,
                    reclaim_borrowed_prefix=(self.backend.kv_bits == 8),
                    cascade=self.backend.cascade,
                    adaptive_split=self.backend.adaptive_split,
                    allow_split_64=self.backend.allow_split_64,
                    chip=self.backend.chip,
                    qgroup_override=self.backend.qgroup_override,
                    simds_override=self.backend.simds_override,
                    fused_slot_write=self.backend.fused_slot_write,
                    on_demand_growth=self.backend.on_demand_growth,
                    budget=self.backend.memory_budget,
                )
            self.order = list(self.rows)
            self.wave.bind(list(self.rows.values()))
            if (
                self.backend.kv_bits == 8
                and self.wave.prefix is not None
                and self.backend.session is not None
                and old_session_kv is not None
            ):
                if old_session_kv.base is None and old_session_kv.length == self.wave.prefix.length:
                    self.backend.session.kv = self.wave.prefix
                elif old_session_kv.base is not None and old_session_kv.base.length == self.wave.prefix.length:
                    old_session_kv.base = self.wave.prefix
            self.backend.peak_shared_pages = max(self.backend.peak_shared_pages, self.wave.shared)
            self.backend.peak_borrowed_pages = max(self.backend.peak_borrowed_pages, self.wave.borrowed)
        else:
            self.bind_contiguous(model)
        states = [self.rows[r] for r in self.order]
        length = max(state.remaining for state in states)
        tokens = mx.array([state.token for state in states])
        for state in states:
            state.kv = None
            state.owned_kv = False
        self.stream = qwen._decode_steps(model, self.wave, self.slots, tokens, length)

    def bind_contiguous(self, model):
        # Preserve surviving physical slots. New requests fill holes first;
        # row membership and committed write positions are independent of
        # the device's one-token resident lookahead.
        self.close()
        if self.wave is None:
            self.wave = qwen.RollingKVState(model.a, model.lo, model.hi, self.backend.kv_bits)
            self.order = []
        previous = {row: i for i, row in enumerate(self.order)}
        arrivals = deque(row for row, state in self.rows.items() if state.kv is not None)
        order = []
        for row in self.order:
            if row in self.rows and self.rows[row].kv is None:
                order.append(row)
            elif arrivals:
                order.append(arrivals.popleft())
        order.extend(arrivals)
        sources = [self.rows[row].kv if self.rows[row].kv is not None else previous[row] for row in order]
        session = getattr(self.backend, "session", None)
        live_kv = session.kv if session is not None else None
        counts = Counter(id(s) for s in sources if isinstance(s, qwen.SeqKV))
        consume = {
            j for j, row in enumerate(order)
            if getattr(self.rows[row], "owned_kv", False)
            and isinstance(sources[j], qwen.SeqKV)
            and sources[j] is not live_kv
            and sources[j].base is None
            and counts[id(sources[j])] == 1
        }
        slots = self.wave.rebind(sources, [self.rows[row].position for row in order], consume=consume)
        self.order = [order[j] for j in slots]

    def finish_prefill(self, row, state, session, first, events, *, cached=False):
        backend = self.backend
        if not cached:
            backend.save_prompt(first)
        if backend.paged:
            state.prompt_tokens = tuple(session.prefix)
        state.kv = session.kv
        state.owned_kv = not cached and session.kv.base is None
        state.position = session.kv.length
        state.session = state.suffix = None
        del self.prefills[row]
        if state.emit(row, first, backend, events):
            self.close()
            self.rows[row] = state

    def prefill_forks(self, encoded, common, events):
        """Finish a warmed document burst with one batched suffix prefill."""
        backend = self.backend
        suffixes = [ids[common:] for _, ids in encoded.values()]
        prefix = backend.session.kv.prefix(common)
        # At shorter contexts native batched GQA is faster than carrying
        # a custom branch mask. Long prefixes amortize that mask.
        hidden, copies = qwen._fork_resident(backend.model, self.slots, prefix, suffixes,
                                             pack_shared_prefix=common >= _PACKED_FORK_CONTEXT)
        self.finish_resident_prefills(encoded, hidden, copies, common, events)

    def prefill_fresh(self, encoded, events):
        from mlx import core as mx
        import numpy as np

        model = self.backend.model
        prompts = [ids for _, ids in encoded.values()]
        lengths = [len(ids) for ids in prompts]
        hidden, caches, _ = qwen.prefill_stage_batch(
            model, model.embed([token for ids in prompts for token in ids]), lengths,
            resident_slots=self.slots, group_fresh=True)
        last = mx.array(np.cumsum(lengths, dtype=np.int32) - 1)
        self.finish_resident_prefills(encoded, hidden[last], caches, 0, events)

    def finish_resident_prefills(self, encoded, hidden, caches, reused, events):
        from mlx import core as mx

        backend = self.backend
        model = backend.model
        logits = model.head(mx.fast.rms_norm(hidden, model.norm, model.a.rms_norm_eps))
        tokens = mx.argmax(logits, axis=-1).tolist()
        if backend.session is None:
            backend.session = qwen.QwenSession(model, [], prefill_chunk=backend.prefill_chunk or 256)
        session = backend.session
        backend.reused = reused
        for (row, (system, ids)), kv, token in zip(encoded.items(), caches, tokens, strict=True):
            backend.system, session.prefix, session.kv = system, ids, kv
            self.finish_prefill(row, self.prefills[row], session, token, events)

    def prefill_resident(self, events, fork=None):
        from mlx import core as mx

        if fork is not None:
            self.prefill_forks(*fork, events)
            return
        backend = self.backend
        encoded = {}
        session = backend.session
        if (backend.paged and not self.expert_affinity and not self.rows and session is not None
                and session.kv is not None and session.kv.length >= _FORK_MIN_CONTEXT
                and 2 <= len(self.prefills) <= 4 and all(s.suffix is None for s in self.prefills.values())):
            encoded = {row: backend.encode(state.chat) for row, state in self.prefills.items()}
            common = backend.fork_prefix(encoded, _FORK_MIN_CONTEXT)
            if common:
                self.prefill_forks(encoded, common, events)
                return
        for row, state in list(self.prefills.items()):
            if state.suffix is None:
                request = encoded.get(row)
                if request is None:
                    request = backend.encode(state.chat)
                first = backend.restore_complete_prompt(request)
                if first is not None:
                    if self.expert_affinity:
                        state.signature = backend.history.get(Backend.family(state.chat), frozenset())
                    self.finish_prefill(row, state, backend.session, first, events, cached=True)
                    continue
                state.suffix = backend.prepare(state.chat, encoded=request)
                state.session = backend.session
            session = state.session
            base_chunk = backend.prefill_chunk or 256
            remaining = len(state.suffix) - state.cursor
            sched = backend.latency_scheduler
            if sched is not None and self.rows:
                now = perf_counter()
                oldest_wait_ms = max(
                    (now - getattr(r, "last_emit_s", now)) * 1000.0 for r in self.rows.values()
                )
                chunk_len = sched.next_prefill_chunk(
                    oldest_wait_ms, remaining, base_chunk=base_chunk, yield_on_exhaust=True
                )
                if chunk_len == 0:
                    break
            else:
                chunk_len = min(base_chunk, remaining)
            chunk = state.suffix[state.cursor:state.cursor + chunk_len]
            state.cursor += len(chunk)
            last = state.cursor == len(state.suffix)
            sample = [] if last and self.expert_affinity else None
            past = session.kv
            split = (backend.paged and last and past is not None and past.base is None
                     and past.length >= 4096)
            # After the first append, an unfinished prompt owns its KV. It
            # can replace a long layer at a time without duplicating the arena.
            reclaim = (past is not None and past.base is None
                       and state.cursor > len(chunk) and past.length >= _RECLAIM_PREFILL_CONTEXT)
            q8_mode = (
                backend.q8_prefill_mode
                if backend.kv_bits == 8 and backend.q8_prefill_mode in ("paged_write", "direct_read")
                else None
            )
            t_pf = perf_counter()
            h, session.kv = qwen._extend_resident(
                backend.model, self.slots, chunk, session.kv,
                route_sample=sample, split_prefix=split, reclaim_private=reclaim,
                q8_mode=q8_mode, q8_q_tile=backend.q8_q_tile,
            )
            if sched is not None:
                sched.observe_prefill(len(chunk), perf_counter() - t_pf)
            session.prefix.extend(chunk)
            if not last:
                if hasattr(session.kv, "q8_layer"):
                    mx.eval(h)
                else:
                    mx.eval(*session.kv.k.values(), *session.kv.v.values())
                break
            model = backend.model
            logits = model.head(mx.fast.rms_norm(h[-1:], model.norm, model.a.rms_norm_eps))
            first = mx.argmax(logits, axis=-1)
            if sample:
                mx.eval(first, *sample)
                state.signature = frozenset((layer, expert) for layer, a in enumerate(sample)
                                            for ids in a.tolist() for expert in ids)
                backend.remember(state.chat, state.signature)
            self.finish_prefill(row, state, session, first.item(), events)

    def prefill_streamed(self, events, *, mixed=False):
        """Share expert reads across pending prompts, retaining per-row causal KV."""
        from mlx import core as mx

        backend = self.backend
        model = backend.model
        pending = list(self.prefills.items())
        # Wide compact waves share one expert sweep across all pending rows.
        width = len(pending)
        if width > 4:
            # Each additional doubling lets the wider wave finish typical
            # short prompts in one sweep over the expert weights.
            full_width = 1 << (width - 1).bit_length()
            default_limit = min(self.streamed_prefill_limit, max(512, 32 * full_width))
        elif self.isolated and width == 1 and not mixed and backend.kv_bits == 8:
            # An isolated request has no decode row to keep responsive and no
            # request can arrive behind it, and every streamed chunk is one
            # more sweep over the expert weights. The shared worker keeps 256:
            # there a request that arrives during a 2,048-token chunk waits
            # for it (7.2 -> 28.9 s to its first token on a base M1).
            default_limit = min(2048, self.streamed_prefill_limit)
        else:
            default_limit = 256
        limit = backend.prefill_chunk or default_limit
        budget = max(1, limit // len(pending))
        ids, lengths, histories = [], [], []
        for _, state in pending:
            if state.suffix is None:
                state.suffix = backend.prepare(state.chat)
                state.kv = None
            chunk = state.suffix[state.cursor:state.cursor + budget]
            state.cursor += len(chunk)
            ids.extend(chunk)
            lengths.append(len(chunk))
            histories.append(state.kv)
        decode_rows = []
        if mixed:
            self.close()
            self.bind_contiguous(model)
            decode_rows = list(self.order)
            hd = model.embed([self.rows[r].token for r in decode_rows])
            for row in decode_rows:
                self.rows[row].kv = None
                self.rows[row].owned_kv = False
            h, caches, signatures, hd = qwen.mixed_prefill_decode_stage(
                model, model.embed(ids), lengths, histories, self.wave, hd, group_fresh=width >= 64)
            backend.mixed_steps += 1
        else:
            h, caches, signatures = qwen.prefill_stage_batch(
                model, model.embed(ids), lengths, histories=histories, group_fresh=width >= 64)
        end = 0
        ready = []
        for (row, state), length, kv, routes in zip(pending, lengths, caches, signatures):
            end += length
            state.kv = kv
            if state.cursor < len(state.suffix):
                continue
            state.owned_kv = kv.base is None
            state.position = kv.length
            state.suffix = None
            del self.prefills[row]
            if self.expert_affinity:
                state.signature = frozenset((i, e) for i, experts in routes.items() for e in experts)
                backend.remember(state.chat, state.signature)
            ready.append((row, state, end - 1))
        if ready or mixed:
            last = h[mx.array([i for _, _, i in ready])] if ready else None
            if mixed:
                last = mx.concatenate((hd, last), axis=0) if ready else hd
            logits = model.head(mx.fast.rms_norm(last, model.norm, model.a.rms_norm_eps))
            tokens = mx.argmax(logits, axis=-1).tolist()
            for row, token in zip(decode_rows, tokens):
                state = self.rows[row]
                state.position += 1
                if not state.emit(row, token, backend, events):
                    del self.rows[row]
            for (row, state, _), token in zip(ready, tokens[len(decode_rows):], strict=True):
                if state.emit(row, token, backend, events):
                    self.close()
                    self.rows[row] = state

    def advance(self, additions, cancelled, fork=None, fresh=None):
        backend = self.backend
        copied = self.wave.retained_copy_bytes if isinstance(self.wave, qwen.RollingKVState) else 0
        if backend.resident and self.slots is None:
            self.slots = backend.model.resident_slot_table()
        for row in cancelled:
            self.rows.pop(row, None)
            dropped = self.prefills.pop(row, None)
            if dropped is not None and getattr(dropped, "session", None) is not None:
                dkv = getattr(dropped.session, "kv", None)
                live_kv = getattr(getattr(backend, "session", None), "kv", None)
                if dkv is not None and dkv is not live_kv and hasattr(dkv, "cancel"):
                    dkv.cancel()
        for row, chat in additions:
            self.prefills[row] = Row(chat)
        events = []
        continuing = bool(self.rows)
        if self.wave is not None and any(r in cancelled for r in self.order):
            self.close()

        mixed = not backend.resident and continuing and bool(self.prefills)
        if fresh is not None:
            self.prefill_fresh(fresh, events)
        elif backend.resident:
            self.prefill_resident(events, fork)
        elif self.prefills:
            self.prefill_streamed(events, mixed=mixed)

        if self.rows and not mixed and (continuing or not events):
            if self.stream is None:
                self.start_decode()
            tokens, _ = next(self.stream)
            for row, token in zip(self.order, tokens):
                state = self.rows[row]
                state.position += 1
                if not state.emit(row, token, backend, events):
                    del self.rows[row]
            if len(self.rows) != len(self.order):
                self.close()
        if isinstance(self.wave, qwen.RollingKVState):
            backend.contiguous_kv_copy_bytes += self.wave.retained_copy_bytes - copied
            backend.peak_contiguous_kv_bytes = max(backend.peak_contiguous_kv_bytes, self.wave.peak_bytes)
        return events


class Row:
    def __init__(self, chat):
        self.chat = chat
        self.remaining = chat.max_tokens
        self.decoder = DecodeStream(skip_special_tokens=True)
        self.suffix = None
        self.cursor = 0
        self.owned_kv = False

    def emit(self, row, token, backend, events):
        self.token = token
        self.remaining -= 1
        self.last_emit_s = perf_counter()
        if token != backend.eos:
            text = self.decoder.step(backend.tokenizer, token)
            if text:
                events.append((row, text, None))
            if self.remaining:
                return True
        events.append((row, "", "stop" if token == backend.eos else "length"))
        return False


def choose_request(backlog, history, active):
    """Prefer predicted expert overlap, allowing at most two bypasses."""
    if len(backlog) < 2 or not active or backlog[0][1].skips >= 2:
        return 0
    def score(job):
        predicted = history.get(Backend.family(job[0]))
        return len(active & predicted) / len(predicted) if predicted else 0
    best = max(range(len(backlog)), key=lambda i: score(backlog[i]))
    if best:
        backlog[0][1].skips += 1
    return best


def create_qwen_app(root, cache_gb, draft_tokens=0, draft_root=None, *, expert_affinity=False,
                    paged=False, prefill_chunk=None, compact_rows=16, resident_compact_rows=4, kv_bits=16,
                    q8_prefill_mode: str | None = None, q8_q_tile: int = 8, cascade: bool = False,
                    adaptive_split: bool = False, fused_slot_write: bool = False,
                    on_demand_growth: bool = False, latency_budget_ms: float | None = None):
    root = Path(root)
    pending = asyncio.Queue()
    stats = dict(active=0, queued=0, completed=0, batches=0, refills=0, max_rows=1, store_bytes=0, affinity_picks=0)

    @asynccontextmanager
    async def lifespan(app):
        with ThreadPoolExecutor(1) as worker:
            loop = asyncio.get_running_loop()
            backend = await loop.run_in_executor(
                worker, partial(Backend, root, cache_gb, draft_tokens, draft_root, paged,
                                prefill_chunk=prefill_chunk, kv_bits=kv_bits,
                                q8_prefill_mode=q8_prefill_mode, q8_q_tile=q8_q_tile, cascade=cascade,
                                adaptive_split=adaptive_split, fused_slot_write=fused_slot_write,
                                on_demand_growth=on_demand_growth, latency_budget_ms=latency_budget_ms))
            if resident_compact_rows > 4 and (not backend.resident or draft_tokens or expert_affinity):
                await loop.run_in_executor(worker, backend.model.close)
                raise ValueError("wide resident waves require resident greedy Qwen without expert affinity")
            app.state.backend = backend
            pump = asyncio.create_task(dispatch(backend, worker))
            try:
                yield
            finally:
                pending.put_nowait(None)
                await pump
                await loop.run_in_executor(worker, backend.model.close)

    app = FastAPI(lifespan=lifespan)

    @app.get("/stats")
    async def metrics():
        backend = app.state.backend
        expert_io = backend.model.store.stats.copy()
        stats["store_bytes"] = expert_io["bytes"]
        stats["mixed_steps"] = backend.mixed_steps
        stats["contiguous_kv_copy_bytes"] = backend.contiguous_kv_copy_bytes
        stats["peak_contiguous_kv_bytes"] = backend.peak_contiguous_kv_bytes
        forecast = dict(predicted=sum(layer.forecast.predicted for layer in backend.model.layers.values()),
                        matched=sum(layer.forecast.matched for layer in backend.model.layers.values()))
        q8_page_stats = (
            backend.session.kv.stats()
            if backend.session is not None and hasattr(backend.session.kv, "stats")
            else None
        )
        return dict(scheduler=stats, resident=backend.resident, reused_tokens=backend.reused, prefix_bytes=backend.pages.used,
                    paged=backend.paged, kv_bits=backend.kv_bits,
                    q8_prefill_mode=backend.q8_prefill_mode, cascade=backend.cascade,
                    adaptive_split=backend.adaptive_split, fused_slot_write=backend.fused_slot_write,
                    on_demand_growth=backend.on_demand_growth,
                    latency_budget=(backend.latency_scheduler.stats() if backend.latency_scheduler is not None else None),
                    q8_page_stats=q8_page_stats,
                    streamed_lookup=vars(backend.lookup_stats),
                    expert_io=expert_io, route_forecast=forecast,
                    peak_shared_pages=backend.peak_shared_pages,
                    peak_borrowed_pages=backend.peak_borrowed_pages)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": root.name, "object": "model"}]}

    async def dispatch(backend, worker):
        loop = asyncio.get_running_loop()
        rolling = backend.model.a.is_moe and not draft_tokens
        affinity = rolling and (expert_affinity or not backend.resident)
        capacity = 4 if rolling else 1
        queued_cap = compact_rows if rolling and not backend.resident else max(_WIDE_FORK_ROWS, resident_compact_rows)
        streamed_prefill_limit = max(2048, 32 * compact_rows)
        backlog = []
        stopping = False
        while not stopping or backlog:
            if not backlog:
                first = await pending.get()
                if first is None:
                    return
                backlog.append(first)
                chat = first[0]
                if (rolling and not affinity and backend.has_long_prefix() and chat.max_tokens <= 128
                        and sum(len(m.content) for m in chat.messages) >= _PACKED_FORK_CONTEXT // 2):
                    # Allow concurrent document uploads to reach the GPU together.
                    deadline = loop.time() + _WIDE_FORK_WAIT_S
                    while len(backlog) < _WIDE_FORK_ROWS:
                        left = deadline - loop.time()
                        if left <= 0:
                            break
                        try:
                            job = await asyncio.wait_for(pending.get(), left)
                        except TimeoutError:
                            break
                        if job is None:
                            stopping = True
                            break
                        backlog.append(job)
                elif rolling and backend.resident and resident_compact_rows > 4 and first[1].compact:
                    if pending.qsize() < resident_compact_rows - 1:
                        await asyncio.sleep(_WIDE_FORK_WAIT_S)
                elif rolling and pending.empty():
                    await asyncio.sleep(0.002)
            batch = RollingBatch(backend, affinity, streamed_prefill_limit=streamed_prefill_limit) if rolling else None
            stream = None
            jobs = {}
            stats["batches"] += 1
            try:
                while True:
                    while len(backlog) < queued_cap and not pending.empty():
                        job = pending.get_nowait()
                        if job is None:
                            stopping = True
                            break
                        backlog.append(job)
                    cancelled = [r for r, out in jobs.items() if out.cancelled]
                    if cancelled and not rolling:
                        break
                    for row in cancelled:
                        del jobs[row]
                    additions = []
                    fork = None
                    fresh = None
                    # Drain a wide wave to fewer than four active rows before
                    # admitting a long prompt. Live slot IDs need not be dense.
                    limit = capacity
                    compact_pending = next((i for i, (_, out) in enumerate(backlog)
                                            if not out.compact), len(backlog))
                    ready_short = len(jobs) + compact_pending
                    if (rolling and not backend.resident and all(out.compact for out in jobs.values())
                            and (compact_pending == len(backlog) or ready_short >= 8)):
                        # Open a larger wave only when enough compact requests are ready.
                        full_width = 1 << (max(ready_short, 1).bit_length() - 1)
                        limit = max(8, min(compact_rows, full_width))
                    elif (rolling and backend.resident and resident_compact_rows > 4 and ready_short >= 8
                          and compact_pending and not batch.prefills and all(out.compact for out in jobs.values())):
                        width = min(resident_compact_rows, 1 << (ready_short.bit_length() - 1))
                        slots = [row for row in range(width) if row not in jobs]
                        vacancies = max(0, width - len(jobs))
                        front = backlog[:min(vacancies, compact_pending)]
                        if front and not any(out.cancelled for _, out in front):
                            inputs = [(row, chat) for row, (chat, _) in zip(slots, front)]
                            fresh = await loop.run_in_executor(worker, backend.fresh_batch, inputs, width)
                            if fresh is not None and not any(out.cancelled for _, out in front):
                                limit = width
                            else:
                                fresh = None
                    elif rolling and not affinity and not jobs and backend.has_long_prefix():
                        front = backlog[:_WIDE_FORK_ROWS]
                        if len(front) == _WIDE_FORK_ROWS and not any(out.cancelled for _, out in front):
                            fork = await loop.run_in_executor(worker, backend.wide_fork, [chat for chat, _ in front])
                            if fork is not None and not any(out.cancelled for _, out in front):
                                limit = _WIDE_FORK_ROWS
                            else:
                                fork = None
                    for row in range(limit):
                        if len(jobs) >= limit:
                            break
                        if row in jobs:
                            continue
                        while backlog:
                            eligible = compact_pending if limit > 4 and fork is None else len(backlog)
                            if not eligible:
                                break
                            pick = 0
                            if affinity and eligible > 1:
                                active = set()
                                for i, state in batch.rows.items():
                                    if i in jobs and i not in cancelled:
                                        active.update(state.signature)
                                for _, admitted in additions:
                                    active.update(backend.history.get(Backend.family(admitted), ()))
                                pick = choose_request(backlog[:eligible], backend.history, active)
                                stats["affinity_picks"] += int(pick != 0)
                            chat, out = backlog.pop(pick)
                            if limit > 4:
                                compact_pending -= 1
                            stats["queued"] -= 1
                            if not out.cancelled:
                                jobs[row] = out
                                additions.append((row, chat))
                                break
                    if not jobs:
                        break
                    if stats["active"]:
                        stats["refills"] += len(additions)
                    stats["active"] = len(jobs)
                    stats["max_rows"] = max(stats["max_rows"], len(jobs))
                    if rolling:
                        events = await loop.run_in_executor(worker, batch.advance, additions, cancelled, fork, fresh)
                    else:
                        if stream is None:
                            stream = backend.generate(additions[0][1])
                        text, finish = await loop.run_in_executor(worker, next, stream)
                        events = [(0, text, finish)]
                    for row, text, finish in events:
                        out = jobs[row]
                        if not out.cancelled:
                            out.put_nowait((text, finish))
                        if finish:
                            stats["completed"] += 1
                            del jobs[row]
                    stats["active"] = len(jobs)
                    if not jobs or (not rolling and jobs[0].cancelled):
                        break
            except Exception as exc:
                for out in jobs.values():
                    out.put_nowait(exc)
            finally:
                owner = batch if rolling else stream
                if owner is not None:
                    await loop.run_in_executor(worker, owner.close)
                stats["active"] = 0

    async def pieces(chat):
        out = ReplyQueue()
        out.compact = compact_request(chat)
        stats["queued"] += 1
        pending.put_nowait((chat, out))
        try:
            while True:
                event = await out.get()
                if isinstance(event, Exception):
                    raise event
                yield event
                if event[1]:
                    return
        finally:
            out.cancelled = True

    @app.post("/v1/chat/completions")
    async def completions(chat: Chat):
        meta = dict(id="chatcmpl-" + uuid4().hex, model=root.name, created=int(time()))

        async def events():
            async for content, finish in pieces(chat):
                choice = dict(index=0, delta={"content": content}, finish_reason=finish)
                yield "data: " + json.dumps(dict(meta, object="chat.completion.chunk", choices=[choice])) + "\n\n"
            yield "data: [DONE]\n\n"

        if chat.stream:
            return StreamingResponse(events(), media_type="text/event-stream")
        parts = []
        async for content, finish in pieces(chat):
            parts.append(content)
        message = dict(role="assistant", content="".join(parts))
        return dict(meta, object="chat.completion", choices=[dict(index=0, message=message, finish_reason=finish)])

    return app
