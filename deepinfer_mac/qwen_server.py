"""Single-owner Qwen3 greedy chat endpoint for converted Mac slabs."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
from pathlib import Path
from time import time
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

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


class ReplyQueue(asyncio.Queue):
    cancelled = False


class Backend:
    def __init__(self, root, cache_gb, draft_tokens, draft_root):
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.eos = self.tokenizer.token_to_id("<|im_end|>")
        self.draft_tokens = draft_tokens
        self.session = None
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
        if draft_tokens and not self.resident:
            self.model.close()
            raise ValueError("Qwen speculation requires enough cache for all experts")

    def prepare(self, chat):
        turns = [f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in chat.messages]
        text = "".join(turns) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = self.tokenizer.encode(text).ids
        self.reused = 0
        if self.resident:
            system = turns[0] if chat.messages[0].role == "system" else None
            if self.session is None or self.system != system:
                self.session = qwen.QwenSession(self.model, [])
                self.system = system
            self.reused = self.session.reuse_prompt(ids)
        return ids[self.reused:]

    def generate(self, chat):
        suffix = self.prepare(chat)
        if self.resident:
            stream = self.session.steps(suffix, chat.max_tokens, retain_prompt=True,
                                        draft_tokens=self.draft_tokens, draft_model=self.draft)
        else:
            stream = (token for token, _ in qwen.slab_greedy_steps(self.model, suffix, chat.max_tokens))
        decoder = DecodeStream(skip_special_tokens=True)
        try:
            for token in stream:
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
        """Reuse prompt KV sequentially, then decode independent rows together."""
        if len(chats) == 1:
            for text, finish in self.generate(chats[0]):
                yield [(0, text, finish)]
            return

        from mlx import core as mx

        caches, first = [], []
        for chat in chats:
            suffix = self.prepare(chat)
            first.extend(self.session.steps(suffix, 1, retain_prompt=True))
            caches.append(self.session.kv)
        decoders = [DecodeStream(skip_special_tokens=True) for _ in chats]
        live = set(range(len(chats)))
        limit = max(chat.max_tokens for chat in chats)

        def tokens():
            yield first
            ragged = len({kv.length for kv in caches}) > 1
            model = self.model
            wave = qwen.WaveKVState(model.a, caches, [1] * len(chats), model.lo, model.hi,
                                    max_new=limit, ragged=ragged)
            slots = model.resident_slot_table()
            for ids, _ in qwen._decode_steps(model, wave, slots, mx.array(first), limit - 1):
                yield ids

        for step, ids in enumerate(tokens(), 1):
            events = []
            for row in tuple(live):
                token = ids[row]
                if token != self.eos:
                    text = decoders[row].step(self.tokenizer, token)
                    if text:
                        events.append((row, text, None))
                    if step < chats[row].max_tokens:
                        continue
                live.remove(row)
                events.append((row, "", "stop" if token == self.eos else "length"))
            if events:
                yield events
            if not live:
                return


def create_qwen_app(root, cache_gb, draft_tokens=0, draft_root=None):
    root = Path(root)
    pending = asyncio.Queue()
    stats = dict(active=0, queued=0, completed=0, batches=0, refills=0, max_rows=1, store_bytes=0)

    @asynccontextmanager
    async def lifespan(app):
        with ThreadPoolExecutor(1) as worker:
            loop = asyncio.get_running_loop()
            backend = await loop.run_in_executor(worker, Backend, root, cache_gb, draft_tokens, draft_root)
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
        stats["store_bytes"] = backend.model.store.stats["bytes"]
        return dict(scheduler=stats, resident=backend.resident, reused_tokens=backend.reused)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": root.name, "object": "model"}]}

    async def dispatch(backend, worker):
        loop = asyncio.get_running_loop()
        capacity = 4 if backend.resident and not draft_tokens else 1
        while True:
            job = await pending.get()
            if job is None:
                return
            jobs = [job]
            if capacity > 1 and pending.empty():
                await asyncio.sleep(0.002)
            while len(jobs) < capacity and not pending.empty():
                more = pending.get_nowait()
                if more is None:
                    pending.put_nowait(None)
                    break
                jobs.append(more)
            stats["queued"] -= len(jobs)
            jobs = [(chat, out) for chat, out in jobs if not out.cancelled]
            if not jobs:
                continue
            stats["active"] = len(jobs)
            stats["max_rows"] = max(stats["max_rows"], len(jobs))
            stats["batches"] += 1
            stream = backend.batch([chat for chat, _ in jobs])
            try:
                while stats["active"] and any(not out.cancelled for _, out in jobs):
                    events = await loop.run_in_executor(worker, next, stream, None)
                    if events is None:
                        break
                    for row, text, finish in events:
                        out = jobs[row][1]
                        if not out.cancelled:
                            out.put_nowait((text, finish))
                        if finish:
                            stats["completed"] += 1
                            stats["active"] -= 1
            except Exception as exc:
                for _, out in jobs:
                    out.put_nowait(exc)
            finally:
                await loop.run_in_executor(worker, stream.close)
                stats["active"] = 0

    async def pieces(chat):
        out = ReplyQueue()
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
