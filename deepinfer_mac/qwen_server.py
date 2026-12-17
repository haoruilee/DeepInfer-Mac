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

    def generate(self, chat):
        turns = [f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in chat.messages]
        text = "".join(turns) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = self.tokenizer.encode(text).ids
        self.reused = 0
        if self.resident:
            prefix = self.tokenizer.encode(turns[0]).ids if chat.messages[0].role == "system" else []
            if ids[:len(prefix)] != prefix:
                prefix = []
            if self.session is None or self.session.prefix != prefix:
                self.session = qwen.QwenSession(self.model, prefix)
            else:
                self.reused = len(prefix)
            stream = self.session.steps(ids[len(prefix):], chat.max_tokens,
                                        draft_tokens=self.draft_tokens, draft_model=self.draft)
        else:
            stream = (token for token, _ in qwen.slab_greedy_steps(self.model, ids, chat.max_tokens))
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


def create_qwen_app(root, cache_gb, draft_tokens=0, draft_root=None):
    root = Path(root)
    owner = asyncio.Lock()
    stats = dict(active=0, queued=0, completed=0, batches=0, refills=0, max_rows=1, store_bytes=0)

    @asynccontextmanager
    async def lifespan(app):
        with ThreadPoolExecutor(1) as worker:
            loop = asyncio.get_running_loop()
            backend = await loop.run_in_executor(worker, Backend, root, cache_gb, draft_tokens, draft_root)
            app.state.backend = backend
            app.state.worker = worker
            try:
                yield
            finally:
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

    async def pieces(chat):
        loop = asyncio.get_running_loop()
        stats["queued"] += 1
        try:
            await owner.acquire()
        finally:
            stats["queued"] -= 1
        stats["active"] = 1
        stats["batches"] += 1
        stream = app.state.backend.generate(chat)
        try:
            while True:
                piece, finish = await loop.run_in_executor(app.state.worker, next, stream)
                if finish:
                    stats["completed"] += 1
                yield piece, finish
                if finish:
                    break
        finally:
            app.state.worker.submit(stream.close)
            stats["active"] = 0
            owner.release()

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
