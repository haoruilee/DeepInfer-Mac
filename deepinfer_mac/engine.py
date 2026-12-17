"""DeepInfer-shaped offline engine: `LLM`, `SamplingParams`, per-token outputs.

Single-sequence, Mac-sized version of what DeepInfer does on a GPU cluster:
  * SWA Bounded Replay -- prefill runs the "encoder" (layers <= the last KV source) over the whole
    prompt but replays only the last `keep_tokens` (DeepInfer default 140) through the decoder
    layers, which see the prompt only through the shared compressed KV and a 128-token window.
  * chunked, expert-major prefill and prefix reuse across calls (multi-turn chat pays only for
    the new tokens).
  * structured output (regex / JSON schema / EBNF / JSON object) via xgrammar.
  * DSpark speculative decoding (engine/dspark.py), opt-in.

Environment knobs mirror DeepInfer's names where one exists:
  DEEPINFER_YOCO_PREFILL_KEEP_TOKENS (140), DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE (compact|off),
  DEEPINFER_ENABLE_MTP_VARLEN (0), DEEPINFER_USE_NEXTN_DECODE (5).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import mlx.core as mx
import numpy as np

from .model.engram import NgramHasher
from .model.model import Args, SeqState, Transformer
from .weights import DiskWeights

DEFAULT_MODEL_DIR = Path(os.environ.get("DEEPINFER_HF_MODEL_DIR", "~/models/dsv41-mac")).expanduser()
EOS_ID = 1


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    max_tokens: int = 1024
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False
    seed: int | None = None
    seq_seed: int | None = None  # DeepInfer's name for the per-request seed
    so_args: dict | None = None  # {"schema_type": "json"|"regex"|"ebnf"|"json_object", "schema": str,
    #                              "trigger_token_ids": [...]}: the grammar starts after the trigger
    #                              (DeepInfer; e.g. </think> so reasoning stays free)
    blacklist: tuple = (0, 2, 129262, 129263, 129264)  # BOS, pad, image specials: never generated (DeepInfer eval)
    top_logprobs: int = 0  # alternatives reported per token


@dataclass
class RequestOutput:
    """One generated token, with the fields DeepInfer's examples read."""

    token_id: int
    token_logprobs: float
    prompt_len: int
    draft_tok: int = 0
    accept_tok: int = 0
    text: str = ""
    top_logprobs: list = field(default_factory=list)  # [(token_id, logprob)] after sampling filters


# ------------------------------------------------------------------------------ sampling


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max()
    return x - m - math.log(np.exp(x - m).sum())


def _distribution(logits: np.ndarray, sp: SamplingParams, mask: np.ndarray | None) -> np.ndarray:
    """Log-probabilities after masking, temperature, then top-p, then top-k (DeepInfer's order).
    Greedy (temperature 0) keeps the raw distribution."""
    x = logits.astype(np.float64, copy=True)
    if mask is not None:
        x[~mask] = -np.inf
    if sp.blacklist:
        x[list(sp.blacklist)] = -np.inf
    if sp.temperature > 0:
        x /= sp.temperature
    m = x.max()
    lp = x - m - math.log(np.exp(x - m).sum())
    if sp.temperature <= 0:
        return lp
    if sp.top_p < 1.0:
        order = np.argsort(-lp)
        c = np.cumsum(np.exp(lp[order]))
        lp[order[np.searchsorted(c, sp.top_p) + 1 :]] = -np.inf
    if sp.top_k and sp.top_k < lp.size:
        lp[lp < np.partition(lp, -sp.top_k)[-sp.top_k]] = -np.inf
    m = lp.max()
    return lp - m - math.log(np.exp(lp - m).sum())


def sample_lp(logits: np.ndarray, sp: SamplingParams, rng: np.random.Generator, mask: np.ndarray | None = None):
    """-> (token, its logprob, top_logprobs [(id, logprob)])."""
    lp = _distribution(logits, sp, mask)
    tok = int(np.argmax(lp)) if sp.temperature <= 0 else int(rng.choice(lp.size, p=np.exp(lp)))
    return tok, float(lp[tok]), top_logprobs(lp, sp.top_logprobs)


def top_logprobs(lp: np.ndarray, count: int) -> list:
    """Alternatives from an already filtered distribution (also used by DSpark)."""
    top = []
    count = min(count, lp.size)
    if count > 0:
        ids = np.argpartition(-lp, count - 1)[:count]
        ids = ids[np.argsort(-lp[ids])]
        top = [(int(i), float(lp[i])) for i in ids]
    return top


def sample(logits: np.ndarray, sp: SamplingParams, rng: np.random.Generator, mask: np.ndarray | None = None) -> int:
    return sample_lp(logits, sp, rng, mask)[0]


class Grammar:
    """xgrammar-backed constraint for one request."""

    _compiler = None

    def __init__(self, so_args: dict, tokenizer_json: Path, vocab_size: int):
        import xgrammar as xgr

        if Grammar._compiler is None:
            vocab = json.loads(Path(tokenizer_json).read_text())
            enc = [""] * vocab_size
            for tok, i in vocab["model"]["vocab"].items():
                if i < vocab_size:
                    enc[i] = tok
            for t in vocab.get("added_tokens", []):
                if t["id"] < vocab_size:
                    enc[t["id"]] = t["content"]
            info = xgr.TokenizerInfo(enc, vocab_type=xgr.VocabType.BYTE_LEVEL, vocab_size=vocab_size, stop_token_ids=[EOS_ID])
            Grammar._compiler = xgr.GrammarCompiler(info)
        c = Grammar._compiler
        kind, schema = so_args.get("schema_type", "json"), so_args.get("schema", "")
        if kind == "json":
            compiled = c.compile_json_schema(schema if isinstance(schema, str) else json.dumps(schema))
        elif kind == "json_object":
            compiled = c.compile_builtin_json_grammar()
        elif kind == "regex":
            compiled = c.compile_regex(schema)
        elif kind in ("ebnf", "grammar"):
            compiled = c.compile_grammar(schema)
        else:
            raise ValueError(f"unknown schema_type {kind!r}")
        self.xgr = xgr
        self.matcher = xgr.GrammarMatcher(compiled)
        self.vocab_size = vocab_size
        self.bitmask = xgr.allocate_token_bitmask(1, vocab_size)
        self.trigger = list(so_args.get("trigger_token_ids") or [])
        self.active = not self.trigger
        self._tail: list[int] = []

    def mask(self) -> np.ndarray | None:
        if not self.active:  # free text until the trigger sequence has been generated
            return None
        self.matcher.fill_next_token_bitmask(self.bitmask)
        bits = self.bitmask.numpy().view(np.uint8)
        return np.unpackbits(bits, bitorder="little")[: self.vocab_size].astype(bool)

    def accept(self, tok: int) -> bool:
        if not self.active:
            self._tail = (self._tail + [tok])[-len(self.trigger):]
            self.active = self._tail == self.trigger
            return True
        return self.matcher.accept_token(tok)

    def done(self) -> bool:
        return self.active and self.matcher.is_terminated()


# ------------------------------------------------------------------------------ prompts

IMAGE_PLACEHOLDER = "<｜image｜>"  # what deepseek-recipe renders
IMAGE_TOKEN = "<｜deepseek_image｜>"  # how this checkpoint's tokenizer spells image_token_id
_recipe_tokenizers: dict = {}


def encode_conversation(conversation, root: Path, raw_sources: bool = False) -> tuple[list[int], list]:
    """deepseek-recipe rendering -> token ids, plus the image sources in placeholder order. The
    image placeholder is spelled differently across tokenizer revisions (the reference takes its id
    from the config), so it is respelled here before encoding."""
    from deepseek_recipe import DeepseekV41Encoding, Tokenizer

    tok = _recipe_tokenizers.get(root) or _recipe_tokenizers.setdefault(root, Tokenizer.from_file(str(root / "tokenizer.json")))
    enc = DeepseekV41Encoding()
    rendered = enc.render_conversation(conversation)
    if not rendered.image_sources:
        return list(enc.with_tokenizer(tok).encode(conversation)), []
    ids = list(tok.encode(rendered.prompt.replace(IMAGE_PLACEHOLDER, IMAGE_TOKEN)))
    if raw_sources:
        return ids, list(rendered.image_sources)
    images = []
    for src in rendered.image_sources:
        if getattr(src, "data", None):
            images.append(bytes(src.data))
        else:
            images.append({"url": src.data_url or src.url})
    return ids, images


def build_chat(root: Path, messages: list[dict], thinking: bool = False, **request):
    """An OpenAI-style conversation rendered as DeepSeek's API renders it (deepseek-recipe):
    -> (prompt ids, images in placeholder order, converted request)."""
    from deepseek_recipe import ChatCompletionRequest, ConversionOptions, ModelVersion

    body = {"model": "deepseek-flash", "messages": messages, "thinking": {"type": "enabled" if thinking else "disabled"}, **request}
    conv = ChatCompletionRequest(json.dumps(body).encode()).convert(
        ConversionOptions().with_model_alias("deepseek-flash", ModelVersion.DeepseekV41Flash)
    )
    return (*encode_conversation(conv.conversation, Path(root)), conv)


# ------------------------------------------------------------------------------ engine


class LLM:
    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL_DIR,
        expert_cache_gb: float | None = None,
        keep_tokens: int | None = None,
        bounded_replay: bool | None = None,
        prefill_chunk: int = 4096,
        speculative: bool | None = None,
        draft_len: int | None = None,
        moe_topk: int | None = None,
        shared_prefix: bool = True,
        index_mesh=None,
        shard_kv: bool = False,
        packed_kv: bool = False,
    ):
        self.root = root = Path(model).expanduser()
        mx.set_cache_limit(1 << 30)  # freed buffers go back to macOS instead of MLX's cache
        cfg = json.loads((root / "inference_config.json").read_text())
        self.args = args = Args.from_dict(cfg)
        if moe_topk:
            args.n_activated_experts = moe_topk
        spec = os.environ.get("DEEPINFER_ENABLE_MTP_VARLEN", "0") == "1" if speculative is None else speculative
        if spec and index_mesh is not None:
            raise ValueError("distributed index scoring requires lockstep plain decode")
        self.index_mesh = index_mesh
        if index_mesh is not None and (args.index_n_heads, args.index_head_dim) != (32, 128):
            raise ValueError("distributed index scoring requires a 32x128 index")
        budget = None if expert_cache_gb is None else int(expert_cache_gb * (1 << 30))
        self.weights = DiskWeights(root, args.dim, args.engram_layer_ids, budget,
                                   max_request=max(args.n_activated_experts, args.dspark_n_activated_experts))
        hasher = NgramHasher.load(args, root, cfg["engram_vocab_size"]) if args.engram_layer_ids else None
        self.model = Transformer(args, self.weights, hasher)
        self.model.packed_kv = packed_kv
        if shard_kv:
            if index_mesh is None:
                raise ValueError("shard_kv requires index_mesh")
            self.model.kv_mesh = index_mesh
        if index_mesh is not None:
            for block in self.model.layers:
                attn = block.attn
                if attn.is_index_source and not (attn.is_candidate_source or attn.uses_candidates):
                    attn.index_mesh = index_mesh
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        mode = os.environ.get("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "compact")
        self.bounded_replay = (mode != "off") if bounded_replay is None else bounded_replay
        self.keep_tokens = keep_tokens or int(os.environ.get("DEEPINFER_YOCO_PREFILL_KEEP_TOKENS", "140"))
        # DeepInfer: the retained suffix must cover the SWA window plus the maximum backtracking length
        assert self.keep_tokens >= args.window_size + 6, "keep_tokens must cover the SWA window + backtracking"
        self.prefill_chunk = max(prefill_chunk, self.keep_tokens)
        self.draft_len = draft_len or int(os.environ.get("DEEPINFER_USE_NEXTN_DECODE", str(args.dspark_block_size)))
        self.dspark = None
        if spec:
            from .dspark import DSpark

            self.dspark = DSpark(args, self.weights, self.model)
        self.shared_prefix = shared_prefix
        self._anchor = None  # same SeqState as _snap; only one extra rollback point
        self._state: SeqState | None = None
        self._snap = None  # (snapshot, its tokens, the state it belongs to)
        self.last_stats: dict = {}

    # -- prefill

    def _reuse_point(self, prompt):
        # Both rollback points refer to the same append-only compressed KV.
        # Always check the longest valid history before truncating anything.
        st = self._state
        if st is not None and len(st.tokens) < len(prompt) and prompt[:len(st.tokens)] == st.tokens:
            return st, None, len(st.tokens)
        for point in (self._snap, self._anchor):
            if point is not None:
                snap, ids, state = point
                if len(ids) < len(prompt) and prompt[:len(ids)] == ids:
                    return state, snap, len(ids)
        return None, None, 0

    def _prefill(self, prompt: list[int], want_hidden: bool):
        """Prefer the live turn, then its prompt body, then the learned shared context."""
        st, rollback, reused = self._reuse_point(prompt)
        body = prompt[:-1]
        if st is None:
            previous = self._snap[1] if self._snap is not None else None
            self.reset()
            st = self.model.new_state()
            if self.shared_prefix and previous is not None:
                # Learn a boundary on the second observation. Round down so a few
                # coincidentally identical question tokens don't spoil the third hit.
                common = next((i for i, (a, b) in enumerate(zip(previous, body)) if a != b),
                              min(len(previous), len(body)))
                split = common - common % 8
                if split >= self.keep_tokens and split < len(body):
                    self._feed_body(st, body[:split])
                    self._anchor = (st.snapshot(), body[:split], st)
                    body = body[split:]
        else:
            if rollback is not None:
                st.restore(rollback)
            body = body[reused:]
        # An old longer snapshot cannot survive a branch: the compressed
        # buffers beyond the rollback position are about to be overwritten.
        self._snap = None
        self._feed_body(st, body)
        self._snap = (st.snapshot(), prompt[:-1], st)
        out = self.model.forward(st, prompt[-1:], want_hidden=want_hidden)
        logits, hidden = out if want_hidden else (out, None)
        return st, logits, hidden, reused

    def _feed_body(self, st: SeqState, body: list[int]):
        # chunking: the last chunk carries at least keep_tokens so bounded replay sees them all
        chunks, i = [], 0
        while len(body) - i > self.prefill_chunk:
            cut = min(self.prefill_chunk, len(body) - i - self.keep_tokens)
            chunks.append(body[i : i + cut])
            i += cut
        if i < len(body):
            chunks.append(body[i:])
        for ci, ch in enumerate(chunks):
            final = ci == len(chunks) - 1
            if not self.bounded_replay:
                replay = None
            elif not final:
                replay = len(ch)  # decoder skipped entirely for this chunk
            else:
                replay = max(0, len(ch) - self.keep_tokens)
            self.model.forward(st, ch, replay_from=replay)

    def _prefill_vl(self, prompt: list[int], images: list, want_hidden: bool):
        """A prompt with images: spans expanded, one chunk, no prefix reuse (image positions all
        carry the same token id, so token-level prefix matching cannot tell images apart)."""
        from .model.vision import expand_images

        toks, types, inputs = expand_images(prompt, images, self.args)
        st = self.model.new_state()
        replay = max(0, len(toks) - self.keep_tokens) if self.bounded_replay else None
        out = self.model.forward(st, toks, replay_from=replay, want_hidden=want_hidden, images=inputs, token_types=types)
        logits, hidden = out if want_hidden else (out, None)
        st.tokens[:] = [-1] * len(st.tokens)  # never reused as a text prefix
        return st, logits, hidden, 0

    # -- generation

    def stream(self, prompt_token_ids: list[int], sp: SamplingParams | None = None, images: list | None = None) -> Iterator[RequestOutput]:
        """`images`: one per image placeholder token in the prompt (bytes, path, URL, or an
        OpenAI/Anthropic image record)."""
        sp = sp or SamplingParams()
        seed = sp.seq_seed if sp.seq_seed is not None else sp.seed
        rng = np.random.default_rng(seed)
        yield from self._stream(prompt_token_ids, sp, images, rng)

    def _stream(self, prompt_token_ids, sp, images, rng):
        """The serving scheduler can carry this RNG into a batch between tokens."""
        grammar = Grammar(sp.so_args, self.root / "tokenizer.json", self.args.vocab_size) if sp.so_args else None
        stops = set(sp.stop_token_ids) | (set() if sp.ignore_eos else {EOS_ID})
        t0 = time.perf_counter()
        io0 = dict(self.weights.experts.stats)
        if images:
            st, logits, hidden, reused = self._prefill_vl(list(prompt_token_ids), images, want_hidden=self.dspark is not None)
        else:
            st, logits, hidden, reused = self._prefill(list(prompt_token_ids), want_hidden=self.dspark is not None)
        prefill_bytes = self.weights.experts.stats["bytes"] - io0["bytes"]
        t_prefill = time.perf_counter() - t0
        n_prompt = len(prompt_token_ids)
        produced = 0
        if self.dspark is not None:
            gen = self.dspark.generate(self, st, logits, hidden, sp, rng, grammar, stops, n_prompt)
        else:
            gen = self._plain_decode(st, logits, sp, rng, grammar, stops, n_prompt)
        t1 = time.perf_counter()
        try:
            for out in gen:
                produced += 1
                yield out
        finally:
            self._state = st
            io = self.weights.experts.stats
            dt = time.perf_counter() - t1
            self.last_stats = {
                "prompt_tokens": n_prompt, "reused_tokens": reused, "prefill_s": round(t_prefill, 2),
                "prefill_tok_s": round((n_prompt - reused) / max(t_prefill, 1e-9), 1),
                "output_tokens": produced, "decode_s": round(dt, 2), "decode_tok_s": round(produced / max(dt, 1e-9), 2),
                "prefill_expert_bytes": prefill_bytes,
                "expert_hit_rate": round(self.weights.experts.hit_rate(), 3),
                "expert_GB_read": round((io["bytes"] - io0["bytes"]) / 1e9, 2),
            }

    def _plain_decode(self, st, logits, sp, rng, grammar, stops, n_prompt):
        for i in range(sp.max_tokens):
            mesh = self.index_mesh
            if mesh is None or mesh.rank == 0:
                lg = np.array(logits[-1], dtype=np.float32)
                tok, lp, top = sample_lp(lg, sp, rng, grammar.mask() if grammar else None)
                if mesh is not None:
                    # One sampler owns stopping and the next replicated input.
                    for peer in mesh.peers:
                        mesh.send(peer, [tok, lp, top])
            else:
                tok, lp, top = mesh.recv(0)
            if grammar is not None:
                grammar.accept(tok)
            yield RequestOutput(tok, lp, n_prompt, text=self.tokenizer.decode([tok], skip_special_tokens=False), top_logprobs=top)
            if tok in stops or (grammar is not None and grammar.done()) or i == sp.max_tokens - 1:
                return  # the last token is not fed: that forward would only serve a token never sampled
            logits = self.model.forward(st, [tok])

    def generate(
        self,
        prompts: list[str] | str | None = None,
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
        prompt_token_ids: list[list[int]] | None = None,
        use_tqdm: bool = False,
        **_,
    ) -> list[list[RequestOutput]]:
        if isinstance(prompts, str):
            prompts = [prompts]
        if prompt_token_ids is None:
            prompt_token_ids = [self.encode(p) for p in prompts]
        sps = sampling_params if isinstance(sampling_params, list) else [sampling_params or SamplingParams()] * len(prompt_token_ids)
        return [list(self.stream(ids, sp)) for ids, sp in zip(prompt_token_ids, sps)]

    def encode(self, text: str) -> list[int]:
        """Raw text -> ids with BOS (special tokens in the text are honoured)."""
        return [0] + self.tokenizer.encode(text, add_special_tokens=False).ids

    def chat_prompt(self, messages: list[dict], thinking: bool = False, **request) -> tuple[list[int], object]:
        """Render an OpenAI-style conversation exactly as DeepSeek's API does (deepseek-recipe)."""
        ids, images, conv = self.chat_inputs(messages, thinking, **request)
        if images:
            raise ValueError("the conversation has images: use chat_inputs() and stream(ids, sp, images)")
        return ids, conv

    def chat_inputs(self, messages: list[dict], thinking: bool = False, **request):
        """-> (prompt ids, images, converted request). Images are returned in placeholder order,
        ready for `stream(ids, sp, images)`."""
        return build_chat(self.root, messages, thinking, **request)

    def cached_prefix_len(self, prompt: list[int]) -> int:
        return self._reuse_point(prompt)[2]

    def reset(self):
        self._state = None
        self._snap = None
        self._anchor = None

    def close(self):
        self.reset()
        self.weights.experts.close()
