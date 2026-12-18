"""deepinfer-mac command line.

  python -m deepinfer_mac convert --out ~/models/dsv41-mac      # stream + convert from the Hub
  python -m deepinfer_mac chat [--think]                         # interactive multi-turn chat
  python -m deepinfer_mac serve [--port 8000]                    # OpenAI/Anthropic-compatible API
  python -m deepinfer_mac batch in.jsonl -o out.jsonl [--samples 16 --rows 1024]   # offline batch jobs
  python -m deepinfer_mac bench [--prompt-len 512 --gen 64]      # throughput numbers
  python -m deepinfer_mac doctor                                 # readiness + conversion status
"""

import argparse
import json
import sys
import time

from .engine import DEFAULT_MODEL_DIR


def _llm(a):
    from .engine import LLM
    from .model.model import MoE

    MoE.SKIP_MISS_BELOW = a.skip_miss
    MoE.PREFILL_TOPK = a.prefill_topk
    MoE.LOOKAHEAD, MoE.LOOKAHEAD_K = a.lookahead > 0, a.lookahead
    MoE.SPEC_K = 0 if a.lookahead else a.spec_k
    return LLM(a.model, expert_cache_gb=a.cache_gb, speculative=a.spec or None,
               moe_topk=a.moe_topk, packed_kv=a.packed_kv, prefill_chunk=a.prefill_chunk or 4096)


def chat(a):
    llm = _llm(a)
    from .engine import EOS_ID, SamplingParams

    msgs = []
    print("DeepSeek-V4.1-Flash on DeepInfer-Mac. Empty line = quit, /reset = new conversation, /img <path> <question>.\n")
    while True:
        try:
            user = input("you> ").strip()
        except EOFError:
            break
        if not user:
            break
        if user == "/reset":
            msgs = []
            llm.reset()
            continue
        if user.startswith("/img "):  # /img <path-or-url> question
            _, path, *rest = user.split(" ", 2)
            import base64, mimetypes

            if not path.startswith(("http://", "https://")):
                mime = mimetypes.guess_type(path)[0] or "image/png"
                path = f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()
            content = [{"type": "text", "text": rest[0] if rest else "Describe this image."}, {"type": "image_url", "image_url": {"url": path}}]
        else:
            content = user
        msgs.append({"role": "user", "content": content})
        extra = {"reasoning_effort": a.effort} if a.think and a.effort else {}
        ids, images, conv = llm.chat_inputs(msgs, thinking=a.think, **extra)
        sp = SamplingParams(temperature=a.temperature, top_p=1.0, max_tokens=a.max_tokens)
        out, shown = [], ""
        print("ds> ", end="", flush=True)
        for o in llm.stream(ids, sp, images):
            if o.token_id == EOS_ID:
                break
            out.append(o.token_id)
            text = llm.tokenizer.decode(out, skip_special_tokens=False)
            if not text.endswith("�"):
                print(text[len(shown):], end="", flush=True)
                shown = text
        print(f"\n   [{json.dumps(llm.last_stats)}]\n")
        reply = shown.split("</think>")[-1].strip()
        msgs.append({"role": "assistant", "content": reply})


def serve(a):
    import uvicorn

    if a.kv_bits == 8 and a.backend != "qwen":
        raise ValueError("--kv-bits 8 requires --backend qwen")
    if a.paged_attention and a.backend != "qwen":
        raise ValueError("--paged-attention requires --backend qwen")
    if a.compact_rows is not None and a.backend != "qwen":
        raise ValueError("--compact-rows requires --backend qwen")
    if a.resident_compact_rows is not None and a.backend != "qwen":
        raise ValueError("--resident-compact-rows requires --backend qwen")
    if a.backend == "qwen":
        from .qwen_server import create_qwen_app
        if a.packed_kv:
            raise ValueError("--packed-kv requires --backend deepseek")
        if a.rows != 1:
            raise ValueError("Qwen chat manages batch size automatically; leave --rows at its default")
        width = a.spec_k if a.spec or a.draft_model else 0
        app = create_qwen_app(a.model, a.cache_gb if a.cache_gb is not None else 4, width, a.draft_model,
                              paged=a.paged_attention, prefill_chunk=a.prefill_chunk, compact_rows=a.compact_rows or 16,
                              resident_compact_rows=a.resident_compact_rows or 4, kv_bits=a.kv_bits)
        return uvicorn.run(app, host=a.host, port=a.port, log_level="info")

    from .server import create_app

    uvicorn.run(create_app(_llm(a), rows=a.rows), host=a.host, port=a.port, log_level="info")


def bench(a):
    from .engine import SamplingParams

    llm = _llm(a)
    text = ("The history of computing is a story of abstraction layered on abstraction. " * 400)
    ids = llm.encode(text)
    ids = (ids * ((a.prompt_len + len(ids) - 1) // len(ids)))[:a.prompt_len]
    for rnd in range(a.rounds):
        llm.reset()
        t = time.perf_counter()
        for _ in llm.stream(ids, SamplingParams(temperature=0, max_tokens=a.gen, ignore_eos=True)):
            pass
        print(json.dumps({"round": rnd, **llm.last_stats, "wall_s": round(time.perf_counter() - t, 1)}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="deepinfer_mac")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("chat", "serve", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--model", default=str(DEFAULT_MODEL_DIR))
        p.add_argument("--cache-gb", type=float, default=None, help="expert cache size (default: free memory - dense weights - 4 GB, keeping >= 9 GB for macOS)")
        p.add_argument("--spec", action="store_true", help="DeepSeek DSpark or Qwen prompt-lookup speculation")
        p.add_argument("--packed-kv", action="store_true", help="store DeepSeek compressed KV in its exact FP4 representation")
        p.add_argument("--moe-topk", type=int, default=None, help="experts per token (model: 6); fewer = faster, lossy")
        p.add_argument("--skip-miss", type=float, default=0.0, help="skip a non-cached expert under this routing-weight share (e.g. 0.08); lossy")
        p.add_argument("--prefill-topk", type=int, default=0, help="experts per prompt token outside the last 140 (e.g. 4); faster TTFT, lossy")
        p.add_argument("--prefill-chunk", type=int,
                       help="prompt tokens per prefill chunk (DeepSeek single-request default: 4096, Qwen resident: 256)")
        p.add_argument("--lookahead", type=int, default=0, help="prefetch the k most confident next-layer experts (0 = off)")
        p.add_argument("--spec-k", type=int, default=3, help="DeepSeek idle-window expert read-ahead; Qwen maximum verification draft width (0 = off)")
        if name == "chat":
            p.add_argument("--think", action="store_true")
            p.add_argument("--effort", choices=["high", "max"], default=None, help="reasoning effort in thinking mode (API default: high = 75)")
            p.add_argument("--temperature", type=float, default=1.0, help="model card: 1.0")
            p.add_argument("--max-tokens", type=int, default=2048)
        if name == "serve":
            p.add_argument("--backend", choices=["deepseek", "qwen"], default="deepseek")
            p.add_argument("--paged-attention", action="store_true", help="read resident Qwen decode KV directly through Metal page tables")
            p.add_argument("--kv-bits", type=int, choices=(8, 16), default=16,
                           help="Qwen contiguous decode KV precision (8: affine quantization, 16: BF16)")
            p.add_argument("--compact-rows", type=int, choices=(16, 32, 64, 128, 256, 512),
                           help="maximum SSD-streamed Qwen compact wave (default: 16)")
            p.add_argument("--resident-compact-rows", type=int, choices=(4, 8, 16, 32),
                           help="maximum Qwen resident compact wave (default: 4)")
            p.add_argument("--draft-model", help="optional same-vocabulary MLX-LM Qwen draft checkpoint for resident or SSD-backed generation")
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8000)
            p.add_argument("--rows", type=int, choices=range(1, 9), default=1,
                           help="maximum concurrent short text requests per SSD sweep (default: serial)")
        if name == "bench":
            p.add_argument("--prompt-len", type=int, default=256)
            p.add_argument("--gen", type=int, default=32)
            p.add_argument("--rounds", type=int, default=2)
    b = sub.add_parser("batch", help="offline generation: many prompts, many samples per prompt, decoded together")
    b.add_argument("prompts", help='JSONL, one {"id", "messages" | "prompt"} per line; optional "n", "max_tokens", "thinking"')
    b.add_argument("-o", "--out", required=True, help="JSONL of answers, appended as they finish; rerunning resumes")
    b.add_argument("--samples", type=int, default=1, help="answers per prompt (a record's \"n\" wins)")
    b.add_argument("--rows", type=int, default=256, help="sequences decoded together: more rows share each expert read "
                   "among more tokens and need more memory for their KV state")
    b.add_argument("--max-tokens", type=int, default=1024)
    b.add_argument("--temperature", type=float, default=1.0, help="0 = greedy")
    b.add_argument("--coalesce", action="store_true",
                   help="share identical decode prefixes (one prompt, samples <= rows)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--think", action="store_true")
    b.add_argument("--prefill-tokens", type=int, default=8192, help="prompt tokens per prefill sweep")
    b.add_argument("--fresh", action="store_true", help="start --out over instead of resuming")
    b.add_argument("--model", default=str(DEFAULT_MODEL_DIR))
    b.add_argument("--cache-gb", type=float, default=4.0, help="expert cache; the rows' KV state uses the memory left")
    b.add_argument("--moe-topk", type=int, default=None, help="experts per token (model: 6); fewer = faster, lossy")
    g = sub.add_parser("gateway", help="route requests across local or SSH-forwarded replica ports")
    g.add_argument("--port", type=int, default=8000)
    g.add_argument("replicas", type=int, nargs="+", metavar="PORT")
    d = sub.add_parser("doctor")
    d.add_argument("--model", default=str(DEFAULT_MODEL_DIR))
    c = sub.add_parser("convert")
    c.add_argument("--out", default=str(DEFAULT_MODEL_DIR))
    c.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    if a.cmd in ("chat", "serve", "bench") and a.prefill_chunk is not None and a.prefill_chunk <= 0:
        ap.error("--prefill-chunk must be positive")
    if a.cmd == "gateway":
        import uvicorn
        from .gateway import create_gateway

        if a.port in a.replicas:
            g.error("the gateway port cannot be a replica")
        return uvicorn.run(create_gateway(a.replicas), host="127.0.0.1", port=a.port)
    if a.cmd == "doctor":
        from pathlib import Path

        from .doctor import main as doctor

        return doctor(Path(a.model).expanduser())
    if a.cmd == "convert":
        from .convert.remote import main as conv

        sys.argv = ["convert", "--out", a.out, "--workers", str(a.workers)]
        return conv()
    if a.cmd == "batch":
        from .batch_job import main as batch

        batch(a)
        return None
    {"chat": chat, "serve": serve, "bench": bench}[a.cmd](a)


if __name__ == "__main__":
    main()
