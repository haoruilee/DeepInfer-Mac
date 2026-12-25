"""Tables for the M1 16 GiB streamed Q8 prefill-chunk runs, computed from the JSONL files in this folder.

    python make_tables.py

Each row is one `tools/entry_mac_context.py` run: one request through `Backend.generate` (which sends
`--kv-bits 8` through the rolling worker) or, with `--rolling`, straight through `RollingBatch`;
shared-document copy task, 64 new tokens, a fresh process with a cold page cache.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def runs(folder: str) -> list[dict]:
    out = []
    for path in sorted((HERE / folder).glob("*.jsonl")):
        out += [r for r in map(json.loads, path.open()) if r.get("kind") == "run"]
    return sorted(out, key=lambda r: (r["prompt_tokens"], -r["kv_bits"], r.get("prefill_chunk") or 0))


def chunk_table() -> str:
    """Explicit --prefill-chunk 256 against 2048 at four prompt lengths, engine as of cfabcb3."""
    rows = runs("long")
    by = {(r["prompt_tokens"], r.get("prefill_chunk")): r for r in rows if r["kv_bits"] == 8}
    out = ["| prompt tokens | first token s: 256 | 2048 | change | SSD read in prefill GB: 256 | 2048 | prefill peak MLX GiB: 256 | 2048 | decode tok/s: 256 | 2048 |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tokens in sorted({k[0] for k in by}):
        a, b = by[tokens, 256], by[tokens, 2048]
        out.append(f"| {tokens:,} | {a['first_s']:.1f} | {b['first_s']:.1f} | {b['first_s'] / a['first_s'] - 1:+.0%} | "
                   f"{a['prefill_store']['bytes'] / 1e9:.1f} | {b['prefill_store']['bytes'] / 1e9:.1f} | "
                   f"{a['prefill_peak_mlx_bytes'] / 2**30:.2f} | {b['prefill_peak_mlx_bytes'] / 2**30:.2f} | "
                   f"{a['decode_tok_s']:.2f} | {b['decode_tok_s']:.2f} |")
    return "\n".join(out)


def default_table() -> str:
    """This branch with no flag against --prefill-chunk 256, alternated in one session."""
    rows = runs("default")
    if not rows:
        return "(no runs in default/)"
    out = ["| prompt tokens | `--prefill-chunk` | first token s | SSD read in prefill GB | prefill peak MLX GiB | decode tok/s | swap growth MB | copy correct |",
           "|---:|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        out.append(f"| {r['prompt_tokens']:,} | {r.get('prefill_chunk') or 'not set'} | {r['first_s']:.1f} | {r['prefill_store']['bytes'] / 1e9:.1f} | "
                   f"{r['prefill_peak_mlx_bytes'] / 2**30:.2f} | {r['decode_tok_s']:.2f} | {max(0.0, r['prefill_system']['swap_used_mb']):.0f} | "
                   f"{'yes' if r['correct'] else 'no'} |")
    return "\n".join(out)


def server_path_table() -> str:
    """BF16 through RollingBatch (the worker the HTTP server gives every MoE request), engine as of cfabcb3."""
    rows = runs("bf16-server-path")
    direct = [r for r in runs("long") if r["kv_bits"] == 16 and r["prompt_tokens"] == 8266]
    out = ["| path | prefill chunk | first token s | SSD read in prefill GB | prefill peak MLX GiB | decode tok/s | swap growth MB | copy correct |",
           "|---|---|---:|---:|---:|---:|---:|---|"]
    for name, group in (("`RollingBatch`", rows), ("`Backend.generate`", direct)):
        for r in sorted(group, key=lambda r: r.get("prefill_chunk") or 0):
            chunk = r.get("prefill_chunk") or ("256 (default)" if r.get("rolling") else "whole prompt")
            out.append(f"| {name} | {chunk} | {r['first_s']:.1f} | {r['prefill_store']['bytes'] / 1e9:.1f} | {r['prefill_peak_mlx_bytes'] / 2**30:.2f} | "
                       f"{r['decode_tok_s']:.2f} | {max(0.0, r['prefill_system']['swap_used_mb']):.0f} | {'yes' if r['correct'] else 'no'} |")
    return "\n".join(out)


def same_tokens() -> dict:
    by = {}
    for r in runs("long") + runs("default") + runs("bf16-server-path"):
        by.setdefault(r["prompt_tokens"], set()).add(tuple(r["tokens"]))
    return {k: len(v) for k, v in sorted(by.items())}


if __name__ == "__main__":
    print(chunk_table())
    print()
    print(default_table())
    print()
    print(server_path_table())
    print()
    print("distinct output token sequences per prompt length:", same_tokens())
