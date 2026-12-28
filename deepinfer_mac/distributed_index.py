"""Replicated DeepSeek with query-sharded prefill and key-sharded decode."""
import argparse
import json
import os
from pathlib import Path

from .batch import Mesh
from .engine import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--hosts", required=True, help="ordered comma-separated addresses on a trusted network")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--port", type=int, default=5600)
    parser.add_argument("--shard-kv", action="store_true", help="stripe compressed KV pages across ranks")
    parser.add_argument("--packed-kv", action="store_true", help="store and transmit compressed KV in its original FP4 codes")
    parser.add_argument("--index-axis", choices=("auto", "key", "query"),
                        help="By default split queries at eight or more rows per rank, otherwise split keys. "
                             "Use auto for the cost model, key for key-only or query for query splits "
                             "whenever there is at least one row per rank.")
    parser.add_argument("--cache-gb", type=float)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("prompt", help="identical raw prompt on every rank")
    args = parser.parse_args()
    hosts = args.hosts.split(",")
    if not 0 <= args.rank < len(hosts):
        parser.error("--rank must index --hosts")
    if args.index_axis is not None:
        os.environ["DEEPINFER_INDEX_SHARD_AXIS"] = args.index_axis
    mesh = Mesh(args.rank, hosts, args.port)
    llm = LLM(args.model, expert_cache_gb=args.cache_gb, index_mesh=mesh, speculative=False,
              shard_kv=args.shard_kv, packed_kv=args.packed_kv)
    try:
        sp = SamplingParams(temperature=0, max_tokens=args.max_tokens)
        ids = [item.token_id for item in llm.generate(args.prompt, sp)[0]]
        print(json.dumps(dict(rank=args.rank, ids=ids, text=llm.tokenizer.decode(ids),
                              index_payload_bytes=mesh.sent - mesh.kv_sent, kv_payload_bytes=mesh.kv_sent), ensure_ascii=False))
    finally:
        llm.close()
        for sock in mesh.socks.values():
            sock.close()


if __name__ == "__main__":
    main()
