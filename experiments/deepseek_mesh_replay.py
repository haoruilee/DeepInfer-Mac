"""Fixed-IDs DeepSeek-V4.1 generation for a local rank or a physical TCP mesh."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import mlx.core as mx

from deepinfer_mac.batch import Mesh
from deepinfer_mac.engine import LLM, SamplingParams


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path.home() / "models/dsv41-mac")
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--cache-gb", type=float, default=3)
    p.add_argument("--port", type=int, default=5660)
    p.add_argument("--hosts")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--shard-kv", action="store_true")
    p.add_argument("--packed-kv", action="store_true")
    a = p.parse_args()
    mesh = Mesh(a.rank, a.hosts.split(","), a.port) if a.hosts else None
    print(json.dumps({"stage":"connected","rank":a.rank,"world":mesh.world if mesh else 1}), flush=True)
    llm = LLM(a.model, expert_cache_gb=a.cache_gb, index_mesh=mesh, shard_kv=a.shard_kv, packed_kv=a.packed_kv, speculative=False)
    try:
        text = """A laboratory measures power in watts and energy in joules. For a workload of fixed size, elapsed wall time depends on memory bandwidth, available arithmetic, and time blocked on I/O. The clean comparison changes one factor at a time. Measurements should be taken with the same input and stopping rule. Warmup is a separate observation. A pipelined stage can work on a second input while the first is on another device. Sharing repeated weights reduces loads without changing the mathematical function.
A compressed attention index selects useful positions in a history. If a bound on a candidate score is smaller than the worst retained score, rejecting that candidate cannot change the selected set. Exact tie-breaking must be consistent across partitions.
"""
        context = llm.encode(text)
        prompt_tails = llm.encode("\nUse the material above to explain, in clear English, why batching reduces expert weight reads. Start your answer now:\n")
        n = a.context - len(prompt_tails)
        ids = (context * (n // len(context) + 1))[:n] + prompt_tails
        mx.reset_peak_memory()
        mx.eval(mx.array(ids[:1]))
        print(json.dumps({"stage":"prefill","context":len(ids),"rank":a.rank}), flush=True)
        start = time.perf_counter()
        tokens, times = [], []
        for v in llm.stream(ids, SamplingParams(temperature=0, max_tokens=a.tokens)):
            tokens.append(v.token_id)
            times.append(time.perf_counter()-start)
            if len(times) == 1:
                print(json.dumps({"stage":"first","ttft_s":times[0],"rank":a.rank}), flush=True)
        buffers = [c.kv.local if a.shard_kv else c.kv for c in llm._state.comp.values()]
        print(json.dumps(dict(stage="done", rank=a.rank, world=mesh.world if mesh else 1, context=len(ids),
                              cache_gb=a.cache_gb, sharded=a.shard_kv, packed=a.packed_kv, ids=tokens, text=llm.tokenizer.decode(tokens),
                              times_s=times, peak_mlx_bytes=mx.get_peak_memory(),
                              local_compressed_rows=sum(b.n for b in buffers),
                              compressed_capacity_bytes=sum(b.buf.nbytes for b in buffers),
                              index_payload_bytes=mesh.sent-mesh.kv_sent if mesh else 0,
                              kv_payload_bytes=mesh.kv_sent if mesh else 0, mesh_exchange_s=mesh.recv_s if mesh else 0,
                              swap=subprocess.check_output(["sysctl","-n","vm.swapusage"],text=True).strip(),
                              stats=llm.last_stats), ensure_ascii=False), flush=True)
    finally:
        llm.close()
        if mesh:
            for sock in mesh.socks.values():
                sock.close()


if __name__ == "__main__":
    main()
