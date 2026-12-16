"""Replay identical four-row greedy batches on a tiny on-disk DeepSeek fixture."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from deepinfer_mac.engine import LLM, SamplingParams
from deepinfer_mac.serving import Request, Scheduler


def replay(model):
    runner = Scheduler(model, 4)
    rng = np.random.default_rng(186)
    for i in range(9):
        tokens = [[] for _ in range(4)]
        batch = []
        for j, row in enumerate(tokens):
            def send(event, value, row=row):
                if event == "tok":
                    row.append(value[0])
                elif event == "err":
                    raise RuntimeError(value)

            prompt = rng.integers(100, 120000, 12 + j).tolist()
            batch.append(Request(prompt, SamplingParams(temperature=0, max_tokens=12), None, send))
        runner.pending.extend(batch)
        start = perf_counter()
        runner._drain()
        elapsed = perf_counter() - start
        assert all(r.done for r in batch)
        yield dict(warmup=i == 0, seconds=elapsed, tokens=tokens)


if __name__ == "__main__":
    llm = LLM(Path(sys.argv[1]), expert_cache_gb=0.01, bounded_replay=False)
    try:
        print(json.dumps(list(replay(llm))))
    finally:
        llm.close()
