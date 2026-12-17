"""Exercise full greedy generation on independent LLM processes over TCP."""
import json
import subprocess
import sys

import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import test_parity as T  # noqa: E402
import tiny_ckpt  # noqa: E402
from deepinfer_mac.engine import LLM, SamplingParams  # noqa: E402


@pytest.mark.parametrize("world", [2, 4])
def test_distributed_generation(tmp_path, world):
    config = dict(index_n_heads=32, index_head_dim=128)
    model, _ = T.build(**config)
    root = tiny_ckpt.write(model, T.tiny_args(**config), tmp_path, T.TOKENIZER, bits=(8, 8, 8))
    prompt = "Explain the relationship between light, energy and momentum. " * 3
    baseline = LLM(root, expert_cache_gb=0.01, speculative=False)
    try:
        params = SamplingParams(temperature=0, max_tokens=5)
        expected = [token.token_id for token in baseline.generate(prompt, params)[0]]
    finally:
        baseline.close()

    workers = [subprocess.Popen(
        [sys.executable, "-m", "deepinfer_mac.distributed_index", "--model", str(root),
         "--cache-gb", "0.01", "--rank", str(rank), "--hosts", ",".join(["127.0.0.1"] * world),
         "--port", "19631", "--max-tokens", "5", prompt], stdout=subprocess.PIPE, text=True)
        for rank in range(world)]
    try:
        for worker in workers:
            stdout, _ = worker.communicate(timeout=45)
            assert worker.returncode == 0
            result = json.loads(stdout.strip().splitlines()[-1])
            assert result["ids"] == expected
            assert result["index_payload_bytes"] > 0
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
