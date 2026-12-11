"""Lockstep batched decode and its multi-machine expert-parallel form, on the tiny checkpoint."""

import json
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_parity as T  # noqa: E402
import tiny_ckpt  # noqa: E402

from deepinfer_mac import batch as BT  # noqa: E402
from deepinfer_mac.engine import LLM  # noqa: E402

PROMPT = [5, 9, 3, 7, 11, 4, 8, 6, 10, 12, 5, 9]
STEPS = 5


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    rm, _ = T.build()
    root = tiny_ckpt.write(rm, T.tiny_args(), tmp_path_factory.mktemp("tiny"), T.TOKENIZER, bits=(8, 8, 8))
    return root, LLM(root, expert_cache_gb=0.01, bounded_replay=False, prefill_chunk=16)


def _tokens(n_rows, vocab):
    rng = np.random.default_rng(0)
    return [[int(t) for t in rng.integers(3, vocab, n_rows)] for _ in range(STEPS)]


def _local(llm, steps, n_rows):
    llm.reset()
    st, logits, _, _ = llm._prefill(PROMPT, False)
    mx.eval(logits)
    bs = BT.BatchState(llm.model, st, n_rows, STEPS + 2)
    return np.stack([np.array(BT.step(llm.model, bs, toks)) for toks in steps]), st


def _cos(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_batch_of_one_is_single_decode(setup):
    """B=1 runs the same kernels as Transformer.forward: identical logits, and the single
    sequence's own state is not disturbed by the batch (the rings are copies)."""
    _, llm = setup
    steps = _tokens(1, llm.args.vocab_size)
    got, st = _local(llm, steps, 1)
    want = np.stack([np.array(llm.model.forward(st, toks)) for toks in steps])
    assert np.array_equal(got, want)


def test_fp8_rings_are_exact(setup):
    """Storing the window KV as fp8 codes + scales loses nothing: identical logits to bf16 rings."""
    _, llm = setup
    steps = _tokens(3, llm.args.vocab_size)
    outs = {}
    for fp8 in (True, False):
        llm.reset()
        st, logits, _, _ = llm._prefill(PROMPT, False)
        bs = BT.BatchState(llm.model, st, 3, STEPS + 2, fp8=fp8)
        outs[fp8] = np.stack([np.array(BT.step(llm.model, bs, toks)) for toks in steps])
        outs[fp8, "bytes"] = sum(r.nbytes for r in bs.ring_kv) + sum(r.nbytes for r in bs.ring_scale)
    assert np.array_equal(outs[True], outs[False])
    assert outs[True, "bytes"] < 0.54 * outs[False, "bytes"]


def test_rows_are_independent(setup):
    """A row's logits do not depend on which other rows share its batch."""
    _, llm = setup
    steps = _tokens(6, llm.args.vocab_size)
    full, _ = _local(llm, steps, 6)
    half, _ = _local(llm, [t[:3] for t in steps], 3)
    assert _cos(full[:, :3], half) > 0.9999


@pytest.mark.parametrize("rows", [[3, 3], [2, 3, 1]])
def test_expert_parallel_matches_one_machine(setup, tmp_path, rows):
    """2 and 3 local processes (unequal row counts) reproduce the one-process batch."""
    root, llm = setup
    n = sum(rows)
    steps = _tokens(n, llm.args.vocab_size)
    want, _ = _local(llm, steps, n)
    job = json.dumps({"prompt": PROMPT, "steps": steps, "rows": rows})
    port = 5700 + 10 * len(rows)
    worker = str(Path(__file__).resolve().parent / "ep_worker.py")
    procs = [subprocess.Popen([sys.executable, worker, str(root), str(r), str(len(rows)), str(port), str(tmp_path / f"r{r}.npy"), job])
             for r in range(len(rows))]
    assert all(p.wait(timeout=300) == 0 for p in procs)
    got = np.concatenate([np.load(tmp_path / f"r{r}.npy") for r in range(len(rows))], axis=1)
    assert got.shape == want.shape
    assert _cos(got, want) > 0.9999
