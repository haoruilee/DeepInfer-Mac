"""Offline batch jobs (deepinfer_mac/batch_job.py): row compaction, continuous refill of finished
rows, every requested sample exactly once, resuming from the output file."""

import argparse
import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_parity as T  # noqa: E402
import tiny_ckpt  # noqa: E402

from deepinfer_mac import batch as BT  # noqa: E402
from deepinfer_mac import batch_job as BJ  # noqa: E402
from deepinfer_mac.engine import EOS_ID, LLM  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    rm, _ = T.build()
    root = tiny_ckpt.write(rm, T.tiny_args(), tmp_path_factory.mktemp("tiny_batch_job"), T.TOKENIZER, bits=(8, 8, 8))
    return root, LLM(root, expert_cache_gb=0.01, bounded_replay=False, prefill_chunk=64)


def _cos(a, b) -> float:
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _prompts(llm, n, seed):
    rng = np.random.default_rng(seed)
    return [rng.integers(3, llm.args.vocab_size, size=int(L)).tolist() for L in rng.integers(5, 24, size=n)]


def test_select_rows_leaves_kept_rows_unchanged(setup):
    """Dropping rows mid-decode: the kept rows' logits match the same rows decoded without dropping."""
    _, llm = setup
    prompts = _prompts(llm, 4, 11)
    toks = np.random.default_rng(12).integers(3, llm.args.vocab_size, size=(8, 4)).tolist()
    sts, _, _ = BT.prefill_ragged_prompts(llm.model, prompts, want_logits=False)
    full = BT.RaggedBatchState(llm.model, sts, max_new=12)
    part = BT.RaggedBatchState(llm.model, sts, max_new=12)
    keep = [3, 1]
    for s in range(8):
        want = np.array(BT.step(llm.model, full, toks[s]))[keep]
        if s == 4:
            part.select_rows(keep)
        got = np.array(BT.step(llm.model, part, toks[s] if s < 4 else [toks[s][r] for r in keep]))
        got = got[keep] if s < 4 else got
        assert _cos(got, want) > 0.99995
        assert np.array_equal(np.argmax(got, axis=-1), np.argmax(want, axis=-1))
    assert part.B == 2 and full.B == 4


def _greedy_alone(model, ids, max_tokens):
    """One prompt on its own (two identical rows, the batched kernels' path), greedy, to EOS or max_tokens."""
    sample = BJ.make_sampler(0.0, model.a.vocab_size)
    sts, lg, _ = BT.prefill_ragged_prompts(model, [ids], want_logits=True)
    out = [int(np.array(sample(lg))[0])]
    bs = BT.RaggedBatchState(model, sts, max_tokens + 4, repeats=[2])
    while out[-1] != EOS_ID and len(out) < max_tokens:
        out.append(int(np.array(BT.step(model, bs, [out[-1]] * 2, sampler=sample))[0]))
    return out


def test_greedy_jobs_match_each_prompt_alone(setup):
    """Uneven lengths force rows to finish at different steps: refills mid-flight, then the tail is
    compacted. Every answer equals the prompt decoded on its own."""
    _, llm = setup
    prompts = _prompts(llm, 5, 21)
    limits = [3, 9, 5, 7, 4]
    jobs = [BJ.Job(str(i), p, [0, 1] if i == 1 else [0], m) for i, (p, m) in enumerate(zip(prompts, limits))]
    got = {}
    stats = BJ.run_jobs(llm.model, jobs, rows=3, temperature=0.0, prefill_tokens=1,
                        emit=lambda s: got.setdefault((s.job.id, s.sample), s.tokens), log=lambda m: None)
    assert sorted(got) == [("0", 0), ("1", 0), ("1", 1), ("2", 0), ("3", 0), ("4", 0)]
    for i, (p, m) in enumerate(zip(prompts, limits)):
        assert got[(str(i), 0)] == _greedy_alone(llm.model, p, m), f"prompt {i}"
    assert got[("1", 0)] == got[("1", 1)]
    assert stats["sequences"] == 6 and stats["gen_tokens"] == sum(len(t) for t in got.values())
    assert stats["prefill_sweeps"] == 5 and stats["compactions"] >= 1


def test_sampled_jobs_emit_every_sample_once(setup):
    _, llm = setup
    prompts = _prompts(llm, 3, 31)
    jobs = [BJ.Job("a", prompts[0], [0, 1, 2], 6), BJ.Job("b", prompts[1], [5], 2), BJ.Job("c", prompts[2], [0, 1, 2, 3], 4)]
    seen = []
    stats = BJ.run_jobs(llm.model, jobs, rows=4, temperature=1.0, seed=3, emit=seen.append, log=lambda m: None)
    assert sorted((s.job.id, s.sample) for s in seen) == [("a", 0), ("a", 1), ("a", 2), ("b", 5),
                                                          ("c", 0), ("c", 1), ("c", 2), ("c", 3)]
    for s in seen:
        assert 1 <= len(s.tokens) <= s.job.max_tokens
        assert s.finished == (s.tokens[-1] == EOS_ID)
        assert s.t_done >= s.t_first
    assert stats["prefill_sweeps"] == 1 and stats["rows"] == 4


def test_rows_over_the_memory_limit_are_refused(setup):
    _, llm = setup
    jobs = [BJ.Job("a", _prompts(llm, 1, 41)[0], list(range(64)), 8)]
    with pytest.raises(MemoryError, match="rows fit"):
        BJ.run_jobs(llm.model, jobs, rows=64, mem_limit_gib=mx.get_active_memory() / 2**30, log=lambda m: None)


def test_command_line_writes_answers_and_resumes(setup, tmp_path):
    root, _ = setup
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in [{"id": "q1", "prompt": "What is 2 + 3?"},
                                                     {"prompt": "Name a prime.", "n": 1},
                                                     {"id": 7, "messages": [{"role": "user", "content": "Hi"}]}]) + "\n")
    out = tmp_path / "out.jsonl"
    a = argparse.Namespace(prompts=str(src), out=str(out), samples=2, rows=3, max_tokens=4, temperature=0.8, seed=0,
                           think=False, prefill_tokens=8192, fresh=False, model=str(root), cache_gb=0.01, moe_topk=None)
    summ = BJ.main(a)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert sorted((r["id"], r["sample"]) for r in rows) == [("1", 0), ("7", 0), ("7", 1), ("q1", 0), ("q1", 1)]
    assert all(1 <= r["n_tokens"] <= 4 and r["prompt_tokens"] > 0 and isinstance(r["text"], str) for r in rows)
    assert summ["sequences"] == 5 and Path(str(out.with_suffix("")) + ".summary.json").exists()
    a.samples = 3
    summ = BJ.main(a)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert summ["skipped"] == 5 and summ["sequences"] == 2
    assert sorted((r["id"], r["sample"]) for r in rows if r["sample"] == 2) == [("7", 2), ("q1", 2)]


def test_prefix_fork(setup):
    """Split twice, including equal last tokens under different parents."""
    _, llm = setup
    model = llm.model
    sts, _, _ = BT.prefill_ragged_prompts(model, _prompts(llm, 1, 31), want_logits=False)
    full = BT.RaggedBatchState(model, sts, 10, repeats=[4])
    tree = BT.RaggedBatchState(model, sts, 10)
    for sources, tokens, expand in [
        ([0], [3], [0, 0, 0, 0]),
        ([0, 0], [5, 6], [0, 1, 0, 1]),
        ([0, 1, 0], [7, 7, 9], [0, 1, 2, 1]),
    ]:
        tree.select_rows(sources)
        expected = np.array(BT.step(model, full, [tokens[i] for i in expand]))
        actual = np.array(BT.step(model, tree, tokens, sample_rows=expand))
        assert _cos(actual, expected) > 0.99995
        assert len({id(h.compressed_ids) for h in tree.ngram}) == tree.B


def test_coalesced_sampling(setup, monkeypatch):
    _, llm = setup
    job = BJ.Job("p", _prompts(llm, 1, 41)[0], list(range(4)), 4)
    draws = iter([[3]*4, [4, 5, 4, EOS_ID], [6, 6, 7], [8, 9, 10]])

    def sample(logits, rows):
        ids = next(draws)
        assert len(ids) == len(rows)
        return mx.array(ids)

    monkeypatch.setattr(BJ, "make_sampler", lambda *_: sample)
    answers = {}
    stats = BJ.run_jobs(llm.model, [job], 4, coalesce=True,
                        emit=lambda s: answers.update({s.sample: s.tokens}))
    assert stats["prefix_rows"] == [1, 2, 3]
    assert answers == {0: [3, 4, 6, 8], 1: [3, 5, 6, 9], 2: [3, 4, 7, 10], 3: [3, EOS_ID]}


def test_factored_draws_across_groups():
    mx.random.seed(31)
    scores = mx.full((2, 513), -float("inf"))
    scores[0, 12] = 0
    scores[0, 13] = 0
    scores[0, 512] = np.log(2.0).item()
    scores[1, 42] = 0
    rows = mx.arange(40000) % 2
    draws = np.array(BJ.make_sampler(1.0, 513)(scores, rows))
    assert (draws[1::2] == 42).all()
    ids, counts = np.unique(draws[::2], return_counts=True)
    assert list(ids) == [12, 13, 512]
    np.testing.assert_allclose(counts / 20000, [.25, .25, .5], atol=.02)
