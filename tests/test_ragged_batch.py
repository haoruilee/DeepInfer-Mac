"""Exactness tests for ragged variable-length multi-prompt prefill, RaggedBatchState decode,
continuous in-flight EOS slot hot-swapping, multi-stage ragged layer pipelining, and cross-wave
rolling multiplicity anchor ranking."""

import json
from pathlib import Path
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_parity as T  # noqa: E402
import tiny_ckpt  # noqa: E402

from deepinfer_mac import batch as BT  # noqa: E402
from deepinfer_mac.engine import LLM  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    rm, _ = T.build()
    root = tiny_ckpt.write(rm, T.tiny_args(), tmp_path_factory.mktemp("tiny_ragged"), T.TOKENIZER, bits=(8, 8, 8))
    return root, LLM(root, expert_cache_gb=0.01, bounded_replay=False, prefill_chunk=64)


def _cos(a, b) -> float:
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_ragged_prefill_and_decode_matches_single_sequences(setup):
    """Prompts of unequal lengths covering every mod-4 compression phase (0, 1, 2, 3), prefilled in
    one pass via prefill_ragged_prompts and decoded together via RaggedBatchState, match independent
    per-prompt decoding across every step."""
    _, llm = setup
    rng = np.random.default_rng(123)
    lengths = [5, 6, 8, 11, 16, 23]  # phases mod 4: 1, 2, 0, 3, 0, 3
    prompts = [rng.integers(3, llm.args.vocab_size, size=L).tolist() for L in lengths]
    steps = 8
    step_toks = rng.integers(3, llm.args.vocab_size, size=(steps, len(prompts))).tolist()

    # Ground-truth independent per-prompt prefill + teacher-forced multi-step decode
    want_first_lg, want_step_lg = [], []
    for m, pr in enumerate(prompts):
        llm.reset()
        st, lg, _, _ = llm._prefill(pr, False)
        mx.eval(lg)
        want_first_lg.append(np.array(lg[-1]))
        seq_lg = []
        for s in range(steps):
            lg_step = np.array(llm.model.forward(st, [step_toks[s][m]]))[0]
            seq_lg.append(lg_step)
        want_step_lg.append(np.stack(seq_lg))

    # Single-pass zero-padding ragged prefill + RaggedBatchState lockstep decode
    llm.reset()
    sts, lgs_rag, sigs = BT.prefill_ragged_prompts(llm.model, prompts, want_logits=True)
    assert len(sigs) == len(prompts) and all(len(s) == len(llm.model.layers) for s in sigs)
    for m in range(len(prompts)):
        assert _cos(np.array(lgs_rag[m]), want_first_lg[m]) > 0.999

    # Compare directly against independent B=2 uniform BatchStates (one per unequal length L_m,
    # matching the B>=2 simdgroup_matrix kernel path) as well as B=1 single-sequence forward.
    ind_bs = [BT.BatchState(llm.model, sts[m], 2, steps + 4) for m in range(len(prompts))]
    ind_logits = [
        np.stack([np.array(BT.step(llm.model, ind_bs[m], [step_toks[s][m], step_toks[s][m]]))[0] for s in range(steps)])
        for m in range(len(prompts))
    ]

    bs = BT.RaggedBatchState(llm.model, sts, max_new=steps + 4)
    got_logits = [np.array(BT.step(llm.model, bs, step_toks[s])) for s in range(steps)]
    for m in range(len(prompts)):
        got_m = np.stack([g[m] for g in got_logits])
        assert _cos(got_m, ind_logits[m]) > 0.99995
        assert np.array_equal(np.argmax(got_m, axis=-1), np.argmax(ind_logits[m], axis=-1))
        assert _cos(got_m, want_step_lg[m]) > 0.99


def test_inflight_eos_slot_hotswap_preserves_all_sequences(setup):
    """Replacing finished rows mid-decode via RaggedBatchState.replace_slot leaves surviving rows
    undisturbed while newly inserted variable-length requests match their standalone decodes."""
    _, llm = setup
    rng = np.random.default_rng(456)
    init_prompts = [rng.integers(3, llm.args.vocab_size, size=L).tolist() for L in (6, 13, 19, 24)]
    arrival_prompts = [rng.integers(3, llm.args.vocab_size, size=L).tolist() for L in (7, 29)]
    toks_init = rng.integers(3, llm.args.vocab_size, size=(8, 4)).tolist()
    toks_arr = rng.integers(3, llm.args.vocab_size, size=(4, 2)).tolist()

    def standalone_b2_logits(st_pref, tok_seq):
        bs_u = BT.BatchState(llm.model, st_pref, 2, len(tok_seq) + 4)
        return np.stack([np.array(BT.step(llm.model, bs_u, [t, t]))[0] for t in tok_seq])

    llm.reset()
    sts_init, _, _ = BT.prefill_ragged_prompts(llm.model, init_prompts, want_logits=False)
    sts_new, _, _ = BT.prefill_ragged_prompts(llm.model, arrival_prompts, want_logits=False)

    ref0 = standalone_b2_logits(sts_init[0], [toks_init[s][0] for s in range(8)])
    ref2 = standalone_b2_logits(sts_init[2], [toks_init[s][2] for s in range(8)])
    ref_a0 = standalone_b2_logits(sts_new[0], [toks_arr[s][0] for s in range(4)])
    ref_a1 = standalone_b2_logits(sts_new[1], [toks_arr[s][1] for s in range(4)])

    bs = BT.RaggedBatchState(llm.model, sts_init, max_new=16, max_pos_cap=48)

    got0, got2 = [], []
    for s in range(4):
        lg = np.array(BT.step(llm.model, bs, toks_init[s]))
        got0.append(lg[0])
        got2.append(lg[2])

    # At step 4, simulate slots 1 and 3 hitting EOS and hot-swap in arrival_prompts[0] and [1]
    bs.replace_slot(1, sts_new[0])
    bs.replace_slot(3, sts_new[1])

    got_a0, got_a1 = [], []
    for s in range(4):
        step_in = [toks_init[4 + s][0], toks_arr[s][0], toks_init[4 + s][2], toks_arr[s][1]]
        lg = np.array(BT.step(llm.model, bs, step_in))
        got0.append(lg[0])
        got_a0.append(lg[1])
        got2.append(lg[2])
        got_a1.append(lg[3])

    for got_l, ref_l in ((got0, ref0), (got2, ref2), (got_a0, ref_a0), (got_a1, ref_a1)):
        g_arr = np.stack(got_l)
        assert _cos(g_arr, ref_l) > 0.99995
        assert np.array_equal(np.argmax(g_arr, axis=-1), np.argmax(ref_l, axis=-1))


@pytest.mark.parametrize("schedule", ["wave", "cohort"])
def test_ragged_multi_stage_layer_pipeline_matches_single_machine(setup, tmp_path, schedule):
    """3-stage circulating wave pipeline (0-1,2-3,4-5, cutting across KV sources 2 and 4) with
    2 ragged waves of mixed lengths produces exact greedy tokens matching 1-process RaggedBatchState."""
    root, llm = setup
    rng = np.random.default_rng(789)
    waves_prompts = [
        [rng.integers(3, llm.args.vocab_size, size=L).tolist() for L in lengths]
        for lengths in ((5, 10, 17, 24), (6, 12, 19, 26), (8, 13, 16, 22), (9, 14, 18, 23))
    ]
    steps = 7
    greedy = lambda lg: mx.argmax(lg, axis=-1)  # noqa: E731

    first_waves, want = [], []
    for w_pr in waves_prompts:
        llm.reset()
        sts_w, lgs_w, _ = BT.prefill_ragged_prompts(llm.model, w_pr, want_logits=True)
        toks = [int(mx.argmax(lgs_w[i])) for i in range(len(w_pr))]
        first_waves.append(list(toks))
        bs = BT.RaggedBatchState(llm.model, sts_w, max_new=steps + 2)
        w_out = []
        for _ in range(steps):
            toks = np.array(BT.step(llm.model, bs, toks, sampler=greedy)).tolist()
            w_out.append(list(toks))
        want.append(w_out)

    out_path = tmp_path / "ragged_pipe.npy"
    job = json.dumps({
        "stages": "0-1,2-3,4-5",
        "ragged_waves": waves_prompts,
        "first": first_waves,
        "steps": steps,
        "schedule": schedule,
        "cohort_size": 2 if schedule == "cohort" else None,
    })
    worker = str(Path(__file__).resolve().parent / "pipe_worker.py")
    procs = [subprocess.Popen([sys.executable, worker, str(root), str(r), "5971", str(out_path), job]) for r in range(3)]
    assert all(p.wait(timeout=300) == 0 for p in procs)
    assert np.array_equal(np.load(out_path), np.array(want))


def test_crosswave_multiplicity_anchors_prefer_multiwave_shared_experts():
    """Across 4 topic-specialized waves, 4-wave rolling bitmask popcount ranking selects an expert
    that fires in all 4 waves (1 row each) over a single-wave burst expert (400 rows in wave 0 only)."""
    from collections import OrderedDict
    from types import SimpleNamespace

    captured = {}

    class DummyStore:
        def __init__(self):
            self._anchors = {}
            self.slabs = {"L20": SimpleNamespace(lru=OrderedDict([(("L20", 1), 0), (("L20", 2), 1)]))}

        def anchor_cap(self, key):
            return 1

        def update_anchors(self, key, ids_ranked):
            captured[key] = list(ids_ranked[:1])
            self._anchors[key] = {(key, int(e)) for e in ids_ranked[:1]}

        def batch_size(self, key, b):
            return b

        def prefetch(self, key, g, optional=True):
            pass

    st = DummyStore()
    ffn = SimpleNamespace(key="L20", experts=st, n_routed=8, EXPERT_BATCH=8, a=SimpleNamespace(swiglu_limit=7.0),
                          _experts_into=lambda y, x, xq, w, idx_np, grp: y)
    x = mx.zeros((4, 8), dtype=mx.bfloat16)
    w = mx.ones((4, 1), dtype=mx.bfloat16)
    y = mx.zeros((4, 8), dtype=mx.float32)

    orig_qmm, orig_cw = BT.FUSED_GATHER_QMM, BT.CROSSWAVE_ANCHORS
    try:
        BT.FUSED_GATHER_QMM = False
        BT.CROSSWAVE_ANCHORS = True
        # Wave 0: expert 1 fires on 3 rows, expert 2 fires on 1 row
        BT._moe_rows(ffn, x, x, w, np.array([[1], [1], [1], [2]], dtype=np.int64), y)
        # Waves 1, 2, 3: shared expert 2 fires in every wave, topic-specific experts 3, 4, 5 fire 3x in one wave only
        for burst_e in (3, 4, 5):
            BT._moe_rows(ffn, x, x, w, np.array([[burst_e], [burst_e], [burst_e], [2]], dtype=np.int64), y)
        assert captured["L20"] == [2]
    finally:
        BT.FUSED_GATHER_QMM, BT.CROSSWAVE_ANCHORS = orig_qmm, orig_cw


@pytest.mark.parametrize("schedule", ["wave", "cohort"])
def test_ragged_multi_stage_pipeline_continuous_eos_hotswap(setup, tmp_path, schedule):
    """3-stage circulating wave pipeline hot-swaps finished slots mid-flight across all stages via
    flags['swaps'], matching single-process RaggedBatchState.replace_slot bit-for-bit."""
    root, llm = setup
    rng = np.random.default_rng(909)
    waves_prompts = [
        [rng.integers(3, llm.args.vocab_size, size=L).tolist() for L in (6, 11, 18, 25)],
        [rng.integers(3, llm.args.vocab_size, size=L).tolist() for L in (5, 14, 20, 23)],
        [rng.integers(3, llm.args.vocab_size, size=L).tolist() for L in (9, 11, 17, 22)],
        [rng.integers(3, llm.args.vocab_size, size=L).tolist() for L in (7, 12, 25, 27)],
    ]
    reserve_prompts = [
        rng.integers(3, llm.args.vocab_size, size=9).tolist(),
        rng.integers(3, llm.args.vocab_size, size=27).tolist(),
    ]
    steps = 7
    greedy = lambda lg: mx.argmax(lg, axis=-1)  # noqa: E731

    llm.reset()
    res_sts, res_lgs, _ = BT.prefill_ragged_prompts(llm.model, reserve_prompts, want_logits=True)
    res_first = [int(mx.argmax(res_lgs[0])), int(mx.argmax(res_lgs[1]))]

    # At step k=3, one wave in each cohort hot-swaps a different row.
    swap_sched = [
        [0, 3, [[1, 1, 0]], [res_first[0]]],
        [2, 3, [[2, 1, 1]], [res_first[1]]],
    ]

    first_waves, want = [], []
    for w_idx, w_pr in enumerate(waves_prompts):
        llm.reset()
        sts_w, lgs_w, _ = BT.prefill_ragged_prompts(llm.model, w_pr, want_logits=True)
        toks = [int(mx.argmax(lgs_w[i])) for i in range(len(w_pr))]
        first_waves.append(list(toks))
        bs = BT.RaggedBatchState(llm.model, sts_w, max_new=steps + 2, max_pos_cap=48)
        w_out = []
        for k in range(steps):
            if k == 3:
                if w_idx == 0:
                    bs.replace_slot(1, res_sts[0])
                    toks[1] = res_first[0]
                elif w_idx == 2:
                    bs.replace_slot(2, res_sts[1])
                    toks[2] = res_first[1]
            toks = np.array(BT.step(llm.model, bs, toks, sampler=greedy)).tolist()
            w_out.append(list(toks))
        want.append(w_out)

    out_path = tmp_path / "ragged_swap_pipe.npy"
    job = json.dumps({
        "stages": "0-1,2-3,4-5",
        "ragged_waves": waves_prompts,
        "reserve_prompts": reserve_prompts,
        "swap_schedule": swap_sched,
        "max_pos_cap": 48,
        "first": first_waves,
        "steps": steps,
        "schedule": schedule,
        "cohort_size": 2 if schedule == "cohort" else None,
    })
    worker = str(Path(__file__).resolve().parent / "pipe_worker.py")
    procs = [subprocess.Popen([sys.executable, worker, str(root), str(r), "5979", str(out_path), job]) for r in range(3)]
    assert all(p.wait(timeout=300) == 0 for p in procs)
    assert np.array_equal(np.load(out_path), np.array(want))


