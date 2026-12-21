"""Lockstep batched decode and its multi-machine expert-parallel form, on the tiny checkpoint."""

import json
import os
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


@pytest.mark.parametrize("rows,dynamic", [([3, 3], "0"), ([2, 3, 1], "0"), ([2, 3, 1], "1"), ([2, 2, 2, 3], "1")])
def test_expert_parallel_matches_one_machine(setup, tmp_path, rows, dynamic):
    """Two to four local processes (unequal row counts) reproduce the one-process batch, also when
    the expert shares are rebalanced after every step."""
    root, llm = setup
    n = sum(rows)
    steps = _tokens(n, llm.args.vocab_size)
    want, _ = _local(llm, steps, n)
    got = _run_ep(root, tmp_path, rows, steps, dynamic)
    assert got.shape == want.shape
    assert _cos(got, want) > 0.9999


def test_ep_singleton_shards_match_local_partitions(setup, tmp_path):
    # B=1 uses different projection kernels. Isolate transport error by
    # holding the local batch shapes fixed across both sides.
    root, llm = setup
    rows = [1, 2, 1, 2]
    steps = _tokens(sum(rows), llm.args.vocab_size)
    cuts = np.cumsum([0] + rows)
    parts = [_local(llm, [step[a:b] for step in steps], b-a)[0]
             for a, b in zip(cuts, cuts[1:])]
    got = _run_ep(root, tmp_path, rows, steps, "1")
    assert _cos(got, np.concatenate(parts, axis=1)) > 0.9999


def _run_ep(root, tmp_path, rows, steps, dynamic):
    job = json.dumps({"prompt": PROMPT, "steps": steps, "rows": rows})
    port = 5700 + 10 * len(rows) + 40 * int(dynamic)
    env = dict(os.environ, EP_DYNAMIC=dynamic)
    worker = str(Path(__file__).resolve().parent / "ep_worker.py")
    procs = [subprocess.Popen([sys.executable, worker, str(root), str(r), str(len(rows)), str(port), str(tmp_path / f"r{r}.npy"), job], env=env)
             for r in range(len(rows))]
    assert all(p.wait(timeout=300) == 0 for p in procs)
    return np.concatenate([np.load(tmp_path / f"r{r}.npy") for r in range(len(rows))], axis=1)


@pytest.mark.parametrize(
    "stages,force",
    [
        ("0-2,3-5", ""),
        ("0-1,2-3,4-5", ""),
        ("0-2,3-4,5-5", ""),
        ("0-0,1-2,3-4,5-5", ""),
        # layers migrate while the waves run: downstream and upstream, across both KV sources
        ("0-2,3-5", "2:0-0,1-5;4:0-4,5-5;5:0-2,3-5"),
        ("0-1,2-3,4-5", "2:0-2,3-3,4-5;3:0-0,1-4,5-5;5:0-1,2-3,4-5"),
    ],
)
def test_layer_pipeline_matches_one_machine(setup, tmp_path, stages, force):
    """Two to four local processes, each running a range of layers, produce exactly the greedy tokens
    of the one-process batch, for every wave. The splits put stage boundaries before, at and after
    the KV-source layers (2, 4), so the compressed-KV replicas and index state are exercised.
    With `force`, the stage boundaries change at the given tokens and the tokens must not."""
    root, llm = setup
    n = stages.count(",") + 1
    rng = np.random.default_rng(1)
    first = [[int(t) for t in rng.integers(3, llm.args.vocab_size, 3)] for _ in range(n)]
    steps = 7
    want = []
    for toks in first:
        llm.reset()
        st, logits, _, _ = llm._prefill(PROMPT, False)
        bs = BT.BatchState(llm.model, st, 3, steps + 2)
        row = []
        for _ in range(steps):
            toks = np.array(BT.step(llm.model, bs, toks, sampler=lambda lg: mx.argmax(lg, axis=-1))).tolist()
            row.append(toks)
        want.append(row)
    job = json.dumps({"prompt": PROMPT, "stages": stages, "first": first, "steps": steps})
    port = (6040 if n == 4 else
            5900 + 20 * ["0-2,3-5", "0-1,2-3,4-5", "0-2,3-4,5-5"].index(stages) + (60 if force else 0))
    worker = str(Path(__file__).resolve().parent / "pipe_worker.py")
    env = dict(os.environ, PIPE_FORCE=force, PIPE_MARGIN="6")
    procs = [subprocess.Popen([sys.executable, worker, str(root), str(r), str(port), str(tmp_path / "tok.npy"), job], env=env) for r in range(n)]
    assert all(p.wait(timeout=300) == 0 for p in procs)
    assert np.array_equal(np.load(tmp_path / "tok.npy"), np.array(want))


def test_concat_states_of_different_prompts(setup):
    """Rows prefilled from different prompts of one length, joined into one state, decode exactly
    as each prompt's own batch does."""
    root, llm = setup
    prompts = [PROMPT, [t + 1 for t in PROMPT[:-1]] + [PROMPT[-1]]]
    greedy = lambda lg: mx.argmax(lg, axis=-1)  # noqa: E731
    rng = np.random.default_rng(2)
    first = [[int(t) for t in rng.integers(3, llm.args.vocab_size, 2)] for _ in prompts]
    want, parts = [], []
    for pr, toks in zip(prompts, first):
        llm.reset()
        st, _, _, _ = llm._prefill(pr, False)
        bs = BT.BatchState(llm.model, st, 2, 8)
        parts.append(BT.BatchState(llm.model, st, 2, 8))
        rows = []
        for _ in range(6):
            toks = np.array(BT.step(llm.model, bs, toks, sampler=greedy)).tolist()
            rows.append(toks)
        want.append(np.array(rows))
    bs = BT.concat_states(parts)
    toks, got = first[0] + first[1], []
    for _ in range(6):
        toks = np.array(BT.step(llm.model, bs, toks, sampler=greedy)).tolist()
        got.append(toks)
    assert np.array_equal(np.array(got), np.concatenate(want, axis=1))


def test_thermal_io_dp_matches_exhaustive_search():
    """Proposition 2: the O(N * L^2) bottleneck DP finds the exact global optimum of the non-linearly
    coupled passive-thermal + SSD-overlap minimax fixed-point problem."""
    import itertools
    from deepinfer_mac import pipeline as PL
    from deepinfer_mac import scaling as SC

    layers = SC.default_v41_layers()[:12]
    nodes = [SC.preset_node("m4", "cold", "n0"), SC.preset_node("m3", "warm", "n1"), SC.preset_node("m4_dev", "cold", "n2")]
    for eff in (12.0, 96.0):
        opt = SC.plan_thermal_io_stages(nodes, layers, rows=2048, eff_streams=eff, cache_gb=4.0)
        best_brute = min(
            SC.pipeline_fixed_point(nodes, layers, [(0, c1), (c1, c2), (c2, len(layers))], rows=2048, eff_streams=eff)["T_cycle_s"]
            for c1, c2 in itertools.combinations(range(1, len(layers)), 2)
        )
        assert abs(opt["T_cycle_s"] - best_brute) < 1e-6
    # Losing idle slack (duty < 1 -> 1) stretches stage compute superlinearly and drops active MHz.
    s_slack = SC.stage_time(nodes[0], layers, 0, 4, 2048, 12.0, T_cycle=12.0)
    s_tight = SC.stage_time(nodes[0], layers, 0, 4, 2048, 12.0, T_cycle=5.0)
    assert s_tight["cmp_s"] > s_slack["cmp_s"] and s_tight["freq_mhz"] < s_slack["freq_mhz"]
    # Thermal-aware best_split penalizes loading an under-utilized fanless stage past its idle cushion.
    _, t_flat = PL.best_split([1.0, 1.0], np.ones(6), [0.0, 0.0], [(2, 4)])
    _, t_therm = PL.best_split([1.0, 1.0], np.ones(6), [0.0, 0.0], [(2, 4)], duty=[0.65, 1.0], alpha=1.88)
    assert t_therm > t_flat


def test_affinity_wave_grouping_reduces_union_bytes():
    """Packing requests into waves by routing-signature overlap strictly cuts expert union bytes
    compared with cyclic/random assignment across distinct clusters."""
    from deepinfer_mac import scaling as SC

    rng = np.random.default_rng(7)
    clusters = [[set(rng.choice(48, size=6, replace=False) + 48 * c) for _ in range(8)] for c in range(4)]
    sigs = []
    for i in range(16):
        c = i % 4  # interleaved arrival order: FIFO puts all 4 clusters into every wave
        sigs.append([set(list(clusters[c][l])[:5] + [int(rng.integers(0, 384))]) for l in range(8)])
    weights = [12.5, 15.5, 12.5, 15.5, 12.5, 15.5, 15.5, 19.9]
    fifo = [list(range(w * 4, (w + 1) * 4)) for w in range(4)]
    aff = SC.group_waves_by_affinity(sigs, 4, weights)
    assert sorted(i for g in aff for i in g) == list(range(16))
    assert all(len(g) == 4 for g in aff)

    def union_cost(groups):
        return sum(len(set().union(*(sigs[i][l] for i in g))) * weights[l] for g in groups for l in range(8))

    assert union_cost(aff) < 0.7 * union_cost(fifo)


def test_sorted_gather_qmm_and_replan_match_fallback(setup):
    """1D-sorted gather_qmm + cross-layer read-ahead + reserve_add reproduce the per-expert
    fallback path token-for-token, and replan_for_keys drops unused layout slabs cleanly."""
    _, llm = setup
    greedy = lambda lg: mx.argmax(lg, axis=-1)  # noqa: E731
    first = [5, 11, 17, 23]
    outs = []
    orig_qmm, orig_ra = BT.FUSED_GATHER_QMM, BT.READAHEAD
    try:
        for use_fast, ra in ((False, 0), (True, 96)):
            BT.FUSED_GATHER_QMM = use_fast
            BT.READAHEAD = ra
            llm.reset()
            st, _, _, _ = llm._prefill(PROMPT, False)
            bs = BT.BatchState(llm.model, st, len(first), 8)
            toks, seq = list(first), []
            for _ in range(5):
                toks = np.array(BT.step(llm.model, bs, toks, sampler=greedy)).tolist()
                seq.append(toks)
            outs.append(seq)
    finally:
        BT.FUSED_GATHER_QMM, BT.READAHEAD = orig_qmm, orig_ra
    assert outs[0] == outs[1]

    store = next(l.ffn.experts for l in llm.model.layers if hasattr(l.ffn.experts, "slabs"))
    k0 = sorted(store.layouts)[0]
    k1 = sorted(store.layouts)[1]
    store.reserve(k0, [1])
    store.reserve_add(k1, [2])
    assert (k0, 1) in store._needed and (k1, 2) in store._needed
    store.reserve(k0, ())
    all_keys = sorted(store.slabs)
    if len(all_keys) >= 2:
        keep = [all_keys[0]]
        before_slots = store.slabs[keep[0]].slots
        store.replan_for_keys(keep)
        assert sorted(store.slabs) == keep
        assert store.slabs[keep[0]].slots >= before_slots
        store.replan_for_keys(all_keys)


def test_prefill_equal_prompts_and_flexgen_schedule(setup, tmp_path):
    """Single-pass multi-prompt prefill and FlexGen weight-major multi-stage schedule both
    reproduce sequential prefill + single-process batched greedy decode exactly."""
    import subprocess

    root, llm = setup
    p0 = list(PROMPT)
    p1 = [t + 1 for t in PROMPT[:-1]] + [PROMPT[-1]]
    greedy = lambda lg: mx.argmax(lg, axis=-1)  # noqa: E731

    # 1. prefill_equal_prompts vs sequential _prefill
    want_first, want_seq = [], []
    for pr in (p0, p1):
        llm.reset()
        st, lg, _, _ = llm._prefill(pr, False)
        f_tok = int(mx.argmax(lg[-1]))
        want_first.append(f_tok)
        bs = BT.BatchState(llm.model, st, 2, 8)
        toks = [f_tok, f_tok]
        rows = []
        for _ in range(5):
            toks = np.array(BT.step(llm.model, bs, toks, sampler=greedy)).tolist()
            rows.append(toks)
        want_seq.append(np.array(rows))

    llm.reset()
    sts, lgs, sigs = BT.prefill_equal_prompts(llm.model, [p0, p1], want_logits=True)
    got_first = [int(mx.argmax(lgs[i])) for i in range(2)]
    assert got_first == want_first
    assert len(sigs) == 2 and all(len(s) == len(llm.model.layers) for s in sigs)
    bs_cat = BT.concat_states([BT.BatchState(llm.model, sts[0], 2, 8), BT.BatchState(llm.model, sts[1], 2, 8)])
    toks = [got_first[0], got_first[0], got_first[1], got_first[1]]
    got_seq = []
    for _ in range(5):
        toks = np.array(BT.step(llm.model, bs_cat, toks, sampler=greedy)).tolist()
        got_seq.append(toks)
    assert np.array_equal(np.array(got_seq), np.concatenate(want_seq, axis=1))

    # 2. 2-stage FlexGen weight-major sweep matches 1-process greedy decode
    first_waves = [[7, 13, 19], [11, 23, 29], [17, 31, 9], [25, 33, 12]]
    steps = 5
    want_fg = []
    for toks_w in first_waves:
        llm.reset()
        st, _, _, _ = llm._prefill(PROMPT, False)
        bs = BT.BatchState(llm.model, st, 3, steps + 2)
        row = []
        for _ in range(steps):
            toks_w = np.array(BT.step(llm.model, bs, toks_w, sampler=greedy)).tolist()
            row.append(toks_w)
        want_fg.append(row)
    worker = str(Path(__file__).resolve().parent / "pipe_worker.py")
    for mode, width in (("flexgen", None), ("cohort", 2)):
        job = json.dumps(dict(prompt=PROMPT, stages="0-2,3-5", first=first_waves, steps=steps,
                              schedule=mode, cohort_size=width))
        output = tmp_path / f"{mode}.npy"
        procs = [subprocess.Popen([sys.executable, worker, str(root), str(r), "5985", str(output), job]) for r in range(2)]
        assert all(p.wait(timeout=300) == 0 for p in procs)
        assert np.array_equal(np.load(output), np.array(want_fg))


@pytest.mark.parametrize("stages, ui_rank", [("0-1,2-3,4-5", 1), ("0-0,1-2,3-4,5-5", 0)])
def test_direct_ring_links_and_live_ui_tap(setup, tmp_path, stages, ui_rank):
    """MESH_DIRECT parses bidirectional rank pairs cleanly, and Stage streams exact
    sampled token slices from the last stage to a middle or first rank without disturbing decode."""
    root, _ = setup
    assert BT.parse_direct_links("3-0:10.77.30.1, 0-2:10.77.20.1") == {
        (3, 0): "10.77.30.1",
        (2, 0): "10.77.20.1",
    }
    first = [[4, 8, 12], [5, 9, 13], [6, 10, 14]]
    steps = 4
    out_path = tmp_path / "ui_ring.npy"
    n = stages.count(",") + 1
    job = json.dumps({
        "prompt": PROMPT,
        "stages": stages,
        "first": first,
        "steps": steps,
        "ui_rank": ui_rank,
        "ui_indices": [0, 2],
    })
    worker = str(Path(__file__).resolve().parent / "pipe_worker.py")
    env = dict(os.environ, MESH_DIRECT=f"{n-1}-0:127.0.0.1")
    procs = [subprocess.Popen([sys.executable, worker, str(root), str(r), "5991", str(out_path), job], env=env) for r in range(n)]
    assert all(p.wait(timeout=300) == 0 for p in procs)
    full_toks = np.load(out_path)  # [waves=3, steps=4, rows=3]
    ui_events = json.loads(Path(str(out_path) + ".ui.json").read_text())
    assert len(ui_events) == 3 * steps
    for w, k, sub in ui_events:
        assert sub == [int(full_toks[w, k, 0]), int(full_toks[w, k, 2])]





def test_mesh_scatter_gather_partial_frames():
    import socket
    from concurrent.futures import ThreadPoolExecutor

    sender = BT.Mesh(0, ["localhost"])
    receiver = BT.Mesh(0, ["localhost"])
    left, right = socket.socketpair()
    with left, right, ThreadPoolExecutor(1) as worker:
        left.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        sender.socks[1], receiver.socks[0] = left, right
        data = np.arange(128 * 1024, dtype=np.uint16)
        arrays = [data, data[::3], data[:0]] + [data[:i] for i in range(1, 70)]
        task = worker.submit(sender.send, 1, ["wave", *arrays])
        tag, *got = receiver.recv(0)
        task.result()
        assert tag == "wave" and len(got) == len(arrays)
        assert sender.sent == sum(x.nbytes for x in arrays)
        for original, received in zip(arrays, got):
            np.testing.assert_array_equal(original, received)


def test_invariant_moe_permutation_and_replay_schema(tmp_path):
    """#05: invariant MoE mode is bit-exact across slot, row, group-width, and hit-first
    permutations, and RoutingRecorder / find_first_divergence identify exact divergence fields."""
    from experiments.four_mac.routing_replay import run_moe_permutation_suite

    inv = run_moe_permutation_suite(n_experts=16, n_rows=16, topk=6, dim=256, inter=128, bits=(4, 4, 4), invariant=True)
    assert inv["all_bit_exact"], inv["cases"]
    # Every permutation has 0.0 diff; physical_slots differs under slot_perm as expected.
    assert inv["cases"]["slot_perm"]["first_divergence"]["field"] == "physical_slots"
    assert inv["cases"]["row_perm"]["first_divergence"] is None
    assert inv["cases"]["group_width_1"]["first_divergence"] is None
    assert inv["cases"]["group_width_3"]["first_divergence"] is None
    assert inv["cases"]["hit_first_reverse"]["first_divergence"] is None

    # Baseline records divergence cleanly (non-invariant physical_slots & reduction_order or float diff).
    base = run_moe_permutation_suite(n_experts=16, n_rows=16, topk=6, dim=256, inter=128, bits=(4, 4, 4), invariant=False)
    assert base["cases"]["slot_perm"]["first_divergence"] is not None

    # Schema-v1 JSONL roundtrip + find_first_divergence margin reporting.
    r0 = BT.make_replay_record(
        model_family="deepseek", mode="invariant", step=0, layer=2, layer_key="L02", row=0, wave=0,
        logical_experts=[3, 1], route_weights=[0.6, 0.4], physical_slots=[5, 2],
        gather_qmm_shape=[1, 1, 256], reduction_order=[[1, 1], [3, 0]],
        top2_logit_margin=0.05, boundary_logit_margin=0.01, token_id=42,
    )
    r1 = dict(r0, logical_experts=[3, 4], top2_logit_margin=0.04)
    p = tmp_path / "trace.jsonl"
    rec = BT.RoutingRecorder()
    rec.add(r0)
    rec.to_jsonl(p)
    loaded = BT.RoutingRecorder.from_jsonl(p)
    assert loaded == [r0]
    div = BT.find_first_divergence([r0], [r1])
    assert div["field"] == "logical_experts"
    assert div["top2_logit_margin_a"] == 0.05
    assert div["boundary_logit_margin_a"] == 0.01


def test_invariant_moe_single_vs_mixed_batch_exact(setup):
    """#05: in invariant mode, single-row decode and batched decode produce identical routed
    experts, reduction order, and greedy tokens on the tiny checkpoint."""
    _, llm = setup
    greedy = lambda lg: mx.argmax(lg, axis=-1)  # noqa: E731
    rng = np.random.default_rng(11)
    first = [int(t) for t in rng.integers(3, llm.args.vocab_size, 4)]

    # Mixed batch of 4 rows with invariant mode + recorder
    llm.reset()
    st, _, _, _ = llm._prefill(PROMPT, False)
    bs_mix = BT.BatchState(llm.model, st, 4, 8)
    rec_mix = BT.RoutingRecorder(mode="invariant")
    toks_mix = list(first)
    seq_mix = []
    with BT.routing_recorder_scope(rec_mix):
        for k in range(4):
            h, pm, hid = BT.step_begin(llm.model, bs_mix, toks_mix)
            h, pm = BT.step_layers(llm.model, bs_mix, h, pm, BT.Shared(), hid, 0, len(llm.model.layers),
                                   invariant=True, step_idx=k, wave_idx=0)
            toks_mix = np.array(BT.step_end(llm.model, h, pm, sampler=greedy)).tolist()
            rec_mix.attach_tokens(k, 0, toks_mix)
            seq_mix.append(toks_mix)

    # Single-row decode for row 0 with invariant mode + recorder
    llm.reset()
    st0, _, _, _ = llm._prefill(PROMPT, False)
    bs_one = BT.BatchState(llm.model, st0, 1, 8)
    rec_one = BT.RoutingRecorder(mode="invariant")
    tok0 = [first[0]]
    seq_one = []
    with BT.routing_recorder_scope(rec_one):
        for k in range(4):
            h, pm, hid = BT.step_begin(llm.model, bs_one, tok0)
            h, pm = BT.step_layers(llm.model, bs_one, h, pm, BT.Shared(), hid, 0, len(llm.model.layers),
                                   invariant=True, step_idx=k, wave_idx=0)
            tok0 = np.array(BT.step_end(llm.model, h, pm, sampler=greedy)).tolist()
            rec_one.attach_tokens(k, 0, tok0)
            seq_one.append(tok0[0])

    assert [r[0] for r in seq_mix] == seq_one
    # Replay row 0 from mixed batch against single-row trace: identical logical experts & tokens.
    mix_r0 = [r for r in rec_mix.records if r["row"] == 0]
    assert len(mix_r0) == len(rec_one.records) > 0
    for a, b in zip(mix_r0, rec_one.records, strict=True):
        assert a["logical_experts"] == b["logical_experts"]
        assert a["reduction_order"] == b["reduction_order"]
        assert a["token_id"] == b["token_id"]


@pytest.mark.parametrize("coalesce_mode", ["slots_only", "merge_compute"])
def test_layer_pipeline_ready_coalesce_matches_single(setup, tmp_path, coalesce_mode):
    """#26: 2-stage loopback pipeline with ready-wave coalescing + invariant MoE reproduces
    single-process greedy tokens across all waves."""
    root, llm = setup
    greedy = lambda lg: mx.argmax(lg, axis=-1)  # noqa: E731
    first = [[4, 9, 13], [7, 11, 15], [5, 8, 12], [6, 10, 14]]
    steps = 5
    want = []
    for toks in first:
        llm.reset()
        st, _, _, _ = llm._prefill(PROMPT, False)
        bs = BT.BatchState(llm.model, st, 3, steps + 2)
        row = []
        for k in range(steps):
            h, pm, hid = BT.step_begin(llm.model, bs, toks)
            h, pm = BT.step_layers(llm.model, bs, h, pm, BT.Shared(), hid, 0, len(llm.model.layers),
                                   invariant=True, step_idx=k)
            toks = np.array(BT.step_end(llm.model, h, pm, sampler=greedy)).tolist()
            row.append(toks)
        want.append(row)

    out_path = tmp_path / f"coalesce_{coalesce_mode}.npy"
    job = json.dumps({"prompt": PROMPT, "stages": "0-2,3-5", "first": first, "steps": steps})
    port = 6110 if coalesce_mode == "slots_only" else 6120
    worker = str(Path(__file__).resolve().parent / "pipe_worker.py")
    env = dict(
        os.environ,
        PIPE_INVARIANT_MOE="1",
        PIPE_COALESCE_MODE=coalesce_mode,
        PIPE_READY_COALESCE_MS="5",
        PIPE_READY_COALESCE_MAX_WAVES="2",
    )
    procs = [subprocess.Popen([sys.executable, worker, str(root), str(r), str(port), str(out_path), job], env=env) for r in range(2)]
    assert all(p.wait(timeout=300) == 0 for p in procs)
    assert np.array_equal(np.load(out_path), np.array(want))
