"""Acceptance tests for Shadow-Cohort next-wave eviction shield (Gate G3.1 & G3.2)."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from deepinfer_mac import format as F
from deepinfer_mac.store import ExpertStore


def _make_multilayer_store(root: Path, n_layers: int, n_experts: int, slots: int, max_request: int = 6):
    lay = F.ExpertLayout(3, 3, 3, dim=128, inter=64)
    rng = np.random.default_rng(77)
    (root / "experts").mkdir(parents=True, exist_ok=True)
    meta = {}
    raw_by_layer = {}
    for i in range(n_layers):
        key = f"L{i:02d}"
        data = rng.integers(0, 256, size=(n_experts, lay.stride), dtype=np.uint8)
        for e in range(n_experts):
            data[e, :8] = np.frombuffer(np.int64(i * 1000 + e).tobytes(), np.uint8)
        data.tofile(root / "experts" / f"{key}.bin")
        meta[key] = lay.to_json()
        raw_by_layer[key] = data
    (root / "layout.json").write_text(json.dumps({"n_experts": n_experts, "experts": meta}))
    store = ExpertStore(root, budget_bytes=slots * lay.stride, threads=4, max_request=max_request)
    return store, raw_by_layer, lay


def test_shadow_cohort_never_deadlocks_at_minimum_budget(tmp_path):
    # Minimum legal budget: 4 * max_request = 24 slots across 4 layers
    max_req = 6
    store, raw, lay = _make_multilayer_store(tmp_path, n_layers=4, n_experts=32, slots=4 * max_req, max_request=max_req)
    try:
        rng = np.random.default_rng(12)
        for step in range(30):
            # Over-saturate shield with ALL 32 experts per layer to force graceful shield relaxation
            store.set_wave_shield({f"L{i:02d}": list(range(32)) for i in range(4)})
            for i in range(4):
                key = f"L{i:02d}"
                ids = rng.choice(32, size=max_req, replace=False).tolist()
                nxt_key = f"L{(i + 1) % 4:02d}"
                guess = rng.choice(32, size=max_req, replace=False).tolist()
                slab, slots = store.get_slots(key, ids, lookahead=(nxt_key, guess))
                for e, sl in zip(ids, slots, strict=True):
                    got = bytes(slab.iovecs(sl)[0])[:8]
                    assert got == bytes(raw[key][e, :8])
    finally:
        store.close()


def test_shadow_cohort_cuts_cross_wave_ssd_misses(tmp_path):
    # 4 layers sharing a 32-slot slab; 4 circulating waves where (W0, W1) share 5/6 experts per layer
    # and (W2, W3) share a disjoint set of 5/6 experts per layer. Without a next-wave shield,
    # intervening layers + unanchored cyclic distance evict shared W0/W1 experts before W1 runs.
    n_layers = 4
    wave_routes = [
        {f"L{i:02d}": [0, 1, 2, 3, 4, 5] for i in range(n_layers)},      # W0
        {f"L{i:02d}": [0, 1, 2, 3, 4, 6] for i in range(n_layers)},      # W1 (partner of W0)
        {f"L{i:02d}": [10, 11, 12, 13, 14, 15] for i in range(n_layers)},  # W2
        {f"L{i:02d}": [10, 11, 12, 13, 14, 16] for i in range(n_layers)},  # W3 (partner of W2)
    ]

    def run_sim(use_shield: bool, sub_dir: Path) -> tuple[int, int]:
        st, _, _ = _make_multilayer_store(sub_dir, n_layers=n_layers, n_experts=32, slots=32, max_request=6)
        try:
            for _step in range(4):
                for w in range(4):
                    if use_shield:
                        nxt_w = (w + 1) % 4
                        st.set_wave_shield(wave_routes[nxt_w])
                    for i in range(n_layers):
                        key = f"L{i:02d}"
                        st.get_slots(key, wave_routes[w][key])
            return st.stats["ssd_bytes"], st.stats["shield_hits"]
        finally:
            st.close()

    unshielded_bytes, _ = run_sim(False, tmp_path / "plain")
    shielded_bytes, shield_hits = run_sim(True, tmp_path / "shadow")
    assert shield_hits > 0
    assert shielded_bytes < unshielded_bytes, f"{shielded_bytes} vs {unshielded_bytes}"


def test_shadow_schedule_matches_single_and_wave_pipeline_tokens(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from test_cross_model_generality import _make_synthetic_qwen_checkpoint, convert_checkpoint
    from experiments.four_mac.report import compare_pipeline, pipeline_tokens
    import socket

    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    vocab = {str(i): i for i in range(255)}
    vocab["unk"] = 255
    tok = Tokenizer(models.WordLevel(vocab, unk_token="unk"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(root / "tokenizer.json"))

    repo = Path(__file__).resolve().parents[1]
    common = ["--cache-gb", ".01", "--prompt-len", "8", "--seed", "7"]
    base_env = dict(os.environ, PIPE_TEMP="0", MESH_DIRECT="")

    def run_proc(args, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        env = base_env | {"PIPE_TOKEN_DUMP": str(d / "tokens_qwen")}
        with (d / "raw.log").open("w") as log:
            return subprocess.Popen(
                [sys.executable, str(repo / "scripts/qwen_slab_engine.py"), *map(str, args)],
                cwd=repo,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    p_single = run_proc(["single", root, "--rows", 8, "--prompts", 4, "--steps", 4, *common], tmp_path / "single")
    assert p_single.wait(timeout=90) == 0, (tmp_path / "single/raw.log").read_text()
    control = pipeline_tokens([tmp_path / "single"])

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    d0, d1 = tmp_path / "shadow0", tmp_path / "shadow1"
    procs = [
        run_proc(
            ["pipe", root, r, "127.0.0.1,127.0.0.1", "0-2,3-6", 4, 2, 4,
             "--prompts", 2, "--distinct-waves", 1, "--schedule", "shadow", "--port", port, *common],
            d,
        )
        for r, d in enumerate((d0, d1))
    ]
    for p, d in zip(procs, (d0, d1), strict=True):
        assert p.wait(timeout=90) == 0, (d / "raw.log").read_text()

    assert compare_pipeline(control, pipeline_tokens([d0, d1]))["exact_ids"] is True


def test_wave_shield_cap_and_optional_prefetch_protection(tmp_path):
    store, raw, _ = _make_multilayer_store(tmp_path, n_layers=4, n_experts=32, slots=32, max_request=4)
    try:
        # Round-robin max_shield_frac=0.5 cap on 32 slots -> strictly <= 16 entries
        store.set_wave_shield({f"L{i:02d}": list(range(10)) for i in range(4)}, max_shield_frac=0.5)
        assert len(store._shield) == 16
        per_layer = {f"L{i:02d}": sum(1 for k, _ in store._shield if k == f"L{i:02d}") for i in range(4)}
        assert all(v == 4 for v in per_layer.values())

        # Optional prefetches must never evict shielded entries
        store.clear_cache()
        shield_ids = list(range(16))
        store.set_wave_shield({"L00": shield_ids}, max_shield_frac=0.5)
        assert len(store._shield) == 16
        for start in range(0, 16, 4):
            store.get_slots("L00", shield_ids[start : start + 4])
            store.set_wave_shield({"L00": shield_ids}, max_shield_frac=0.5)
        store.release_completed()
        # Fill remaining 16 free slots with L01, then issue optional prefetch on L02
        for start in range(0, 16, 4):
            store.get_slots("L01", list(range(start, start + 4)))
        store.release_completed()
        store.prefetch("L02", [0, 1, 2, 3], optional=True, cold=True)
        # Every shielded L00 entry must still be resident
        assert all(store.resident("L00", e) for e in shield_ids)
        for e in range(4):
            assert not store.resident("L02", e)
        # Sanity check bytes unaffected for shielded entries
        slab, slots = store.get_slots("L00", shield_ids[:4])
        for e, sl in zip(shield_ids[:4], slots, strict=True):
            assert bytes(slab.iovecs(sl)[0])[:8] == bytes(raw["L00"][e, :8])
    finally:
        store.close()


def test_ready_overlap_tracker_and_coalesce_moe_waves():
    """#26: ReadyOverlapTracker counts only simultaneous-ready duplicate bytes, and
    coalesce_moe_waves preserves exact (wave, row, route) mapping in both slots_only
    and merge_compute modes (bit-exact with invariant=True)."""
    from types import SimpleNamespace
    import mlx.core as mx
    from deepinfer_mac import batch as BT
    from experiments.four_mac.routing_replay import _PermutableSlab, _PermutableStore

    tracker = BT.ReadyOverlapTracker()
    # Non-simultaneous sequential single waves must report 0 overlap bytes.
    tracker.record("L00", {0: [1, 2, 3]}, expert_bytes=10.0)
    tracker.record("L00", {1: [1, 2, 3]}, expert_bytes=10.0)
    s_seq = tracker.summary()
    assert s_seq["coalesced_events"] == 0
    assert s_seq["total_overlap_bytes"] == 0.0
    # Simultaneous ready pair sharing experts {1, 2} reports exact 20.0 overlap bytes.
    ev = tracker.record("L00", {0: [1, 2, 3], 1: [1, 2, 4]}, expert_bytes=10.0, window_wait_s=0.002)
    assert ev["overlap_experts"] == 2
    assert ev["overlap_bytes"] == 20.0
    assert ev["union_experts"] == 4
    s_all = tracker.summary()
    assert s_all["coalesced_events"] == 1
    assert s_all["total_overlap_bytes"] == 20.0

    # Verify coalesce_moe_waves accuracy against per-wave reference.
    mx.random.seed(26)
    rng = np.random.default_rng(26)
    n_exp, dim, inter, topk = 12, 256, 128, 4
    w1 = (mx.random.normal((n_exp, inter, dim)) * 0.05).astype(mx.bfloat16)
    w3 = (mx.random.normal((n_exp, inter, dim)) * 0.05).astype(mx.bfloat16)
    w2 = (mx.random.normal((n_exp, dim, inter)) * 0.05).astype(mx.bfloat16)
    slab = _PermutableSlab(w1, w3, w2, bits=(4, 4, 4))
    store = _PermutableStore(slab, batch_width=8)
    ffn = SimpleNamespace(key="L00", n_routed=n_exp, EXPERT_BATCH=8, a=SimpleNamespace(swiglu_limit=10.0), experts=store)

    def _mk_wave(wid, rows):
        x = (mx.random.normal((rows, dim)) * 0.1).astype(mx.bfloat16)
        idx = np.stack([rng.choice(n_exp, size=topk, replace=False) for _ in range(rows)]).astype(np.int64)
        rw = mx.array(np.full((rows, topk), 1.0 / topk, dtype=np.float32))
        y0 = (mx.random.normal((rows, dim)) * 0.05).astype(mx.float32)
        return (wid, x, x, rw, idx, y0)

    items = [_mk_wave(0, 3), _mk_wave(1, 5)]
    ref = [BT._moe_rows(ffn, x, xq, w, idx, y, invariant=True) for _, x, xq, w, idx, y in items]
    mx.eval(*ref)

    t_slots = BT.ReadyOverlapTracker()
    last_slots = {0: {}, 1: {}}
    out_slots = BT.coalesce_moe_waves(ffn, items, mode="slots_only", invariant=True, wave_last_ids=last_slots, overlap_tracker=t_slots)
    mx.eval(*out_slots)
    for o, r in zip(out_slots, ref, strict=True):
        np.testing.assert_array_equal(np.asarray(o), np.asarray(r))

    t_merge = BT.ReadyOverlapTracker()
    last_merge = {0: {}, 1: {}}
    out_merge = BT.coalesce_moe_waves(ffn, items, mode="merge_compute", invariant=True, wave_last_ids=last_merge, overlap_tracker=t_merge)
    mx.eval(*out_merge)
    for o, r in zip(out_merge, ref, strict=True):
        np.testing.assert_array_equal(np.asarray(o), np.asarray(r))
    assert t_merge.summary()["coalesced_events"] == 1
    assert set(last_merge[0]["L00"]) == set(np.unique(items[0][4]).tolist())
    assert set(last_merge[1]["L00"]) == set(np.unique(items[1][4]).tolist())


def test_stage_collect_ready_waves_deadline_and_message_order():
    """#26: _collect_ready_waves respects the oldest-wave deadline, never drops non-matching
    messages, and avoids stalling recv threads."""
    import collections
    import queue
    import time
    from deepinfer_mac.pipeline import Stage

    st = object.__new__(Stage)
    st.coalesce_mode = "merge_compute"
    st.ready_coalesce_ms = 5.0
    st.ready_coalesce_max_waves = 2
    st.states = [None, None, None]
    st.held = {}
    st.pending = [set(), set(), set()]
    st.ver = [0, 0, 0]
    st.rng = [(0, 4), (0, 4), (0, 4)]
    st.inq = queue.Queue()
    st._pending_msgs = collections.deque()
    st._err = []
    st.pack_backend = "cpu"

    # Case 1: wave 1 already in inq + unrelated pack message right after -> wave 1 coalesced, pack preserved.
    m0 = [("h", 0, 0, {"ver": 0})]
    m1 = [("h", 1, 0, {"ver": 0})]
    m_pack = [("pack", 2, 0, [])]
    st.inq.put(m1)
    st.inq.put(m_pack)
    grp, wait_s = st._collect_ready_waves(0, m0)
    assert [w for w, _ in grp] == [0, 1]
    assert wait_s < 0.05
    # Verify unrelated pack message wasn't touched.
    assert list(st._pending_msgs) == []
    assert st.inq.get_nowait() == m_pack

    # Case 2: unrelated ui_tok followed by wave 2 -> stops without reordering, preserves FIFO order.
    m_ui = [("ui_tok", 0, 0, [])]
    m2 = [("h", 2, 0, {"ver": 0})]
    st.inq.put(m_ui)
    st.inq.put(m2)
    grp2, _ = st._collect_ready_waves(0, m0)
    assert [w for w, _ in grp2] == [0]
    assert list(st._pending_msgs) == [m_ui]
    assert st.inq.get_nowait() == m2
    st._pending_msgs.clear()

    # Case 2b: wave 2 arriving asynchronously within deadline IS coalesced.
    import threading
    threading.Timer(0.001, lambda: st.inq.put(m2)).start()
    grp2b, wait2b = st._collect_ready_waves(0, m0)
    assert [w for w, _ in grp2b] == [0, 2]
    assert wait2b < 0.05

    # Case 3: no second wave arrives -> returns strictly after short deadline (no cohort barrier!).
    t0 = time.perf_counter()
    grp3, wait3 = st._collect_ready_waves(0, m0)
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert [w for w, _ in grp3] == [0]
    assert 3.0 <= elapsed_ms < 50.0, f"unexpected deadline wait: {elapsed_ms:.2f} ms"
    assert wait3 > 0.0
