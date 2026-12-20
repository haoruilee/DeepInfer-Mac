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
