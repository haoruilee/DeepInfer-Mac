"""Acceptance tests for L2 Peer-RAM Expert Cache Pool over TCP/Thunderbolt (Gate G4.1)."""
import json
from pathlib import Path

import numpy as np

from deepinfer_mac import format as F
from deepinfer_mac.remote_slab import ExpertCacheServer, RemoteExpertClient
from deepinfer_mac.store import ExpertStore


def _build_synthetic_store(root: Path, n_experts: int = 24, slots: int = 24):
    lay = F.ExpertLayout(3, 3, 3, dim=128, inter=64)
    rng = np.random.default_rng(2026)
    (root / "experts").mkdir(parents=True, exist_ok=True)
    data = rng.integers(0, 256, size=(n_experts, lay.stride), dtype=np.uint8)
    for e in range(n_experts):
        data[e, :8] = np.frombuffer(np.int64(9000 + e).tobytes(), np.uint8)
    data.tofile(root / "experts" / "L00.bin")
    (root / "layout.json").write_text(json.dumps({"n_experts": n_experts, "experts": {"L00": lay.to_json()}}))
    store = ExpertStore(root, budget_bytes=slots * lay.stride, threads=4)
    return store, data, lay


def _verify_slot_bytes(slab, slot: int, expected_record: np.ndarray, lay: F.ExpertLayout):
    for name, _shape, _dtype, off, nbytes in lay.parts():
        # Reconstruct from slab.parts raw memoryview
        raw = slab.mem[name][slot * nbytes : (slot + 1) * nbytes]
        np.testing.assert_array_equal(
            np.frombuffer(raw, dtype=np.uint8),
            expected_record[off : off + nbytes],
        )


def test_remote_slab_zero_nand_hit_o1_bypass_and_fault_fallback(tmp_path):
    store, data, lay = _build_synthetic_store(tmp_path, n_experts=24, slots=24)
    # Donor server holds experts 0..11 in RAM; experts 12..23 stay local-only
    donor = ExpertCacheServer("127.0.0.1", 0, budget_bytes=64 << 20)
    loaded = donor.preload_checkpoint(tmp_path, layers=["L00"], experts_per_layer=range(12))
    assert loaded == 12
    donor.start()
    client = RemoteExpertClient("127.0.0.1", donor.port, max_conns=4)
    store.attach_remote(client, own=True)
    try:
        # 1. Requesting donor-resident experts [0..5]: 100% L2 RAM hits, 0 local SSD bytes!
        slab, slots = store.get_slots("L00", [0, 1, 2, 3, 4, 5])
        for e, sl in zip([0, 1, 2, 3, 4, 5], slots, strict=True):
            _verify_slot_bytes(slab, sl, data[e], lay)
        assert store.stats["remote_hits"] == 6
        assert store.stats["remote_bytes"] == 6 * lay.nbytes
        assert store.stats["ssd_bytes"] == 0
        assert donor.stats["requests"] == 6 and donor.stats["misses"] == 0

        # 2. Requesting non-donor experts [12..15]: O(1) local directory filter -> 0 network RPCs!
        req_before = donor.stats["requests"]
        slab, slots = store.get_slots("L00", [12, 13, 14, 15])
        for e, sl in zip([12, 13, 14, 15], slots, strict=True):
            _verify_slot_bytes(slab, sl, data[e], lay)
        assert donor.stats["requests"] == req_before  # strictly 0 network calls on L2 miss
        assert store.stats["ssd_bytes"] == 4 * lay.nbytes

        # 3. Abruptly kill donor server mid-run and request donor-listed experts [6..11]:
        # ExpertStore must seamlessly fall back to local NVMe without raising or corrupting slots!
        donor.close()
        client.close()  # sever active sockets to simulate sudden link drop
        # Re-open a client wrapper whose directory still believes [6..11] were remote,
        # while the remote port is dead
        client._degraded = False
        slab, slots = store.get_slots("L00", [6, 7, 8, 9, 10, 11])
        for e, sl in zip([6, 7, 8, 9, 10, 11], slots, strict=True):
            _verify_slot_bytes(slab, sl, data[e], lay)
        assert store.stats["remote_fallbacks"] >= 1
        assert store.stats["ssd_bytes"] == 10 * lay.nbytes
    finally:
        donor.close()
        store.close()


def test_remote_slab_server_close_severs_live_accepted_sockets(tmp_path):
    store, data, lay = _build_synthetic_store(tmp_path, n_experts=24, slots=24)
    donor = ExpertCacheServer("127.0.0.1", 0, budget_bytes=64 << 20)
    assert donor.preload_checkpoint(tmp_path, layers=["L00"], experts_per_layer=range(24)) == 24
    donor.start()
    client = RemoteExpertClient("127.0.0.1", donor.port, max_conns=4, timeout_s=1.0)
    store.attach_remote(client, own=True)
    try:
        # Warm persistent pooled socket(s) with real L2 hits
        slab, slots = store.get_slots("L00", [0, 1, 2, 3])
        for e, sl in zip([0, 1, 2, 3], slots, strict=True):
            _verify_slot_bytes(slab, sl, data[e], lay)
        assert store.stats["remote_hits"] == 4
        assert store.stats["ssd_bytes"] == 0
        assert len(client._all_socks) >= 1

        # True donor kill: close ONLY the server — do NOT call client.close() or reset _degraded
        donor.close()

        slab, slots = store.get_slots("L00", [4, 5, 6, 7])
        for e, sl in zip([4, 5, 6, 7], slots, strict=True):
            _verify_slot_bytes(slab, sl, data[e], lay)
        assert store.stats["remote_fallbacks"] >= 1
        assert store.stats["ssd_bytes"] == 4 * lay.nbytes
        assert client._degraded is True
        assert len(client._all_socks) == 0
    finally:
        donor.close()
        store.close()


def test_parallel_split_scheduler_and_activation_priority(tmp_path):
    """#09: split policy distributes directory hits across bounded local/remote queues
    with byte-identical records and yields to activation traffic."""
    store, data, lay = _build_synthetic_store(tmp_path, n_experts=24, slots=24)
    donor = ExpertCacheServer("127.0.0.1", 0, budget_bytes=64 << 20)
    assert donor.preload_checkpoint(tmp_path, layers=["L00"], experts_per_layer=range(24)) == 24
    donor.start()
    client = RemoteExpertClient("127.0.0.1", donor.port, max_conns=4, timeout_s=1.0)
    store.attach_remote(client, own=True, remote_threads=2)
    try:
        store.set_remote_policy("split")
        slab, slots = store.get_slots("L00", list(range(8)))
        for e, sl in zip(range(8), slots, strict=True):
            _verify_slot_bytes(slab, sl, data[e], lay)
        assert store.stats["split_local_count"] + store.stats["split_remote_count"] == 8
        assert store.stats["remote_bytes"] + store.stats["ssd_bytes"] == 8 * lay.nbytes

        # Static 50:50 split over a coalesced run (split ahead of submission)
        store.COALESCE_IO = True
        store.MAX_COALESCE_RUN = 8
        store.set_remote_policy("static", static_remote_ratio=0.5)
        r_before = store.stats["split_remote_count"]
        l_before = store.stats["split_local_count"]
        slab, slots = store.get_slots("L00", list(range(8, 16)))
        for e, sl in zip(range(8, 16), slots, strict=True):
            _verify_slot_bytes(slab, sl, data[e], lay)
        assert store.stats["split_remote_count"] - r_before == 4
        assert store.stats["split_local_count"] - l_before == 4

        # Activation priority forces expert reads to local NVMe
        client.set_activation_priority(True)
        r_before = store.stats["remote_hits"]
        s_before = store.stats["ssd_bytes"]
        slab, slots = store.get_slots("L00", [16, 17, 18, 19])
        for e, sl in zip([16, 17, 18, 19], slots, strict=True):
            _verify_slot_bytes(slab, sl, data[e], lay)
        assert store.stats["remote_hits"] == r_before
        assert store.stats["ssd_bytes"] - s_before == 4 * lay.nbytes
        assert store.stats["split_activation_yields"] >= 4
    finally:
        donor.close()
        store.close()


def test_remote_partial_packet_failure_aborts_and_fully_overwrites_from_ssd(tmp_path):
    """#09 strict correctness: if remote writer corrupts part of a slot then fails,
    the store must abort that writer and completely overwrite the slot from local SSD."""
    store, data, lay = _build_synthetic_store(tmp_path, n_experts=12, slots=24)

    class _PartialCorruptRemote:
        _degraded = False

        def __init__(self):
            self.aborted = 0

        def contains(self, key, e):
            return True

        def allows_expert_traffic(self):
            return True

        def estimate_bw_and_fixed(self):
            return 10.0e9, 0.0  # force split scheduler to pick remote

        def fetch_into(self, key, e, iovecs, expected_bytes, offset=0, *, cancel_event=None):
            # Simulate torn partial packet: scribble 0xAA into the first bytes then fail.
            mv = iovecs[0]
            mv[: min(len(mv), 32)] = b"\xAA" * min(len(mv), 32)
            return False

    fake = _PartialCorruptRemote()
    store.attach_remote(fake, own=False, remote_threads=2)
    store.set_remote_policy("split")
    try:
        slab, slots = store.get_slots("L00", [0, 1, 2, 3])
        for e, sl in zip([0, 1, 2, 3], slots, strict=True):
            _verify_slot_bytes(slab, sl, data[e], lay)
        assert store.stats["remote_abort_recoveries"] == 4
        assert store.stats["remote_fallbacks"] == 4
        assert store.stats["ssd_bytes"] == 4 * lay.nbytes
    finally:
        store.close()

