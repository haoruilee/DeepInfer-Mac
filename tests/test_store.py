"""ExpertStore slab/LRU invariants on a synthetic expert file."""

import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from deepinfer_mac import format as F
from deepinfer_mac.store import ExpertStore


def _make(tmp_path, n, slots=96, threads=8):
    lay = F.ExpertLayout(2, 2, 3, dim=128, inter=64)
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, size=(n, lay.stride), dtype=np.uint8)
    for e in range(n):
        data[e, :8] = np.frombuffer(np.int64(e).tobytes(), np.uint8)  # expert id in its first bytes
    (tmp_path / "experts").mkdir()
    data.tofile(tmp_path / "experts" / "L00.bin")
    (tmp_path / "layout.json").write_text(json.dumps({"experts": {"L00": lay.to_json()}}))
    s = ExpertStore(tmp_path, budget_bytes=slots * lay.stride, threads=threads)
    return s, data, lay


@pytest.fixture()
def store(tmp_path):
    made = _make(tmp_path, 64)
    yield made
    made[0].close()


@pytest.fixture()
def big_store(tmp_path):
    made = _make(tmp_path, 384)
    yield made
    made[0].close()


def _check(s, data, lay, key, ids):
    """Every byte of every requested record, across all slab parts, equals the file."""
    slab, slots = s.get_slots(key, ids)
    for e, sl in zip(ids, slots):
        for name, shape, dtype, off, n in lay.parts():
            got = np.array(slab.parts[name][sl]).view(np.uint8).reshape(-1)[:n]
            assert np.array_equal(got, data[e, off : off + n]), (e, sl, name)


def test_contents_and_eviction(store):
    s, data, lay = store
    rng = np.random.default_rng(1)
    for step in range(300):  # far more distinct experts over time than slots
        ids = rng.choice(64, 6, replace=False).tolist()
        _check(s, data, lay, "L00", ids)
    # a request mixing many residents with misses must not evict its own residents
    big = list(range(64))
    _check(s, data, lay, "L00", big[:40])
    _check(s, data, lay, "L00", big[20:64])
    assert 0 < s.hit_rate() < 1


def test_optional_prefetch_never_breaks_requests(store):
    s, data, lay = store
    for i in range(50):
        s.prefetch("L00", [(i * 7 + j) % 64 for j in range(30)], optional=True)
        _check(s, data, lay, "L00", [(i * 5 + j) % 64 for j in range(6)])


def test_verified_union_learns_committed_routes_and_prioritizes_demand(store, monkeypatch):
    s, data, lay = store
    order = []
    submit = s.pool.submit

    def record(fn, key, expert, slot, *args):
        order.append((key, expert))
        return submit(fn, key, expert, slot, *args)

    monkeypatch.setattr(s.pool, "submit", record)
    s.get_slots("L00", [0, 1, 2, 3, 4, 5], lookahead=("L00", [10, 11]), observe=False)
    assert order[:6] == [("L00", i) for i in range(6)]
    assert order[6:] == [("L00", 10), ("L00", 11)]
    assert not s._rate
    base = s._sweep
    s.commit_routes({"L00": [[0, 1], [2, 3], [4, 5]]}, 2)
    assert s._sweep == base + 1
    assert s._rate[("L00", 0)][1] == base
    assert s._rate[("L00", 2)][1] == base + 1
    assert ("L00", 4) not in s._rate
    _check(s, data, lay, "L00", [10, 11])
    assert s.stats["spec_used_bytes"] == 2 * lay.nbytes
    s.release_completed()
    assert not any(s.slabs["L00"].pins)


def test_adjacent_records_share_one_uncached_read(store):
    s, data, lay = store
    s.COALESCE_IO = True
    _check(s, data, lay, "L00", [5, 3, 4, 10, 11, 20])
    assert s.stats["io_requests"] == 3
    assert s.stats["bytes"] == 6 * lay.nbytes
    _check(s, data, lay, "L00", [11, 5, 3, 4, 10, 20])
    assert s.stats["io_requests"] == 3


def test_prefill_batches_fit_minimum_slab(big_store):
    """Expert-major prefill: batches of EXPERT_BATCH with the next batch prefetched (optional),
    as MoE._slab_moe does, over every expert -- must never exhaust a minimum-size slab."""
    from deepinfer_mac.model.model import MoE

    s, data, lay = big_store
    B = MoE.EXPERT_BATCH
    for rep in range(3):
        ids = list(range(384))
        batches = [ids[i : i + B] for i in range(0, len(ids), B)]
        for bi, batch in enumerate(batches):
            if bi + 1 < len(batches):
                s.prefetch("L00", batches[bi + 1], optional=True)
            _check(s, data, lay, "L00", batch)


def test_unrequested_lookahead_reads_do_not_leak(big_store):
    """Lookahead mispredictions (optional prefetches never requested) must become evictable once
    their reads finish, or they slowly eat the slab."""
    import time

    s, data, lay = big_store
    for i in range(200):
        s.prefetch("L00", [(i * 13 + j) % 384 for j in range(6)], optional=True)  # never requested
        time.sleep(0.001)
        _check(s, data, lay, "L00", [(i * 7 + j) % 384 for j in range(6)])


def test_split_reads_and_page_cache_give_identical_contents(big_store):
    from deepinfer_mac.store import ExpertStore

    s, data, lay = big_store
    saved = (ExpertStore.IO_SPLIT, ExpertStore.PAGE_CACHE)
    try:
        ExpertStore.IO_SPLIT, ExpertStore.PAGE_CACHE = 4, True
        import os
        for fd in s.fds.values():
            os.close(fd)
        s.fds.clear()
        for i in range(60):
            _check(s, data, lay, "L00", [(i * 11 + j) % 384 for j in range(6)])
    finally:
        ExpertStore.IO_SPLIT, ExpertStore.PAGE_CACHE = saved


def test_speculation_is_cold_and_never_evicts_used_experts(big_store):
    """Idle-window speculation: guesses enter at the cold LRU end, so filling the slab with wrong
    guesses evicts guesses first and never an expert a request used; contents stay correct."""
    s, data, lay = big_store
    slab = s.slabs["L00"]
    used = list(range(len(slab.free) + len(slab.lru) - 20))  # nearly fill the slab with used experts
    for i in range(0, len(used), 6):
        _check(s, data, lay, "L00", used[i : i + 6])
    for i in range(30):  # many more wrong guesses than free slots
        s.speculate("L00", [300 + (i * 3 + j) % 80 for j in range(3)], after=[])
        s.spec_pool.submit(lambda: None).result()  # let the speculation thread run
        for f in list(s.inflight.values()):
            f.result()
    resident = {e for (_, e) in slab.lru}
    assert set(used) <= resident, "a guess evicted an expert that was used"
    _check(s, data, lay, "L00", [300, 301, 302] + used[:3])  # guesses that hit are correct data


def test_speculation_waits_for_demand_reads(big_store):
    s, data, lay = big_store
    order = []
    import concurrent.futures as cf
    gate = cf.Future()
    gate.add_done_callback(lambda _: order.append("demand"))
    s.speculate("L00", [10, 11], after=[gate])
    s.prefetch("L00", [1])  # demand traffic proceeds meanwhile
    assert ("L00", 10) not in s.slabs["L00"].lru  # nothing speculative before the demand read lands
    gate.set_result(None)
    s.spec_pool.submit(lambda: None).result()
    assert ("L00", 10) in s.slabs["L00"].lru and order == ["demand"]
    _check(s, data, lay, "L00", [10, 11, 1])


def test_demand_hit_cannot_be_evicted_between_prefetch_and_pin(big_store):
    """Completed prefetched records are pinned before releasing the first store lock."""
    s, data, lay = big_store
    s.prefetch("L00", range(96))
    for f in list(s.inflight.values()):
        f.result()
    paused, resume = threading.Event(), threading.Event()
    lock = s.lock

    class PausingLock:
        count = 0

        def __enter__(self):
            lock.acquire()

        def __exit__(self, *args):
            lock.release()
            if threading.current_thread().name.startswith("demand-test"):
                self.count += 1
                if self.count == 1:
                    paused.set()
                    assert resume.wait(5)

    s.lock = PausingLock()
    with ThreadPoolExecutor(1, thread_name_prefix="demand-test") as pool:
        demand = pool.submit(s.get_slots, "L00", [0])
        try:
            assert paused.wait(5)
            s.prefetch("L00", [96], optional=True, cold=True)
        finally:
            resume.set()
        slab, slots = demand.result(timeout=5)
    s.lock = lock
    first = np.array(slab.parts["w1.q"][slots[0]]).view(np.uint8).reshape(-1)
    assert np.array_equal(first[:8], data[0, :8])
    assert not slab.busy


def test_budget_adapts_prefill_and_reserves_demand_capacity(tmp_path):
    s, data, lay = _make(tmp_path, 384, slots=24)
    gate = threading.Event()
    original = s._read

    def delayed(key, e, slot):
        if e >= 100:
            assert gate.wait(5)
        return original(key, e, slot)

    try:
        assert s.batch_size("L00") == 6
        assert s.array_bytes <= s.used <= s.budget == 24 * lay.stride
        _check(s, data, lay, "L00", range(6))
        _check(s, data, lay, "L00", range(6, 12))
        s._read = delayed
        s.prefetch("L00", range(100, 180), optional=True)
        assert len(s._prefetched) == 6  # remaining six slots belong to demand
        assert s.stats["spec_skipped"] == 74
        _check(s, data, lay, "L00", range(12, 18))
    finally:
        gate.set()
        s.close()


def test_prefill_all_experts_with_smallest_budget(tmp_path):
    s, data, lay = _make(tmp_path, 384, slots=24)
    try:
        B = s.batch_size("L00")
        for _ in range(3):
            for start in range(0, 384, B):
                s.prefetch("L00", range(start + B, min(start + 2 * B, 384)), optional=True)
                _check(s, data, lay, "L00", range(start, min(start + B, 384)))
    finally:
        s.close()


def test_cold_start_prefetch_cannot_starve_later_demand_batches(tmp_path):
    s, data, lay = _make(tmp_path, 384, slots=24)
    gate = threading.Event()
    original = s._read

    def delayed(key, e, slot):
        if e >= 100:
            assert gate.wait(5)
        return original(key, e, slot)

    try:
        s._read = delayed
        s.prefetch("L00", range(100, 180), optional=True)
        assert len(s._prefetched) == 6
        for start in range(0, 60, 6):
            _check(s, data, lay, "L00", range(start, start + 6))
    finally:
        gate.set()
        s.close()


def test_finished_optional_group_is_resident_without_retaining_futures(store, monkeypatch):
    s, data, lay = store
    monkeypatch.setattr(s, "COALESCE_IO", True)
    monkeypatch.setattr(s, "IO_SPLIT", 1)
    monkeypatch.setattr(s, "MAX_COALESCE_RUN", 3)
    ids = [7, 8, 9]
    queued = []
    f = Future()

    def submit(fn, *args):
        queued.append((fn, args))
        return f

    with monkeypatch.context() as m:
        m.setattr(s.pool, "submit", submit)
        s.prefetch("L00", ids, optional=True)
    assert len(queued) == 1
    fn, args = queued[0]
    f.set_result(fn(*args))
    for e in ids:
        assert s.resident("L00", e)
        assert ("L00", e) not in s.inflight
        assert s._lifecycle["L00", e]["state"] == "done"
    assert s.needs_resident_touch("L00", ids)
    _check(s, data, lay, "L00", ids)
    assert not s.needs_resident_touch("L00", ids)
    assert s.stats["io_requests"] == 1
    assert s.stats["prefetch_hits"] == len(ids)
    assert s.stats["spec_used_bytes"] == len(ids) * lay.nbytes


@pytest.mark.parametrize("cancel", [False, True])
def test_failed_optional_read_is_retried(store, monkeypatch, cancel):
    s, data, lay = store
    monkeypatch.setattr(s, "IO_SPLIT", 1)
    f = Future()
    with monkeypatch.context() as m:
        m.setattr(s.pool, "submit", lambda *args: f)
        s.prefetch("L00", [3], optional=True)
        if cancel:
            assert f.cancel()
        else:
            f.set_exception(OSError("injected prefetch failure"))
        assert not s.resident("L00", 3)
        assert s.inflight["L00", 3] is f
    _check(s, data, lay, "L00", [3])
    assert s.stats["io_requests"] == 2


def test_late_callback_cannot_complete_a_replacement(store, monkeypatch):
    s, _, _ = store
    k = "L00", 3
    old, replacement = Future(), Future()
    callbacks = []
    # Hold the first callback until the same key has a new writer.
    with monkeypatch.context() as m:
        m.setattr(s, "IO_SPLIT", 1)
        m.setattr(s.pool, "submit", lambda *args: old)
        m.setattr(old, "add_done_callback", callbacks.append)
        s.prefetch("L00", [3], optional=True)
    old.set_result(None)
    with s.lock:
        s.inflight[k] = replacement
        s._inflight_priority[k] = "optional"
        s._mark_lifecycle_queued_locked(k, priority="optional")
    callbacks[0](old)
    assert s.inflight[k] is replacement
    assert s._inflight_priority[k] == "optional"
    assert s._lifecycle[k]["state"] == "queued"
    assert s.stats["lifecycle_done"] == 0
    replacement.cancel()


def test_failed_read_releases_lease_and_can_retry(store, monkeypatch):
    s, data, lay = store
    original = s._read

    def broken(*args):
        raise OSError("injected read failure")

    monkeypatch.setattr(s, "_read", broken)
    with pytest.raises(OSError, match="injected read failure"):
        s.get_slots("L00", [3])
    assert not s.resident("L00", 3)
    assert not s.slabs["L00"].busy
    assert ("L00", 3) not in s.inflight
    monkeypatch.setattr(s, "_read", original)
    _check(s, data, lay, "L00", [3])


def test_split_failure_waits_for_every_writer_before_reusing_slot(store, monkeypatch):
    s, data, lay = store
    gate, failed, writing = threading.Event(), threading.Event(), threading.Event()
    original = s._read_part

    def part(key, e, slot, i, n):
        if i == 0:
            failed.set()
            raise OSError("failed split")
        writing.set()
        assert gate.wait(5)
        original(key, e, slot, i, n)

    monkeypatch.setattr(s, "IO_SPLIT", 2)
    monkeypatch.setattr(s, "_read_part", part)
    try:
        s.prefetch("L00", [2])
        assert failed.wait(5) and writing.wait(5)
        fut = s.inflight[("L00", 2)]
        assert not fut.done()
        assert not s.resident("L00", 2)
    finally:
        gate.set()
    with pytest.raises(OSError, match="failed split"):
        fut.result(timeout=5)
    monkeypatch.setattr(s, "_read_part", original)
    _check(s, data, lay, "L00", [2])


def test_split_reads_do_not_occupy_io_pool_with_joiners(tmp_path):
    """Split-read fan-in must not consume pool threads or starve subsequent parts."""
    s, data, lay = _make(tmp_path, 32, slots=24, threads=2)
    s.IO_SPLIT = 2
    second_started = threading.Event()
    original = s._read_part

    def part(key, e, slot, i, n):
        if e == 1 and i == 0:
            second_started.set()
        if e == 0 and i == 1:
            assert second_started.wait(5), "joiner occupied the remaining I/O worker"
        return original(key, e, slot, i, n)

    try:
        s._read_part = part
        s.prefetch("L00", [0, 1])
        _check(s, data, lay, "L00", [0, 1])
        assert s.stats["io_requests"] == 4
    finally:
        second_started.set()
        s.close()


def test_nested_demand_lease_covers_both_overlap_groups(big_store):
    s, data, lay = big_store
    with s.demand("L00", [1, 2, 3]):
        _check(s, data, lay, "L00", [1])
        s.prefetch("L00", range(100, 200), optional=True)
        _check(s, data, lay, "L00", [2, 3])
        assert len(s.slabs["L00"].busy) == 3
    assert not s.slabs["L00"].busy


@pytest.mark.parametrize("policy", ["lru", "cycle", "lfu", "partition"])
def test_layer_sweep_below_capacity(tmp_path, policy):
    """Decode sweeps the layers in order. With fewer slots than one sweep's experts, LRU evicts
    exactly the layer about to run and never hits; the cycle policy keeps part of the sweep.
    Contents stay correct under every policy."""
    lay = F.ExpertLayout(2, 2, 3, dim=128, inter=64)
    rng = np.random.default_rng(0)
    (tmp_path / "experts").mkdir()
    layers = [f"L{i:02d}" for i in range(8)]
    data = {}
    for k in layers:
        data[k] = rng.integers(0, 256, size=(16, lay.stride), dtype=np.uint8)
        data[k].tofile(tmp_path / "experts" / f"{k}.bin")
    (tmp_path / "layout.json").write_text(json.dumps({"experts": {k: lay.to_json() for k in layers}}))
    s = ExpertStore(tmp_path, budget_bytes=40 * lay.stride)  # 40 slots < 8 layers x 6 experts
    s.POLICY = policy
    try:
        for step in range(12):
            for k in layers:
                _check(s, data[k], lay, k, [0, 1, 2, 3, 4, 5])
        hit = s.hit_rate()
    finally:
        s.close()
    if policy == "lru":
        assert hit == 0.0
    elif policy == "cycle":
        assert hit > 0.5, hit


@pytest.mark.parametrize("foreign_keys", [1, 8])
def test_evictable_preserves_pins_and_shared_writers(store, foreign_keys):
    """Sparse and dense global queues must respect this slab's physical slots."""
    s, _, _ = store
    slab = s.slabs["L00"]
    with s.lock:
        for e in range(16):
            slab.lru["L00", e] = slab.free.pop()
        entries = list(slab.lru.items())
        slots = list(slab.lru.values())
        slab.pins = [{slots[0]}, {slots[1]}]
        slab.busy[slots[2]] = 2
        protect = {slots[3]}
        writing, failed, cancelled, done = (Future() for _ in range(4))
        s.inflight.update({("L00", e): future for e, future in
                           enumerate((writing, writing, failed, cancelled, done), start=4)})
        s.inflight.update({("other", e): writing for e in range(foreign_keys)})
        failed.set_exception(OSError("read error"))
        cancelled.cancel()
        done.set_result(None)

        # A failed or cancelled fill can be evicted, but neither member of
        # an in-progress coalesced read may be reused before completion.
        assert list(s._evictable(slab, protect)) == entries[6:]
        writing.set_result(None)
        assert list(s._evictable(slab, protect)) == entries[4:]
        assert slab.pins == [{slots[0]}, {slots[1]}] and protect == {slots[3]}


def test_optional_admission_skips_unneeded_future_probes():
    class CountingFuture(Future):
        probes = 0

        def done(self):
            self.probes += 1
            return super().done()

    # Four slots available after reserving three request windows. Six free
    # slots keep the test on the allocation path, independent of eviction.
    s = object.__new__(ExpertStore)
    slab = SimpleNamespace(slots=16, request_limit=4, free=list(range(10, 16)),
                           lru={("L00", i): i for i in range(10)}, busy={})
    shared = CountingFuture()
    s.inflight = {("L00", i): shared for i in range(2)}
    assert list(s._take_slots(slab, 2, True, set(), "L00")) == [15, 14]
    assert shared.probes == 0


def test_optional_admission_counts_only_active_local_slots_at_the_boundary():
    # Three pending slots, including two members of one coalesced read.
    # A completed read, a busy lease and a foreign entry must not reduce
    # the one remaining admission. Account for it before resuming the generator.
    s = object.__new__(ExpertStore)
    slab = SimpleNamespace(slots=16, request_limit=4, free=list(range(10, 16)),
                           lru={("L00", i): i for i in range(10)}, busy={4: 1})
    shared, done = Future(), Future()
    done.set_result(None)
    s.inflight = {("L00", 0): shared, ("L00", 1): shared, ("L00", 2): Future(),
                  ("L00", 3): done, ("L00", 4): Future(), ("L01", 0): Future()}
    slots = s._take_slots(slab, 2, True, set(), "L00")
    slot = next(slots)
    assert slot == 15
    slab.lru["L00", 10] = slot
    s.inflight["L00", 10] = Future()
    assert next(slots, None) is None
    shared.set_result(None)
    assert list(s._take_slots(slab, 1, True, set(), "L00")) == [14]


def test_group_eviction_preserves_order_and_protection_tiers(big_store):
    """At equal rates cycle ties follow LRU, with anchors ahead of reservations for eviction."""
    s, data, lay = big_store
    s.POLICY = "cycle"
    slab = s.slabs["L00"]
    for i in range(0, 96, 16):
        _check(s, data, lay, "L00", range(i, i + 16))
    # Last 32 slots are pinned. Reserve all but four unpinned records.
    # Only 2 and 3 are ordinary victims; anchors 0 and 1 go next.
    s.reserve("L00", range(4, 64))
    s.update_anchors("L00", [0, 1])
    before = dict(slab.lru)
    ids = [5, 96, 97, 98, 99, 100, 101, 5]
    _, slots = s.get_slots("L00", ids)
    assert slots == [before["L00", i] for i in (5, 2, 3, 0, 1, 4, 6, 5)]
    _check(s, data, lay, "L00", ids)
    assert not slab.busy
    assert slab.pins[0] == slab.pins[1] == set(slots)


def test_prefetch_lifecycle_upgrade_and_dedup(big_store, monkeypatch):
    """#04: track forecast->queued->done->first_use->evict, upgrade optional inflight future
    on confirmed demand without issuing a second read, and count deduplicated requests."""
    s, data, lay = big_store
    gate = threading.Event()
    started = threading.Event()
    reads = []
    original = s._read

    def controlled(key, e, slot):
        reads.append((key, e))
        if e == 10:
            started.set()
            assert gate.wait(5)
        return original(key, e, slot)

    monkeypatch.setattr(s, "_read", controlled)
    try:
        s.record_forecast("L00", [10, 11], ahead=1, confidence=0.9)
        s.prefetch("L00", [10, 11], optional=True, cold=True, confidence=0.9)
        assert started.wait(5)
        # Duplicate optional prefetch must not re-read
        s.prefetch("L00", [10], optional=True, cold=True, confidence=0.5)
        assert s.stats["lifecycle_deduped"] >= 1
        assert reads.count(("L00", 10)) == 1
        # Confirmed demand arrives while 10 is still in flight -> upgrades existing future
        with ThreadPoolExecutor(1) as pool:
            fut = pool.submit(s.get_slots, "L00", [10])
            import time
            time.sleep(0.02)
            assert s.stats["lifecycle_upgraded"] >= 1
            assert reads.count(("L00", 10)) == 1
            gate.set()
            slab, slots = fut.result(timeout=5)
        _check(s, data, lay, "L00", [10, 11])
        summary = s.prefetch_lifecycle_summary()
        assert summary["forecast"] == 2
        assert summary["queued"] >= 2
        assert summary["done"] >= 1
        assert summary["first_use"] == 2
        assert summary["demand_absorbed_bytes"] == 2 * lay.nbytes
    finally:
        gate.set()


def test_adaptive_prefetch_inflight_cap_and_hysteresis(big_store, monkeypatch):
    """#04: dynamic lookahead throttling respects inflight byte cap and hysteresis recovery."""
    s, data, lay = big_store
    gate = threading.Event()
    started = threading.Event()
    original = s._read

    def delayed(key, e, slot):
        if e in (20, 21, 22):
            started.set()
            assert gate.wait(5)
        return original(key, e, slot)

    monkeypatch.setattr(s, "_read", delayed)
    s.set_adaptive_prefetch(
        True,
        max_inflight_bytes=2 * lay.nbytes,
        low_water_ratio=0.5,
        min_depth=0,
        max_depth=4,
    )
    try:
        # Queue two optional reads hitting the exact 2-expert cap
        s.prefetch("L00", [20, 21], optional=True, cold=True, confidence=0.9)
        assert started.wait(5)
        # Third low-confidence optional read must be throttled
        s.prefetch("L00", [22, 23], optional=True, cold=True, confidence=0.5)
        assert s.stats["prefetch_throttled"] >= 2
        # Trigger hysteresis with demand exceeding cap
        s.prefetch("L00", [24], optional=False)
        assert s._update_prefetch_hysteresis_locked() is True or s.inflight_bytes() <= 2 * lay.nbytes
        gate.set()
        for f in list(s.inflight.values()):
            f.result(timeout=5)
        # Once drained below low watermark, hysteresis recovers to normal
        assert s.recommended_lookahead_depth() >= 1
        assert s.prefetch_lifecycle_summary()["hysteresis_throttled"] is False
    finally:
        gate.set()


def test_gap_discard_coalescing_and_short_read_byte_exact(store, monkeypatch):
    """#13: gap-discard scatter coalesces nearby experts via a separate discard buffer,
    stays byte-identical under short reads, and urgent reads skip gap coalescing."""
    import os

    s, data, lay = store
    s.set_coalesce_policy(enabled=True, gap_discard_bytes=lay.stride, max_run=4)
    # Urgent read must NOT merge across a gap
    assert s._read_runs([2, 4, 5], key="L00", urgent=True) == [[2], [4, 5]]
    # Non-urgent read merges across the 1-record gap
    assert s._read_runs([2, 4, 5], key="L00", urgent=False) == [[2, 4, 5]]

    # Force short reads (at most 128 bytes per preadv call) to validate iovec advancement across gap buffer
    real_preadv = os.preadv

    def short_preadv(fd, buffers, offset):
        capped = []
        rem = 128
        for b in buffers:
            if rem <= 0:
                break
            take = min(len(b), rem)
            capped.append(b[:take])
            rem -= take
        return real_preadv(fd, capped, offset)

    monkeypatch.setattr(os, "preadv", short_preadv)
    before_reqs = s.stats["io_requests"]
    _check(s, data, lay, "L00", [2, 4, 5])
    assert s.stats["io_requests"] - before_reqs == 1
    assert s.stats["ssd_gap_bytes"] == lay.stride
    assert s.stats["ssd_bytes"] == 3 * lay.nbytes
    assert s.stats["ssd_total_read_bytes"] == 4 * lay.stride
    assert s.syscall_gap_bytes() >= 0


def test_wait_time_saving_cost_eviction_and_hysteresis_anchors(big_store):
    """#23: cost policy weights read latency, remote coverage, congestion, prefetch timeliness,
    slot bytes; hysteresis adjusts only `max_delta` anchors per call while keeping demand &
    async_eval safe slots intact."""
    s, data, lay = big_store
    s.set_cache_policy("cost")
    _check(s, data, lay, "L00", list(range(12)))

    class _FakeRemote:
        _degraded = False
        _activation_priority = False

        def contains(self, key, e):
            return e == 0

    s.remote_client = _FakeRemote()
    try:
        # Healthy remote: expert 0 (backed by peer RAM) has lower wait saved than local-only expert 1
        b0 = s.eviction_cost_breakdown("L00", 0)
        b1 = s.eviction_cost_breakdown("L00", 1)
        assert b0["in_remote"] and not b1["in_remote"]
        assert b0["wait_saved_ms_per_gib"] < b1["wait_saved_ms_per_gib"]

        # Under remote congestion (activation priority), replaceability cost rises toward local-only
        s.remote_client._activation_priority = True
        b0_cong = s.eviction_cost_breakdown("L00", 0)
        assert b0_cong["remote_congested"] is True
        assert b0_cong["wait_saved_ms_per_gib"] > b0["wait_saved_ms_per_gib"]

        # Hysteresis anchors swap at most max_delta=1 per call
        cap = s.anchor_cap("L00")
        assert cap >= 4
        s.update_anchors_hysteresis("L00", list(range(cap)), max_delta=1)
        before_anchors = set(s._anchors["L00"])
        swaps = s.update_anchors_hysteresis("L00", list(range(cap + 5, cap + 5 + cap)), max_delta=1)
        assert swaps == 1
        assert len(s._anchors["L00"] - before_anchors) == 1
    finally:
        s.remote_client = None


def test_cycle_victims_limit_and_equal_cutoff(store):
    """A later high score must remove the newest member of a tie, not the oldest."""
    s, _, _ = store
    # Single layer: all candidates have the same distance. Slot and expert
    # numbers must not break ties, even after the initial heap fills.
    ids = [10, 9, 12, 4, 8, 1, 2]
    rates = [0.5, 0.5, 0.125, 0.5, 0.25, 0.25, 0.125]
    candidates = [(("L00", e), 60 - e) for e in ids]
    for (k, _), p in zip(candidates, rates):
        s._rate[k] = (p, s._sweep)
    expected = [12, 2, 8, 1, 10, 9, 4]
    for limit in (0, 1, 2, 3, 5, 7, 8):
        chosen = s._cycle_victims(candidates, limit)
        assert chosen == [(("L00", e), 60 - e) for e in expected[:limit]]
    assert s._cycle_victims([], 3) == []


def test_cycle_and_cost_victims_cache_matches_naive_exact(tmp_path):
    """Issue #12 comment #14: cached per-sweep `_cycle_victims` and `_cost_victims` must match
    naive full-sort references identically across ties, anchors, touches, and commits."""
    import heapq

    lay = F.ExpertLayout(2, 2, 3, dim=128, inter=64)
    (tmp_path / "experts").mkdir()
    layers = [f"L{i:02d}" for i in range(6)]
    rng = np.random.default_rng(7)
    for k in layers:
        rng.integers(0, 256, size=(20, lay.stride), dtype=np.uint8).tofile(tmp_path / "experts" / f"{k}.bin")
    (tmp_path / "layout.json").write_text(json.dumps({"experts": {k: lay.to_json() for k in layers}}))
    s = ExpertStore(tmp_path, budget_bytes=96 * lay.stride)

    class _FakeRemote:
        _degraded = False
        _activation_priority = False

        def contains(self, key, e):
            return (e % 3) == 0

    def naive_cycle(candidates, limit):
        n = len(s._pos)

        def enu(item):
            k = item[0]
            p = s._p(k)
            return ((s._pos[k[0]] - s._at) % n or n) + n * (1 - p) / p

        return heapq.nlargest(limit, candidates, key=enu)

    def naive_cost(candidates, limit):
        return heapq.nsmallest(limit, candidates, key=lambda item: s._wait_saved_per_gib_locked(item[0]))

    try:
        candidates = [((layers[i % len(layers)], i // len(layers)), i) for i in range(96)]
        # Mix seen, unseen (prior ties), and multi-sweep rates
        s._touch("L00", [0, 1, 2])
        s._touch("L02", [1, 3, 5])
        s.commit_routes({"L01": [[0, 2], [4, 6]], "L03": [[1], [3]]}, 2)
        s.update_anchors("L00", [0, 1])

        for at_layer in layers:
            s._advance(at_layer)
            s._touch(at_layer, [0, 2, 7])
            for limit in (1, 3, 6, 12):
                assert s._cycle_victims(candidates, limit) == naive_cycle(candidates, limit)
            for remote_mode in (None, False, True):
                if remote_mode is None:
                    s.remote_client = None
                else:
                    rc = _FakeRemote()
                    rc._activation_priority = remote_mode
                    s.remote_client = rc
                for limit in (1, 3, 6, 12):
                    assert s._cost_victims(candidates, limit) == naive_cost(candidates, limit)
        # Verify clear_cache resets victim cache cleanly
        s.clear_cache()
        assert s._cycle_victims(candidates, 4) == naive_cycle(candidates, 4)
        assert s._cost_victims(candidates, 4) == naive_cost(candidates, 4)
    finally:
        s.remote_client = None
        s.close()




