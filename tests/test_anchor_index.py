# SPDX-License-Identifier: Apache-2.0
"""Anchor protection during replacement on a full, shared expert slab."""

import json

import pytest

from deepinfer_mac import format as F
from deepinfer_mac.store import ExpertStore


def _fill(s):
    # Only exercise replacement metadata. No expert reads or outstanding writers.
    slab = s.slabs["L00"]
    with s.lock:
        slab.free.clear()
        slab.lru.update((("L00", i), i) for i in range(slab.slots))


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(ExpertStore, "POLICY", "cycle")
    monkeypatch.setattr(ExpertStore, "LOOP_CUT", True)
    monkeypatch.setattr(ExpertStore, "USE_RESERVE", True)
    lay = F.ExpertLayout(2, 2, 3, dim=128, inter=64)
    meta = {key: lay.to_json() for key in ("L00", "L01")}
    (tmp_path / "layout.json").write_text(json.dumps({"experts": meta}))
    # Five 16-slot windows plus two anchors per layer.
    s = ExpertStore(tmp_path, budget_bytes=84 * lay.stride, threads=1)
    try:
        assert s.anchor_cap("L00") == 2
        _fill(s)
        yield s
    finally:
        s.close()


def _take(s, count, *, optional=True):
    slab = s.slabs["L00"]
    protect = set()
    taken = []
    with s.lock:
        for slot in s._take_slots(slab, count, optional, protect, "L00"):
            protect.add(slot)
            taken.append(slot)
    return taken


def test_replacing_one_layers_anchors_preserves_the_other(store):
    s = store
    slab = s.slabs["L00"]
    with s.lock:
        slab.lru["L01", 0] = slab.lru.pop(("L00", 2))
    s.reserve("L00", range(3, slab.slots))
    s.update_anchors("L00", [0])
    s.update_anchors("L01", [0])
    s.update_anchors("L00", [1])
    # L00:0 was released, L01:0 and L00:1 must both remain protected.
    assert _take(s, 2) == [0]


def test_hysteresis_initialization_and_swap(store):
    s = store
    s.reserve("L00", range(2, s.slabs["L00"].slots))
    assert s.update_anchors_hysteresis("L00", [0, 1]) == 2
    assert _take(s, 1) == []
    s.reserve("L00", range(3, s.slabs["L00"].slots))
    assert s.update_anchors_hysteresis("L00", [1, 2], max_delta=1) == 1
    assert _take(s, 2) == [0]


def test_clear_cache_releases_old_anchors(store):
    s = store
    s.update_anchors("L00", [0])
    s.clear_cache()
    _fill(s)
    s.update_anchors("L01", [0])
    s.reserve("L00", range(1, s.slabs["L00"].slots))
    assert _take(s, 1) == [0]


@pytest.mark.parametrize("optional,count,expected", [
    (True, 2, [4]),          # optional reads stop after the only spare
    (False, 1, [4]),         # enough spare capacity to respect the shield
    (False, 2, [2, 4]),      # relax only the shield
    (False, 3, [0, 2, 4]),   # then allow anchors before reserved experts
])
def test_overlapping_shield_anchors_and_reservations(store, optional, count, expected):
    s = store
    s.update_anchors("L00", [0, 1])
    s.set_wave_shield({"L00": [0, 2, 3]})
    s.reserve("L00", [1, 3, *range(5, s.slabs["L00"].slots)])
    assert sorted(_take(s, count, optional=optional)) == expected


def test_demand_can_progress_when_every_expert_is_reserved(store):
    s = store
    s.update_anchors("L00", [0, 1])
    s.reserve("L00", range(s.slabs["L00"].slots))
    assert _take(s, 1) == []
    assert len(_take(s, 1, optional=False)) == 1
