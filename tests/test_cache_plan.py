"""Budget certificates use production layouts without allocating production slabs."""

import json

import numpy as np
import pytest

from deepinfer_mac.cache_plan import plan_cache
from deepinfer_mac.format import ExpertLayout, expert_layout_for
from deepinfer_mac.store import ExpertStore
from deepinfer_mac import weights


def production_layouts():
    return {**{f"L{i:02d}": expert_layout_for(i) for i in range(40)},
            **{f"M{i}": expert_layout_for(i, is_mtp=True) for i in range(3)}}


@pytest.mark.parametrize("gb", [2, 2.5, 3.5, 4.5, 5, 5.5, 6.5])
def test_mixed_layout_budget_is_hard_limit(gb):
    budget = int(gb * 2**30)
    plan = plan_cache(production_layouts(), budget)
    assert sum(p.reserved_bytes for p in plan.values()) <= budget
    assert len(plan) == 3
    for lay, p in plan.items():
        assert p.array_bytes == p.slots * lay.nbytes <= p.reserved_bytes
        assert 4 * p.request_limit <= p.slots
        assert p.request_limit >= 6


def test_varied_budgets_and_decode_widths():
    layouts = production_layouts()
    rng = np.random.default_rng(71)
    for width in (1, 2, 6, 8, 24):
        minimum = sum(4 * width * lay.stride for lay in set(layouts.values()))
        for budget in (minimum, minimum + 1, *rng.integers(minimum, minimum * 4, 100)):
            plan = plan_cache(layouts, int(budget), max_request=width)
            assert sum(p.reserved_bytes for p in plan.values()) <= budget
            assert all(width <= p.request_limit <= p.slots // 4 for p in plan.values())
            assert plan == plan_cache(layouts, int(budget), max_request=width)


def test_impossible_budget_rejected_before_allocation(tmp_path, monkeypatch):
    lay = ExpertLayout(2, 2, 3, dim=128, inter=64)
    (tmp_path / "layout.json").write_text(json.dumps({"experts": {"L00": lay.to_json()}}))

    def no_allocation(*args, **kwargs):
        pytest.fail("allocated a slab before validating the global budget")

    monkeypatch.setattr("deepinfer_mac.store.Slab", no_allocation)
    with pytest.raises(MemoryError, match="safe minimum"):
        ExpertStore(tmp_path, 24 * lay.stride - 1)
    with pytest.raises(ValueError):
        plan_cache({"L00": lay}, -1)


@pytest.mark.parametrize("available,total,expected", [(0, 24, 0), (6, 24, 1), (24, 10, 0)])
def test_default_budget_does_not_override_memory_cap(tmp_path, monkeypatch, available, total, expected):
    dense = tmp_path / "dense"
    dense.mkdir()
    with (dense / "globals.safetensors").open("wb") as f:
        f.truncate(1 << 30)  # sparse file; no large allocation
    monkeypatch.setattr(weights, "available_memory", lambda: available << 30)
    monkeypatch.setattr(weights, "total_memory", lambda: total << 30)
    assert weights.default_expert_budget(tmp_path) == expected << 30
