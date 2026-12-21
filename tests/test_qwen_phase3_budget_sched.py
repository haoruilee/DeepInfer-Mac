"""Focused tests for Qwen Phase 3: #19 on-demand growth & joint budget, #25 latency budget scheduler."""
from types import SimpleNamespace

import mlx.core as mx
import pytest

from deepinfer_mac.paged_attention import PAGE, JointMemoryBudget, PagedWave
from deepinfer_mac.qwen_server import LatencyBudgetScheduler
from scripts.qwen_slab_engine import SeqKV


def _rand(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


# ---------------------------------------------------------------------------
# #19: On-demand page growth & joint KV/expert budget table
# ---------------------------------------------------------------------------

def test_19_joint_memory_budget_accounting_and_strict_limit():
    budget = JointMemoryBudget(
        total_bytes=24 << 30,
        resident_weight_bytes=14 << 30,
        min_expert_slot_bytes=2 << 30,
        scratch_workspace_bytes=512 << 20,
        system_headroom_bytes=3 << 30,
        strict=True,
    )
    assert budget.kv_budget_bytes == (5 << 30) - (512 << 20)
    bpp = 1 << 20  # 1 MiB per page
    tbl = budget.to_dict(bytes_per_page=bpp)
    assert tbl["max_kv_pages"] == budget.kv_budget_bytes // bpp

    # On-demand grows strictly to required pages (no over-allocation).
    assert budget.plan_growth(0, 17, bpp, on_demand=True) == 17
    assert budget.plan_growth(17, 25, bpp, on_demand=True) == 25
    # Strict cap raises if demand exceeds joint KV budget.
    with pytest.raises(MemoryError, match="exceeds joint KV budget"):
        budget.plan_growth(0, tbl["max_kv_pages"] + 1, bpp, on_demand=True)


@pytest.mark.parametrize("kv_bits", [8, 16])
def test_19_on_demand_growth_vs_default_and_wave_boundary_reclaim(kv_bits):
    model = SimpleNamespace(lo=0, hi=2, a=SimpleNamespace(n_kv_heads=4, head_dim=128))
    wave_std = PagedWave(model, kv_bits=kv_bits, on_demand_growth=False)
    wave_od = PagedWave(model, kv_bits=kv_bits, on_demand_growth=True)

    # Short 5-page request: default allocates capacity=5 (growth>=4); subsequent +1 allocates +4 vs +1.
    def make_state(n):
        kv = SeqKV(n, {i: _rand(1, 4, n, 128) for i in range(2)}, {i: _rand(1, 4, n, 128) for i in range(2)})
        return SimpleNamespace(position=n, prompt_tokens=[7] * n, kv=kv)

    s_std = make_state(16 * PAGE - 1)
    s_od = make_state(16 * PAGE - 1)
    wave_std.bind([s_std])
    wave_od.bind([s_od])
    assert wave_std.capacity == wave_od.capacity == 16

    s_std.kv = s_od.kv = None
    wave_std.advance()
    wave_od.advance()
    _ = wave_std.pos
    _ = wave_od.pos
    # Standard grows by 25% (+4 pages); on-demand grows strictly by +1 page.
    assert wave_std.capacity == 20
    assert wave_od.capacity == 17
    assert wave_od.arena_bytes < wave_std.arena_bytes
    assert len(wave_od.growth_events) == 2
    assert wave_od.peak_coexistence_bytes >= wave_od.arena_bytes

    # Wave boundary reclaim trims unused trailing pages without touching active borrowed pages.
    reclaimed = wave_od.reclaim_wave_boundary(active_blocks={-2, -3, 0, 1, 2})
    assert reclaimed == 14
    assert wave_od.capacity == 3
    assert wave_od.reclaimed_pages == 14

    # Full empty wave boundary frees arena completely (zero leak).
    reclaimed_all = wave_od.reclaim_wave_boundary(active_blocks=set())
    assert reclaimed_all == 3
    assert wave_od.capacity == 0
    assert wave_od.arena_bytes == 0


# ---------------------------------------------------------------------------
# #25: Mixed-length prefill/decode latency budget scheduler
# ---------------------------------------------------------------------------

def test_25_latency_budget_scheduler_chunks_and_fairness():
    sched = LatencyBudgetScheduler(
        target_decode_itl_ms=40.0,
        min_chunk=32,
        max_chunk=512,
        default_chunk=256,
        max_short_wait_ms=80.0,
        max_long_skips=3,
        init_ms_per_token=0.2,
    )
    # Full budget -> 40 / 0.2 = 200 -> aligned down to 192 tokens.
    assert sched.next_prefill_chunk(oldest_decode_wait_ms=0.0, remaining_tokens=1000) == 192
    # Tight budget -> yields cleanly to decode when yield_on_exhaust=True.
    assert sched.next_prefill_chunk(oldest_decode_wait_ms=45.0, remaining_tokens=1000, yield_on_exhaust=True) == 0
    assert sched.decode_yields == 1
    # Fast observed prefill widens chunk up to max_chunk.
    sched.observe_prefill(256, 0.01)  # 0.039 ms/token
    widened = sched.next_prefill_chunk(oldest_decode_wait_ms=0.0, remaining_tokens=1000)
    assert widened >= 256

    # Aged short request force-admitted even when long request has higher share score.
    pick = sched.choose_admission_index(
        ages_ms=[10.0, 95.0, 20.0],
        is_short=[False, True, True],
        skip_counts=[0, 0, 0],
        share_scores=[0.9, 0.0, 0.0],
    )
    assert pick == 1
    assert sched.forced_short_admits == 1

    # Long request capped after max_long_skips -> prevents starvation.
    pick_long = sched.choose_admission_index(
        ages_ms=[200.0, 150.0],
        is_short=[False, True],
        skip_counts=[3, 0],
        share_scores=[0.0, 1.0],
    )
    assert pick_long == 0
    assert sched.long_skip_caps == 1
