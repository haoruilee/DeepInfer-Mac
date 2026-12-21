"""Standalone expert control helpers for Qwen slab serving (#04, #17, #21).

Designed for clean, zero-side-effect import and wiring into `scripts/qwen_slab_engine.py`:
  - #04 `AdaptiveForecastController` + `rank_expert_union`: per-layer activation forecast
    margin calibration, dynamic lookahead depth with hysteresis, and confidence-gated
    throttling tied to `ExpertStore` inflight byte pressure and queue p95 wait.
  - #17 `SpeculativeCostController` + `RoundAccounting`: per-round wall-clock cost per
    committed token comparing `direct`, `lookup`, and `neural` proposals with explicit
    draft/verify/rollback/expert-union accounting and low-acceptance cooldown/probing.
  - #21 `should_group_experts`, `build_stable_expert_order`, `pack_gate_up_weights`,
    `fused_silu_up`, and `resident_moe_grouped_ffn`: reusable resident MoE grouping and
    packed gate/up SiLU*up fusion with exact `(row, route_rank)` order restoration (#05).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import format as F


# ---------------------------------------------------------------------------
# #04 Adaptive forecast controller & expert union ranking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastPlan:
    """Proposed prefetch expert list for an upcoming layer."""

    ids: list[int]
    all_ranked: list[int]
    width: int
    depth: int
    confidence: float
    throttled: bool
    reason: str


def rank_expert_union(
    scores: np.ndarray,
    topk: int,
    width: int,
    limit: int,
) -> tuple[list[int], list[int]]:
    """Rank likely block experts by predicting row count and rank weight.

    Returns `(ranked_prefetch_ids, unique_predicted_ids)`.
    """
    arr = np.asarray(scores, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    order = np.argsort(-arr, axis=-1, kind="stable")[:, :topk]
    n = max(1, min(int(width), 4, int(topk)))
    candidates = order[:, :n]
    weights = np.tile(np.arange(n, 0, -1, dtype=np.float64), len(candidates))
    counts = np.bincount(candidates.ravel(), weights=weights, minlength=arr.shape[-1])
    ids = np.flatnonzero(counts)
    ranked = ids[np.argsort(-counts[ids], kind="stable")[:limit]].tolist()
    return [int(x) for x in ranked], [int(x) for x in np.unique(order).tolist()]


@dataclass
class _LayerForecastState:
    margin: float = 0.15
    pending: tuple[np.ndarray, np.ndarray, int] | None = None
    predicted: int = 0
    matched: int = 0
    absorbed_bytes: int = 0
    wasted_bytes: int = 0
    lead_times: deque[float] = field(default_factory=lambda: deque(maxlen=32))
    wait_times: deque[float] = field(default_factory=lambda: deque(maxlen=32))

    @property
    def precision(self) -> float:
        return (4.0 * 0.5 + self.matched) / (4.0 + self.predicted)

    @property
    def absorbed_ratio(self) -> float:
        total = self.absorbed_bytes + self.wasted_bytes
        return self.absorbed_bytes / total if total else 1.0


class AdaptiveForecastController:
    """Dynamic lookahead depth and confidence-gated forecast controller (#04).

    Tracks per-layer router margin calibration, absorbed bytes, and queue wait p95.
    Uses hysteresis to avoid oscillating between normal and throttled prefetching.
    """

    def __init__(
        self,
        *,
        min_depth: int = 0,
        max_depth: int = 4,
        high_water_wait_s: float = 0.008,
        low_water_wait_s: float = 0.004,
        high_water_inflight_bytes: int = 128 << 20,
        low_water_inflight_ratio: float = 0.6,
        min_confidence: float = 0.35,
        init_margin: float = 0.15,
        min_margin: float = 0.10,
    ):
        self.min_depth = int(min_depth)
        self.max_depth = int(max_depth)
        self.high_water_wait_s = float(high_water_wait_s)
        self.low_water_wait_s = float(low_water_wait_s)
        self.high_water_inflight_bytes = int(high_water_inflight_bytes)
        self.low_water_inflight_ratio = float(low_water_inflight_ratio)
        self.min_confidence = float(min_confidence)
        self.init_margin = float(init_margin)
        self.min_margin = float(min_margin)
        self._layers: dict[str, _LayerForecastState] = {}
        self._throttled = False
        self._throttle_events = 0
        self._recover_events = 0

    def _state(self, layer_key: str) -> _LayerForecastState:
        st = self._layers.get(layer_key)
        if st is None:
            st = _LayerForecastState(margin=self.init_margin)
            self._layers[layer_key] = st
        return st

    def _update_hysteresis(self, store=None, layer_key: str | None = None) -> bool:
        ib = store.inflight_bytes() if (store is not None and hasattr(store, "inflight_bytes")) else 0
        p95 = store.queue_wait_p95_s() if (store is not None and hasattr(store, "queue_wait_p95_s")) else 0.0
        if p95 == 0.0 and layer_key is not None and layer_key in self._layers:
            waits = sorted(self._layers[layer_key].wait_times)
            if len(waits) >= 4:
                p95 = waits[min(len(waits) - 1, int(0.95 * (len(waits) - 1)))]
        low_cap = int(self.high_water_inflight_bytes * self.low_water_inflight_ratio)
        if not self._throttled:
            if ib > self.high_water_inflight_bytes or p95 > self.high_water_wait_s:
                self._throttled = True
                self._throttle_events += 1
        else:
            if ib <= low_cap and p95 <= self.low_water_wait_s:
                self._throttled = False
                self._recover_events += 1
        return self._throttled

    def recommended_depth(self, layer_key: str | None = None, *, store=None) -> int:
        throttled = self._update_hysteresis(store=store, layer_key=layer_key)
        if throttled:
            return self.min_depth
        st = self._layers.get(layer_key) if layer_key is not None else None
        absorbed = st.absorbed_ratio if st is not None else (
            store.absorbed_byte_ratio() if (store is not None and hasattr(store, "absorbed_byte_ratio")) else 1.0
        )
        ib = store.inflight_bytes() if (store is not None and hasattr(store, "inflight_bytes")) else 0
        headroom = max(0.0, 1.0 - ib / max(1, self.high_water_inflight_bytes))
        span = self.max_depth - self.min_depth
        depth = self.min_depth + int(round(span * min(1.0, max(0.2, headroom * max(0.25, absorbed)))))
        return max(self.min_depth, min(self.max_depth, depth))

    def propose(
        self,
        layer_key: str,
        scores: np.ndarray,
        topk: int,
        limit: int,
        *,
        store=None,
        is_multi_row: bool = False,
        ahead: int = 1,
    ) -> ForecastPlan:
        """Select upcoming prefetch experts with calibrated margin and hysteresis throttling."""
        st = self._state(layer_key)
        arr = np.asarray(scores, dtype=np.float32)
        throttled = self._update_hysteresis(store=store, layer_key=layer_key)
        depth = self.recommended_depth(layer_key, store=store)

        if is_multi_row or arr.ndim == 2:
            ranked, uniq = rank_expert_union(arr, topk, max(1, min(limit, depth if throttled else max(1, limit))), limit)
            conf = st.precision
            if throttled and conf < 0.8:
                return ForecastPlan([], uniq, 0, depth, conf, True, "backlog_throttled")
            if conf < self.min_confidence and depth <= self.min_depth:
                return ForecastPlan([], uniq, 0, depth, conf, throttled, "low_confidence")
            if store is not None and hasattr(store, "record_forecast") and ranked:
                store.record_forecast(layer_key, ranked, ahead=ahead, confidence=conf)
            return ForecastPlan(ranked, uniq, len(ranked), depth, conf, throttled, "ok")

        order = np.argsort(-arr, kind="stable")
        rank = order[:topk]
        if topk >= len(order):
            ids = [int(x) for x in rank[:limit].tolist()]
            return ForecastPlan(ids, [int(x) for x in rank.tolist()], len(ids), depth, 1.0, False, "all")
        spread = max(float(arr[order[0]] - arr[order[min(15, len(order) - 1)]]), 1e-6)
        gaps = (arr[rank] - arr[order[topk]]) / spread
        raw_width = min(int(limit), max(min(4, int(topk)), int(np.count_nonzero(gaps >= st.margin))))
        # Estimate confidence from top margin quality blended with observed precision
        margin_conf = float(np.clip(np.mean(gaps[:raw_width]) / max(st.margin, 1e-3), 0.0, 1.0)) if raw_width else 0.0
        conf = 0.5 * st.precision + 0.5 * margin_conf
        if throttled and conf < 0.8:
            st.pending = (rank, gaps, 0)
            return ForecastPlan([], [int(x) for x in rank.tolist()], 0, depth, conf, True, "backlog_throttled")
        if throttled:
            width = min(raw_width, max(1, min(2, int(limit))))
        elif depth <= 0 and conf < self.min_confidence:
            st.pending = (rank, gaps, 0)
            return ForecastPlan([], [int(x) for x in rank.tolist()], 0, depth, conf, False, "low_confidence")
        else:
            width = min(raw_width, max(min(4, int(topk)), depth * 2)) if self.max_depth > 0 else raw_width
        st.pending = (rank, gaps, width)
        ids = [int(x) for x in rank[:width].tolist()]
        if store is not None and hasattr(store, "record_forecast") and ids:
            store.record_forecast(layer_key, ids, ahead=ahead, confidence=conf)
        return ForecastPlan(ids, [int(x) for x in rank.tolist()], width, depth, conf, throttled, "ok")

    def observe(
        self,
        layer_key: str,
        actual_ids,
        *,
        wait_s: float = 0.0,
        lead_s: float = 0.0,
        absorbed_bytes: int = 0,
        wasted_bytes: int = 0,
    ) -> None:
        st = self._state(layer_key)
        if wait_s > 0.0:
            st.wait_times.append(float(wait_s))
        if lead_s > 0.0:
            st.lead_times.append(float(lead_s))
        if absorbed_bytes > 0:
            st.absorbed_bytes += int(absorbed_bytes)
        if wasted_bytes > 0:
            st.wasted_bytes += int(wasted_bytes)
        if st.pending is None:
            return
        rank, gaps, width = st.pending
        selected = np.isin(rank, list(actual_ids))
        if width > 0:
            st.predicted += width
            st.matched += int(selected[:width].sum())
        false_margin = float(gaps[~selected].max(initial=0.0))
        st.margin = max(self.min_margin, 0.94 * st.margin, false_margin + 0.025)
        st.pending = None

    def snapshot(self) -> dict:
        return {
            "throttled": self._throttled,
            "throttle_events": self._throttle_events,
            "recover_events": self._recover_events,
            "layers": {
                k: {
                    "margin": round(st.margin, 4),
                    "precision": round(st.precision, 4),
                    "absorbed_ratio": round(st.absorbed_ratio, 4),
                    "predicted": st.predicted,
                    "matched": st.matched,
                }
                for k, st in sorted(self._layers.items())
            },
        }


# ---------------------------------------------------------------------------
# #17 SSD speculative cost-per-token controller
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundAccounting:
    """Explicit per-round accounting for direct / lookup / neural decoding (#17)."""

    mode: str  # "direct" | "lookup" | "neural"
    probabilities: tuple[float, ...]
    accepted_tokens: int
    draft_seconds: float
    verify_seconds: float
    direct_seconds: float
    rollback_seconds: float = 0.0
    extra_target_tokens: int = 1
    verify_expert_union_bytes: int = 0
    direct_expert_bytes: int = 0

    @property
    def committed_tokens(self) -> int:
        return max(1, int(self.accepted_tokens) + int(self.extra_target_tokens))

    @property
    def total_seconds(self) -> float:
        return max(0.0, float(self.draft_seconds) + float(self.verify_seconds) + float(self.rollback_seconds))

    @property
    def cost_per_token(self) -> float:
        return self.total_seconds / self.committed_tokens


@dataclass(frozen=True)
class SpeculativeDecision:
    """Controller output choosing decoding mode and max draft length."""

    mode: str
    draft_len: int
    expected_cost_per_token: float
    in_cooldown: bool
    is_probe: bool
    reason: str


@dataclass
class _ModeLedger:
    rounds: int = 0
    committed_tokens: int = 0
    accepted_tokens: int = 0
    proposed_tokens: int = 0
    rollback_events: int = 0
    draft_seconds: float = 0.0
    verify_seconds: float = 0.0
    rollback_seconds: float = 0.0
    union_bytes: int = 0
    ema_cost_per_token: float | None = None
    bad_streak: int = 0
    cooldown_remaining: int = 0
    cooldown_triggers: int = 0
    probe_pending: bool = False


class SpeculativeCostController:
    """Cost-per-committed-token controller for SSD-streamed speculative decoding (#17).

    Tracks per-mode wall-clock costs (draft, verify, rollback, expert union bytes),
    calibrates token acceptance probabilities, and applies cooldown + short probe
    rounds on low-acceptance workloads so drafting never slows down SSD decoding.
    """

    def __init__(
        self,
        *,
        moe: bool = True,
        min_gain_margin: float = 1.03,
        min_accept_rate: float = 0.25,
        cooldown_trigger: int = 3,
        cooldown_rounds: int = 6,
        max_draft_len: int = 4,
    ):
        self.alpha = 0.55 if moe else 0.10
        self.draft_cost = 0.04
        self.rollback_cost = 0.01
        self.min_gain_margin = float(min_gain_margin)
        self.min_accept_rate = float(min_accept_rate)
        self.cooldown_trigger = int(cooldown_trigger)
        self.cooldown_rounds = int(cooldown_rounds)
        self.max_draft_len = int(max_draft_len)
        self.seen = np.zeros(10, dtype=np.int64)
        self.hits = np.zeros(10, dtype=np.int64)
        self.direct_ema_s: float = 0.0
        self._modes: dict[str, _ModeLedger] = {
            "direct": _ModeLedger(),
            "lookup": _ModeLedger(),
            "neural": _ModeLedger(),
        }

    @staticmethod
    def _bin(probability: float) -> int:
        p = min(1.0, max(0.0, float(probability)))
        return min(9, int(p * 10))

    def probability(self, confidence: float) -> float:
        i = self._bin(confidence)
        return float((4.0 * confidence + self.hits[i]) / (4.0 + self.seen[i]))

    @staticmethod
    def _union_increment(index: int) -> float:
        return 1.0 / (1.0 + 0.18 * index)

    @staticmethod
    def rollback_plan(committed_pos: int, accepted_len: int, total_proposed_len: int) -> tuple[int, int]:
        """Return `(new_committed_pos, tokens_to_revoke)` after a verify step."""
        accepted = max(0, min(int(accepted_len), int(total_proposed_len)))
        revoked = max(0, int(total_proposed_len) - accepted)
        return int(committed_pos) + accepted + 1, revoked

    def expected_cost_per_token(self, probabilities, *, mode: str = "neural") -> float:
        """Expected normalized wall-clock cost per committed token for a draft sequence."""
        useful, survival, cost = 1.0, 1.0, 1.0
        d_cost = 0.0 if mode == "lookup" else self.draft_cost
        for i, p in enumerate(probabilities):
            survival *= self.probability(p)
            useful += survival
            cost += self.alpha * self._union_increment(i) + d_cost
        if probabilities:
            # Expected rollback overhead weighted by chance of rejecting at least one token.
            cost += (1.0 - survival) * self.rollback_cost
        return cost / useful

    def permits(self, confidence: float, previous, *, mode: str = "neural") -> bool:
        """Drop-in compatible with `_SSDProposalCost.permits` with cooldown gating."""
        ledger = self._modes.get(mode)
        if ledger is not None and ledger.cooldown_remaining > 0:
            return False
        if ledger is not None and ledger.probe_pending and len(previous) >= 1:
            return False
        d_cost = 0.0 if mode == "lookup" else self.draft_cost
        useful, survival, cost = 1.0, 1.0, 1.0
        for i, p in enumerate(previous):
            survival *= self.probability(p)
            useful += survival
            cost += self.alpha * self._union_increment(i) + d_cost
        extra = survival * self.probability(confidence)
        next_cost = cost + self.alpha * self._union_increment(len(previous)) + d_cost
        margin = self.min_gain_margin if not previous else 1.0
        return (useful + extra) / next_cost > margin * useful / cost

    def choose_mode(
        self,
        confidence_estimates: dict[str, list[float]] | None = None,
        *,
        lookup_match_len: int = 0,
    ) -> SpeculativeDecision:
        """Choose best decoding mode (`direct` / `lookup` / `neural`) and draft length."""
        estimates = confidence_estimates or {}
        best = SpeculativeDecision("direct", 0, 1.0, False, False, "baseline")

        # Tick cooldowns? Only tick on observe_round for direct rounds so choose_mode is pure.
        for mode in ("lookup", "neural"):
            ledger = self._modes[mode]
            if ledger.cooldown_remaining > 0:
                continue
            if ledger.probe_pending:
                if mode == "lookup" and lookup_match_len >= 2:
                    return SpeculativeDecision(mode, 1, 1.0, False, True, "cooldown_probe")
                if mode == "neural" and estimates.get("neural"):
                    return SpeculativeDecision(mode, 1, 1.0, False, True, "cooldown_probe")
                continue
            probs = estimates.get(mode, [])
            if mode == "lookup" and lookup_match_len < 2:
                continue
            if not probs:
                continue
            # Pick draft length minimizing expected cost/token.
            chosen_len = 0
            chosen_cost = 1.0
            for k in range(1, min(self.max_draft_len, len(probs)) + 1):
                c = self.expected_cost_per_token(probs[:k], mode=mode)
                threshold = 1.0 / self.min_gain_margin if chosen_len == 0 else chosen_cost
                if c < threshold:
                    chosen_len = k
                    chosen_cost = c
            if chosen_len > 0 and chosen_cost < best.expected_cost_per_token:
                best = SpeculativeDecision(mode, chosen_len, chosen_cost, False, False, "expected_gain")

        if best.mode == "direct":
            in_cd = all(self._modes[m].cooldown_remaining > 0 for m in ("lookup", "neural"))
            return SpeculativeDecision("direct", 0, 1.0, in_cd, False, "cooldown" if in_cd else "no_gain")
        return best

    def observe_round(self, acct: RoundAccounting) -> None:
        """Record full accounting for one completed direct or speculative round."""
        mode = acct.mode if acct.mode in self._modes else "neural"
        ledger = self._modes[mode]
        ledger.rounds += 1
        ledger.committed_tokens += acct.committed_tokens
        ledger.accepted_tokens += max(0, int(acct.accepted_tokens))
        ledger.proposed_tokens += len(acct.probabilities)
        ledger.draft_seconds += max(0.0, float(acct.draft_seconds))
        ledger.verify_seconds += max(0.0, float(acct.verify_seconds))
        ledger.rollback_seconds += max(0.0, float(acct.rollback_seconds))
        ledger.union_bytes += max(0, int(acct.verify_expert_union_bytes))
        if len(acct.probabilities) > acct.accepted_tokens:
            ledger.rollback_events += 1

        cpt = acct.cost_per_token
        ledger.ema_cost_per_token = cpt if ledger.ema_cost_per_token is None else (
            0.75 * ledger.ema_cost_per_token + 0.25 * cpt
        )

        direct_s = max(float(acct.direct_seconds), 1e-9)
        if mode == "direct":
            self.direct_ema_s = direct_s if self.direct_ema_s == 0.0 else (0.75 * self.direct_ema_s + 0.25 * direct_s)
            for m in ("lookup", "neural"):
                ml = self._modes[m]
                if ml.cooldown_remaining > 0:
                    ml.cooldown_remaining -= 1
                    if ml.cooldown_remaining == 0:
                        ml.probe_pending = True
            return

        if self.direct_ema_s == 0.0:
            self.direct_ema_s = direct_s

        # Update confidence calibration bins
        matched = max(0, int(acct.accepted_tokens))
        for i, p in enumerate(acct.probabilities[: matched + 1]):
            b = self._bin(p)
            self.seen[b] += 1
            self.hits[b] += int(i < matched)

        # Update online cost model coefficients
        if acct.probabilities:
            union = sum(self._union_increment(j) for j in range(len(acct.probabilities)))
            alpha = max(0.05, (acct.verify_seconds / direct_s - 1.0) / max(union, 1e-6))
            self.alpha = 0.75 * self.alpha + 0.25 * alpha
            if mode == "neural":
                draft = acct.draft_seconds / (len(acct.probabilities) * direct_s)
                self.draft_cost = 0.75 * self.draft_cost + 0.25 * draft
            if acct.rollback_seconds > 0 and matched < len(acct.probabilities):
                self.rollback_cost = 0.75 * self.rollback_cost + 0.25 * (acct.rollback_seconds / direct_s)

        # Cooldown/probe update: compare realized cost/token vs direct baseline
        accept_rate = matched / len(acct.probabilities) if acct.probabilities else 0.0
        worse = cpt > direct_s or accept_rate < self.min_accept_rate
        if ledger.probe_pending:
            ledger.probe_pending = False
            if worse:
                ledger.cooldown_remaining = self.cooldown_rounds
                ledger.cooldown_triggers += 1
                ledger.bad_streak = 0
            else:
                ledger.bad_streak = 0
            return

        if worse:
            ledger.bad_streak += 1
            if ledger.bad_streak >= self.cooldown_trigger:
                ledger.cooldown_remaining = self.cooldown_rounds
                ledger.cooldown_triggers += 1
                ledger.bad_streak = 0
        else:
            ledger.bad_streak = 0

    def observe(self, probabilities, matched, verify_seconds, draft_seconds, direct_seconds) -> None:
        """Backward-compatible adapter matching `_SSDProposalCost.observe`."""
        self.observe_round(RoundAccounting(
            mode="neural",
            probabilities=tuple(float(p) for p in probabilities),
            accepted_tokens=int(matched),
            draft_seconds=float(draft_seconds),
            verify_seconds=float(verify_seconds),
            direct_seconds=float(direct_seconds),
        ))

    def summary(self) -> dict:
        out = {
            "alpha": round(self.alpha, 4),
            "draft_cost": round(self.draft_cost, 4),
            "rollback_cost": round(self.rollback_cost, 4),
            "direct_ema_s": self.direct_ema_s,
            "modes": {},
        }
        for name, l in self._modes.items():
            total_s = l.draft_seconds + l.verify_seconds + l.rollback_seconds
            out["modes"][name] = {
                "rounds": l.rounds,
                "committed_tokens": l.committed_tokens,
                "accepted_tokens": l.accepted_tokens,
                "proposed_tokens": l.proposed_tokens,
                "accept_rate": (l.accepted_tokens / l.proposed_tokens) if l.proposed_tokens else 0.0,
                "rollback_events": l.rollback_events,
                "draft_seconds": l.draft_seconds,
                "verify_seconds": l.verify_seconds,
                "rollback_seconds": l.rollback_seconds,
                "union_bytes": l.union_bytes,
                "cost_per_token_s": (total_s / l.committed_tokens) if l.committed_tokens else None,
                "cooldown_remaining": l.cooldown_remaining,
                "cooldown_triggers": l.cooldown_triggers,
                "probe_pending": l.probe_pending,
            }
        return out


# ---------------------------------------------------------------------------
# #21 Resident MoE expert grouping & packed gate/up SiLU*up fusion helpers
# ---------------------------------------------------------------------------


def should_group_experts(
    num_rows: int,
    expert_ids: mx.array | np.ndarray,
    *,
    min_rows: int = 8,
    min_avg_rows_per_expert: float = 1.5,
) -> tuple[bool, dict]:
    """Decide whether grouping by expert beats direct `gather_qmm` on multi-row reuse."""
    e_np = np.asarray(expert_ids, dtype=np.int32).reshape(-1)
    total_pairs = int(e_np.size)
    if total_pairs == 0:
        return False, {"rows": int(num_rows), "pairs": 0, "unique_experts": 0, "mean_reuse": 0.0, "max_bucket": 0}
    uniq, counts = np.unique(e_np, return_counts=True)
    mean_reuse = float(total_pairs / len(uniq))
    max_bucket = int(counts.max())
    use_grouped = int(num_rows) >= int(min_rows) and mean_reuse >= float(min_avg_rows_per_expert)
    return use_grouped, {
        "rows": int(num_rows),
        "pairs": total_pairs,
        "unique_experts": int(len(uniq)),
        "mean_reuse": mean_reuse,
        "max_bucket": max_bucket,
    }


def build_stable_expert_order(
    expert_ids: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Build stable `(expert_id, row, route_rank)` grouping order for `[R, K]` indices.

    Returns `(sorted_experts, sorted_rows, sorted_ranks, inverse_order)` where:
      - `sorted_experts[p] = expert_ids.reshape(-1)[order[p]]`
      - `inverse_order[flat_pos] = p` restores original `(row, route_rank)` order (#05).
    """
    rows, k = expert_ids.shape
    flat = expert_ids.reshape(-1)
    # Deterministic stable sort by (expert_id, original flat_index == row*K + rank).
    e_np = np.asarray(flat, dtype=np.int32)
    order_np = np.argsort(e_np, kind="stable").astype(np.int32)
    inv_np = np.empty_like(order_np)
    inv_np[order_np] = np.arange(order_np.size, dtype=np.int32)
    s_rows_np = (order_np // k).astype(np.int32)
    s_ranks_np = (order_np % k).astype(np.int32)
    return (
        mx.array(e_np[order_np], dtype=mx.int32),
        mx.array(s_rows_np, dtype=mx.int32),
        mx.array(s_ranks_np, dtype=mx.int32),
        mx.array(inv_np, dtype=mx.int32),
    )


def pack_gate_up_weights(
    w1_q: mx.array,
    w1_s: mx.array,
    w1_b: mx.array,
    w3_q: mx.array,
    w3_s: mx.array,
    w3_b: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pack `[E, I, ...]` gate (w1) and up (w3) tensors into `[E, 2*I, ...]` layout."""
    return (
        mx.concatenate([w1_q, w3_q], axis=1),
        mx.concatenate([w1_s, w3_s], axis=1),
        mx.concatenate([w1_b, w3_b], axis=1),
    )


@lru_cache(maxsize=1)
def _compiled_silu_up():
    return mx.compile(lambda g, u: nn.silu(g) * u, shapeless=True)


def fused_silu_up(gate_up: mx.array) -> mx.array:
    """Split packed `[..., 2*I]` gate/up output and compute fused `SiLU(gate) * up`."""
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"gate_up last dim ({gate_up.shape[-1]}) must be even")
    g, u = mx.split(gate_up, 2, axis=-1)
    return _compiled_silu_up()(g, u)


def resident_moe_grouped_ffn(
    x: mx.array,
    expert_ids: mx.array,
    weights: mx.array,
    p_gate_up: tuple[mx.array, mx.array, mx.array, int],
    p_down: tuple[mx.array, mx.array, mx.array, int],
    *,
    p_up: tuple[mx.array, mx.array, mx.array, int] | None = None,
    residual: mx.array | None = None,
    group_size: int = F.GROUP,
    min_rows: int = 8,
    min_avg_rows_per_expert: float = 1.5,
) -> tuple[mx.array, dict]:
    """Evaluate resident MoE SwiGLU choosing grouped vs direct `gather_qmm` (#21).

    When grouped mode is selected, rows are stably sorted by `(expert_id, row, route_rank)`,
    evaluated through packed `gate_up` (when `p_up is None`) with fused `SiLU*up`, and
    scattered back into exact original `(row, route_rank)` order before FP32 weighted
    summation so reductions are deterministic and batch-invariant (#05).
    """
    rows, k = expert_ids.shape
    use_grouped, info = should_group_experts(
        rows,
        expert_ids,
        min_rows=min_rows,
        min_avg_rows_per_expert=min_avg_rows_per_expert,
    )
    info["path"] = "grouped" if use_grouped else "direct"
    info["packed_gate_up"] = p_up is None

    if use_grouped:
        s_exp, s_rows, _s_ranks, inv = build_stable_expert_order(expert_ids)
        xr = x[s_rows][:, None, :]
        if p_up is None:
            gu = mx.gather_qmm(
                xr, *p_gate_up[:3], rhs_indices=s_exp, transpose=True,
                group_size=group_size, bits=p_gate_up[3], sorted_indices=True,
            )
            act = fused_silu_up(gu).astype(x.dtype)
        else:
            g = mx.gather_qmm(
                xr, *p_gate_up[:3], rhs_indices=s_exp, transpose=True,
                group_size=group_size, bits=p_gate_up[3], sorted_indices=True,
            )
            u = mx.gather_qmm(
                xr, *p_up[:3], rhs_indices=s_exp, transpose=True,
                group_size=group_size, bits=p_up[3], sorted_indices=True,
            )
            act = (nn.silu(g) * u).astype(x.dtype)
        y_sorted = mx.gather_qmm(
            act, *p_down[:3], rhs_indices=s_exp, transpose=True,
            group_size=group_size, bits=p_down[3], sorted_indices=True,
        ).squeeze(1)
        # Restore exact original (row, route_rank) order before weighted reduction (#05).
        y_orig = y_sorted[inv].reshape(rows, k, -1)
    else:
        xr = x[:, None, None, :]
        if p_up is None:
            gu = mx.gather_qmm(
                xr, *p_gate_up[:3], rhs_indices=expert_ids, transpose=True,
                group_size=group_size, bits=p_gate_up[3], sorted_indices=False,
            )
            act = fused_silu_up(gu).astype(x.dtype)
        else:
            g = mx.gather_qmm(
                xr, *p_gate_up[:3], rhs_indices=expert_ids, transpose=True,
                group_size=group_size, bits=p_gate_up[3], sorted_indices=False,
            )
            u = mx.gather_qmm(
                xr, *p_up[:3], rhs_indices=expert_ids, transpose=True,
                group_size=group_size, bits=p_up[3], sorted_indices=False,
            )
            act = (nn.silu(g) * u).astype(x.dtype)
        y_orig = mx.gather_qmm(
            act, *p_down[:3], rhs_indices=expert_ids, transpose=True,
            group_size=group_size, bits=p_down[3], sorted_indices=False,
        ).squeeze(2)

    out_f32 = (y_orig.astype(mx.float32) * weights.astype(mx.float32)[..., None]).sum(axis=1)
    if residual is not None:
        out_f32 = out_f32 + residual.astype(mx.float32)
    return out_f32.astype(x.dtype), info
