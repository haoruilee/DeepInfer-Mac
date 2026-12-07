"""Plan heterogeneous expert slabs without allocating GPU memory.

Each layout gets four request-sized windows: two lazy-compute pins, the next demand,
and read-ahead. Extra capacity is apportioned by layer count and record size. Integer
rounding can leave unused bytes, but cannot exceed the caller's budget.
"""

from collections import Counter
from dataclasses import dataclass

from .format import ExpertLayout


@dataclass(frozen=True)
class SlabPlan:
    slots: int
    request_limit: int
    reserved_bytes: int
    array_bytes: int


def plan_cache(layouts: dict[str, ExpertLayout], budget_bytes: int,
               max_request: int = 6, max_batch: int = 16) -> dict[ExpertLayout, SlabPlan]:
    """A byte-feasible plan, or an error *before* any MLX allocations.

    `max_request` covers the largest decode routing set (including MTP). Prefill may
    shrink below `max_batch`; the store retains one request's worth of evictable slots
    when admitting optional reads. Reserved bytes include disk-record padding and
    bound array payloads, not the rest of the model or allocator bookkeeping.
    """
    if budget_bytes < 0 or max_request < 1 or max_batch < 1:
        raise ValueError("budget must be nonnegative and request/batch sizes positive")
    counts = Counter(layouts.values())
    if not counts:
        return {}
    floor = 4 * max_request
    minimum = sum(floor * lay.stride for lay in counts)
    if budget_bytes < minimum:
        raise MemoryError(f"expert cache budget {budget_bytes} bytes is below the safe minimum "
                          f"{minimum} bytes ({minimum / 2**30:.3f} GiB); raise --cache-gb")
    extra = budget_bytes - minimum
    weight = sum(n * lay.stride for lay, n in counts.items())
    slots = {lay: floor + extra * n // weight for lay, n in counts.items()}
    left = budget_bytes - sum(slots[lay] * lay.stride for lay in counts)
    # Largest fractional slot share first. Sorting is stable, so a plan is reproducible.
    for lay in sorted(counts, key=lambda lay: extra * counts[lay] % weight, reverse=True):
        if lay.stride <= left:
            slots[lay] += 1
            left -= lay.stride
    return {lay: SlabPlan(n, max(max_request, min(max_batch, n // 4)), n * lay.stride, n * lay.nbytes)
            for lay, n in slots.items()}
