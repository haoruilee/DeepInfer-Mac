"""Compare the packed selector with local stock IDs on FP4 cancellations."""
import mlx.core as mx
import pytest

from experiments.fp4_index_cutoff import probe


@pytest.mark.parametrize("rows,n,slot", [(1, 65537, 65536), (2, 65537, 65536), (2, 131200, 131071)])
def test_fp4_cutoff(rows, n, slot):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    results = probe(rows, n, slot)
    for result in results.values():
        assert result["score"] in (0, 2**-26)
        assert result["last_id"] == (slot if result["score"] > 2**-27 else 511)
