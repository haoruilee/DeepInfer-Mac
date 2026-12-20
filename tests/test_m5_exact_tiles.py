"""Compare the optional M5 path with native dense scoring, including tie order."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model.flash_indexer_mlx import run_flash_indexer


ATTN = SimpleNamespace(
    a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                      candidate_block_size=8, candidate_topk_blocks=2048),
    is_candidate_source=False, uses_candidates=False,
)


@pytest.mark.parametrize("case", ["mixed", "ties", "unpackable", "short"])
def test_m5_exact_tiles_are_opt_in_and_preserve_ordered_ids(case, monkeypatch):
    is_m5 = (mx.metal.is_available() and mx.default_device() == mx.gpu
             and mx.device_info()["device_name"].startswith("Apple M5"))
    if not is_m5 and case != "mixed":
        pytest.skip("M5 kernel coverage")
    # Exercise odd row counts, partial key tiles and visibility at the Top-K boundary.
    rows, width = 65, 131071 if case == "short" else 131073
    rng = np.random.default_rng(41)
    q = rng.integers(-96, 97, (rows, 32, 128), dtype=np.int16).astype(np.float32) / 16
    k = rng.integers(-96, 97, (width, 128), dtype=np.int16).astype(np.float32) / 32
    w = rng.standard_normal((rows, 32), dtype=np.float32)
    if case == "mixed":
        k[17, 3] = 1 / 128
        k[-1, 0] = 8
        q[-1, 0, 0] = 1 / 256
    elif case == "ties":
        k.fill(0)
    elif case == "unpackable":
        k[:, 2] = 1 / 128
    visible = [0, 1, 31, 32, 511, 512, 513] + list(range(width - rows + 8, width + 1))
    q, k, w = (mx.array(x).astype(mx.bfloat16) for x in (q, k, w))
    args = (ATTN, q, w, mx.array(visible, mx.int32), k, width, None)
    monkeypatch.delenv("DEEPINFER_M5_EXACT_TILES", raising=False)
    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", str(1 << 30))
    default = {}
    expected = run_flash_indexer(*args, profile=default)
    mx.eval(expected)
    assert not default.get("m5_partition_rows")
    monkeypatch.setenv("DEEPINFER_M5_EXACT_TILES", "1")
    profile = {}
    got = run_flash_indexer(*args, profile=profile)
    assert got.dtype == mx.int32
    np.testing.assert_array_equal(np.array(got), np.array(expected))
    enabled = is_m5 and case != "short"
    assert profile.get("m5_partition_rows", 0) == (rows if enabled else 0)
    recompute = enabled and case != "unpackable"
    assert profile.get("m5_recompute_rows", 0) == (rows if recompute else 0)
