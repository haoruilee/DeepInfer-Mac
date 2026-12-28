"""Exercise each row count with ties crossing the boundary and mixed lengths."""
import json
import os

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix


def reference(row, length):
    # Positive finite BF16 scores are represented here by their high 16 bits.
    # Reverse the signed value, sorting equal scores by original position.
    chosen = np.argsort(-row[:length].astype(np.int32), kind="stable")[:512]
    expected = np.full(512, -1, np.int32)
    expected[:len(chosen)] = np.sort(chosen)
    return expected


def main():
    assert mx.device_info()["device_name"] == "Apple M2 Pro"
    assert not any(key.startswith("DEEPINFER_") for key in os.environ)
    assert mx.default_device() == mx.gpu
    mx.set_cache_limit(96 << 20)
    rng = np.random.default_rng(20261228)
    flag = "DEEPINFER_M2_PRO_RADIX_SPLIT"
    for width in (131072, 131073, 196609, 262272):
        pool = rng.integers(0x3f00, 0x3f20, (16, width), dtype=np.uint16)
        for r in range(1, 17):
            limits = np.array(([width, 0, 511, 512, 513, width - 1, 8191, 8192,
                                8193, width - 512, 131071, 1, 510, 1024, 16383, 16385])[:r], np.int32)
            scores = pool[:r].copy()
            for row, limit in zip(scores, limits, strict=True):
                row[limit:] = 0x4080  # invisible scores always beat visible ones
            # Random ties plus a strict winner at the final visible position.
            scores[0, -1] = 0x4000
            want = np.array([reference(v, n) for v, n in zip(scores, limits, strict=True)])
            x = mx.array(scores).view(mx.bfloat16)
            v = mx.array(limits, mx.int32)
            for mode in ("0", "1"):
                os.environ[flag] = mode
                assert ix._packed_radix_enabled(r, width) == (mode == "1")
                actual = ix.radix_topk_sorted(x, v, 512)
                np.testing.assert_array_equal(np.asarray(actual), want)
            print(json.dumps(dict(width=width, rows=r, checked=want.size, exact=True)))


if __name__ == "__main__":
    main()
