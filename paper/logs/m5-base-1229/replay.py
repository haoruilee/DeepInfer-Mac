"""Run paired timings in one specified order on unpacked Layer 2 captures."""
import argparse
import os
from pathlib import Path

import mlx.core as mx

import m4_radix_split_ab as ab


def cases():
    for prefix in (262144, 393216, 524288):
        for rows in (1, 2, 4, 8, 9, 16):
            yield f"m4-layer2-{prefix}.npz", rows, False
    yield "m4-layer2-393216-coherent16.npz", 16, True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("order", choices=("forward", "reverse", "focus", "first"))
    args = parser.parse_args()
    if mx.default_device() != mx.gpu or mx.device_info()["device_name"] != "Apple M5":
        parser.error("requires base M5 Metal")
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        parser.error("unset DEEPINFER_* overrides")
    mx.set_cache_limit(96 << 20)
    shapes = list(cases())
    pairs = 40
    if args.order == "reverse":
        shapes.reverse()
    elif args.order == "focus":
        shapes = [("m4-layer2-524288.npz", 4, False)]
        pairs = 80
    elif args.order == "first":
        shapes = shapes[:1]
        pairs = 80
    for name, count, trim in shapes:
        ab.replay(args.captures / name, count, pairs, trim=trim)
