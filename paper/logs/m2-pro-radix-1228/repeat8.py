"""Recheck the weak eight-row shapes in a fresh process."""
import os
from pathlib import Path
import sys
import mlx.core as mx
import m4_radix_split_ab as ab

assert mx.device_info()["device_name"] == "Apple M2 Pro"
assert not any(k.startswith("DEEPINFER_") for k in os.environ)
mx.set_cache_limit(96 << 20)
for prefix in sys.argv[2:]:
    ab.replay(Path(sys.argv[1]) / f"m4-layer2-{prefix}.npz", 8, 50)
