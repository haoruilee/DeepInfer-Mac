"""Host-only comparison of two index_wire.py files on the published layer-2 IDs.

From the repository root:
    git show 13205ab:deepinfer_mac/index_wire.py > /tmp/index_wire_base.py
    python experiments/index_wire_pack_ab.py /tmp/index_wire_base.py

No GPU, model download or network. Rows are split by the query mesh's
two-rank visible-work rule. Timings include both halves, in series.
"""
import argparse
import json
from pathlib import Path
import platform
import runpy
from statistics import median
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / "paper/logs/night18/captures"


def captures():
    for path in sorted(CAPTURES.glob("*-layer2-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            work = np.cumsum(np.maximum(data["visible"], 1), dtype=np.int64)
            cut = int(np.searchsorted(work, work[-1] // 2, side="right"))
            dtype = np.uint16 if data["visible"].max() <= 65535 else np.int32
            ids = (data["topk"] + 1).astype(dtype)
            yield path.name, (ids[:cut], ids[cut:])


def check(shards, codecs):
    size = 0
    for ids in shards:
        ids.flags.writeable = False
        before, after = [c["pack_query_ids"](ids) for c in codecs]
        assert len(before) == len(after)
        for a, b in zip(before, after):
            assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())
            size += a.nbytes
        for codec in codecs:
            for packet in (before, after):
                np.testing.assert_array_equal(codec["unpack_query_ids"](packet), ids, strict=True)
    return size


def elapsed(codec, shards, decode, batch):
    pack, unpack = codec["pack_query_ids"], codec["unpack_query_ids"]
    start = perf_counter_ns()
    for _ in range(batch):
        for ids in shards:
            if decode:
                unpack(pack(ids))
            else:
                pack(ids)
    return (perf_counter_ns() - start) / (batch * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="trusted copy of the unmodified index_wire.py")
    args = parser.parse_args()
    codecs = [runpy.run_path(str(p)) for p in (args.baseline, ROOT / "deepinfer_mac/index_wire.py")]
    print(json.dumps(dict(python=platform.python_version(), numpy=np.__version__,
                          machine=platform.machine(), warmups=3, pairs=20, batch=12)))
    for name, shards in captures():
        size = check(shards, codecs)
        for decode in (False, True):
            samples = []
            for j in range(-3, 20):
                order = (0, 1) if j % 4 in (0, 3) else (1, 0)
                values = [0, 0]
                for i in order:
                    values[i] = round(elapsed(codecs[i], shards, decode, 12), 3)
                if j >= 0:
                    samples.append(values)
            old, new = map(median, zip(*samples))
            print(json.dumps(dict(capture=name, rows=[len(x) for x in shards],
                                  payload_bytes=size, mode="roundtrip" if decode else "pack",
                                  median_us=[old, new], faster=sum(b < a for a, b in samples),
                                  reduction_pct=round(100 * (1 - new / old), 2), pairs_us=samples)))


if __name__ == "__main__":
    main()
