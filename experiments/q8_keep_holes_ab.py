"""Replay a Qwen3-30B-shaped 16 → 12 → 16 rolling Q8 wave, without weights.

Run with PYTHONPATH=.:scripts python -m experiments.q8_keep_holes_ab.
Report logical retained KV bytes, not DRAM counter values. All times include
GPU synchronization; synthetic row construction and correctness checks do not.
"""
import json
import os
import platform
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx

from deepinfer_mac.qwen_quantized_kv import quantize_pair
from scripts.qwen_slab_engine import RollingKVState, SeqKV


ARGS = SimpleNamespace(n_kv_heads=4, head_dim=128)
LAYERS = 48
LIVE = [i for i in range(16) if i not in (2, 5, 8, 11)]
REFILL = [16, 17, 18, 19]


def inputs(lengths):
    # Rotate distinct rows by layer to keep the BF16 fixture small. The live
    # Q8 arena still allocates independent buffers for all 48 layers.
    def bank():
        return [mx.random.normal((1, 4, 255, 128)).astype(mx.bfloat16) for _ in lengths]

    keys, values = bank(), bank()
    packed = [quantize_pair(k, v) for k, v in zip(keys, values)]
    mx.eval(keys, values, packed)

    def layers(bank, row, n):
        return {i: bank[(row + i) % len(bank)][:, :, :n] for i in range(LAYERS)}

    seqs = [SeqKV(n, layers(keys, j, n), layers(values, j, n)) for j, n in enumerate(lengths)]
    return seqs, packed


def check_rows(state, ids, packed):
    # Compaction appends fresh rows; refilling holes interleaves them.
    # Compare committed words in logical request order, never physical order.
    checks = []
    for slot, req, n in zip(state.slots, ids, state.positions.tolist(), strict=True):
        for i in range(LAYERS):
            pair = packed[(req + i) % len(packed)]
            for cache, expected in zip((state.k_cache, state.v_cache), pair):
                checks.append(mx.array_equal(cache[i][slot, :, :n], expected[0, :, :n]))
    assert mx.all(mx.stack(checks)).item()
    return len(checks)


def trial(seqs, packed, keep_holes, resize, check):
    os.environ["DEEPINFER_Q8_KEEP_HOLES"] = str(int(keep_holes))
    os.environ["DEEPINFER_Q8_RAGGED_RESIZE"] = str(int(resize))
    state = RollingKVState(ARGS, 0, LAYERS, kv_bits=8)
    state.rebind(seqs[:16], [s.length for s in seqs[:16]])
    exit_pos = [seqs[i].length for i in LIVE]
    new_rows = [*range(len(LIVE)), *seqs[16:]]
    full_pos = exit_pos + [seqs[i].length for i in REFILL]
    mx.synchronize()
    mx.reset_peak_memory()
    start = perf_counter_ns()
    first = state.rebind(LIVE, exit_pos)
    mx.synchronize()
    drop = perf_counter_ns() - start
    exit_copies = state.retained_copy_bytes
    dead = state.nbytes() // state.capacity * (state.capacity - len(LIVE))
    assert first == list(range(len(LIVE))) and state.max_cap == 288
    assert dead == (63_700_992 if keep_holes else 0)
    checked = check_rows(state, LIVE, packed) if check else 0
    start = perf_counter_ns()
    order = state.rebind(new_rows, full_pos)
    mx.synchronize()
    refill = perf_counter_ns() - start
    peak = mx.get_peak_memory()
    if check:
        checked += check_rows(state, [(LIVE + REFILL)[j] for j in order], packed)
    expected = 0 if keep_holes else 55_296 * sum(exit_pos)
    assert (exit_copies, state.retained_copy_bytes) == (expected, 2 * expected)
    return dict(drop_ns=drop, refill_ns=refill, total_ns=drop + refill,
                retained_copy_bytes=state.retained_copy_bytes, dead_bytes=dead,
                peak_mlx_bytes=peak, checked_tensors=checked)


def run(mixed, resize):
    lengths = [255 - (i % 5 if mixed else 0) for i in range(20)]
    seqs, packed = inputs(lengths)
    trials = {"compact": [], "holes": []}
    checked = 0
    for pair in range(-1, 8):
        for enabled in (pair % 2, 1 - pair % 2):
            row = trial(seqs, packed, enabled, resize, check=pair < 0)
            checked += row.pop("checked_tensors")
            if pair >= 0:
                trials["holes" if enabled else "compact"].append(row)
    times = {name: median(r["total_ns"] for r in rows) / 1e6 for name, rows in trials.items()}
    print(json.dumps(dict(lengths=lengths, live=LIVE, ragged_resize=resize, checked_tensors=checked,
                          median_ms=times, trials=trials)), flush=True)


if __name__ == "__main__":
    mx.random.seed(35)
    mx.set_cache_limit(128 << 20)
    print(json.dumps(dict(device=mx.device_info()["device_name"], mlx=mx.__version__,
                          macos=platform.mac_ver()[0], python=platform.python_version(), seed=35)))
    for mixed, resize in ((False, False), (True, False), (True, True)):
        run(mixed, resize)
