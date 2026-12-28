# Apple M5 Pro: Checked MPP L20 + Candidate Gather & 8 KiB Scratch Aliasing

## Machine & Software

- Machine: MacBook Pro (`Mac17,9`), Apple M5 Pro (15-core CPU: 5 Super + 10 Performance, 16-core GPU, `applegpu_g17s`, Metal 4), 24 GiB unified memory
- OS / Runtime: macOS 26.5.1 (25F80), Python 3.12.16, MLX 0.32.4, NumPy 2.5.4
- Base commit: `13205ab` (clean environment, no pre-set `DEEPINFER_*` variables)
- Scope: Isolated indexer component replay only (compact-trace-derived five-layer replay and real Layer 2 capture proxies). No full-checkpoint loading or end-to-end generation throughput is claimed.

## Summary of Changes

1. **8 KiB threadgroup scratch aliasing in `deepinfer_mac/model/_m5_candidates.py` (`_gather_kernel`)**:
   - The previous MPP four-block gather kernel allocated `threadgroup bfloat kg[32 * 128]` (8 KiB) and a separate `threadgroup float dots[1024]` (4 KiB), totaling 12 KiB per 32-thread threadgroup (capping Apple GPU per-core threadgroup memory occupancy at `floor(32 / 12) = 2` resident threadgroups).
   - Because `kg` is dead once `op.run(a, b, acc)` returns, adding a `simdgroup_barrier(mem_flags::mem_threadgroup)` and aliasing `dots` onto `alignas(16) threadgroup bfloat kg[32 * 128]` lowers threadgroup memory to 8 KiB (`floor(32 / 8) = 4` threadgroups/core) while keeping identical arithmetic and head reduction order (0 BF16 bit mismatches).
2. **Opt-in `DEEPINFER_M5_CANDIDATES=1` support on `Apple M5 Pro` (`deepinfer_mac/model/flash_indexer_mlx.py`)**:
   - Extends `_m5_candidate_shape()` from `"Apple M5"` to `("Apple M5", "Apple M5 Pro")`, keeping the switch off by default and preserving every existing guard (`128 <= rows <= 256`, `32768 <= keys <= 524288`, `keys % 32 == 0`, `DEEPINFER_DENSE_MODE=auto`, high-pressure fallback, alignment check, and exact-integer FP32 dot certificate `checked_inputs`).

## Results

### 1. Isolated `_gather_kernel` 12 KiB → 8 KiB Aliasing (`gather-alias.jsonl`)

24 alternating AB/BA pairs per shape after 4 warmup pairs, run in both ascending and descending row order across `R in {64, 128, 256}` × `K in {32768, 131072, 262144}` (`2048` blocks/row). Zero BF16 bit mismatches and `0 B` MLX peak delta on all 18 runs.

| Row Order | Median Latency Reduction | Faster Shapes | Faster Pairs | Min / Max Shape Reduction |
|---|---:|---:|---:|---:|
| Ascending (`64 → 128 → 256`) | **17.87%** | 9/9 | 182/216 | +10.26% / +21.49% |
| Descending (`256 → 128 → 64`) | **16.11%** | 9/9 | 181/216 | +12.56% / +20.58% |

### 2. Compact-Trace Five-Layer Replay: L20 + L24/28/32/36 (`trace-5layer.jsonl`)

12 alternating reps after 2 warmup reps via `experiments/m5_candidates_ab.py`. All ordered token IDs and L20 candidate block IDs matched across all 5 layers on every trial (`0` mismatches).

| Shape (`R × K`) | `auto` Total (ms) / Peak (MiB) | `dense` (`M5_DENSE=1`) L20 → Total (ms) / Peak (MiB) | `new` (`M5_CANDIDATES=1`) L20 → Total (ms) / Peak (MiB) | 5-Layer vs `dense` | 5-Layer vs `auto` |
|---|---:|---:|---:|---:|---:|
| `128 × 131072` | 53.18 / 1,093.25 | 7.46 → 23.11 / 37.25 | **6.90 → 13.58 / 23.60** | **−41.3%** | **−74.5%** |
| `128 × 262144` | 87.12 / 2,092.00 | 14.16 → 29.80 / 73.25 | **13.38 → 20.27 / 43.63** | **−32.0%** | **−76.7%** |
| `256 × 131072` | 101.17 / 2,186.50 | 14.57 → 44.51 / 74.50 | **12.84 → 23.52 / 31.11** | **−47.1%** | **−76.7%** |
| `256 × 262144` | 158.53 / 4,184.00 | 30.08 → 60.36 / 146.50 | **23.93 → 35.09 / 55.15** | **−41.9%** | **−77.9%** |
| `256 × 524288` | 239.89 / 4,808.00 | 59.96 → 91.33 / 290.50 | **47.04 → 59.63 / 103.21** | **−34.7%** | **−75.1%** |
| `256 × 32768` (`both`) | 62.09 / 548.50 | 4.29 → 39.43 / 20.50 | **4.24 → 16.17 / 20.50** | **−59.0%** | **−74.0%** |

In the `split` diagnostic mode, all 5 certificate checks passed (`0` rejections) with median host wait `1.47–3.47 ms` across the 5 calls (`submit_ms` `0.25–0.38 ms`).

### 3. Real Layer 2 Captures Proxy (`layer2-captures.jsonl`)

12 alternating reps after 2 warmup reps on unpacked Layer 2 captures (`m4-layer2-{262144,393216,524288}.npz`). Every trial matched both the archived ground-truth `topk` and reference candidate blocks identically.

| Capture (`R × K`) | `auto` (ms / MiB) | `dense` (ms / MiB) | `block_first` (ms / MiB) | `new` (ms / MiB) | `new` vs `dense` |
|---|---:|---:|---:|---:|---:|
| `m4-layer2-262144.npz` (`256 × 131200`) | 104.74 / 2,188.67 | 19.56 / 74.58 | 58.58 / 19.02 | **11.41 / 31.16** | **−41.6%** |
| `m4-layer2-393216.npz` (`256 × 196736`) | 140.93 / 3,162.06 | 23.70 / 110.58 | 81.71 / 23.02 | **16.24 / 43.18** | **−31.5%** |
| `m4-layer2-524288.npz` (`256 × 262272`) | 200.01 / 4,186.08 | 31.49 / 146.58 | 112.52 / 27.02 | **21.36 / 55.19** | **−32.2%** |

## Reproduction

```bash
export PYTHONPATH=.:scripts
P=.venv/bin/python
"$P" -m pytest -v tests/test_m5_candidates.py
"$P" experiments/m5_gather_alias_ab.py --pairs 24
"$P" experiments/m5_candidates_ab.py --rows 128 --keys 131072 262144 --reps 12 --modes auto dense new split
"$P" experiments/m5_candidates_ab.py --rows 256 --keys 131072 262144 524288 --reps 12 --modes auto dense new split
"$P" experiments/m5_candidates_ab.py --rows 256 --keys 32768 --reps 12 --modes auto dense both
TMPD=$(mktemp -d)
"$P" experiments/unpack_frontier_captures.py "$TMPD/captures"
"$P" experiments/m5_candidates_ab.py \
  --capture "$TMPD/captures/m4-layer2-262144.npz" "$TMPD/captures/m4-layer2-393216.npz" "$TMPD/captures/m4-layer2-524288.npz" \
  --reps 12 --modes auto dense block_first new split
rm -rf "$TMPD"
```
