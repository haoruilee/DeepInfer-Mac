# M1 16 GiB: why the indexer's pressure fallback (`block`) costs more on the base M1, and a bit-identical fix

MacBook Pro M1 (MacBookPro17,1, 4P+4E, 8-core GPU), 16 GiB, macOS 15.6.1, MLX 0.33.0, commit `cfabcb3`,
AC power, launched over ssh. December 26, 2026. One machine. No model weights are involved: this is the
Tier 1 harness (`experiments/dosa_captured_ab.py`) on the captured DeepSeek layer-2 index inputs
(256 queries; 131,200 / 196,736 / 262,272 compressed keys for 262K / 393K / 524K tokens), Top-512.

**Memory held.** A loaded DeepSeek-V4.1-Flash is stood in for by incompressible MLX arrays that stay
allocated during the run (`--ballast-gib`). 8.7 GiB is the dense weights (7.6 GiB) plus the smallest
expert cache the planner accepts (1.07 GiB). MLX's recommended working set on this Mac is 10.67 GiB.

Harness numbers are the median of 6 trials in ms, run 1 / run 2; run 2 has the arms in mirrored order.
642 harness rows in all, every Top-512 equal to the capture. `tables.md`, the raw JSONL and the scripts cited
below are on the fork branch
[`index-pressure-data`](https://github.com/kangtegong/DeepInfer-Mac/tree/index-pressure-data/paper/logs/m1-16-index-pressure).

## Finding

1. **`block` costs 16–31% over `tiled` here, 4–5% on the M4.** That is the
   range over the 30 pairs of runs in this log that have both with memory free. The M4 rows are
   the maintainer's record, `paper/logs/optimization-roadmap-20261221/item01-dosa-captured-f850893.jsonl`.
   `chunked` is slower than `block` on the M4 and 15–20% faster than `block` here, so the order of the
   two low-peak paths is reversed between the chips.

   | capture | chip | `tiled` ms | `block` ms | `chunked` (4096 keys) ms | `block` / `tiled` | `chunked` / `block` |
   |---|---|---:|---:|---:|---:|---:|
   | 262K | M4, maintainer's record | 121.0 | 126.5 | 139.8 | 1.05 | 1.11 |
   | 262K | base M1, run 1 / run 2 | 250 / 236 | 303 / 302 | 258 / 247 | 1.21 / 1.28 | 0.85 / 0.82 |
   | 393K | M4, maintainer's record | 184.7 | 194.1 | 206.5 | 1.05 | 1.06 |
   | 393K | base M1, run 1 / run 2 | 375 / 352 | 452 / 450 | 377 / 366 | 1.21 / 1.28 | 0.83 / 0.81 |
   | 524K | M4, maintainer's record | 248.7 | 259.7 | 272.7 | 1.04 | 1.05 |
   | 524K | base M1, run 1 / run 2 | 501 / 466 | 602 / 599 | 499 / 477 | 1.20 / 1.28 | 0.83 / 0.80 |

2. **The pressure rule picks `block`.** `auto` takes `block` when active memory plus the score estimate
   exceeds the recommended working set. With 8.7 GiB held that is every 256-query slab at 262K and 393K.
   A 524K context is scored as four 64-query slabs, which stay on `tiled` until 9.6 GiB is held.
   `block` itself does not care how much memory is held: 298–304 ms at 262K in every run of this
   log without the option, from 0 to 10 GiB.

   262K capture (131,200 keys):

   | memory held, GiB | `chunked`, 8192 keys | `chunked`, 4096 keys | `block` | engine default | path of engine default | swap in use after, MB |
   |---:|---:|---:|---:|---:|---|---:|
   | 0 | 238 / 235 | 258 / 247 | 303 / 302 | 237 / 230 | tiled | 717 / 589 |
   | 0, no high-peak mode in the mix | 234 / 232 | 241 / 235 | 302 / 302 |  |  | 717 / 597 |
   | 0, helper thread sleeping 20 µs |  | 251 / 251 | 296 / 296 | 225 / 227 | tiled | 677 / 661 |
   | 4 | 237 / 232 | 237 / 235 | 301 / 301 |  |  | 717 / 597 |
   | 7 | 242 / 235 | 260 / 256 | 303 / 303 | 242 / 237 | tiled | 717 / 597 |
   | 8.7 | 235 / 235 | 235 / 235 | 301 / 301 | 302 / 302 | block | 717 / 597 |
   | 8.7, helper thread sleeping 20 µs | 224 / 225 | 230 / 229 | 295 / 295 | 295 / 295 | block | 661 / 661 |
   | 9.2 | 231 / 230 | 235 / 235 | 301 / 301 | 301 / 301 | block | 709 / 645 |
   | 9.6 | 236 / 236 | 253 / 252 | 301 / 300 | 302 / 302 | block | 701 / 653 |

   393K capture (196,736 keys):

   | memory held, GiB | `chunked`, 8192 keys | `chunked`, 4096 keys | `block` | engine default | path of engine default | swap in use after, MB |
   |---:|---:|---:|---:|---:|---|---:|
   | 0 | 365 / 346 | 377 / 366 | 452 / 450 | 373 / 344 | tiled | 717 / 589 |
   | 0, no high-peak mode in the mix | 347 / 344 | 355 / 349 | 450 / 448 |  |  | 717 / 597 |
   | 0, helper thread sleeping 20 µs |  | 379 / 379 | 443 / 444 | 344 / 342 | tiled | 677 / 661 |
   | 4 | 353 / 344 | 356 / 348 | 449 / 447 |  |  | 717 / 597 |
   | 7 | 365 / 348 | 394 / 380 | 452 / 450 | 364 / 347 | tiled | 717 / 597 |
   | 8.7 | 345 / 345 | 350 / 349 | 448 / 447 | 451 / 451 | block | 717 / 597 |
   | 8.7, helper thread sleeping 20 µs | 337 / 335 | 343 / 343 | 441 / 441 | 442 / 442 | block | 661 / 661 |
   | 9.2 | 346 / 345 | 349 / 350 | 448 / 448 | 448 / 449 | block | 709 / 645 |
   | 9.6 | 351 / 352 | 381 / 379 | 448 / 449 | 447 / 451 | block | 677 / 645 |

   524K capture (262,272 keys):

   | memory held, GiB | `chunked`, 8192 keys | `chunked`, 4096 keys | `block` | engine default | path of engine default | swap in use after, MB |
   |---:|---:|---:|---:|---:|---|---:|
   | 0 | 484 / 459 | 499 / 477 | 602 / 599 | 497 / 460 | tiled | 717 / 589 |
   | 0, no high-peak mode in the mix | 460 / 451 | 473 / 458 | 597 / 596 |  |  | 717 / 589 |
   | 0, helper thread sleeping 20 µs |  | 505 / 511 | 591 / 592 | 461 / 469 | tiled | 677 / 653 |
   | 4 | 462 / 452 | 463 / 457 | 597 / 596 |  |  | 717 / 597 |
   | 7 | 498 / 460 | 522 / 497 | 602 / 599 | 509 / 475 | tiled ×2 | 717 / 597 |
   | 8.7 | 456 / 455 | 458 / 458 | 595 / 596 | 467 / 466 | tiled ×4 | 709 / 597 |
   | 8.7, helper thread sleeping 20 µs | 450 / 451 | 455 / 455 | 589 / 589 | 460 / 460 | tiled ×4 | 661 / 661 |
   | 9.2 | 457 / 460 | 470 / 471 | 597 / 596 | 471 / 474 | tiled ×4 | 709 / 645 |
   | 9.6 | 463 / 463 | 497 / 497 | 597 / 596 | 605 / 597 | block ×4 | 677 / 645 |

3. **The cause is one stage of the block kernel: its BF16 roundings run in 32 iterations on 8 of a SIMD
   group's 32 lanes.** `_score_blocks_kernel` works in SIMD groups of 32 lanes. All 32 compute the
   head × key dot products of a block of 8 keys. Then lanes 0–7 take one key each and loop over the
   32 heads (round the dot product to BF16, ReLU, multiply by the head weight, round to BF16, add),
   and lanes 8–31 have nothing to do. `tools/block_stages.py` compiles timing-only variants of the
   repo's kernel source with one stage removed or simplified:

   | kernel | 262K, ms | 393K, ms | 524K, ms | of the `block` scorer's time | scores bit-identical to `block` |
   |---|---:|---:|---:|---:|---|
   | `block` scorer as in the repo | 288.0 | 431.6 | 575.3 | 100% |  |
   | … its head reduction without the two BF16 roundings per head | 221.8 | 332.6 | 442.9 | 77% | no (timing only) |
   | … without the head reduction | 190.2 | 284.9 | 379.7 | 66% | no (timing only) |
   | … without the matrix products | 86.5 | 129.4 | 172.3 | 30% | no (timing only) |
   | … on IEEE half inputs instead of BF16 | 211.1 | 316.3 | 425.0 | 73% | no (timing only) |
   | … the two roundings done on the float's bits | 268.0 | 401.7 | 535.3 | 93% | yes |
   | `block` scorer with `DEEPINFER_BLOCK_WIDE_REDUCE=1` | 237.8 | 356.3 | 475.1 | 83% | yes |
   | tile scorer (the one of `tiled`) | 229.1 | 346.3 | 469.8 | 80% | yes |

   The tile scorer's trials alternate with its place in the mix (it allocates its scratch anew, the block kernel has none):

   - 262K: 217 to 272 ms over 12 trials, the faster half at 217; `block` with the option 238 to 239
   - 393K: 334 to 357 ms over 12 trials, the faster half at 342; `block` with the option 356 to 357
   - 524K: 437 to 494 ms over 12 trials, the faster half at 455; `block` with the option 474 to 476

   - The head reduction is 34% of the kernel, and its two roundings per head alone are
     23%. Without them the kernel takes the tile scorer's time: they are the gap of item 1.
   - It is the BF16 conversion that is slow on this GPU. The same rounding written as three integer
     operations on the float's bits returns the same bits 7% sooner, and the whole kernel on
     IEEE half, with the same two casts per head, is 26–27% faster.
   - It is not selection (Top-512 of a finished score matrix takes 7–20 ms, `sweep-2/parts-r*.jsonl`),
     not the memory held (item 2), and not the CPU clock: a helper thread that keeps a performance core
     awake, the remedy for streamed decode on this Mac (`m1-16-clock-idle-gap`), moves `block` by 1–2%.

4. **The fix: do the roundings on all 32 lanes. Same bits, 17% less time.** With
   `DEEPINFER_BLOCK_WIDE_REDUCE=1` every lane rounds 8 of the block's 256 (head, key) terms in place,
   in 8 iterations, and lanes 0–7 then add the 32 finished terms of their key in the same head order.
   Each term goes through the same operations and the additions keep their order, so the scores are
   bit-identical. A SIMD group runs its lanes in lockstep, so the roundings should now cost a quarter
   of what they did. That predicts 238.3 / 357.3 / 476.0 ms for the three captures (the row without roundings plus
   a quarter of their cost), and the kernel measures 237.8 / 356.3 / 475.1 ms.

   The kernel has three callers, and the one option covers them:

   | caller of the kernel | capture | as in the repo, ms | with the option, ms | change | same bits |
   |---|---|---:|---:|---:|---|
   | 256 queries, every key (pressure fallback, `DEEPINFER_DENSE_MODE=block`) | 262K | 288.0 | 237.8 | -17.5% | yes |
   | 256 queries, every key (pressure fallback, `DEEPINFER_DENSE_MODE=block`) | 393K | 431.6 | 356.3 | -17.4% | yes |
   | 256 queries, every key (pressure fallback, `DEEPINFER_DENSE_MODE=block`) | 524K | 575.3 | 475.1 | -17.4% | yes |
   | 256 queries, 2048 gathered candidate blocks each, random ids (the call of layers 24–36) | 262K | 37.5 | 31.3 (31.1–45.1) | -16.5% | yes |
   | 256 queries, 2048 gathered candidate blocks each, random ids (the call of layers 24–36) | 393K | 38.2 | 31.9 | -16.4% | yes |
   | 256 queries, 2048 gathered candidate blocks each, random ids (the call of layers 24–36) | 524K | 38.5 (37.6–39.9) | 32.0 (31.5–33.5) | -16.7% | yes |
   | 1 query, every key (a decode step over a long context) | 262K | 1.8 (1.5–2.2) | 1.6 (1.4–1.8) | -11.9% | yes |
   | 1 query, every key (a decode step over a long context) | 393K | 2.7 (2.3–3.0) | 2.2 (2.0–2.6) | -18.7% | yes |
   | 1 query, every key (a decode step over a long context) | 524K | 3.2 (2.7–3.6) | 2.7 (2.5–3.0) | -15.3% | yes |

   The one-query call takes 2–3 ms and its trials overlap, so only its direction is resolved. DoSA++
   reaches this kernel only through its exact fallback, which no group took on these captures:
   76 / 91 / 101 → 77 / 91 / 100 ms with the option (`dosa-pp/`). With the option
   `block` ends 6–9% over `tiled` with memory free (`wide-mix/free`), down from 27–30% in
   the same runs.

   Engine default under held memory, one path per process. The option changes no path and no peak:

   MLX buffer cache limit 0.5 GiB (the harness's setting):

   | capture | memory held, GiB | path (same with the option) | engine default, ms | with the option, ms | change | peak above held, GiB: default → option |
   |---|---:|---|---:|---:|---:|---|
   | 262K | 0 | tiled | 230 / 230 | 232 / 230 | +1% | 2.16 → 2.16 |
   | 262K | 8.7 | block | 299 / 298 | 249 / 249 | -17% | 0.10 → 0.10 |
   | 262K | 9.2 | block | 300 / 299 | 248 / 249 | -17% | 0.10 → 0.10 |
   | 262K | 9.6 | block | 299 / 299 | 249 / 250 | -17% | 0.10 → 0.10 |
   | 262K | 10 | block | 299 / 299 | 249 / 249 | -17% | 0.10 → 0.10 |
   | 393K | 0 | tiled | 351 / 345 | 345 / 348 | -1% | 3.14 → 3.14 |
   | 393K | 8.7 | block | 445 / 445 | 370 / 370 | -17% | 0.14 → 0.14 |
   | 393K | 9.2 | block | 446 / 445 | 371 / 370 | -17% | 0.14 → 0.14 |
   | 393K | 9.6 | block | 446 / 446 | 370 / 371 | -17% | 0.14 → 0.14 |
   | 393K | 10 | block | 451 / 450 | 376 / 375 | -17% | 0.14 → 0.14 |
   | 524K | 0 | tiled | 463 / 459 | 461 / 460 | -0% | 4.15 → 4.15 |
   | 524K | 8.7 | tiled ×4 | 465 / 460 | 460 / 460 | -0% | 1.53 → 1.53 |
   | 524K | 9.2 | tiled ×4 | 471 / 470 | 470 / 470 | -0% | 1.53 → 1.53 |
   | 524K | 9.6 | block ×4 | 596 / 595 | 492 / 493 | -17% | 0.19 → 0.19 |
   | 524K | 10 | block ×4 | 595 / 595 | 493 / 495 | -17% | 0.19 → 0.19 |

   MLX buffer cache limit 1 GiB (the engine's setting):

   | capture | memory held, GiB | path (same with the option) | engine default, ms | with the option, ms | change | peak above held, GiB: default → option |
   |---|---:|---|---:|---:|---:|---|
   | 262K | 8.7 | block | 299 / 300 | 249 / 248 | -17% | 0.10 → 0.10 |
   | 262K | 9.2 | block | 298 / 299 | 249 / 248 | -17% | 0.10 → 0.10 |
   | 262K | 9.6 | block | 299 / 299 | 249 / 249 | -17% | 0.10 → 0.10 |
   | 393K | 8.7 | block | 446 / 445 | 370 / 370 | -17% | 0.14 → 0.14 |
   | 393K | 9.2 | block | 447 / 445 | 371 / 370 | -17% | 0.14 → 0.14 |
   | 393K | 9.6 | block | 445 / 446 | 370 / 370 | -17% | 0.14 → 0.14 |
   | 524K | 8.7 | tiled ×4 | 457 / 458 | 457 / 458 | -0% | 1.53 → 1.53 |
   | 524K | 9.2 | tiled ×4 | 474 / 469 | 469 / 483 | +1% | 1.53 → 1.53 |
   | 524K | 9.6 | block ×4 | 595 / 593 | 493 / 494 | -17% | 0.19 → 0.19 |

   The same with the paths interleaved in one process, as the harness normally runs them:

   262K capture (131,200 keys):

   | memory held, GiB | `tiled` | `block` | `block` + option | `chunked`, 8192 keys | engine default | engine default + option | path of engine default | swap in use after, MB |
   |---:|---:|---:|---:|---:|---:|---:|---|---:|
   | 0 | 230 / 235 | 302 / 302 | 252 / 252 |  | 231 / 234 | 229 / 234 | tiled | 525 / 722 |
   | 8.7 |  | 298 / 299 | 251 / 250 | 230 / 231 | 301 / 301 | 249 / 249 | block | 1378 / 730 |
   | 9.2 |  | 299 / 299 | 251 / 251 | 230 / 230 | 301 / 301 | 248 / 249 | block | 1800 / 786 |
   | 9.6 |  | 299 / 299 | 249 / 251 | 233 / 231 | 299 / 298 | 249 / 249 | block | 1914 / 794 |
   | 10 |  | 298 / 299 | 249 / 249 |  | 299 / 300 | 249 / 249 | block | 2043 / 794 |

   393K capture (196,736 keys):

   | memory held, GiB | `tiled` | `block` | `block` + option | `chunked`, 8192 keys | engine default | engine default + option | path of engine default | swap in use after, MB |
   |---:|---:|---:|---:|---:|---:|---:|---|---:|
   | 0 | 347 / 353 | 449 / 450 | 374 / 374 |  | 350 / 359 | 346 / 353 | tiled | 525 / 722 |
   | 8.7 |  | 446 / 445 | 372 / 372 | 343 / 340 | 448 / 448 | 370 / 370 | block | 1412 / 730 |
   | 9.2 |  | 446 / 446 | 373 / 373 | 348 / 344 | 449 / 448 | 369 / 370 | block | 2103 / 786 |
   | 9.6 |  | 445 / 445 | 372 / 370 | 349 / 349 | 448 / 446 | 370 / 369 | block | 2200 / 794 |
   | 10 |  | 451 / 451 | 375 / 375 |  | 451 / 451 | 375 / 376 | block | 2043 / 794 |

   524K capture (262,272 keys):

   | memory held, GiB | `tiled` | `block` | `block` + option | `chunked`, 8192 keys | engine default | engine default + option | path of engine default | swap in use after, MB |
   |---:|---:|---:|---:|---:|---:|---:|---|---:|
   | 0 | 467 / 476 | 598 / 598 | 499 / 498 |  | 469 / 475 | 462 / 471 | tiled | 525 / 722 |
   | 8.7 |  | 593 / 592 | 496 / 497 | 454 / 454 | 465 / 463 | 461 / 458 | tiled ×4 | 1870 / 730 |
   | 9.2 |  | 593 / 593 | 495 / 495 | 459 / 456 | 477 / 470 | 469 / 466 | tiled ×4 | 2489 / 770 |
   | 9.6 |  | 593 / 593 | 496 / 494 | 460 / 462 | 596 / 600 | 492 / 492 | block ×4 | 2346 / 794 |
   | 10 |  | 598 / 601 | 500 / 500 |  | 596 / 596 | 493 / 494 | block ×4 | 2035 / 794 |

Trial by trial, with the option against without (faster in n of 12 trials, mean change):

- 0 GiB held, `block`: 262K: 12/12, -17%, 393K: 12/12, -17%, 524K: 12/12, -17%
- 8.7 GiB held, `block`: 262K: 12/12, -16%, 393K: 12/12, -16%, 524K: 12/12, -16%
- 9.2 GiB held, `block`: 262K: 12/12, -16%, 393K: 12/12, -16%, 524K: 12/12, -16%
- 9.6 GiB held, `block`: 262K: 12/12, -16%, 393K: 12/12, -16%, 524K: 12/12, -16%
- 10 GiB held, `block`: 262K: 12/12, -17%, 393K: 12/12, -17%, 524K: 12/12, -17%

5. **The other exact paths on this chip** (unmodified engine). `DEEPINFER_INDEXER_QUEUE=1` (PR #15) and
   `DEEPINFER_RADIX_BANDS=1` (PR #22) are both within 3% of `tiled` with memory free. The queue yields to
   the pressure rule by design, so under pressure it is `block`. `chunked` with 8192-key chunks stays 6–9% ahead of `block` with the
   option under 8.7–9.6 GiB held (230 against 250 ms at 262K, `wide-mix/`), for 0.86–1.09 GiB above
   the held memory against 0.10–0.19. Pair-wise tiles (PR #24's path, its device check answered as
   `Apple M1 Pro`, `sweep-2/`) are level with `tiled` for 0.60–0.69 GiB, measured with memory free.

   262K capture (131,200 keys):

   | memory held, GiB | `tiled` | `tiled` + `DEEPINFER_RADIX_BANDS=1` | `DEEPINFER_INDEXER_QUEUE=1` | `block` | path of `DEEPINFER_INDEXER_QUEUE=1` | swap in use after, MB |
   |---:|---:|---:|---:|---:|---|---:|
   | 0 | 246 / 247 | 246 / 245 | 238 / 241 | 303 / 303 | queued | 697 / 697 |
   | 9.2 |  |  | 300 / 299 | 301 / 300 | block | 697 / 697 |

   393K capture (196,736 keys):

   | memory held, GiB | `tiled` | `tiled` + `DEEPINFER_RADIX_BANDS=1` | `DEEPINFER_INDEXER_QUEUE=1` | `block` | path of `DEEPINFER_INDEXER_QUEUE=1` | swap in use after, MB |
   |---:|---:|---:|---:|---:|---|---:|
   | 0 | 391 / 376 | 378 / 366 | 380 / 370 | 452 / 451 | queued | 697 / 697 |
   | 9.2 |  |  | 447 / 447 | 447 / 447 | block | 697 / 697 |

   524K capture (262,272 keys):

   | memory held, GiB | `tiled` | `tiled` + `DEEPINFER_RADIX_BANDS=1` | `DEEPINFER_INDEXER_QUEUE=1` | `block` | path of `DEEPINFER_INDEXER_QUEUE=1` | swap in use after, MB |
   |---:|---:|---:|---:|---:|---|---:|
   | 0 | 502 / 489 | 488 / 495 | 489 / 482 | 601 / 601 | queued | 697 / 697 |
   | 9.2 |  |  | 594 / 595 | 593 / 594 | block | 697 / 697 |

6. **Seen on the way: the rule's estimate is low for `tiled` on the four-slab case.** For a 64-query,
   262,272-key slab the rule counts 1.03 GiB. The engine default's `tiled ×4` at 524K measures 1.53 GiB
   above the held memory (`block ×4`: 0.19). With 9.2 GiB held the rule therefore stays on `tiled` and
   MLX's active memory peaks at 10.73 GiB against the 10.67 GiB recommended working set.
   Swap in use grew during that capture in 3 of the 8 one-path processes that ran it with 9.2 GiB held
   (591 → 1451, 686 → 1479 and 710 → 1535 MB) and in 1 of the 8 with 8.7 GiB held (1229 → 1849 MB).

## Limits

- The held memory is MLX ballast, not a loaded model. Nothing reads the SSD during these runs, and the
  page cache of a 338 GiB checkpoint is absent. DeepSeek-V4.1-Flash itself has not been run on this Mac
  (it needs 340 GB of disk).
- One Mac, and one layer's captured inputs at 256 queries. The M4 column is the maintainer's record at
  `f850893`, possibly with another MLX version.
- The stages are measured on this GPU only. The M4 record shows `block` 4–5% over `tiled`; how the
  stages divide there, and what the 32-lane form does on other chips, is not measured, so the option is
  off by default. `tools/block_stages.py` gives the rows of the two tables of items 3 and 4 in about
  40 s per capture.
- Why BF16 conversion is slow on this GPU is not established. The measurement shows only that integer
  rounding and IEEE half are faster.
- In `stages/` the tile scorer's trials alternate between two levels with its place in the mix (`tables.md`
  has the ranges), so its median there is not a clean number. The harness rows (`tiled`) are the ones to
  quote for it.
- Swap in use grew during 12 captures of this log (`tables.md` lists each with the paths that ran
  in it). None of that depends on the option, which changes no path and no peak. In the
  one-path-per-process runs it grew in 4 of the 16 processes that scored 524K as `tiled ×4` (item 6), and
  once with 10 GiB held while only `block` ran: that level is past what this Mac holds without swapping,
  whichever path scores. In the interleaved runs it grew only in captures that include `chunked`
  (0.9–1.1 GiB of scratch): in run 1 of `wide-mix/` with 8.7–9.6 GiB held, and once in `sweep-1/`.

## Files

On the data branch, not in this PR:

- `make_tables.py` prints every table (`tables.md`) from the JSONL files.
- `sweep-1/`, `sweep-2/`, `other-opt-ins/`: the unmodified engine at `cfabcb3`.
  `sweep-2/parts-r*.jsonl` is the split of scoring and selection. "tiles in pairs" in `sweep-2/` is
  PR #24's path with its device check answered as `Apple M1 Pro`.
- `stages/`, `wide-solo/`, `wide-mix/`, `dosa-pp/`: `cfabcb3` with the patched `flash_indexer_mlx.py` of
  this change (SHA-1 prefix `6bededc822e3` in every header line). `wide.log` is the run log of the first three.
  `dosa-pp/` is `index_modes.py` with `--mode dosa_pp --mode dosa_pp+wide`, the two swapped in run 2.
  File names in `wide-solo/` are `c<cache limit>-h<GiB held>-<mode>-r<run>`.
- `tools/`: `block_stages.py` times the kernel's stages and its three callers, `index_modes.py` wraps the
  harness's `measure()` (held memory, extra modes, one JSON line per capture and mode), `index_parts.py`
  times scoring and selection apart, and the shell scripts are the arms as they ran.
