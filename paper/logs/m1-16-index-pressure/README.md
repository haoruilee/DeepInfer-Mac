# M1 16 GiB: the index opt-ins on a base M1, and two bit-identical fixes

MacBook Pro M1 (MacBookPro17,1, 4P+4E, 8-core GPU), 16 GiB, macOS 15.6.1, MLX 0.33.0, commit `cfabcb3`,
AC power, launched over ssh. December 26 to 28, 2026. Item 12 is the branch rebased onto `4f81793`. Items 1–9 involve no model weights: they are the
Tier 1 harness (`experiments/dosa_captured_ab.py`) on the captured DeepSeek layer-2 index inputs
(256 queries; 131,200 / 196,736 / 262,272 compressed keys for 262K / 393K / 524K tokens), Top-512.

**Memory held.** A loaded DeepSeek-V4.1-Flash is stood in for by incompressible MLX arrays that stay
allocated during the run (`--ballast-gib`). 8.7 GiB is the dense weights (7.6 GiB) plus the smallest
expert cache the planner accepts (1.07 GiB). MLX's recommended working set on this Mac is 10.67 GiB.

Harness numbers are the median of 6 trials in ms, run 1 / run 2; run 2 has the arms in mirrored order.
642 harness rows in all, every Top-512 equal to the capture. Items 7 to 9 add 354 rows with memory free
(`chip-matrix/`), every output equal to its baseline's, and 150 rows on a base M4 (MacBook Pro Mac16,1, 24 GB,
macOS 15.7.9, MLX 0.33.0, December 27; `chip-matrix/m4/`). `tables.md`, the raw JSONL and the scripts cited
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

7. **Every index opt-in of `cfabcb3` on this chip** (`chip-matrix/run*.jsonl`, `tools/chip_matrix.py`). Each
   opt-in against its baseline in one process, 6 trials per arm, two runs with the arms in mirrored order.
   A kernel gated to another chip's device name is reached by answering the device check for that arm only,
   as `paper/logs/r3-eval-20261223/pr26-pr27-timing.jsonl` did for PR #26 and #27 on a base M4. Time is the
   range over 262K / 393K / 524K and both runs. Peak is MLX's peak above the start of the call.

   | opt-in | on the chip it was written for | base M1: time against its baseline | base M1: peak, GiB |
   |---|---|---|---|
   | `DEEPINFER_RADIX_SCAN4=1` (PR #22) | | -5 to +5% (selection alone -17 to -22%) | unchanged |
   | `DEEPINFER_RADIX_BANDS=1` (PR #22) | | -1 to +1% (selection alone -36 to -44%) | unchanged |
   | `DEEPINFER_INDEXER_QUEUE=1` (PR #15) | base M4: 524K peak -52.5% | -2 to +2% | 2.04–4.15 → 0.56–1.35 |
   | `DEEPINFER_BLOCK_PRESCREEN=1` (PR #20) | | -4 to +2% | unchanged |
   | `DEEPINFER_BLOCK_PRESCREEN=recompute` (PR #20) | M4, maintainer: +4.6 / -0.9 / -4.1%, peak -98% | **+29 to +40%** (item 9) | 2.09–4.14 → 0.08 or less |
   | 4-key head sum (PR #21, on by device name) | M1 Max: -4.3 to -9.5% | -2 to +1% | unchanged |
   | `DEEPINFER_M1_PRO_PAIRS=1` (PR #24) | M1 Pro: +3.3 / -0.9%, 524K peak 4.15 → 1.11–1.19 | -4 to +3% | 2.16–4.15 → 0.56–0.69 |
   | `DEEPINFER_M4_MAX_DENSE=1` (PR #26) | M4 Max: -17 to -18% against `block`. Base M4, maintainer: -20% | **-11 to -13%** | 2.16–4.15 → 0.10–0.19 |
   | `DEEPINFER_L20_BLOCK_FIRST=1` (Issue #12) | M4, maintainer: -5 / -11 / -13% | **17 to 21 times slower** (item 8) | 2.14–4.08 → 0.02–0.03 |
   | `DEEPINFER_M4_PRO_GATHER=1` (PR #27) | M4 Pro: -17% | **14 to 18 times slower** (item 8) | unchanged |
   | `DEEPINFER_M5_DENSE=1`, `DEEPINFER_M5_EXACT_TILES=1`, `DEEPINFER_M6_MPP=1` | M5, M6 | do not build on macOS 15.6.1: `MetalPerformancePrimitives.h` not found | |
   | victim cache (Issue #12 #14, on by default, CPU) | M4: 2.39–3.35×. M3 Pro: 1.46–1.56× | 2.53–3.66× faster | |

   The "written for" column is `docs/community_eval_zh.md`, the PR bodies and `paper/logs/r3-eval-20261223/`.
   PR #26's kernel is the fastest exact dense path measured here, at `block`'s peak. PR #21's sum does
   nothing on the base M1. `recompute` is the other opt-in that departs from the M4 record (item 9).

   The exact rows of §4.1 of `docs/hotos2027_story_zh.md` (262,272 keys, 256 queries) on this chip. The peak
   is the larger of the two runs; each row ran beside its own `tiled` baseline, 464–487 ms.

   | path or switch | in §4.1 (M4 unless named): ms, peak MiB | base M1: ms, run 1 / run 2 | base M1: added peak, MiB | base M1 with the options of this change: ms |
   |---|---|---:|---:|---:|
   | `tiled` | 235–244, 4,254 | 464 / 468 | 4,246 | |
   | `block` | 260, 196 | 599 / 598 | 196 | 499 / 498 |
   | PR #22, `DEEPINFER_RADIX_BANDS=1` | 236, 4,254 | 478 / 466 | 4,118 | |
   | PR #15, `DEEPINFER_INDEXER_QUEUE=1` | 287 (control 294), 1,381 | 482 / 476 | 1,380 | |
   | PR #20, `DEEPINFER_BLOCK_PRESCREEN=recompute` | 225 (control 235), 82 | 607 / 608 | 81 | 505 / 506 |
   | L20 block-first, the candidate-source call | M4 Pro: 185 (default 214), +27 | 9573 / 8581 (`tiled` 486 / 472) | 30 | 520 / 508 |
   | PR #26, `DEEPINFER_M4_MAX_DENSE=1` | not in §4.1 | 428 / 415 | 197 | |
   | PR #20 `DEEPINFER_M5_EXACT_TILES=1`, PR #16 `DEEPINFER_M5_DENSE=1` | base M5: 38–39. M5 Pro: 24 | do not build on macOS 15.6.1 | | |

8. **The two reversals of 14 to 21 times are loops left rolled, and one pragma removes them with the same bits.**
   `_l20_block_scores_kernel` (L20 block-first) and `_gather_four_blocks_kernel` (PR #27) keep a 4×4 array of
   `simdgroup_float8x8` accumulators and walk it with `for` loops of four. `_m4_max_dense_kernel` (PR #26)
   keeps the same 16 accumulators, marks those loops `#pragma clang loop unroll(full)`, and is fast here.
   The same pragma on every loop of four in the two kernels, nothing else changed (`tools/unroll_probe.py`,
   the kernels alone, median of 6 trials, ms):

   | kernel | 262K | 524K | bits |
   |---|---:|---:|---|
   | L20 block maxima, as in the repo | 4155 | 8351 | |
   | … loops of four unrolled | 234 | 467 | same |
   | PR #27's four-block scorer, as in the repo | 573 | 587 | |
   | … loops of four unrolled | 28.0 | 27.9 | same |
   | general gathered scorer | 37.4 | 37.3 | same as PR #27's |
   | tile scorer | 233 | 460 | |
   | PR #26's kernel | 195 | 390 | |

   `DEEPINFER_SIMD_UNROLL=1`, off by default, puts the pragma before those loops through a macro that is
   empty without the option. Through the engine's own calls (`chip-matrix/fix*.jsonl`, run 1 / run 2, ms):

   The candidate-source call (token Top-512 and 2,048 candidate blocks), 256 queries:

   | capture | `tiled` | `block` | block-first | block-first + option | option against as is | against `tiled` | against `block` |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | 32K | 36.7 / 37.5 | 38.6 / 38.6 | 616 / 587 | 67.8 / 67.7 | 9.1× / 8.7× | +85% / +81% | +76% / +75% |
   | 262K | 243 / 246 | 303 / 305 | 4453 / 4144 | 275 / 275 | 16.2× / 15.1× | +13% / +12% | -9% / -10% |
   | 393K | 377 / 356 | 452 / 456 | 7821 / 6432 | 393 / 392 | 19.9× / 16.4× | +4% / +10% | -13% / -14% |
   | 524K | 486 / 472 | 602 / 606 | 9573 / 8581 | 520 / 508 | 18.4× / 16.9× | +7% / +8% | -14% / -16% |
   | M4, maintainer's record, 262K / 393K / 524K | 121 / 184 / 244 | 119 / 175 / 232 | 115 / 163 / 213 | | | | |

   2,048 gathered candidate blocks per query (`score_candidate_blocks_topk`, the call of layers 24–36):

   | capture | queries | general scorer | PR #27's kernel | PR #27's kernel + option | option against as is | against the general scorer |
   |---|---:|---:|---:|---:|---:|---:|
   | 32K | 256 | 37.6 / 37.5 | 580 / 569 | 28.4 / 28.4 | 20.4× / 20.1× | -25% / -24% |
   | 262K | 256 | 38.7 / 39.0 | 710 / 555 | 29.4 / 29.9 | 24.2× / 18.6× | -24% / -23% |
   | 393K | 256 | 42.1 / 41.6 | 632 / 578 | 33.7 / 33.1 | 18.7× / 17.4× | -20% / -20% |
   | 524K | 256 | 42.8 / 42.5 | 630 / 578 | 34.2 / 33.9 | 18.4× / 17.1× | -20% / -20% |
   | 393K | 16 | 3.04 / 3.02 | 40.7 / 36.4 | 2.52 / 2.47 | 16.2× / 14.8× | -17% / -18% |

   Every row returns the tokens, blocks and score bits of its baseline. With the option PR #27's kernel is
   20–25% faster than the general scorer on this chip (17% on the M4 Pro it was written for). Block-first
   becomes the lowest-peak exact path, 0.02–0.03 GiB against `block`'s 0.08–0.15, and 9–16% faster than
   `block` from 262K up. It stays 4–13% behind `tiled`: its block-maxima pass takes as long as the tile scorer
   (234 against 233 ms at 262K) and the 2,048 candidate blocks are scored on top (37 ms). At 32K those
   candidates are nearly every key, so the context is scored twice. With 16 queries block-first is not taken,
   as in the maintainer's record. With `DEEPINFER_BLOCK_WIDE_REDUCE=1` as well, block-first takes
   269 / 268, 392 / 384 and 503 / 502 ms.

   **On a base M4 the option changes nothing** (`chip-matrix/m4/`, the same script and patched file, run 1 / run 2, ms):

   | call | capture | as is | with the option | bits |
   |---|---|---:|---:|---|
   | block-first | 262K | 98.5 / 98.5 | 98.6 / 98.7 | same |
   | block-first | 393K | 141 / 141 | 141 / 141 | same |
   | block-first | 524K | 184 / 184 | 184 / 184 | same |
   | PR #27's kernel, 256 queries | 262K | 10.9 / 10.9 | 11.0 / 11.0 | same |
   | PR #27's kernel, 256 queries | 524K | 11.0 / 11.0 | 11.0 / 11.0 | same |
   | PR #27's kernel, 16 queries | 393K | 0.95 / 0.98 | 0.95 / 0.97 | same |

   The kernels alone: block maxima 84.9 → 85.0 ms at 262K and 170 → 170 at 524K, the four-block scorer
   10.3 → 10.3 and 10.4 → 10.4. Every call is within 1% with and without the option, so the pragma costs
   nothing where the unmarked kernels are already fast. That M4 gives the ratios of the maintainer's record:
   block-first -6 / -11 / -13% against `tiled`, PR #27's kernel -16% against the general scorer.
   `DEEPINFER_BLOCK_WIDE_REDUCE=1` on the same M4: `block` 104 → 101, 156 → 152 and 207 → 202 ms (-2 to -3%),
   the gathered call 13.1 → 12.8 ms (-2%), and `block` at 16 queries 12.4 → 12.9 ms (+4%).

   PR #26 also marks its 16-step loop `unroll_count(2)`. The same on these two kernels is a further 2–4% on
   both chips with the same bits (`*_d2` in the probe) and is not in this change.

9. **`recompute` is 29–40% slower than `tiled` here for the same reason as `block`, and the same option takes
   17% off.** `block_prescreen_recompute_topk` is four steps (`tools/recompute_stages.py`, `chip-matrix/stages-*.jsonl`,
   median of 12 trials, ms at 262K / 393K / 524K):

   | step | ms | |
   |---|---:|---|
   | maxima of every 32-key block, over every key | 279 / 419 / 558 | |
   | … without the two BF16 roundings per head | 216 / 324 / 432 | timing only |
   | … without the head reduction | 184 / 275 / 367 | timing only |
   | … with the option | 232 / 348 / 464 | same bits |
   | Top-512 of the maxima | 0.8 / 1.0 / 1.5 | |
   | exact recompute of the 16,896 keys kept per query | 42.4 / 42.6 / 42.8 | |
   | … with the option | 34.7 / 34.8 / 35.1 | same bits |
   | Top-512 of those | 1.6 / 1.8 / 2.1 | |
   | the four steps added | 324 / 464 / 605 | |
   | `recompute`, the whole call | 322 / 462 / 602 | |
   | `block` scorer, for scale | 289 / 434 / 582 | |
   | tile scorer, for scale | 221 / 334 / 453 | |

   The first pass is a block scorer that keeps maxima instead of scores. It reduces the heads on lanes 0–7 with
   the same two BF16 roundings, and that stage is again 34% of the pass and its roundings 23%, the shares of
   item 3. So on this chip `recompute` costs what `block` costs plus 43 ms of recompute. On the M4 `block` is
   within 5% of `tiled`, and `recompute` within 8%.

   `DEEPINFER_BLOCK_WIDE_REDUCE=1` now covers these two kernels as well (`chip-matrix/recompute*.jsonl`,
   the harness, run 1 / run 2, ms):

   | capture | `tiled` | `block` | `block` + option | `recompute` | `recompute` + option | change | `recompute` against `tiled`: as is → option |
   |---|---:|---:|---:|---:|---:|---:|---|
   | 262K | 235 / 234 | 301 / 302 | 252 / 252 | 328 / 329 | 273 / 273 | -17% | +40% → +16% |
   | 393K | 351 / 352 | 451 / 452 | 375 / 375 | 468 / 468 | 389 / 389 | -17% | +33% → +11% |
   | 524K | 464 / 468 | 599 / 598 | 499 / 498 | 607 / 608 | 505 / 506 | -17% | +31% → +9% |
   | 393K, 16 queries | 23.3 / 23.2 | 42.4 / 42.3 | 37.4 / 37.7 | 44.7 / 44.5 | 38.5 / 38.5 | -14% | +92% → +65% |

   Every row returns the Top-512 of `tiled` and of the capture, and the peak does not change (0.05–0.08 GiB).
   With the option `recompute` is level with `block` + option (505 against 499 ms at 524K) for less than half
   its peak (81 against 196 MiB).

   On a base M4 the stage is small (`chip-matrix/m4/stages-262144.jsonl`, 262K): the first pass takes 95.6 ms,
   91.6 without the two roundings and 83.9 without the head reduction, so the reduction is 12% of the pass and
   its roundings 4%, against 34% and 23% on the M1. The option there (`chip-matrix/m4/recompute*.jsonl`, the
   harness, run 1 / run 2, ms):

   | capture | `tiled` | `block` | `block` + option | `recompute` | `recompute` + option | change |
   |---|---:|---:|---:|---:|---:|---:|
   | 262K | 101 / 102 | 102 / 102 | 99.4 / 99.4 | 110 / 110 | 107 / 107 | -3% / -2% |
   | 393K | 154 / 155 | 152 / 152 | 149 / 149 | 157 / 158 | 153 / 153 | -3% |
   | 524K | 206 / 206 | 203 / 203 | 198 / 199 | 205 / 205 | 200 / 200 | -3% |
   | 393K, 16 queries | 10.6 / 10.5 | 12.2 / 12.2 | 12.8 / 12.7 | 11.8 / 11.8 | 12.3 / 12.3 | +5% |

   Same Top-512 in every row. As in `block`, the option gains 2–3% at 256 queries on the M4 and costs 5% at 16.

10. **DeepSeek-V4.1-Flash on the real weights, on this Mac: the engine's own prefill returns the same indices
    and the same logits, and the index stage takes 9–16% less.** December 27 (`deepseek/`). Layers 0–2 of the
    converted checkpoint (layer 2 is the first index layer), this PR's engine files, the repository's
    Markdown as the prompt, fed in 4,096-token chunks as `deepinfer_mac.engine.LLM` feeds it. `ds_index.py`
    wraps `run_flash_indexer` from outside the engine, times every call and hashes the key indices it
    returns; the engine scores each chunk in 16 blocks of 256 queries. Layer 1's Engram
    table is stubbed with zeros, as `scripts/decode_speed.py` stubs it (its 101 GB were not on this Mac), so
    the hidden states are not the full model's; every comparison is the same run with and without the option.

    | prompt, tokens (keys at the end) | `DEEPINFER_DENSE_MODE`, expert cache | scorer the engine reached, launches | layer-2 index stage, s: as is | with the option | change | prefill, s: as is → option | experts read, GB | indices and logits |
    |---|---|---|---|---|---|---|---:|---|
    | 65,536 (32,768) | `block`, 4 GiB | block kernel, 256 | 9.97 / 10.02 | 8.41 / 8.37 | -16% / -16% | 248 / 257 → 247 / 258 | 258 | same bits |
    | 188,416 (94,208) | unset, 9 GiB | tile scorer, 496, then block kernel, 240 | 80.6 / 79.5 | 72.8 / 72.4 | -10% / -9% | 1193 / 1123 → 1144 / 1113 | 723 | same bits |

    Run 2 has the arms in mirrored order. The hash over every index array the stage returned (one Top-512
    per query) is the same with and without the option in all eight runs, and so is the hash of the final
    logits. In the second row nothing is forced: with a 9 GiB expert cache on this 16 GiB Mac the engine's own
    pressure rule sends the last 15 of the 46 chunks, from 126,976 tokens on, to the block kernel. The
    option acts on those 240 launches and takes 7.1–7.8 s off the stage (peak MLX memory 13.2 GiB;
    275–289 MB of swap in use, 15 MB more after the second run and level otherwise).

11. **Why the roundings cost so much on this GPU: a BF16 rounding costs 16–18 times an IEEE-half one here,
    and more than the multiply-add it rounds.** `tools/cast_bench.py` times the rounding alone, without a
    model or the repo: a kernel adds 1,024 rounded products per input value, and the variants differ only
    in the rounding (`cast/`, run 1 / run 2, picoseconds per product at 1,048,576 values).

    | GPU | multiply-add, no rounding | + `static_cast<bfloat>` | + the same rounding in three integer operations | + `static_cast<half>` |
    |---|---|---|---|---|
    | base M1 | 5.9 / 5.9 | 7.5 / 7.4 | 4.2 / 4.2 | 0.47 / 0.42 |
    | base M4 | 3.2 / 3.2 | 0.17 / 0.14 | 1.9 / 1.9 | 0.13 / 0.15 |

    The outputs have the same bits on both GPUs (the `bfloat` and integer columns agree with each other as
    well). On the M4's GPU a BF16 rounding costs what an IEEE-half one costs, a twentieth of the
    multiply-add. On the M1's GPU it costs more than the multiply-add itself and 1.8 times the three
    integer operations that give the same bits, while on the M4 those three operations cost about twelve
    times its cast. So the M4's GPU rounds to BF16 at the price of a native conversion and the M1's does
    not. That is the 23% of the block pass on this M1 against 4% on the M4 (item 9), and it is why
    spreading the roundings over all 32 lanes pays here and not there.

12. **The two options are independent: each changes only the kernels that have its loop, on either chip**
    (December 28, after review; `options/`, `tools/option_matrix.py`). The branch is rebased onto `4f81793`.
    The four-block gather kernel is one factory, `_gather_four_blocks_kernel(partial, unroll)`: `partial` is
    #44's final block of 1–7 keys, `unroll` the pragma of item 8. Six calls on the 262K capture, each through
    the default path and under the four settings of the two options, interleaved; median ms of run 1 / run 2
    (run 2 in mirrored order), and in brackets the change against the same call with neither option.

    Base M1 (6 trials per run):

    | call | queries × keys | default path | neither | `SIMD_UNROLL=1` | `BLOCK_WIDE_REDUCE=1` | both |
    |---|---|---|---|---|---|---|
    | L20 block-first | 256 × 131,200 | 254.72 / 250.60 | 4198.99 / 4192.95 | 274.41 / 274.68 (−93.5%) | 4191.21 / 4190.02 (−0.1%) | 267.23 / 267.09 (−93.6%) |
    | dense `block` | 256 × 131,200 | 244.58 / 240.17 | 302.23 / 304.71 | 303.89 / 303.71 (+0.1%) | 254.09 / 253.72 (−16.3%) | 253.84 / 251.21 (−16.8%) |
    | `recompute` | 256 × 131,200 | 242.70 / 235.75 | 323.25 / 324.48 | 324.55 / 324.47 (+0.2%) | 269.39 / 269.43 (−16.8%) | 269.41 / 268.67 (−16.9%) |
    | gather, general scorer | 256 × 131,200 | 73.83 / 73.84 | 73.86 / 73.87 | 73.85 / 73.86 (0.0%) | 61.66 / 61.67 (−16.5%) | 61.66 / 61.67 (−16.5%) |
    | gather, four-block scorer | 256 × 131,200 | 73.89 / 73.86 | 1119.32 / 1128.65 | 56.14 / 56.11 (−95.0%) | 1120.63 / 1129.97 (+0.1%) | 56.09 / 56.18 (−95.0%) |
    | gather, four-block scorer, 5-key final block | 8 × 131,197 | 4.10 / 4.21 | 34.43 / 36.05 | 2.31 / 2.54 (−93.1%) | 35.10 / 35.74 (+0.5%) | 2.25 / 2.50 (−93.3%) |

    Base M4 (8 trials per run):

    | call | queries × keys | default path | neither | `SIMD_UNROLL=1` | `BLOCK_WIDE_REDUCE=1` | both |
    |---|---|---|---|---|---|---|
    | L20 block-first | 256 × 131,200 | 103.69 / 103.88 | 98.56 / 98.66 | 98.62 / 98.66 (0.0%) | 98.16 / 98.55 (−0.3%) | 98.34 / 98.55 (−0.2%) |
    | dense `block` | 256 × 131,200 | 103.46 / 103.72 | 104.13 / 103.76 | 103.83 / 103.80 (−0.1%) | 101.65 / 101.78 (−2.1%) | 101.93 / 101.75 (−2.0%) |
    | `recompute` | 256 × 131,200 | 102.65 / 102.51 | 110.52 / 110.46 | 110.45 / 110.28 (−0.1%) | 107.66 / 107.89 (−2.5%) | 107.54 / 107.72 (−2.6%) |
    | gather, general scorer | 256 × 131,200 | 25.22 / 25.18 | 25.27 / 25.22 | 25.25 / 25.27 (+0.1%) | 24.69 / 24.53 (−2.5%) | 24.72 / 24.62 (−2.3%) |
    | gather, four-block scorer | 256 × 131,200 | 25.21 / 25.30 | 20.86 / 20.90 | 20.89 / 20.85 (−0.1%) | 20.87 / 20.91 (0.0%) | 20.93 / 20.87 (+0.1%) |
    | gather, four-block scorer, 5-key final block | 8 × 131,197 | 1.24 / 1.26 | 0.96 / 0.96 | 0.97 / 1.00 (+2.0%) | 0.96 / 0.98 (+0.5%) | 0.99 / 0.96 (+1.2%) |

    The default path is `tiled` for the first three calls and the general gather scorer for the last three;
    the four-block rows answer the device check as an M4 Pro with `DEEPINFER_M4_PRO_GATHER=1` (PR #27) and,
    in the final-block row, as an M4 with `DEEPINFER_M4_GATHER=1` (#44). Every output equals the default
    path's: 6 calls × 5 settings × 2 runs on each Mac. `SIMD_UNROLL=1` builds a different
    kernel only where the rolled loop is (`l20_block_scores`, `gather_four_blocks` with and without the
    final-block path) and `BLOCK_WIDE_REDUCE=1` only where the head reduction is (`score_blocks`,
    `score_max32_blocks`, `refine_prescreen_32`); `options/tables.md` lists the kernels each setting built.
    Each option moves its own rows by the same amount with the other set or unset, and leaves the other rows
    within 0.5% (2% on the 1 ms call of the M4). On the M1 the unroll takes 93–95% off the two kernels it
    touches and the wide reduction 16–17% off the three it touches; on the M4 the unroll changes nothing and
    the wide reduction takes 2.0–2.6% off.

## Conditions

- Measured on one base M1 and, for the options, one base M4. In items 1–9 the memory a loaded model would
  hold is MLX ballast and nothing reads the SSD; item 10 is DeepSeek-V4.1-Flash itself, layers 0–2 on its
  real weights with the experts read from the SSD.
- The M4 column of the first tables is the maintainer's record at `f850893`, possibly with another MLX
  version.
- The option is off by default: on a base M4 the 32-lane form takes 2–3% off at 256 queries and adds 4–5%
  at 16 (items 8 and 9). `tools/block_stages.py` gives the rows of the two tables of items 3 and 4 in about
  40 s per capture, `tools/cast_bench.py` the row of item 11 in under a minute.
- Items 8 and 11 time the kernels; the code the Metal compiler emits was not disassembled. The M4 ran with
  3.9–4.2 GB of swap in use and a load average of 1.0–3.0.
- Item 7 is one layer's captures with memory free. The three kernels that need `MetalPerformancePrimitives.h`
  do not build on this macOS, so their rows are empty.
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
- `chip-matrix/`: items 7 and 8. `run1.jsonl` and `run2.jsonl` are the unmodified engine at `cfabcb3`,
  `fix1.jsonl` and `fix2.jsonl` the patched `flash_indexer_mlx.py` of this change (SHA-1 prefix `6611c8c6461e`),
  `probe-*.jsonl` the kernels alone, `victim.jsonl` the victim-cache replay, `tables.md` every table.
  `m4/` is the two `fix` runs and the probe on a base M4 (`tools/chip-matrix-m4.sh`), and item 9's runs there
  (`tools/chip-matrix-m4-recompute.sh`).
  `recompute*.jsonl` and `stages-*.jsonl` are item 9, with the patched file as it is now (SHA-1 prefix `c7b4d9a4289f`).
- `options/`: item 12. `m1/` and `m4/` hold `run1.jsonl`, `run2.jsonl` and `run.log` (commit `f99a0a4`, the rebased
  head before this item was written); `tables.md` is `tools/option_tables.py options/m1 options/m4`.
- `deepseek/`: item 10. `ix65.*`, `ix188.*` and `ix188b.*` are the chains (`m1ix.sh`), `ds_index.py` the wrapper, `tables.py` prints `tables.md`.
- `cast/`: item 11, two runs per Mac of `tools/cast_bench.py --n 1048576 --k 1024`; `tables.py` prints `tables.md`.
- `tools/`: `block_stages.py` times the kernel's stages and its three callers, `index_modes.py` wraps the
  harness's `measure()` (held memory, extra modes, one JSON line per capture and mode), `index_parts.py`
  times scoring and selection apart, `chip_matrix.py` runs every opt-in against its baseline,
  `unroll_probe.py` times the two kernels with and without the pragma, `cast_bench.py` the cost of one rounding, `recompute_stages.py` the steps of
  `recompute`, `chip_tables.py` prints
  `chip-matrix/tables.md`, and the shell scripts are the arms as they ran.
