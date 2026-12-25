# Tables of this log, printed by `make_tables.py` from the JSONL files

Median ms over 6 trials per run, run 1 / run 2 (run 2 has the arms in mirrored order).

## Checks

- `sweep-1/`: 132 rows, Top-512 not equal to the capture or to the first path: none; swap in use 520 to 893 MB
- `sweep-2/`: 234 rows, Top-512 not equal to the capture or to the first path: none; swap in use 589 to 717 MB
- `wide-solo/`: 96 rows, Top-512 not equal to the capture or to the first path: none; swap in use 569 to 2029 MB
- `wide-mix/`: 144 rows, Top-512 not equal to the capture or to the first path: none; swap in use 525 to 2489 MB
- `other-opt-ins/`: 36 rows, Top-512 not equal to the capture or to the first path: none; swap in use 697 to 705 MB

Captures during which swap in use grew by more than 16 MB, with every path that ran in that capture:

- `sweep-1/held96-r1.jsonl`, 9.6 GiB held, 524K: 520 → 893 MB; block, block_prescreen_recompute, chunked_flat, block ×4
- `wide-solo/c0.5-h10.0-default-r1.jsonl`, 10 GiB held, 262K: 959 → 1101 MB; block
- `wide-solo/c0.5-h8.7-default-r1.jsonl`, 8.7 GiB held, 524K: 1229 → 1849 MB; tiled ×4
- `wide-solo/c0.5-h9.2-default_wide-r1.jsonl`, 9.2 GiB held, 524K: 591 → 1451 MB; tiled ×4
- `wide-solo/c1.0-h9.2-default-r2.jsonl`, 9.2 GiB held, 524K: 686 → 1479 MB; tiled ×4
- `wide-solo/c1.0-h9.2-default_wide-r2.jsonl`, 9.2 GiB held, 524K: 710 → 1535 MB; tiled ×4
- `wide-mix/held87-r1.jsonl`, 8.7 GiB held, 393K: 1378 → 1412 MB; block, chunked_flat
- `wide-mix/held87-r1.jsonl`, 8.7 GiB held, 524K: 1412 → 1870 MB; block, chunked_flat, tiled ×4
- `wide-mix/held92-r1.jsonl`, 9.2 GiB held, 393K: 1800 → 2103 MB; block, chunked_flat
- `wide-mix/held92-r1.jsonl`, 9.2 GiB held, 524K: 2103 → 2489 MB; block, chunked_flat, tiled ×4
- `wide-mix/held96-r1.jsonl`, 9.6 GiB held, 393K: 1914 → 2200 MB; block, chunked_flat
- `wide-mix/held96-r1.jsonl`, 9.6 GiB held, 524K: 2200 → 2346 MB; block, chunked_flat, block ×4

## M4 and base M1, memory free

| capture | chip | `tiled` ms | `block` ms | `chunked` (4096 keys) ms | `block` / `tiled` | `chunked` / `block` |
|---|---|---:|---:|---:|---:|---:|
| 262K | M4, maintainer's record | 121.0 | 126.5 | 139.8 | 1.05 | 1.11 |
| 262K | base M1, run 1 / run 2 | 250 / 236 | 303 / 302 | 258 / 247 | 1.21 / 1.28 | 0.85 / 0.82 |
| 393K | M4, maintainer's record | 184.7 | 194.1 | 206.5 | 1.05 | 1.06 |
| 393K | base M1, run 1 / run 2 | 375 / 352 | 452 / 450 | 377 / 366 | 1.21 / 1.28 | 0.83 / 0.81 |
| 524K | M4, maintainer's record | 248.7 | 259.7 | 272.7 | 1.04 | 1.05 |
| 524K | base M1, run 1 / run 2 | 501 / 466 | 602 / 599 | 499 / 477 | 1.20 / 1.28 | 0.83 / 0.80 |

## The block scorer's stages (`stages/`), median of 12 trials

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

## The three callers of the block kernel with `DEEPINFER_BLOCK_WIDE_REDUCE=1` (`stages/`), median of 12 trials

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

## Engine default with `DEEPINFER_BLOCK_WIDE_REDUCE=1`, one path per process (`wide-solo/`)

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

## `DEEPINFER_BLOCK_WIDE_REDUCE=1`, paths interleaved in one process (`wide-mix/`)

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

Trial by trial, with the option against without (faster in n of 12, mean change):

- free, `block`: 262K: 12/12, -17%, 393K: 12/12, -17%, 524K: 12/12, -17%
- free, engine default: 262K: 8/12, -0%, 393K: 9/12, -1%, 524K: 9/12, -1%
- held87, `block`: 262K: 12/12, -16%, 393K: 12/12, -16%, 524K: 12/12, -16%
- held87, engine default: 262K: 12/12, -18%, 393K: 12/12, -18%, 524K: 9/12, -1%
- held92, `block`: 262K: 12/12, -16%, 393K: 12/12, -16%, 524K: 12/12, -16%
- held92, engine default: 262K: 12/12, -18%, 393K: 12/12, -18%, 524K: 10/12, -1%
- held96, `block`: 262K: 12/12, -16%, 393K: 12/12, -16%, 524K: 12/12, -16%
- held96, engine default: 262K: 12/12, -17%, 393K: 12/12, -18%, 524K: 12/12, -18%
- held100, `block`: 262K: 12/12, -17%, 393K: 12/12, -17%, 524K: 12/12, -17%
- held100, engine default: 262K: 12/12, -17%, 393K: 12/12, -17%, 524K: 12/12, -18%

## DoSA++ (`dosa-pp/`): it reaches the block kernel only through its exact fallback, which no group took here

| capture | `dosa_pp`, ms | with the option, ms |
|---|---:|---:|
| 262K | 76.1 | 76.7 |
| 393K | 90.6 | 90.7 |
| 524K | 100.5 | 100.3 |

## Exact paths against memory held (`sweep-2/`)

262K capture (131,200 keys):

| memory held, GiB | `tiled` | tiles in pairs | `chunked`, 16384 keys | `chunked`, 8192 keys | `chunked`, 4096 keys | `chunked`, 2048 keys | `block` | engine default | path of engine default | swap in use after, MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 250 / 236 | 243 / 237 | 241 / 230 | 238 / 235 | 258 / 247 |  | 303 / 302 | 237 / 230 | tiled | 717 / 589 |
| 0, no high-peak mode in the mix |  |  |  | 234 / 232 | 241 / 235 |  | 302 / 302 |  |  | 717 / 597 |
| 0, helper thread sleeping 20 µs | 225 / 228 |  |  |  | 251 / 251 |  | 296 / 296 | 225 / 227 | tiled | 677 / 661 |
| 4 |  |  |  | 237 / 232 | 237 / 235 |  | 301 / 301 |  |  | 717 / 597 |
| 7 |  |  |  | 242 / 235 | 260 / 256 |  | 303 / 303 | 242 / 237 | tiled | 717 / 597 |
| 8.7 |  |  |  | 235 / 235 | 235 / 235 | 243 / 243 | 301 / 301 | 302 / 302 | block | 717 / 597 |
| 8.7, helper thread sleeping 20 µs |  |  |  | 224 / 225 | 230 / 229 |  | 295 / 295 | 295 / 295 | block | 661 / 661 |
| 9.2 |  |  |  | 231 / 230 | 235 / 235 |  | 301 / 301 | 301 / 301 | block | 709 / 645 |
| 9.6 |  |  |  | 236 / 236 | 253 / 252 | 244 / 246 | 301 / 300 | 302 / 302 | block | 701 / 653 |

393K capture (196,736 keys):

| memory held, GiB | `tiled` | tiles in pairs | `chunked`, 16384 keys | `chunked`, 8192 keys | `chunked`, 4096 keys | `chunked`, 2048 keys | `block` | engine default | path of engine default | swap in use after, MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 375 / 352 | 359 / 352 | 353 / 339 | 365 / 346 | 377 / 366 |  | 452 / 450 | 373 / 344 | tiled | 717 / 589 |
| 0, no high-peak mode in the mix |  |  |  | 347 / 344 | 355 / 349 |  | 450 / 448 |  |  | 717 / 597 |
| 0, helper thread sleeping 20 µs | 341 / 344 |  |  |  | 379 / 379 |  | 443 / 444 | 344 / 342 | tiled | 677 / 661 |
| 4 |  |  |  | 353 / 344 | 356 / 348 |  | 449 / 447 |  |  | 717 / 597 |
| 7 |  |  |  | 365 / 348 | 394 / 380 |  | 452 / 450 | 364 / 347 | tiled | 717 / 597 |
| 8.7 |  |  |  | 345 / 345 | 350 / 349 | 360 / 360 | 448 / 447 | 451 / 451 | block | 717 / 597 |
| 8.7, helper thread sleeping 20 µs |  |  |  | 337 / 335 | 343 / 343 |  | 441 / 441 | 442 / 442 | block | 661 / 661 |
| 9.2 |  |  |  | 346 / 345 | 349 / 350 |  | 448 / 448 | 448 / 449 | block | 709 / 645 |
| 9.6 |  |  |  | 351 / 352 | 381 / 379 | 368 / 368 | 448 / 449 | 447 / 451 | block | 677 / 645 |

524K capture (262,272 keys):

| memory held, GiB | `tiled` | tiles in pairs | `chunked`, 16384 keys | `chunked`, 8192 keys | `chunked`, 4096 keys | `chunked`, 2048 keys | `block` | engine default | path of engine default | swap in use after, MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 501 / 466 | 482 / 465 | 467 / 446 | 484 / 459 | 499 / 477 |  | 602 / 599 | 497 / 460 | tiled | 717 / 589 |
| 0, no high-peak mode in the mix |  |  |  | 460 / 451 | 473 / 458 |  | 597 / 596 |  |  | 717 / 589 |
| 0, helper thread sleeping 20 µs | 461 / 472 |  |  |  | 505 / 511 |  | 591 / 592 | 461 / 469 | tiled | 677 / 653 |
| 4 |  |  |  | 462 / 452 | 463 / 457 |  | 597 / 596 |  |  | 717 / 597 |
| 7 |  |  |  | 498 / 460 | 522 / 497 |  | 602 / 599 | 509 / 475 | tiled ×2 | 717 / 597 |
| 8.7 |  |  |  | 456 / 455 | 458 / 458 | 491 / 490 | 595 / 596 | 467 / 466 | tiled ×4 | 709 / 597 |
| 8.7, helper thread sleeping 20 µs |  |  |  | 450 / 451 | 455 / 455 |  | 589 / 589 | 460 / 460 | tiled ×4 | 661 / 661 |
| 9.2 |  |  |  | 457 / 460 | 470 / 471 |  | 597 / 596 | 471 / 474 | tiled ×4 | 709 / 645 |
| 9.6 |  |  |  | 463 / 463 | 497 / 497 | 494 / 495 | 597 / 596 | 605 / 597 | block ×4 | 677 / 645 |

MLX peak above the held memory, GiB (largest over runs):

| capture | `tiled` | tiles in pairs | `chunked`, 16384 keys | `chunked`, 8192 keys | `chunked`, 4096 keys | `chunked`, 2048 keys | `block` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 262K | 2.16 | 0.60 | 2.07 | 0.86 | 0.91 | 0.88 | 0.10 |
| 393K | 3.14 | 0.64 | 1.66 | 1.09 | 0.98 | 0.96 | 0.14 |
| 524K | 4.15 | 0.69 | 1.71 | 1.03 | 1.00 | 1.04 | 0.19 |

## Scoring and selection timed apart (`sweep-2/parts-r*.jsonl`)

| capture | keys | tile scorer, ms | block scorer, ms | Top-512 of a finished score matrix, ms | block scorer − tile scorer, ms |
|---|---:|---:|---:|---:|---:|
| 262K | 131,200 | 232 / 222 | 297 / 295 | 7 / 7 | 69 |
| 393K | 196,736 | 358 / 334 | 444 / 442 | 15 / 12 | 97 |
| 524K | 262,272 | 491 / 455 | 588 / 588 | 19 / 20 | 115 |

## The first sweep (`sweep-1/`)

262K capture (131,200 keys):

| memory held, GiB | `tiled` | `chunked`, 4096 keys | `block` | `block_recompute` | engine default | path of engine default | swap in use after, MB |
|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 245 / 260 | 279 / 279 | 303 / 304 | 329 / 329 | 252 / 262 | tiled | 520 / 520 |
| 0, scan4 | 241 / 249 | 273 / 268 | 302 / 301 | 328 / 328 | 249 / 257 | tiled | 520 / 520 |
| 8.7 |  | 234 / 241 | 301 / 302 | 329 / 329 | 301 / 303 | block | 520 / 837 |
| 8.7, scan4 |  | 241 / 238 | 300 / 300 | 330 / 329 | 300 / 301 | block | 877 / 845 |
| 9.6 |  | 262 / 261 | 302 / 302 | 329 / 329 | 299 / 300 | block | 520 / 837 |

393K capture (196,736 keys):

| memory held, GiB | `tiled` | `chunked`, 4096 keys | `block` | `block_recompute` | engine default | path of engine default | swap in use after, MB |
|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 378 / 391 | 400 / 411 | 452 / 453 | 469 / 469 | 381 / 392 | tiled | 520 / 520 |
| 0, scan4 | 374 / 375 | 407 / 412 | 448 / 450 | 469 / 469 | 377 / 373 | tiled | 520 / 520 |
| 8.7 |  | 349 / 363 | 450 / 451 | 468 / 469 | 449 / 451 | block | 520 / 837 |
| 8.7, scan4 |  | 356 / 358 | 448 / 448 | 469 / 469 | 451 / 452 | block | 877 / 845 |
| 9.6 |  | 394 / 397 | 451 / 450 | 469 / 470 | 447 / 449 | block | 520 / 837 |

524K capture (262,272 keys):

| memory held, GiB | `tiled` | `chunked`, 4096 keys | `block` | `block_recompute` | engine default | path of engine default | swap in use after, MB |
|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 512 / 499 | 537 / 532 | 601 / 600 | 610 / 608 | 511 / 508 | tiled | 520 / 520 |
| 0, scan4 | 500 / 504 | 535 / 536 | 598 / 598 | 609 / 610 | 501 / 508 | tiled | 520 / 520 |
| 8.7 |  | 466 / 467 | 596 / 598 | 610 / 609 | 474 / 483 | tiled ×4 | 520 / 837 |
| 8.7, scan4 |  | 477 / 473 | 596 / 596 | 609 / 609 | 480 / 478 | tiled ×4 | 877 / 845 |
| 9.6 |  | 532 / 529 | 598 / 598 | 608 / 610 | 598 / 601 | block ×4 | 893 / 837 |

## The other exact opt-ins (`other-opt-ins/`)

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

MLX peak above the held memory, GiB (largest over runs):

| capture | `tiled` | `tiled` + `DEEPINFER_RADIX_BANDS=1` | `DEEPINFER_INDEXER_QUEUE=1` | `block` |
|---|---:|---:|---:|---:|
| 262K | 2.16 | 2.16 | 0.68 | 0.10 |
| 393K | 3.14 | 3.14 | 1.02 | 0.14 |
| 524K | 4.15 | 4.15 | 1.35 | 0.19 |
