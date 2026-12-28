# M1 16 GiB: prefill chunk for a lone streamed Q8 prompt

MacBook Pro M1 (MacBookPro17,1), 16 GiB, macOS 15.6.1, MLX 0.33.0, Qwen3-30B-A3B slab, AC power, launched over ssh. The model is not resident on this machine, so every layer streams its experts from SSD.

## Finding

A lone `--kv-bits 8` request goes through the rolling worker's streamed prefill, which cut the prompt into 256-token chunks. Each chunk is one more sweep over the expert weights, so a long prompt read the experts from SSD many times. With 2,048-token chunks the same prompt reads 60–73% fewer bytes and reaches its first token 10–30% sooner, with the same output tokens and a prefill peak within 0.12 GiB.

## Explicit `--prefill-chunk`, engine as of `cfabcb3`

One request through `Backend.generate`, shared-document copy task from `experiments/qwen_shared_document_ab.py`, 64 new tokens, expert cache 4 GiB, a fresh process with a cold page cache per row, one run per row.

| prompt tokens | first token s: 256 | 2048 | change | SSD read in prefill GB: 256 | 2048 | prefill peak MLX GiB: 256 | 2048 | decode tok/s: 256 | 2048 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,274 | 60.4 | 54.6 | -10% | 42.3 | 16.8 | 5.42 | 5.49 | 5.04 | 4.98 |
| 8,266 | 162.8 | 120.8 | -26% | 76.1 | 25.2 | 6.33 | 6.45 | 3.85 | 3.76 |
| 16,866 | 394.7 | 278.0 | -30% | 124.1 | 37.0 | 7.91 | 7.95 | 2.92 | 2.84 |
| 34,786 | 1014.0 | 727.7 | -28% | 209.2 | 55.8 | 11.19 | 11.31 | 1.89 | 1.94 |

All rows copy the 16 numbers correctly. Zero swap growth through 16.9K tokens; at 34.8K both chunk sizes swap with a 4 GiB cache (910 and 622 MB by the first token).

## This branch with no flag

`RollingBatch.prefill_streamed` now cuts 2,048-token chunks for an isolated Q8 request: `Backend.batch` with one chat, which is what `Backend.generate` runs for Q8, where no other request can arrive. The choice is `min(2048, streamed_prefill_limit)`. The HTTP server's shared worker keeps its 256-token chunks for a lone prompt (the next section is why), whatever `--compact-rows` is. An explicit `--prefill-chunk` is used as given on both paths. Runs through `Backend.generate` alternated in one session at 8.3K tokens: no flag, `--prefill-chunk 256`, `--prefill-chunk 256`, no flag. The no-flag rows match the explicit 2,048 row above (25.2 GB read, 6.45 GiB peak).

| prompt tokens | `--prefill-chunk` | first token s | SSD read in prefill GB | prefill peak MLX GiB | decode tok/s | swap growth MB | copy correct |
|---:|---|---:|---:|---:|---:|---:|---|
| 8,266 | not set | 124.2 | 25.2 | 6.45 | 3.93 | 0 | yes |
| 8,266 | not set | 123.2 | 25.2 | 6.45 | 3.98 | 0 | yes |
| 8,266 | 256 | 164.9 | 76.1 | 6.33 | 3.85 | 0 | yes |
| 8,266 | 256 | 165.3 | 76.1 | 6.33 | 3.85 | 0 | yes |

## A short request that arrives during the lone prefill: why the shared worker keeps 256

December 28, after review (`wait/`), measured at `beec290`, where the shared worker also made the 2,048-token choice; `not set` below is that choice. The 8,266-token Q8 prompt is being prefilled alone (`--compact-rows 16`, expert cache 4 GiB) and a 14-token request with 8 new tokens arrives just after the call whose chunk starts at token 2,048 has begun. `tools/lone_prefill_wait.py` calls `RollingBatch.advance` the way the server's dispatch loop does and hands the request to the next call. Order: not set, 256, 256, not set, then the long request alone.

| `--prefill-chunk` | short request | chunk in flight when it arrives: tokens | s it waits for that chunk | its first token, s after arrival | its last token, s after arrival | long request: first token s |
|---|---|---:|---:|---:|---:|---:|
| not set | arrives | 2,048 | 26.2 | 28.9 | 66.2 | 135.0 |
| 256 | arrives | 256 | 4.7 | 7.2 | 42.5 | 163.2 |
| 256 | arrives | 256 | 4.7 | 7.2 | 42.4 | 165.9 |
| not set | arrives | 2,048 | 26.3 | 28.9 | 66.4 | 135.3 |
| not set | none | – | – | – | – | 119.7 |
| 256 | none | – | – | – | – | 162.8 |

With 2,048-token chunks the short request waits one chunk, 26 s here against 4.7 s, and its first token comes 21.7 s later; the long request reaches its first token 28–31 s sooner. Once the short request is in, the long prompt goes on in 256-token chunks beside it and returns to 2,048 when it has finished. The six runs give one output for the long request and one for the short one, and swap did not grow.

The second review judged 7.2 → 28.9 s to the first token of the second request too large a regression for a shared server, so the shared worker is left as it was and the choice is made only for an isolated request. An explicit `--prefill-chunk 2048` on the server is not the measured arm: it also widens the chunks a prompt takes beside decoding rows.

## BF16 through the same worker

`Backend.generate` prefills a lone BF16 prompt in one chunk, but the HTTP server gives MoE requests to `RollingBatch` whenever draft tokens are off, so a lone BF16 prompt sent to `serve` is also cut into 256-token chunks. The 8,266-token prompt at `cfabcb3`, through `RollingBatch` (`--rolling`), order 256, 2,048, 2,048, 256, with the `Backend.generate` row from `long/` for reference:

| path | prefill chunk | first token s | SSD read in prefill GB | prefill peak MLX GiB | decode tok/s | swap growth MB | copy correct |
|---|---|---:|---:|---:|---:|---:|---|
| `RollingBatch` | 256 (default) | 169.7 | 76.1 | 6.33 | 4.60 | 0 | yes |
| `RollingBatch` | 256 (default) | 170.9 | 76.1 | 6.33 | 4.61 | 0 | yes |
| `RollingBatch` | 2048 | 124.1 | 25.2 | 6.45 | 4.58 | 0 | yes |
| `RollingBatch` | 2048 | 124.7 | 25.2 | 6.45 | 4.52 | 0 | yes |
| `Backend.generate` | whole prompt | 95.8 | 12.0 | 6.52 | 4.34 | 0 | yes |

This branch does not change BF16 (see the PR text for why).

Every run at the same prompt length produced the same output tokens, at all four lengths and in all three tables.

## Reproduce

The driver is `tools/entry_mac_context.py` with `tools/entry_mac_sweep.py` on the data branch (below); copy both into `experiments/`.

```sh
cd experiments
python entry_mac_context.py run "$SLAB" --rows 640 --cache 4 --kv-bits 8 --task copy --query 0 --tokens 64
python entry_mac_context.py run "$SLAB" --rows 640 --cache 4 --kv-bits 8 --chunk 256 --task copy --query 0 --tokens 64
python entry_mac_context.py run "$SLAB" --rows 640 --cache 4 --kv-bits 16 --rolling --task copy --query 0 --tokens 64
```

`--rows` 256, 640, 1280 and 2560 give 3,274, 8,266, 16,866 and 34,786 prompt tokens.

## Files

On the fork branch [`q8-prefill-chunk-data`](https://github.com/kangtegong/DeepInfer-Mac/tree/q8-prefill-chunk-data/paper/logs/m1-16-q8-prefill-chunk), not in this PR:

- `long/` – the explicit 256 and 2,048 rows (and the BF16 rows of the same request, which take the direct path and are not affected by this change).
- `default/` – this branch with no flag against `--prefill-chunk 256`, and the script that ran it.
- `bf16-server-path/` – BF16 through `RollingBatch` at 256 and 2,048, and the script that ran it.
- `wait/` – the short request that arrives during the lone prefill: `wait.jsonl`, the run log, `tables.py`.
- `tools/` – the driver. `entry_mac_context.py` imports its guard and counters from `entry_mac_sweep.py`. `lone_prefill_wait.py` is the driver of `wait/`, `wait34_m1.sh` the arms as they ran.
- `make_tables.py` – prints every table above from the JSONL.

## Limits

- One machine and one task.
- The explicit rows ran once each; the no-flag comparison ran twice per arm.
- Only Q8 is changed. BF16 through the server's worker is measured above at one prompt length and left as it is.
- In a shared worker a request that arrives while a lone prompt is prefilling waits for the chunk in flight: 26 s against 4.7 s at 8.3K tokens (measured above), and on average 43 s against 7.5 s at 34.8K tokens (first-token time divided by the number of chunks). The automatic choice is therefore made only for an isolated request, and the shared worker keeps 256.
- macOS's `mediaanalysisd` was running in the background during all of these runs, using about 0.9 of a core at background priority.
