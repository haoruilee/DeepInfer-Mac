# Real model inputs for the indexer and activation benchmarks

The frontier captures were recorded during the Dec 17–18 run of the
converted 338 GiB DeepSeek-V4.1-Flash checkpoint. They contain actual
Layer-2 queries, head weights, compressed keys, causal visibility and
selected Top-K IDs from actual key histories.

| Capture | Query rows | Compressed keys |
|---|---:|---:|
| M3, 32,768-token prefix | 256 | 16,512 |
| M4, 262,144-token prefix | 256 | 131,200 |
| M4, 393,216-token prefix | 256 | 196,736 |
| M4, 393,216-token prefix, coherent selection | 16 | 196,736 |
| M4, 524,288-token prefix | 256 | 262,272 |

The M4 captures share identical historical keys. The [manifest](manifest.json)
stores the longest key history once, the exact 128-key append from
each shorter capture, and the coherent group's row indices. This is
lossless deduplication. The activation file contains six actual BF16
stage tensors from 16-row DeepSeek waves (layers 12, 23 and 33).

Reconstruct six standalone NPZ files from the repository root:

```sh
python experiments/unpack_frontier_captures.py /tmp/deepinfer-captured
```

All integer arrays were compared element by element with the original
captures after reconstruction. The BF16 tensors are stored as raw
`uint16` bits, so load them with `mx.array(data["q"]).view(mx.bfloat16)`
(and likewise for `w` and `keys`). The corpus and full-model replay
are described in [the frontier protocol](../README.md#real-half-million-token-deepseek-prefix).
The full replay requires a checkpoint; the captured indexer experiments use the released arrays.
The December 18 publication check replayed the longest captured slab with
the current tiled dense scorer on the local M4: all 131,072 Top-K IDs
(256 queries × 512 selections) matched the reference exactly.

## Historical screening experiments

The scripts in [replay/](replay/) are the saved research harnesses.
They vary in-process kernel geometry for measurement while keeping the installed engine and default dispatcher intact. Run them with
the indicated historical implementation on `PYTHONPATH`. The
pre-planner-change revision `31b6374` contains the local dense and
screening functions used by the anchor, screen and sign-vote trials.

```sh
git worktree add --detach "$TRIAL" 31b6374
PYTHONPATH="$TRIAL" python paper/logs/night18/captures/replay/anchor_sweep.py \
  /tmp/deepinfer-captured/m4-layer2-524288.npz
PYTHONPATH="$TRIAL" python paper/logs/night18/captures/replay/dosa_hot_sweep.py \
  /tmp/deepinfer-captured/m4-layer2-524288.npz
PYTHONPATH="$TRIAL" python paper/logs/night18/captures/replay/dosa-negative-sign-votes.py \
  /tmp/deepinfer-captured/m4-layer2-524288.npz
```

For the default-width screen-tile follow-up, use `6bea511` with
`dosa-screen-tile-product-ab.py`. The early prototype
`dosa_parallel_vote_abba.py` uses the earlier serial-vote implementation
(`02b02a4`); `dosa_parallel_main.py` and `dosa_coherent_main.py` use
the integrated selector (`0dd0065`) with their full or 16-query trace.
All runs compare against the captured IDs. Use the public timing
records to distinguish the forced-screen configurations from the
default full-model dispatcher.
