# CPU slot selection with outstanding reads

[ZhanTong27's M4 replay](https://github.com/haoruilee/DeepInfer-Mac/issues/12#issuecomment-8116995552)
identified avoidable per-entry work when the future table is empty. Real lookahead
can leave both completed and unfinished futures in the table. Under the store lock
we map each unfinished writer on this slab to a protected physical slot, then
filter the LRU once in order. If the global table exceeds half the slab's LRU
length, we instead probe by resident key: other slabs can dominate that table.
The cutoff bounds the extra scan; it is not a measured optimum.

## M4, 24 GiB, CPython 3.12.14

Each row sums the four case medians from [m4.jsonl](m4.jsonl). Wall time covers
the CPU replay loop, including lookahead simulation. The last column counts
faster paired trials out of 16. The host was shared with other work.

| Slots | Lookahead | d76d7e3 (ms) | Projected (ms) | Change | Faster |
|---:|:---|---:|---:|---:|---:|
| 202 | top 8 | 1,624.31 | 1,448.14 | −10.85% | 14 |
| 404 | top 8 | 2,442.03 | 2,281.23 | −6.58% | 15 |
| 202 | off | 972.95 | 910.20 | −6.45% | 13 |
| 404 | off | 1,690.26 | 1,487.83 | −11.98% | 15 |

The adverse case was **story, 404 slots, top 8**: +15.33% in the main run and
+23.59% in a [separate check](m4-story-check.jsonl). To isolate filtering, we
then ran both implementations back-to-back on each identical LRU state, varying
the order ABBA. [All 5,211 candidate lists matched](m4-story-snapshots.jsonl).
The projected filter was faster on 4,652 snapshots, with median duration
110,625 → 71,666 ns. These local savings did not reliably translate to a faster
whole replay in this case.

## Protocol

- Four [Qwen3-30B-A3B routing traces](../dec18-ssd-decode/README.md), cycle
  policy, one shared slab, request limit 16. Each arm replays 79 × 48 calls
  per case, with the first 8 × 48 excluded from timing. Trial order: AB, BA,
  BA, AB. The old arm loads the store from Git at d76d7e3.
- Demand misses complete immediately. With lookahead, requested entries of the
  preceding next-rank forecast complete before the call, the rest after that
  call. Finished futures remain until use or eviction. At call entry, including
  warmup, 9,225/15,168 (202 slots) and 8,094/15,168 (404 slots) have unfinished
  forecasts. With lookahead disabled, the future table stays empty.
- For all 60,672 calls across the 16 configurations, every returned slot sequence
  matched. Final LRU order, pins and accounting counters matched as well.
  Scheduled logical bytes use 2,654,208 bytes per expert and are unchanged.
  The replay does not read weights or measure SSD bytes, GPU time or token rate.

Run from the repository root with the baseline commit available locally:

```sh
PYTHONPATH=. nice -n 10 .venv/bin/python paper/logs/victims-1228/replay.py
PYTHONPATH=.:paper/logs/victims-1228 nice -n 10 .venv/bin/python -c \
  "import replay as r; r.compare((r.baseline(),r.ExpertStore),404,'story',dict(r.frames())['story'],True)"
PYTHONPATH=. nice -n 10 .venv/bin/python paper/logs/victims-1228/story_check.py
PYTHONPATH=.:scripts .venv/bin/python -m pytest -q tests/test_store.py
```
