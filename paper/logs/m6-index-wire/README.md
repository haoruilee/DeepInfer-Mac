# Top-512 ID packing on the M6 CPU

Stock `13205ab504733acaede645abb7767fc522b23395`, base Apple M6, 24 GiB,
macOS 27.3.1, CPython 3.12.14, NumPy 2.3.5. The four public layer-2
captures are inputs, not new inference runs. Two 128-row shards per
capture, as in the two-rank visible-work partition. No changes to the
default setting, decoder, or byte format.

| Prefix | Payload B (two shards) | Pack µs | Pack + unpack µs | Local exchange µs | Exchange wins / 20 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 138,500 | 125.58 → 71.50 | 354.18 → 296.90 | 355.01 → 293.77 | 16 |
| 262,144 | 262,144 | 63.59 → 28.13 | 224.02 → 188.04 | 357.61 → 329.14 | 14 |
| 393,216 | 262,144 | 63.98 → 27.56 | 222.87 → 186.89 | 343.42 → 318.73 | 14 |
| 524,288 | 262,144 | 63.90 → 27.72 | 225.49 → 187.06 | 330.02 → 305.04 | 16 |

Three warm-up pairs, then five AB/BA/BA/AB cycles. Values are medians.
[CPU pairs](codec.jsonl) time both halves serially, 12 iterations per arm.
[Exchange pairs](pair.jsonl) use two spawned processes and a local socket
pair with default buffers, each rank simultaneously sending its own half.
Each arm times 10 calls including packing, Mesh.exchange and decoding,
then checks the final received IDs outside the timer. Take the slower
rank's mean per call within each arm before taking medians. The columns
are separate experiments. No physical link, GPU, SSD or end-to-end model
claim. Timing noise on this shared host is visible in the raw samples.

From the repo root, with a trusted baseline and NumPy 2.x:

```sh
base=$(mktemp -d)
git show 13205ab:deepinfer_mac/index_wire.py > "$base/stock.py"
python experiments/index_wire_pack_ab.py "$base/stock.py"
python paper/logs/m6-index-wire/pair.py "$base/stock.py"
python paper/logs/m6-index-wire/check.py "$base/stock.py"
```

The pack benchmark checks both directions of compatibility, shape, dtype
and payload bytes before timing. The seeded differential check adds 2,100
cases (212 raw, 440 packed without escapes, 1,448 with escapes), including
non-contiguous views and read-only source arrays. The local replay loads
just the five host methods from the checked-out Mesh class since importing
the full package requires Metal. Generated with OpenAI Codex assistance.

A [fresh process pair](pair-repeat.jsonl) gave exchange reductions of
6.35%, 5.59%, 8.09% and 8.29%, respectively. The effect at 32,768 was
smaller on repetition. No timing threshold is used as a correctness test.
