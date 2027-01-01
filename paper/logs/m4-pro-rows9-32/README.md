# M4 Pro long-row Top-512 replay

Apple M4 Pro (24 GiB), Metal, MLX 0.32.4, Python 3.12. Based on `13205ab`.
The opt-in `DEEPINFER_M4_PRO_RADIX_SPLIT=1` reuses the existing eight-way
packed selector. The independent short-query opt-in still covers 1–8 rows.
Both are off by default. No changes to score generation.

## What changed in component latency?

Each row below summarizes one fresh process. A shape is the pair of query row count
and key width. For each shape, compute 100 × (1 − median split time / median stock time).
The table gives the median of those reductions, weighting each shape equally.
Pair wins count individual time comparisons, including noisy trials.
All raw times are in microseconds. Additional MLX peak allocation is in bytes.

|Run|Rows per width|Pairs per shape|Lower indexer medians|Indexer reduction|Pairs faster|Selector reduction|
|---|---|---:|---:|---:|---:|---:|
|1|9, 12, 16, 17, 24, 32|20|17/19|8.88%|239/380|67.46%|
|2|Descending subset|36|34/34|7.56%|989/1224|69.64%|
|3|9–32, step 7 modulo 24|24|73/73|6.29%|1359/1752|66.36%|
|4|Reverse of run 3 within each width|24|73/73|6.35%|1419/1752|67.17%|

The widths are 131200, 196736 and 262272. Each process also measured the
trimmed 16 × 196693 coherent capture last. Run 1 regressed at 16 × 131200
(+3.36% latency) and 32 × 262272 (+1.18%). In runs 3 and 4 those shapes
improved by 3.63% / 3.90% and 5.74% / 5.40% respectively.
At 32 × 262272, the run 3 indexer median went from 25561.15 to 24093.30 µs.
Peak allocation over the pre-call baseline rose from 570777604 to 571301900 bytes.
These are captured indexer calls. No checkpoint, generation rate or system memory
pressure was measured.

## Why keep eight partitions?

`sweep.jsonl` and `repeat.jsonl` use the same inputs and trial order.
Zero denotes the stock selector. All counts share one precomputed score slab
per shape. Skip four partitions at the largest width because local indices
would exceed 16 bits. Eight beat stock on all 18 shapes in both processes.
Sixteen cut median selector time relative to eight by 3.41% and 1.07% on
the widest slab, but lost at both smaller widths and raised maximum additional
selector allocation from 589836 to 1114124 bytes. No second tuning threshold
or new kernel is proposed. The sweep only measures selection.

## Exactness checks

Each timed mode compares every ordered ID with the saved oracle after the timer.
`verify.py` separately observes dispatch without changing the device name.
All 110 traces matched with the switch off and on, including 348674880 BF16
bit patterns and 971776 ordered IDs. Packed calls were observed in 73 of 79
capture traces (controls at 8 and 33 rows), 2 of 3 visibility tests (limits
131071–131073), and 9 of 28 FP4 scorer traces. The FP4 probes compare each
scorer to itself across selector modes. For 65537 keys the stock cutoff winner
was 65536 at one row and 511 at two. At 16 × 131073 the block scorer chose
131072 while stock chose 511. These differences persist with either selector.

## Reproduce

After the project test setup, run from the repository root on an M4 Pro with
no `DEEPINFER_*` overrides. Timed runs used a 96 MiB MLX cache limit and a
2 GiB MLX allocation limit in an isolated component harness that bypassed
application startup. The commands below use the ordinary project imports.
The capture bundle lives in `paper/logs/night18/captures`.

```sh
d=paper/logs/m4-pro-rows9-32
python "$d/summary.py"  # audit the saved runs, standard library only
export PYTHONPATH=.:experiments
python -m pytest -q tests/test_m4_radix_split.py
python "$d/verify.py"
python "$d/sweep.py"
ab=experiments/m4_radix_split_ab.py
python "$ab" --pairs 20
python "$ab" --pairs 36 --rows 32 24 17 16 15 14 13 12 11 10 9
python "$ab" --pairs 24 --rows 9 16 23 30 13 20 27 10 17 24 31 14 21 28 11 18 25 32 15 22 29 12 19 26
python "$ab" --pairs 24 --rows 26 19 12 29 22 15 32 25 18 11 28 21 14 31 24 17 10 27 20 13 30 23 16 9
```
