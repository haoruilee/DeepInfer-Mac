# Resident Qwen3-30B-A3B: mixed requests and returning documents

M4 Air, 24 GiB, 4-bit slab, 16 GiB expert budget, in-process HTTP.
[Replay](../../../../experiments/qwen_online_replay.py) starts one replica
per version. Run with the same script against each checkout via PYTHONPATH.
[Fixed batches](fixed.jsonl) are ad90e3a; [rolling batches](rolling.jsonl)
use FIFO refill and the page cache. One short request and one five-request
burst warm the replica. Each measured burst submits eight number-copy
questions together with output limits 6, 12, 18, 48, 10, 16, 22, 8.
Elapsed time ends when the last answer arrives.

| Request group | Fixed (s) | Rolling (s) |
|---|---:|---:|
| Burst 1 | 7.647 | 4.712 |
| Burst 2, same prompts | 7.608 | 3.653 |
| File A | 2.710 | 2.689 |
| File B | 2.649 | 2.701 |
| File A again | 2.714 | 0.571 |

All returned strings matched by request. Each burst refilled four slots.
Summing the two bursts gives 1.82×. This is a combined service comparison:
the second burst also reused pages. It does not isolate refill from page
reuse or measure single-stream decoding. The final A reused 320 tokens
and finished 4.75× sooner; including the two builds gives 1.35× for A/B/A.
Both files contain the same 30 orders with a different leading label.
The prompt cache held 114 MiB of pages after the sequence.

## Scheduling and draft ablations

The experimental Python option `create_qwen_app(..., expert_affinity=True)`
samples up to 16 final prefill tokens at layers 0, 8, 16 and 24. The
scheduler looks up the last sample for matching first/last message
prefixes (64 characters each) and favors the largest fraction of expert
IDs shared with active requests. It considers eight waiting jobs and
allows two bypasses of the oldest request. This predicts routing; it
never changes which experts the model uses.

For eight requests asking for explanations of five topics with three
repeats, limits 6/28/30/32/12/18/18/18, A/B/B/A after warmup took
3.531/3.627/3.633/3.587 s. Both paths recorded signatures; B made two
non-FIFO choices per burst. All answers matched. The 2% slowdown leaves
FIFO as default, with sampling off.

[Hybrid draft replay](draft.json) used the 0.6B 4-bit draft, window 4,
and three 64-token prompts after warmup. Lookup precedes neural proposals.
The draft retires when two proposed blocks cost at least as much per
emitted token as the direct calibration step. Hybrid took 5.00 s vs
4.59 s direct, with 134/192 matching IDs. Multi-token verification can
change the numerical path; the draft remains opt-in.
