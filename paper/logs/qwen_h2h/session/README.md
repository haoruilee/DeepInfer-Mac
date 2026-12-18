# Reusing a Qwen3-30B-A3B document on one M4 Air

Python session example and historical measurements. The current HTTP service also shares pages and warm suffix prefills; see [the 25K warm-document study](../../night18/#cached-documents-over-the-http-service).

Use a resident MoE slab and tokenize the **complete** prompt. Split only at
an identical token boundary. Keep one session per trusted document and
discard it when the document changes. Each request reuses the immutable document prefix.

```python
from scripts.qwen_slab_engine import QwenSession, QwenSlabModel

model = QwenSlabModel(slab_path, cache_gb=16)
try:
    session = QwenSession(model, prefix_ids)
    for ids in prompts:
        assert ids[:len(prefix_ids)] == prefix_ids
        for token in session.steps(ids[len(prefix_ids):], 32, draft_tokens=12):
            if token == eos:
                break
            print(token)
finally:
    model.close()
```

For free generation omit `draft_tokens` to use pipelined single-token
decode. For copying, the longest matching 2–8 token suffix proposes
continuations from earlier context. One causal forward pass verifies
the block. With m consecutive matches we emit m+1 target tokens and
retain KV only through the accepted inputs. A mismatch emits the target’s correction. Matrix shape changes can affect low-precision rounding and greedy text. Compute includes rejected proposals, so speed uses elapsed time as well as emitted tokens.

## Measured on four distinct receipt lookups

Run `python experiments/qwen_session_replay.py "$SLAB" session.json`.
One warm process, 473 shared input tokens, four questions, greedy
generation to chat end or 32 tokens. The harness alternates order.
Both trials scored 4/4 in each mode. Model loading and tokenization
are excluded. Full prefill uses the existing grouped path above 256
tokens; the session builds in 256-token resident chunks, so the
full-to-session difference includes the change in prefill algorithm.

| Draft limit | Full prompts | Build once | Cached queries | Cached + lookup queries | Accepted / proposed | Verification blocks |
|---|---:|---:|---:|---:|---:|---:|
| [4](draft4.json) | 18.506 s | 3.240 s | 3.474 s | 3.281 s | 66/80 | 28 |
| [12](session.json) | 17.302 s | 3.293 s | 3.035 s | 2.677 s | 74/144 | 20 |

For limit 12 the measured ratio is 17.302 / (3.293 + 2.677) = **2.90x**
including construction. With the prefix already built, lookup adds
**1.13x** versus the same session without speculation. The 6.46x
full-to-warm ratio applies only after construction. For N similar
queries, building pays off when N times the mean saved query time
exceeds build time. The result measures repeated copying within one engine.

## Separate kernel and streaming checks

* [Metal](metal.json): same 128-token procedure as [ordered replay](../replay/).
  The BF16 direct path fuses expert weighting, FP32 accumulation and
  output conversion, avoiding a weighted FP32 pair tensor. All 384
  post-warmup IDs matched final1. Decode measured 46.91 tok/s once;
  the prior two-run mean was 46.08. The timing compares complete recorded decode paths.
* [Before](old.json) (afe28d9) and [after](new.json): run
  `experiments/qwen_head_to_head.py slab "$SLAB" out.json --cache-gb 4`.
  Next-layer reads now start while the current router is running.
  Three warm requests took 10.45 vs 9.95 seconds. Only 19/24 generated
  IDs matched across these streamed runs. The single pair has differing
  outputs; use the later matched comparisons for sustained throughput.
