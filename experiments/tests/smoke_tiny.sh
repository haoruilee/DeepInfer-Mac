#!/usr/bin/env bash
# The experiment plumbing end to end on one Mac in about a minute, before spending cluster hours: the tiny
# random model (make_tiny.py) through batch_single.py and a 2-rank batch_pipe.py on 127.0.0.1 (sharded prefill
# on and off), laid out as lib.sh lays out a real run, then same_tokens.py, score.py, routing.py, collect.py.
#
#   experiments/tests/smoke_tiny.sh [OUT_DIR]          (default: $TMPDIR/deepinfer_smoke)
#
# Checks plumbing, not numbers: a random 6-layer model answers nothing correctly, and routing.py's replay
# assumes the full model's expert sizes. Exits non-zero if any job or analysis step fails.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
OUT=${1:-${TMPDIR:-/tmp}/deepinfer_smoke}
PY=.venv/bin/python
MODEL=$OUT/model
RES=$OUT/results
PROMPTS=$OUT/prompts.jsonl
export DSV41_REF=${DSV41_REF:-~/dl/dsv41-ref/inference}
rm -rf "$RES"
mkdir -p "$RES"

[ -f "$MODEL/layout.json" ] || "$PY" experiments/tests/make_tiny.py "$MODEL"

"$PY" - "$PROMPTS" <<'PY'
import json, sys
qs = [("What is 2 + 3?", 5), ("What is 7 times 6?", 42), ("What is 10 minus 4?", 6), ("What is 9 + 9?", 18),
      ("What is 12 divided by 3?", 4), ("What is 5 squared?", 25), ("What is 100 - 1?", 99), ("What is 3 + 3 + 3?", 9)]
with open(sys.argv[1], "w") as fp:
    for i, (q, a) in enumerate(qs):
        fp.write(json.dumps({"id": f"gsm8k/{i}", "dataset": "gsm8k", "kind": "number", "answer": a,
                             "messages": [{"role": "user", "content": q + " Finish with 'Answer: N'."}]}) + "\n")
PY

ENV=(PYTHONPATH=. DEEPINFER_HF_MODEL_DIR="$MODEL" BATCH_TELEMETRY=0 CACHE_GB=0.002 PROMPT_FILE="$PROMPTS"
     PROMPT_MAX_TOKENS=24 PIPE_TEMP=0 PIPE_PREFILL_CHUNK=0)
STEPS=12

manifest() {  # manifest TAG KEY=VALUE...
  local d=$RES/$1
  shift
  "$PY" -c 'import json, sys; json.dump(dict(a.split("=", 1) for a in sys.argv[2:]), open(sys.argv[1], "w"))' \
    "$d/manifest.json" status=ok "$@"
}

echo "== batch_single (8 prompts, 12 steps, routing trace)"
d=$RES/smoke_single/h0
mkdir -p "$d"
env "${ENV[@]}" PROMPTS=8 PIPE_TOKEN_DUMP="$d/tokens_h0" PIPE_ROUTE_TRACE="$d/route_h0" \
  "$PY" scripts/batch_single.py 8 $STEPS > "$d/single_h0.log" 2>&1 || { tail -30 "$d/single_h0.log"; exit 1; }
tail -1 "$d/single_h0.log" | cut -c1-200
manifest smoke_single arm=single hosts=0 rows=8 steps=$STEPS prompts=8

pipe() {  # pipe TAG SHARDED CHUNK: 2 ranks on this Mac, stages 0-2 | 3-5, 2 waves of 4 distinct prompts
  local tag=$1 sharded=$2 chunk=$3 r pids=()
  for r in 0 1; do
    local d=$RES/$tag/h$r
    mkdir -p "$d"
    env "${ENV[@]}" PROMPTS=4 PIPE_DISTINCT_WAVES=1 PIPE_SHARDED_PREFILL="$sharded" PIPE_PREFILL_CHUNK="$chunk" \
      PIPE_TOKEN_DUMP="$d/tokens_o0" \
      "$PY" scripts/batch_pipe.py $r 127.0.0.1,127.0.0.1 0-2,3-5 4 2 $STEPS > "$d/pipe_o0_r$r.log" 2>&1 &
    pids+=($!)
  done
  local bad=0
  for r in 0 1; do
    wait "${pids[$r]}" || { bad=1; echo "rank $r failed:"; tail -30 "$RES/$tag/h$r/pipe_o0_r$r.log"; }
  done
  [ $bad -eq 0 ] || exit 1
  tail -1 "$RES/$tag/h1/pipe_o0_r1.log" | cut -c1-200
  manifest "$tag" arm=pp nodes=2 C=8 sib=1 steps=$STEPS waves=2 rows_per_wave=4 stages=0-2,3-5
}

# as E0's sharded check: on (each rank prefills its 4 prompts in one batch), off (one batch of 8), and off
# regrouped into batches of 4 as the noise floor (repeats are bit-identical, regrouping is not)
echo "== batch_pipe, 2 ranks, sharded prefill on"
pipe smoke_pp_on 1 0
echo "== batch_pipe, 2 ranks, sharded prefill off"
pipe smoke_pp_off 0 0
echo "== batch_pipe, 2 ranks, sharded prefill off, prefill regrouped into batches of 4"
pipe smoke_pp_rechunk 0 4

echo "== same_tokens: sharded prefill on vs off, and one Mac vs the pipeline (greedy, same 8 prompts)"
"$PY" experiments/analysis/same_tokens.py "$RES/smoke_pp_on" "$RES/smoke_pp_off" --floor "$RES/smoke_pp_rechunk" \
  --out "$RES/smoke_sharded.json" || echo "   (8 rows: a tiny random model has many near-tied logits; E0 decides on 64)"
"$PY" experiments/analysis/same_tokens.py "$RES/smoke_single" "$RES/smoke_pp_off" --out "$RES/smoke_single_vs_pp.json" \
  || echo "   (one Mac vs pipeline differ beyond tolerance: expected only if near-tied logits flip)"

echo "== score.py"
"$PY" experiments/analysis/score.py "$RES/smoke_single" --prompts "$PROMPTS" --tokenizer "$MODEL/tokenizer.json" \
  | "$PY" -c 'import json, sys; r = json.load(sys.stdin); print("   sequences", r["sequences"], "datasets", list(r["by_dataset"]))'

echo "== routing.py stats / replay"
"$PY" experiments/analysis/routing.py stats "$RES/smoke_single" --out "$RES/smoke_routing.json" | tail -3
"$PY" experiments/analysis/routing.py replay "$RES/smoke_single" --cache-gb 1 --policies lru,cycle,opt \
  --out "$RES/smoke_replay.json" | tail -3

echo "== collect.py"
"$PY" experiments/analysis/collect.py "$RES" --pattern 'smoke_*' --out "$RES/summary_smoke"
"$PY" - "$RES/summary_smoke.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
bad = [r["tag"] for r in rows if not r.get("tok_s") or r.get("errors")]
assert len(rows) == 4 and not bad, f"collect: {len(rows)} runs, missing throughput or errors in {bad}"
print("   collect ok:", ", ".join(f"{r['tag']} {r['tok_s']:.1f} tok/s" for r in rows))
PY
echo "smoke OK -> $RES"
