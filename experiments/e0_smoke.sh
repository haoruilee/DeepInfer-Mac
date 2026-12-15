#!/usr/bin/env bash
# E0: is the cluster ready, what are its limits, and what does the model predict for E1/E2?
#
#   experiments/e0_smoke.sh [preflight|hosts|sharded|limits|cal|all]      (default: all, about 9 h)
#
#   preflight  every Mac: code identical, mlx/Python versions, model files, AC power, Low Power Mode off,
#              free disk, swap, no stray jobs, clocks within 2 s, mesh peers reachable, prompt files present
#   hosts      the same 64-row greedy job on every Mac at once -> results/e0_hosts.json (step-time factors;
#              a Mac > 10% slower than the median is flagged) and cross-host token agreement
#   sharded    greedy 2- and 4-stage pipelines with PIPE_SHARDED_PREFILL=1 vs 0, plus 0 with its prefill
#              batches regrouped as the noise floor: sharded prefill must not change the generations more
#              than regrouping the same prompts into other batches does
#   limits     prefill chunk, rows per Mac (KV sized for QUALITY_STEPS and for 64 steps) and the largest
#              expert cache of each arm -> results/e0_limits.json, results/config.local.suggested.sh
#   cal        calibration runs (8 single-Mac batches incl. siblings, 2 hybrid) with routing traces, then
#              working_set.py calibrate + predict -> experiments/model/{params,predictions_e1}.json
#
# Pass criteria (PLAN.md, E0): preflight clean; host factors recorded; sharded PASS; every limit found;
# predictions written and committed before E1 starts.
source "$(dirname "$0")/lib.sh"
STAGE=${1:-all}
BASE_OFFSET=$E0_OFFSET
GREEDY="PROMPT_FILE=$POOL PIPE_TEMP=0"
SWAP0=()
trap 'kill_runs; telemetry_stop; exit 130' INT TERM

preflight() {
  log "E0 preflight"
  local bad=0
  for f in "$REPO_DIR/$POOL" "$REPO_DIR/$EVAL"; do
    [ -s "$f" ] || { echo "missing $f: .venv/bin/python experiments/datasets.py --pool 19000" >&2; bad=1; }
  done
  [ $bad -eq 0 ] || exit 1
  local n_pool
  n_pool=$(wc -l < "$REPO_DIR/$POOL")
  [ "$n_pool" -ge "$MIN_POOL" ] || { echo "$POOL has $n_pool records, the suite draws up to $MIN_POOL" >&2; exit 1; }
  sync_code
  local i out
  : > "$RESULTS/e0_preflight.jsonl"
  for i in "${!HSSH[@]}"; do
    out=$(on "$i" ".venv/bin/python experiments/preflight.py --peers $HOSTS_IP --files $POOL,$EVAL ${MODEL_DIR:+--model-dir $MODEL_DIR}" 2>&1 | tail -1) || bad=1
    echo "$out" >> "$RESULTS/e0_preflight.jsonl"
  done
  "$PY" - "$RESULTS/e0_preflight.jsonl" <<'PY' || bad=1
import json, sys
rows = []
for i, line in enumerate(open(sys.argv[1])):
    try:
        rows.append((i, json.loads(line)))
    except json.JSONDecodeError:
        rows.append((i, {"problems": [f"no report: {line.strip()[:200]}"]}))
bad = False
for i, r in rows:
    print(f"h{i} {r.get('host', '?'):24s} {r.get('chip', '?'):14s} mlx {r.get('mlx', '?'):8s} code {r.get('code', '?')} "
          f"free {r.get('free_gb', '?')} GB  swap {r.get('swap_used_mb', '?')} MB")
    for p in r.get("problems", []):
        print(f"   PROBLEM {p}"); bad = True
    for w in r.get("warnings", []):
        print(f"   warning {w}")
ok = [r for _, r in rows if "code" in r]
for key in ("code", "mlx", "python", "macos", "layout_sha"):
    vals = {r.get(key) for r in ok}
    if len(vals) > 1:
        print(f"   PROBLEM Macs differ in {key}: {sorted(map(str, vals))}"); bad = True
if ok:
    clocks = [r["clock"] for r in ok]
    if max(clocks) - min(clocks) > 2 + 0.5 * len(ok):  # reports are collected one Mac after another
        print(f"   PROBLEM clocks differ by {max(clocks) - min(clocks):.1f} s (sntp -sS time.apple.com)"); bad = True
sys.exit(1 if bad else 0)
PY
  [ $bad -eq 0 ] || { log "preflight FAILED (results/e0_preflight.jsonl)"; exit 1; }
  log "preflight ok"
}

hosts() {
  local jobs=() i
  for i in $(seq 0 $((NHOSTS - 1))); do
    jobs+=("e0_host_h$i|$i|64|24|64|$E0_OFFSET|$GREEDY")
  done
  run_round "${jobs[@]}"
  "$PY" experiments/analysis/hosts.py "$RESULTS"
}

sharded() {
  # 64 distinct prompts per pipeline. on: each rank prefills its 64/n in one batch; off: one batch of 64.
  # Repeats are bit-identical, so the noise floor is off regrouped into batches of 64/n (same batch sizes as
  # on, different members): it measures what regrouping alone does to greedy tokens.
  local s2="0-19,20-39" s4="0-9,10-19,20-29,30-39" i4
  i4=$(seq -s, 0 $((NHOSTS - 1)))
  run_pipe e0_sharded2_on 0,1 "$s2" 2 32 32 32 $GREEDY PIPE_PREFILL_CHUNK=0
  run_pipe e0_sharded2_off 0,1 "$s2" 2 32 32 32 $GREEDY PIPE_SHARDED_PREFILL=0 PIPE_PREFILL_CHUNK=0
  run_pipe e0_sharded2_rechunk 0,1 "$s2" 2 32 32 32 $GREEDY PIPE_SHARDED_PREFILL=0 PIPE_PREFILL_CHUNK=32
  run_pipe e0_sharded4_on "$i4" "$s4" 4 16 16 32 $GREEDY PIPE_PREFILL_CHUNK=0
  run_pipe e0_sharded4_off "$i4" "$s4" 4 16 16 32 $GREEDY PIPE_SHARDED_PREFILL=0 PIPE_PREFILL_CHUNK=0
  run_pipe e0_sharded4_rechunk "$i4" "$s4" 4 16 16 32 $GREEDY PIPE_SHARDED_PREFILL=0 PIPE_PREFILL_CHUNK=16
  local rc=0
  for n in 2 4; do
    "$PY" experiments/analysis/same_tokens.py "$RESULTS/e0_sharded${n}_on" "$RESULTS/e0_sharded${n}_off" \
      --floor "$RESULTS/e0_sharded${n}_rechunk" --out "$RESULTS/e0_sharded$n.json" || rc=1
  done
  [ $rc -eq 0 ] && log "sharded prefill PASS" || log "sharded prefill FAIL: run E1 pipelines with PIPE_SHARDED_PREFILL=0 (EXTRA_ENV)"
}

swap_mark() {  # swap_mark TAG before|after: swap in use on every Mac -> results/e0_swap.tsv
  local i
  for i in $(seq 0 $((NHOSTS - 1))); do
    if [ "$2" = before ]; then
      SWAP0[$i]=$(swap_mb "$i")
    else
      printf '%s\th%s\t%s\t%s\n' "$1" "$i" "${SWAP0[$i]:-0}" "$(swap_mb "$i")" >> "$RESULTS/e0_swap.tsv"
    fi
  done
}

limit_round() {  # limit_round SPEC...: run_round with swap recorded for every tag of the round
  local s tags=()
  for s in "$@"; do tags+=("${s%%|*}"); done
  swap_mark - before
  run_round "$@"
  for s in "${tags[@]}"; do swap_mark "$s" after; done
}

limits() {
  local q=$QUALITY_STEPS long=experiments/data/e0_long.jsonl
  # the 256 longest graded prompts, untruncated as in E3: the worst case for prefill activations
  "$PY" - "$REPO_DIR/$EVAL" "$REPO_DIR/$long" <<'PY'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
size = lambda r: len(json.dumps(r.get("messages") or r.get("prompt")))
recs.sort(key=size, reverse=True)
with open(sys.argv[2], "w") as fp:
    for r in recs[:256]:
        fp.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{sys.argv[2]}: 256 longest of {len(recs)} graded prompts")
PY
  sync_code
  log "E0 limits: rows per Mac"
  limit_round "e0_lim_rows1024_q|0|1024|12|1024|0|PROMPT_FILE=$EVAL PROMPT_MAX_TOKENS=0 PIPE_TEMP=0 BATCH_ALLOC_STEPS=$q" \
              "e0_lim_rows1536_q|1|1536|12|1536|0|PROMPT_FILE=$EVAL PROMPT_MAX_TOKENS=0 PIPE_TEMP=0 BATCH_ALLOC_STEPS=$q" \
              "e0_lim_rows2048_q|2|2048|12|2048|0|PROMPT_FILE=$EVAL PROMPT_MAX_TOKENS=0 PIPE_TEMP=0 BATCH_ALLOC_STEPS=$q" \
              "e0_lim_rows1024_a64|3|1024|12|1024|$E0_OFFSET|$GREEDY BATCH_ALLOC_STEPS=64"
  log "E0 limits: prefill chunk"
  limit_round "e0_lim_chunk32|0|256|4|256|0|PROMPT_FILE=$long PROMPT_MAX_TOKENS=0 PIPE_TEMP=0 PIPE_PREFILL_CHUNK=32" \
              "e0_lim_chunk64|1|256|4|256|0|PROMPT_FILE=$long PROMPT_MAX_TOKENS=0 PIPE_TEMP=0 PIPE_PREFILL_CHUNK=64" \
              "e0_lim_chunk128|2|256|4|256|0|PROMPT_FILE=$long PROMPT_MAX_TOKENS=0 PIPE_TEMP=0 PIPE_PREFILL_CHUNK=128" \
              "e0_lim_chunk256|3|256|4|256|0|PROMPT_FILE=$long PROMPT_MAX_TOKENS=0 PIPE_TEMP=0 PIPE_PREFILL_CHUNK=256"
  log "E0 limits: expert cache per arm (C = 1024, KV for 64 steps)"
  limit_round "e0_lim_cache_dp_6|0|256|16|256|$E0_OFFSET|$GREEDY CACHE_GB=6 BATCH_ALLOC_STEPS=64" \
              "e0_lim_cache_dp_8|1|256|16|256|$E0_OFFSET|$GREEDY CACHE_GB=8 BATCH_ALLOC_STEPS=64" \
              "e0_lim_cache_dp_10|2|256|16|256|$E0_OFFSET|$GREEDY CACHE_GB=10 BATCH_ALLOC_STEPS=64" \
              "e0_lim_cache_dp_12|3|256|16|256|$E0_OFFSET|$GREEDY CACHE_GB=12 BATCH_ALLOC_STEPS=64"
  local g
  for g in 6 8 10 12; do
    swap_mark - before
    PP_STAGES_4="0-9,10-19,20-29,30-39" CACHE_GB=$g run_pp "e0_lim_cache_pp_$g" 1024 1 16 $GREEDY PIPE_ALLOC_STEPS=64
    swap_mark "e0_lim_cache_pp_$g" after
    swap_mark - before
    PP_STAGES_2="0-19,20-39" CACHE_GB=$g run_hybrid "e0_lim_cache_hy_$g" 1024 1 16 $GREEDY PIPE_ALLOC_STEPS=64
    swap_mark "e0_lim_cache_hy_$g" after
  done
  "$PY" experiments/analysis/limits.py "$RESULTS" --quality-steps "$q"
  log "review results/config.local.suggested.sh and copy it into experiments/config.local.sh before E1"
}

cal() {
  local o=$E0_OFFSET
  log "E0 calibration runs (48 steps, routing traces)"
  ROUTE=1 run_round "e0_cal_single_b1024|0|1024|48|1024|$o|$GREEDY" "e0_cal_single_b256|1|256|48|256|$o|$GREEDY" \
                    "e0_cal_single_b64|2|64|48|64|$o|$GREEDY" "e0_cal_single_b16|3|16|48|16|$o|$GREEDY"
  ROUTE=1 run_round "e0_cal_single_b256s16|0|256|48|16|$o|PROMPT_FILE=$POOL PIPE_TEMP=1.0" \
                    "e0_cal_single_b512|1|512|48|512|$o|$GREEDY" "e0_cal_single_b128|2|128|48|128|$o|$GREEDY" \
                    "e0_cal_single_b32|3|32|48|32|$o|$GREEDY"
  PP_STAGES_2="0-19,20-39" run_hybrid e0_cal_hybrid_c128 128 1 48 $GREEDY
  PP_STAGES_2="0-19,20-39" run_hybrid e0_cal_hybrid_c512 512 1 48 $GREEDY
  "$PY" experiments/analysis/collect.py "$RESULTS" --pattern 'e0_*' --out "$RESULTS/summary_e0"
  "$PY" experiments/analysis/routing.py stats "$RESULTS"/e0_cal_single_* --out "$RESULTS/routing_stats_e0.json"
  local hs=()
  [ -f "$RESULTS/e0_hosts.json" ] && hs=(--host-speed "$RESULTS/e0_hosts.json")
  "$PY" experiments/model/working_set.py calibrate --summary "$RESULTS/summary_e0.jsonl" --pattern 'e0_cal_*' \
    --popularity "$RESULTS/routing_stats_e0.json" "${hs[@]}"
  "$PY" experiments/model/working_set.py predict --popularity "$RESULTS/routing_stats_e0.json" --cache-sweep 4,6,8,10,12
  log "E0 done. Pre-register before E1:"
  log "  git add experiments/model/params.json experiments/model/predictions_e1.json && git commit -m 'E1 pre-registration'"
}

case "$STAGE" in
  preflight) preflight ;;
  hosts | sharded | limits | cal)
    telemetry_start
    "$STAGE"
    telemetry_stop ;;
  all)
    preflight
    telemetry_start
    hosts
    sharded
    limits
    cal
    telemetry_stop ;;
  *) echo "usage: $0 [preflight|hosts|sharded|limits|cal|all]" >&2; exit 2 ;;
esac
