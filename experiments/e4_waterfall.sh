#!/usr/bin/env bash
# E4: which mechanisms matter? Leave-one-out ablation with repeats, so that effects inside run-to-run noise
# are reported as such and dropped from the contribution list.
#
#   experiments/e4_waterfall.sh [single|pp|analyze|all]          (default: all, about 10 h)
#
#   single   9 configurations on one Mac each (256 distinct prompts, greedy, 48 steps): the full engine,
#            each mechanism switched off alone, and everything off. Latin rectangle: in round r, Mac h runs
#            configuration (r + h) mod 9, so every configuration runs once on every Mac (the pairs) and the
#            Macs' speed differences and the time-of-run drift cancel in the paired ratios
#   pp       the pipeline-only mechanisms on a 4-stage pipeline, C = 1024, 48 steps, 2 interleaved repeats
#   analyze  paired ratios (configuration / full engine) with 95% t intervals -> results/e4_*.json, figure
#
# Pass criteria (PLAN.md, E4): none; every mechanism whose interval contains 1 is labelled "within noise"
# in the paper.
source "$(dirname "$0")/lib.sh"
STAGE=${1:-all}
GREEDY="PROMPT_FILE=$POOL PIPE_TEMP=0"
trap 'kill_runs; telemetry_stop; exit 130' INT TERM

NAMES=(base noloopcut lru noreadahead nohitfirst noasyncdb nogatherqmm noreserve naive)
ENVS=(""
      "STORE_LOOP_CUT=0"
      "DEEPINFER_CACHE_POLICY=lru"
      "BT_READAHEAD=0 BT_GROUPS_AHEAD=0"
      "BT_HIT_FIRST=0"
      "BT_ASYNC_DB=0"
      "BT_GATHER_QMM=0"
      "STORE_RESERVE=0"
      "STORE_LOOP_CUT=0 DEEPINFER_CACHE_POLICY=lru BT_READAHEAD=0 BT_GROUPS_AHEAD=0 BT_HIT_FIRST=0 BT_ASYNC_DB=0 BT_GATHER_QMM=0 STORE_RESERVE=0")
PP_NAMES=(base nocrosswave noreplan lru)
PP_ENVS=("" "BT_CROSSWAVE_ANCHORS=0" "PIPE_REPLAN_SLABS=0" "DEEPINFER_CACHE_POLICY=lru")

single() {
  local n=${#NAMES[@]} r h c jobs
  log "E4 single-Mac ablation: $n configurations x $NHOSTS Macs"
  for r in $(seq 0 $((n - 1))); do
    jobs=()
    for h in $(seq 0 $((NHOSTS - 1))); do
      c=$(((r + h) % n))
      jobs+=("e4_${NAMES[$c]}_h$h|$h|256|48|256|0|$GREEDY ${ENVS[$c]}")
    done
    run_round "${jobs[@]}"
  done
}

pp() {
  [ "$PP_STAGES_4" = auto ] && PP_STAGES_4=$(predicted_stages 4 2>/dev/null || echo "0-9,10-19,20-29,30-39")
  local rep k order
  for rep in 0 1; do
    order=$(seq 0 $((${#PP_NAMES[@]} - 1)))
    [ $rep = 1 ] && order=$(echo "$order" | sort -rn)
    for k in $order; do
      BASE_OFFSET=0 run_pp "e4pp_${PP_NAMES[$k]}_rep$rep" 1024 1 48 $GREEDY ${PP_ENVS[$k]}
    done
  done
}

analyze() {
  "$PY" experiments/analysis/collect.py "$RESULTS" --pattern 'e4*' --out "$RESULTS/summary_e4"
  "$PY" experiments/analysis/paired.py "$RESULTS/summary_e4.jsonl" --pattern 'e4_*' --base base \
    --out "$RESULTS/e4_single.json"
  "$PY" experiments/analysis/paired.py "$RESULTS/summary_e4.jsonl" --pattern 'e4pp_*' --base base \
    --out "$RESULTS/e4_pp.json"
  "$PY" experiments/analysis/ablation_plot.py "$RESULTS/e4_single.json" "$RESULTS/e4_pp.json" \
    --out "$RESULTS/fig_e4_ablation"
}

case "$STAGE" in
  single | pp)
    telemetry_start
    "$STAGE"
    telemetry_stop ;;
  analyze) analyze ;;
  all)
    telemetry_start
    single
    pp
    telemetry_stop
    analyze ;;
  *) echo "usage: $0 [single|pp|analyze|all]" >&2; exit 2 ;;
esac
