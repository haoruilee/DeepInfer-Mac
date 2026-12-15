#!/usr/bin/env bash
# E2: does the workload decide? C = 256 rows on the cluster as 256 / S prompts x S sampled continuations
# (best-of-n / majority voting), S = 1, 4, 16, 64, replicated (dp) and pooled (pp), temperature 1.0, plus
# S = 16 at temperature 0.6. 256 decode steps, routing traces on every run.
#
#   experiments/e2_workload.sh [run|analyze|all]          (default: all, about 12 h)
#
# Pass criteria (PLAN.md, E2): model error per run reported (same K1 threshold as E1); K4 decides whether
# the sibling-sampling claim survives (dp, S = 16: U(S=1) / U(16) >= 2).
source "$(dirname "$0")/lib.sh"
STAGE=${1:-all}
C=256
STEPS=256
trap 'kill_runs; telemetry_stop; exit 130' INT TERM

run() {
  require_preregistration
  [ "$PP_STAGES_4" = auto ] && PP_STAGES_4=$(predicted_stages 4)
  telemetry_start
  local k=0 S arm
  for S in 1 4 16 64; do
    for arm in $([ $((k % 2)) = 0 ] && echo "dp pp" || echo "pp dp"); do
      ROUTE=1 BASE_OFFSET=0 "run_$arm" "e2_${arm}_s${S}_t1p0" $C "$S" $STEPS PROMPT_FILE=$POOL PIPE_TEMP=1.0
    done
    k=$((k + 1))
  done
  for arm in dp pp; do
    ROUTE=1 BASE_OFFSET=0 "run_$arm" "e2_${arm}_s16_t0p6" $C 16 $STEPS PROMPT_FILE=$POOL PIPE_TEMP=0.6
  done
  telemetry_stop
}

analyze() {
  "$PY" experiments/analysis/collect.py "$RESULTS" --pattern 'e2_*' --out "$RESULTS/summary_e2"
  "$PY" experiments/analysis/routing.py stats "$RESULTS"/e2_* --out "$RESULTS/routing_stats_e2.json"
  "$PY" experiments/model/working_set.py validate "$RESULTS/summary_e2.jsonl" --pattern 'e2_*' \
    --out experiments/model/validation_e2.json
  "$PY" experiments/analysis/siblings.py "$RESULTS"
}

case "$STAGE" in
  run) run ;;
  analyze) analyze ;;
  all) run; analyze ;;
  *) echo "usage: $0 [run|analyze|all]" >&2; exit 2 ;;
esac
