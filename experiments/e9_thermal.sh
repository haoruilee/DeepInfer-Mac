#!/usr/bin/env bash
# E9: does the passive-thermal DVFS model predict how a fanless Mac slows down over an hour, and that the
# slowdown grows with the batch (DVFS slows only row-proportional GPU work, not the SSD-bound part)?
#
#   experiments/e9_thermal.sh [run|analyze|all]          (default: all, about 3 h)
#
#   run      2 rounds from a cold start (every Mac below COOL_TEMP_C), about 1 h of decode each, telemetry on.
#            Round 0: Macs 0, 1 decode C = 64 rows, Macs 2, 3 decode C = E9_LARGE rows; round 1 swaps them, so
#            every Mac (they differ: m4, m3, m4_dev, m4) runs both sizes. Distinct greedy pool prompts, the same
#            ones (offset 0) on every Mac, so Macs differ only in hardware.
#            Steps are sized for E9_DECODE_S of decode from E0's unthrottled step time at the nearest batch
#            (results/summary_e0.jsonl), at least 48; E9_STEPS_SMALL / E9_STEPS_LARGE override
#   analyze  experiments/analysis/thermal.py -> results/e9_thermal.json, results/fig_e9_thermal.{png,pdf}
#
# Pass criteria (PLAN.md, E9): median |error| of the predicted steady step time <= 15% and the measured
# slowdown T_inf / T_0 larger at E9_LARGE than at 64, as predicted. No parameter is fitted to E9.
source "$(dirname "$0")/lib.sh"
STAGE=${1:-all}
: "${E9_SMALL:=64}"
: "${E9_LARGE:=$QUALITY_ROWS}"
: "${E9_DECODE_S:=3600}"
: "${E9_KINDS:=m4,m3,m4_dev,m4}"           # node preset of each Mac in HOSTS order (thermal.py --kinds)
GREEDY="PROMPT_FILE=$POOL PIPE_TEMP=0"
trap 'kill_runs; telemetry_stop; exit 130' INT TERM

steps_for() {  # steps_for C DEFAULT CAP: steps that take about E9_DECODE_S at C rows, from E0's step time
  "$PY" - "$RESULTS/summary_e0.jsonl" "$1" "$E9_DECODE_S" "$2" "$3" <<'PY'
import json, os, re, sys
import numpy as np
path, C, budget, default, cap = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
pts = {}
if os.path.exists(path):
    for line in open(path):
        r = json.loads(line)
        if re.fullmatch(r"e0_cal_single_b\d+", r.get("tag", "")) and r.get("status") == "ok" and r.get("tpot_s"):
            pts[int(r["C"])] = float(r["tpot_s"])
if len(pts) < 2:
    print(f"E9: no E0 calibration step times, using {default} steps for C={C}", file=sys.stderr)
    print(default)
    sys.exit()
x, y = np.log(sorted(pts)), np.log([pts[c] for c in sorted(pts)])
lc = np.log(C)
i = int(np.clip(np.searchsorted(x, lc) - 1, 0, len(x) - 2))  # bracketing segment, extended at both ends
step = float(np.exp(y[i] + (y[i + 1] - y[i]) * (lc - x[i]) / (x[i + 1] - x[i])))
n = max(48, min(cap, int(budget / step)))
print(f"E9: C={C} unthrottled step {step:.2f} s (E0 calibration) -> {n} steps", file=sys.stderr)
print(n)
PY
}

run() {
  [ -n "$E9_LARGE" ] || { echo "E9_LARGE (default QUALITY_ROWS) is unset: set it from results/e0_limits.json" >&2; exit 1; }
  local s_small s_large r h c n tag jobs
  s_small=${E9_STEPS_SMALL:-$(steps_for "$E9_SMALL" 600 2048)}
  # the large batch's KV state is sized for QUALITY_STEPS (E0 limits): never decode past it
  s_large=${E9_STEPS_LARGE:-$(steps_for "$E9_LARGE" 120 "$QUALITY_STEPS")}
  log "E9: C=$E9_SMALL for $s_small steps, C=$E9_LARGE for $s_large steps"
  for r in 0 1; do
    jobs=()
    for h in $(seq 0 $((NHOSTS - 1))); do
      if [ $(((h / 2 + r) % 2)) -eq 0 ]; then
        c=$E9_SMALL n=$s_small tag=e9_c${E9_SMALL}_h$h
      else
        c=$E9_LARGE n=$s_large tag=e9_cL_h$h
      fi
      jobs+=("$tag|$h|$c|$n|$c|0|$GREEDY")
    done
    run_round "${jobs[@]}"
  done
}

analyze() {
  "$PY" experiments/analysis/thermal.py "$RESULTS" --pattern 'e9_*' --kinds "$E9_KINDS" --skip-s 30
}

case "$STAGE" in
  run)
    telemetry_start
    run
    telemetry_stop ;;
  analyze) analyze ;;
  all)
    telemetry_start
    run
    telemetry_stop
    analyze ;;
  *) echo "usage: $0 [run|analyze|all]" >&2; exit 2 ;;
esac
