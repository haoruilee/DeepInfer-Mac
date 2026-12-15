#!/usr/bin/env bash
# E1: pool the laptops into a pipeline, or replicate? The deployment matrix on distinct prompts, run
# against the model's pre-registered predictions (experiments/model/predictions_e1.json, committed).
#
#   experiments/e1_deploy_matrix.sh [plan|main|seeds|maxcache|validate|all]     (default: all, ~22 h)
#
#   main      C = 64, 256, 1024, 4096 concurrent sequences x {dp, pp, hybrid} at CACHE_GB, every row its own
#             prompt, greedy, 64 decode steps (48 at C = 4096); arm order rotates with C; routing traces
#             for dp and pp at C = 256 and 1024
#   seeds     C = 256 and 1024 again on two fresh prompt samples (pool offsets 6000 and 12000)
#   maxcache  C = 256 and 1024 with every arm at the largest expert cache it holds (E0 limits): pipeline
#             stages hold fewer layers, so they can give the cache more memory
#   validate  summary -> working_set.py validate (per-run error, K1, which arm the model picks and the
#             throughput lost by following it, K2), the Pareto figure, routing statistics
#   plan      the runs and their predicted duration, nothing launched
#
# Pass criteria (PLAN.md, E1): every run status ok; median |model error| <= 25% (K1); report decision
# accuracy and regret whatever they are.
source "$(dirname "$0")/lib.sh"
STAGE=${1:-all}
GREEDY="PROMPT_FILE=$POOL PIPE_TEMP=0"
CS=(64 256 1024 4096)
ARMS=(dp pp hybrid)
trap 'kill_runs; telemetry_stop; exit 130' INT TERM

if [ "$STAGE" != validate ]; then
  require_preregistration
  for n in 4 2; do
    var=PP_STAGES_$n
    pred=$(predicted_stages $n)
    if [ "${!var}" = auto ]; then
      printf -v "$var" '%s' "$pred"
    elif [ "${!var}" != "$pred" ]; then
      log "warning: $var=${!var} differs from the pre-registered split $pred"
    fi
  done
  log "stages: 4-Mac $PP_STAGES_4, 2-Mac $PP_STAGES_2"
fi

steps_for() { if [ "$1" -ge 4096 ]; then echo 48; else echo 64; fi; }

arm_order() {  # arm_order K: the three arms rotated by K
  local k=$1 j
  for j in 0 1 2; do echo "${ARMS[$(((j + k) % 3))]}"; done
}

run_arm() {  # run_arm ARM TAG C STEPS [ENV...]
  local arm=$1
  shift
  local C=$2
  if [ $((C / NHOSTS)) -gt "$MAX_ROWS_PER_MAC" ]; then
    log "skip $1: $((C / NHOSTS)) rows per Mac exceeds MAX_ROWS_PER_MAC=$MAX_ROWS_PER_MAC (E0 limits)"
    return 0
  fi
  case $arm in
    dp) run_dp "$1" "$C" 1 "${@:3}" ;;
    pp) run_pp "$1" "$C" 1 "${@:3}" ;;
    hybrid) run_hybrid "$1" "$C" 1 "${@:3}" ;;
  esac
}

main() {
  local k=0 C arm route
  for C in "${CS[@]}"; do
    for arm in $(arm_order $k); do
      route=0
      if [ "$arm" != hybrid ] && { [ "$C" = 256 ] || [ "$C" = 1024 ]; }; then route=1; fi
      ROUTE=$route BASE_OFFSET=0 run_arm "$arm" "e1_${arm}_c${C}_s0" "$C" "$(steps_for "$C")" $GREEDY
    done
    k=$((k + 1))
  done
}

seeds() {
  local seed C arm k=1
  for seed in 1 2; do
    for C in 256 1024; do
      for arm in $(arm_order $k); do
        BASE_OFFSET=$((seed * 6000)) run_arm "$arm" "e1_${arm}_c${C}_s$seed" "$C" 64 $GREEDY
      done
      k=$((k + 1))
    done
  done
}

maxcache() {
  if [ -z "$DP_MAX_CACHE" ] || [ -z "$PP_MAX_CACHE" ] || [ -z "$HY_MAX_CACHE" ]; then
    log "maxcache skipped: set DP_MAX_CACHE, PP_MAX_CACHE, HY_MAX_CACHE in config.local.sh from E0 limits"
    return 0
  fi
  local C arm g k=2
  for C in 256 1024; do
    for arm in $(arm_order $k); do
      case $arm in dp) g=$DP_MAX_CACHE ;; pp) g=$PP_MAX_CACHE ;; hybrid) g=$HY_MAX_CACHE ;; esac
      CACHE_GB=$g BASE_OFFSET=0 run_arm "$arm" "e1_${arm}_c${C}_max_s0" "$C" 64 $GREEDY
    done
    k=$((k + 1))
  done
}

validate() {
  "$PY" experiments/analysis/collect.py "$RESULTS" --pattern 'e1_*' --out "$RESULTS/summary_e1"
  "$PY" experiments/model/working_set.py validate "$RESULTS/summary_e1.jsonl" --pattern 'e1_*' \
    --out experiments/model/validation_e1.json
  "$PY" experiments/analysis/pareto.py "$RESULTS/summary_e1.jsonl" --cache "$CACHE_GB"
  local traced=()
  for d in "$RESULTS"/e1_*_s0; do
    compgen -G "$d/h*/route_*.npz" >/dev/null && traced+=("$d")
  done
  if [ ${#traced[@]} -gt 0 ]; then
    "$PY" experiments/analysis/routing.py stats "${traced[@]}" --out "$RESULTS/routing_stats_e1.json"
  fi
}

plan() {
  "$PY" - "$REPO_DIR/experiments/model/predictions_e1.json" "$CACHE_GB" "${DP_MAX_CACHE:-}" "${PP_MAX_CACHE:-}" "${HY_MAX_CACHE:-}" <<'PY'
import json, sys
pre = json.load(open(sys.argv[1]))
cache = float(sys.argv[2])
mx = {"dp": sys.argv[3], "pp": sys.argv[4], "hybrid": sys.argv[5]}
pts = {(p["arm"], p["C"], round(p["cache_gb"], 1)): p for p in pre["points"] if p["sib"] == 1}
overhead = 420  # model load, cool-down, log pull
def run_s(arm, C, steps, gb):
    p = pts.get((arm, C, round(gb, 1)))
    return None if p is None else p["prefill_s"] + steps * p["tpot_s"] + overhead
tot = {}
for C in (64, 256, 1024, 4096):
    for arm in ("dp", "pp", "hybrid"):
        steps = 48 if C >= 4096 else 64
        t = run_s(arm, C, steps, cache)
        tot["main"] = tot.get("main", 0) + (t or 0)
        print(f"main     {arm:6s} C={C:5d} {steps} steps: {'?' if t is None else f'{t / 3600:.2f} h'}")
for C in (256, 1024):
    for arm in ("dp", "pp", "hybrid"):
        tot["seeds"] = tot.get("seeds", 0) + 2 * (run_s(arm, C, 64, cache) or 0)
        if mx[arm]:
            tot["maxcache"] = tot.get("maxcache", 0) + (run_s(arm, C, 64, float(mx[arm])) or 0)
for k, v in tot.items():
    print(f"{k:9s} {v / 3600:5.1f} h (predicted)")
print(f"total     {sum(tot.values()) / 3600:5.1f} h")
PY
}

case "$STAGE" in
  plan) plan ;;
  main | seeds | maxcache)
    telemetry_start
    "$STAGE"
    telemetry_stop ;;
  validate) validate ;;
  all)
    plan
    telemetry_start
    main
    seeds
    maxcache
    telemetry_stop
    validate ;;
  *) echo "usage: $0 [plan|main|seeds|maxcache|validate|all]" >&2; exit 2 ;;
esac
