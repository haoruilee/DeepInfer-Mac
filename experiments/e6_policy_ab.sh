#!/usr/bin/env bash
# E6: does the replacement rule matter on the real machine, against strong alternatives and not only LRU?
# Four policies (lru, cycle = ours, lfu = decayed LFU, partition = equal per-layer shares) at two cache sizes
# and two workloads, on single Macs, in Latin squares; plus the same demand replayed through every policy
# and Belady's MIN (the offline optimum) to show how much any online rule could still gain.
#
#   experiments/e6_policy_ab.sh [run|trace|analyze|all]          (default: all, about 8 h)
#
#   run      for each (workload, cache): 4 rounds, in round r Mac h runs policy (r + h) mod 4, so every policy
#            runs once on every Mac; 256 rows, 48 steps. Workloads: dist (256 distinct prompts, greedy) and
#            sib16 (16 prompts x 16 samples, T = 1.0). Caches 3.0 and 4.5 GB (tags c30, c45)
#   trace    one routing-traced run per workload (cycle, 4.5 GB, 96 steps) for the replay
#   analyze  paired ratios against lru per (workload, cache) -> results/e6_live.json + figure; replay of the
#            traces through lru, lfu, partition, cycle and MIN at both cache sizes -> results/e6_replay.json
#
# Pass criteria (PLAN.md, E6): none; a policy is a contribution only where its interval excludes 1.
source "$(dirname "$0")/lib.sh"
STAGE=${1:-all}
POLICIES=(lru cycle lfu partition)
trap 'kill_runs; telemetry_stop; exit 130' INT TERM

wl_env() {  # wl_env WORKLOAD -> "PROMPTS|ENV"
  case $1 in
    dist) echo "256|PROMPT_FILE=$POOL PIPE_TEMP=0" ;;
    sib16) echo "16|PROMPT_FILE=$POOL PIPE_TEMP=1.0" ;;
  esac
}

run() {
  local wl gb lab r h p spec prompts envs jobs
  for wl in dist sib16; do
    spec=$(wl_env $wl)
    prompts=${spec%%|*}
    envs=${spec#*|}
    for gb in 3.0 4.5; do
      lab=c${gb/./}
      log "E6 $wl at $gb GB"
      for r in 0 1 2 3; do
        jobs=()
        for h in $(seq 0 $((NHOSTS - 1))); do
          p=${POLICIES[$(((r + h) % 4))]}
          jobs+=("e6_${wl}_${lab}_${p}_h$h|$h|256|48|$prompts|0|$envs CACHE_GB=$gb DEEPINFER_CACHE_POLICY=$p")
        done
        run_round "${jobs[@]}"
      done
    done
  done
}

trace() {
  local wl spec
  for wl in dist sib16; do
    spec=$(wl_env $wl)
    ROUTE=1 run_single "e6_trace_$wl" 0 256 96 "${spec%%|*}" 0 ${spec#*|} CACHE_GB=4.5
  done
}

analyze() {
  "$PY" experiments/analysis/collect.py "$RESULTS" --pattern 'e6_*' --out "$RESULTS/summary_e6"
  "$PY" experiments/analysis/paired.py "$RESULTS/summary_e6.jsonl" --pattern 'e6_*_h*' --base lru --out "$RESULTS/e6_live.json"
  "$PY" experiments/analysis/ablation_plot.py "$RESULTS/e6_live.json" --out "$RESULTS/fig_e6_policies"
  local wl
  for wl in dist sib16; do
    [ -d "$RESULTS/e6_trace_$wl" ] || continue
    "$PY" experiments/analysis/routing.py replay "$RESULTS/e6_trace_$wl" --cache-gb 3,4.5 \
      --policies lru,lfu,partition,cycle,opt --out "$RESULTS/e6_replay_$wl.json"
  done
}

case "$STAGE" in
  run | trace)
    telemetry_start
    "$STAGE"
    telemetry_stop ;;
  analyze) analyze ;;
  all)
    telemetry_start
    run
    trace
    telemetry_stop
    analyze ;;
  *) echo "usage: $0 [run|trace|analyze|all]" >&2; exit 2 ;;
esac
