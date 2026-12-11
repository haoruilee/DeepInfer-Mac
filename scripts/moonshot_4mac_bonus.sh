#!/bin/bash
# Surgical 2-run 4-Mac rebalancing follow-up after inspecting moonshot_4mac.sh stage telemetry.
# 1. cold_p4_same_rebal: shifts 0-9,10-19,20-29,30-39 -> 0-8,9-18,19-29,30-39 (relieving Rank 0 19.1s -> Rank 2 14.6s)
# 2. cold_p4_mixed64_aff_big: shifts 11/11/9/9 -> 0-9,10-19,20-29,30-39 at ROWS=2560 + AffinityWave on 64 distinct prompts
set -u
cd ~/DeepInfer-Mac
mkdir -p ~/runs

M4=test-ds-2@192.168.2.1
M3=deepinfer@192.168.2.2
M4B=deepinfer@192.168.2.4

pull_logs() {
  local tag=$1
  rsync -a "$M4:runs/${tag}_r0.log" ~/runs/ 2>/dev/null || true
  rsync -a "$M3:runs/${tag}_r1.log" ~/runs/ 2>/dev/null || true
  rsync -a "$M4B:runs/${tag}_r3.log" ~/runs/ 2>/dev/null || true
  rsync -a "$M4:runs/therm.log" ~/runs/m4_therm.log 2>/dev/null || true
  rsync -a "$M3:runs/therm.log" ~/runs/m3_therm.log 2>/dev/null || true
  rsync -a "$M4:runs/telemetry.jsonl" ~/runs/m4_telemetry.jsonl 2>/dev/null || true
  rsync -a "$M3:runs/telemetry.jsonl" ~/runs/m3_telemetry.jsonl 2>/dev/null || true
  rsync -a "$M4B:runs/telemetry.jsonl" ~/runs/m4b_telemetry.jsonl 2>/dev/null || true
  cp -f ~/runs/telemetry.jsonl ~/runs/dev_telemetry.jsonl 2>/dev/null || true
}

run_exp() {
  local tag=$1 env_str=$2
  shift 2
  local t0=$(date +%s)
  echo "================================================================"
  echo "#### $tag START $(date '+%Y-%m-%d %H:%M:%S')"
  EP_ENV="$env_str" "$@"
  local rc=$?
  local t1=$(date +%s)
  echo "$tag $t0 $t1" >> ~/runs/cold_index.txt
  pull_logs "$tag"
  echo "#### $tag DONE (rc=$rc, $((t1 - t0))s) $(date '+%Y-%m-%d %H:%M:%S')"
  sleep 60
}

# Run 9: Rebalanced 4-Mac Shared-Prompt Large-Batch (ROWS=2560, 24 steps, 245,760 tokens)
run_exp cold_p4_same_rebal "CACHE_GB=4.2 PROMPTS=1" \
  scripts/pipe_launch.sh cold_p4_same_rebal 0-8,9-18,19-29,30-39 2560 4 24

# Safety check on Rank 0 battery (bus-powered over Thunderbolt) before 64-prompt run
BATT_PCT=$(ssh -o ConnectTimeout=5 "$M4" "pmset -g batt" | grep -Eo '[0-9]+%' | head -1 | tr -d '%')
echo "Rank 0 battery check before cold_p4_mixed64_aff_big: ${BATT_PCT:-0}%"
if [ "${BATT_PCT:-0}" -ge 20 ]; then
  # Run 10: Rebalanced 4-Mac 64-Prompt AffinityWave Large-Batch (ROWS=2560, 24 steps, 245,760 tokens)
  run_exp cold_p4_mixed64_aff_big "CACHE_GB=4.3 PROMPTS=16 PIPE_AFFINITY=1" \
    scripts/pipe_launch.sh cold_p4_mixed64_aff_big 0-9,10-19,20-29,30-39 2560 4 24
else
  echo "Skipping cold_p4_mixed64_aff_big because Rank 0 battery (${BATT_PCT}%) < 20%"
fi

echo "==== BONUS 4-MAC REBALANCED RUNS COMPLETED $(date '+%Y-%m-%d %H:%M:%S') ===="
