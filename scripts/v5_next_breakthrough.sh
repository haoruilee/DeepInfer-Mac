#!/bin/bash
# Tonight's Extreme Fan-Cooled 4-Mac v5 Breakthrough + Live Showcase Suite (driven from dev = Rank 2).
# Automatically records 5s 4-node telemetry (`thermal_state`, CPU/GPU load, RSS, NVMe I/O, battery/AC),
# auto-detects the 1-hop Thunderbolt ring (`10.77.30.1`) via `pipe_launch.sh` when plugged in, and
# streams live sampled tokens to `http://127.0.0.1:8765` (Live Cluster mode) for 60 FPS video capture.

set -u
cd ~/DeepInfer-Mac
mkdir -p ~/runs

M4="test-ds-2@192.168.2.1"
M3="deepinfer@192.168.2.2"
M4B="deepinfer@192.168.2.4"

pull_logs() {
  local tag=$1
  rsync -a "${M4}:runs/${tag}_r0.log" ~/runs/ 2>/dev/null || true
  rsync -a "${M3}:runs/${tag}_r1.log" ~/runs/ 2>/dev/null || true
  rsync -a "${M4B}:runs/${tag}_r3.log" ~/runs/ 2>/dev/null || true
  rsync -a "${M4}:runs/telemetry.jsonl" ~/runs/m4_telemetry.jsonl 2>/dev/null || true
  rsync -a "${M3}:runs/telemetry.jsonl" ~/runs/m3_telemetry.jsonl 2>/dev/null || true
  rsync -a "${M4B}:runs/telemetry.jsonl" ~/runs/m4b_telemetry.jsonl 2>/dev/null || true
  cp -f ~/runs/telemetry.jsonl ~/runs/dev_telemetry.jsonl 2>/dev/null || true
}

start_telemetry() {
  for h in "$M4" "$M3" "$M4B"; do
    rsync -a scripts/sys_telemetry.py "${h}:DeepInfer-Mac/scripts/"
    ssh -o ConnectTimeout=5 "$h" "pkill -f '[s]ys_telemetry.py' || true; cd ~/DeepInfer-Mac && nohup .venv/bin/python scripts/sys_telemetry.py >/dev/null 2>&1 </dev/null &"
  done
  pkill -f '[s]ys_telemetry.py' || true
  nohup .venv/bin/python scripts/sys_telemetry.py >/dev/null 2>&1 </dev/null &
}

stop_telemetry() {
  for h in "$M4" "$M3" "$M4B"; do
    ssh -o ConnectTimeout=5 "$h" "pkill -f '[s]ys_telemetry.py' || true" 2>/dev/null || true
  done
  pkill -f '[s]ys_telemetry.py' || true
}

trap stop_telemetry EXIT

echo "=== Checking 4-Mac battery, AC power, thermal state, and 1-hop Thunderbolt ring status ==="
: > ~/runs/live_showcase.jsonl
scripts/setup_tb_ring.sh status
start_telemetry

LIVE_ENV="PIPE_SHOWCASE_FILE=$HOME/runs/live_showcase.jsonl PIPE_UI_RANK=2"

run_exp() {
  local tag=$1 cool=$2 env_str=$3
  shift 3
  local t0=$(date +%s)
  echo "================================================================"
  echo "#### $tag START $(date '+%Y-%m-%d %H:%M:%S')"
  EP_ENV="$LIVE_ENV $env_str" "$@"
  local rc=$?
  local t1=$(date +%s)
  echo "$tag $t0 $t1" >> ~/runs/cold_index.txt
  pull_logs "$tag"
  echo "#### $tag DONE (rc=$rc, $((t1 - t0))s) $(date '+%Y-%m-%d %H:%M:%S')"
  [ "$cool" -gt 0 ] && sleep "$cool"
  return $rc
}

# 1. Matched Fan-Cooled v5 Shared-Prompt Sprint (2560 x 4 = 10,240 sequences, 24 steps -> direct A/B vs passive v4 165.7 tok/s)
run_exp fan_p4_v5_same_b2560 40 "CACHE_GB=4.3 PROMPTS=1" \
  scripts/pipe_launch.sh fan_p4_v5_same_b2560 0-8,9-18,19-29,30-39 2560 4 24

# 2. Fan-Cooled Ultra-Batch Shared-Prompt Maximum-Throughput Sprint (3840 x 4 = 15,360 sequences, 16 steps -> targeting 180-200+ tok/s!)
run_exp fan_p4_v5_same_b3840 45 "CACHE_GB=3.9 PROMPTS=1" \
  scripts/pipe_launch.sh fan_p4_v5_same_b3840 0-8,9-18,19-29,30-39 3840 4 16

# 3. Fan-Cooled YOCO-Rebalanced 64-Prompt Ultra Sprint (3328 x 4 = 13,312 sequences, 64 distinct prompts, 24 steps -> direct A/B vs passive v4 130.7 tok/s)
run_exp fan_p4_v5_mixed64_yoco_b3328 30 "CACHE_GB=3.9 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh fan_p4_v5_mixed64_yoco_b3328 0-8,9-17,18-28,29-39 3328 4 24
