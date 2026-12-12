#!/bin/bash
# Morning 4-Mac Deep Breakthrough & Peer-Algorithm Showdown Suite (driven from dev = rank 2).
# Ranks: 0 = M4 (.1), 1 = M3 (.2), 2 = dev M4 (.3), 3 = new M4 (.4).
set -u
cd ~/DeepInfer-Mac
mkdir -p ~/runs

M4=test-ds-2@192.168.2.1
M3=deepinfer@192.168.2.2
M4B=deepinfer@192.168.2.4

pull_logs() {
  local tag=$1
  rsync -a "${M4}:runs/${tag}_r0.log" ~/runs/ 2>/dev/null || true
  rsync -a "${M3}:runs/${tag}_r1.log" ~/runs/ 2>/dev/null || true
  rsync -a "${M4B}:runs/${tag}_r3.log" ~/runs/ 2>/dev/null || true
  rsync -a "${M4}:runs/therm.log" ~/runs/m4_therm.log 2>/dev/null || true
  rsync -a "${M3}:runs/therm.log" ~/runs/m3_therm.log 2>/dev/null || true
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

start_telemetry

run_exp() {
  local tag=$1 cool=$2 env_str=$3
  shift 3
  local t0=$(date +%s)
  echo "================================================================"
  echo "#### $tag START $(date '+%Y-%m-%d %H:%M:%S')"
  EP_ENV="$env_str" "$@"
  local rc=$?
  local t1=$(date +%s)
  echo "$tag $t0 $t1" >> ~/runs/cold_index.txt
  pull_logs "$tag"
  echo "#### $tag DONE (rc=$rc, $((t1 - t0))s) $(date '+%Y-%m-%d %H:%M:%S')"
  [ "$cool" -gt 0 ] && sleep "$cool"
  return $rc
}

# 1. 4-step Ultra-Batch Envelope Probe at ROWS=3840 (15,360 concurrent sequences across 64 distinct prompts!)
run_exp smoke_p4_v4_b3840 30 "CACHE_GB=3.9 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh smoke_p4_v4_b3840 0-9,10-19,20-29,30-39 3840 4 4

ULTRA_ROWS=$(.venv/bin/python - <<'PY'
import glob, json, os
peaks = []
for p in sorted(glob.glob(os.path.expanduser("~/runs/smoke_p4_v4_b3840_r*.log"))):
    js = [json.loads(x) for x in open(p).read().splitlines() if x.startswith("{")]
    if js:
        peaks.append(js[-1].get("peak_GB", 24.0))
if len(peaks) == 4 and max(peaks) < 18.6:
    print(4096)
elif len(peaks) == 4 and max(peaks) < 20.8:
    print(3840)
else:
    print(3328)
PY
)
echo "Selected ULTRA_ROWS=$ULTRA_ROWS per wave ($((ULTRA_ROWS * 4)) concurrent sequences)"

# 2. Peer Algorithm Baseline A: FlexGen / GPipe Weight-Major Synchronized Multi-Stage Sweep (12 steps, 64 prompts, 8,192 rows)
run_exp cold_p4_flexgen64 60 "CACHE_GB=4.3 PROMPTS=16 PIPE_DISTINCT_WAVES=1 PIPE_SCHEDULE=flexgen" \
  scripts/pipe_launch.sh cold_p4_flexgen64 0-9,10-19,20-29,30-39 2048 4 12

# 3. Peer Algorithm Baseline B: Conventional LRU Expert Offloading + FIFO Waves (8 steps, 64 prompts, 8,192 rows)
run_exp cold_p4_lru_fifo64 60 "CACHE_GB=4.3 PROMPTS=16 PIPE_DISTINCT_WAVES=1 DEEPINFER_CACHE_POLICY=lru STORE_RESERVE=0 STORE_LOOP_CUT=0 BT_HIT_FIRST=0" \
  scripts/pipe_launch.sh cold_p4_lru_fifo64 0-9,10-19,20-29,30-39 2048 4 8

# 4. Matched-Batch v4 Breakthrough A/B on 64 Distinct Prompts (ROWS=2560, 24 steps = 245,760 tokens vs 118.93 tok/s prior)
run_exp cold_p4_v4_mixed64_b2560 60 "CACHE_GB=4.3 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh cold_p4_v4_mixed64_b2560 0-9,10-19,20-29,30-39 2560 4 24

# 5. Ultra-Batch v4 64-Prompt Multi-User Record (ROWS=$ULTRA_ROWS, 24 steps)
run_exp cold_p4_v4_mixed64_ultra 60 "CACHE_GB=3.9 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh cold_p4_v4_mixed64_ultra 0-9,10-19,20-29,30-39 "$ULTRA_ROWS" 4 24

# 6. Matched-Batch v4 Shared-Prompt A/B (ROWS=2560, 24 steps = 245,760 tokens vs 152.60 tok/s prior)
run_exp cold_p4_v4_same_b2560 60 "CACHE_GB=4.3 PROMPTS=1" \
  scripts/pipe_launch.sh cold_p4_v4_same_b2560 0-8,9-18,19-29,30-39 2560 4 24

# 7. Ultra-Batch v4 Shared-Prompt Record (ROWS=$ULTRA_ROWS, 24 steps, gated on Rank 0 battery >= 16%)
BATT_PCT=$(ssh -o ConnectTimeout=5 "$M4" "pmset -g batt" | grep -Eo '[0-9]+%' | head -1 | tr -d '%')
echo "Rank 0 battery check before cold_p4_v4_same_ultra: ${BATT_PCT:-0}%"
if [ "${BATT_PCT:-0}" -ge 16 ]; then
  run_exp cold_p4_v4_same_ultra 30 "CACHE_GB=3.9 PROMPTS=1" \
    scripts/pipe_launch.sh cold_p4_v4_same_ultra 0-8,9-18,19-29,30-39 "$ULTRA_ROWS" 4 24
fi

echo "==== ALL MORNING 4-MAC BREAKTHROUGH & PEER EXPERIMENTS COMPLETED $(date '+%Y-%m-%d %H:%M:%S') ===="
