#!/bin/bash
# Overnight 4-Mac Moonshot experimental suite (driven from dev = rank 2).
# Ranks: 0 = M4 (.1), 1 = M3 (.2), 2 = dev M4 (.3), 3 = new M4 (.4).
# Archives all 4 ranks' logs and telemetry to ~/runs/ after every run, with 90s thermal cooldowns.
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

start_telemetry() {
  for h in "$M4" "$M3" "$M4B"; do
    rsync -a scripts/sys_telemetry.py "$h:DeepInfer-Mac/scripts/"
    ssh -o ConnectTimeout=5 "$h" "cd ~/DeepInfer-Mac && (pgrep -f '[s]ys_telemetry.py' >/dev/null || nohup .venv/bin/python scripts/sys_telemetry.py >/dev/null 2>&1 </dev/null &)"
  done
  pgrep -f '[s]ys_telemetry.py' >/dev/null || nohup .venv/bin/python scripts/sys_telemetry.py >/dev/null 2>&1 </dev/null &
}

start_telemetry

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
  sleep 90
}

# 1. 4-Mac Wave Pipeline, Shared Prompt (30 steps, 2048x4 = 245,760 tokens): 100x+ milestone
run_exp cold_p4_same_bal "CACHE_GB=4.5 PROMPTS=1" \
  scripts/pipe_launch.sh cold_p4_same_bal 0-9,10-19,20-29,30-39 2048 4 30

# 2. Exo-style 1-Wave Equal-Layer 4-Mac Ring Baseline (12 steps, 16 prompts, 1 circulating wave)
run_exp cold_p4_exo_ring1 "CACHE_GB=4.5 PROMPTS=16 PIPE_REPLAN_SLABS=0 BT_GATHER_QMM=0 BT_READAHEAD=0" \
  scripts/pipe_launch.sh cold_p4_exo_ring1 0-9,10-19,20-29,30-39 2048 1 12

# 3. 4-Mac Wave Pipeline, 16 Unrelated Prompts (30 steps, ThermoIO-Split, 2048x4 = 245,760 tokens)
run_exp cold_p4_mixed16_bal "CACHE_GB=4.5 PROMPTS=16" \
  scripts/pipe_launch.sh cold_p4_mixed16_bal 0-10,11-21,22-30,31-39 2048 4 30

# 4. 4-Mac Expert Parallelism Baseline over 3-hop Thunderbolt Bridge (20 steps, B=880+800+960+880=3520)
run_exp cold_p4_ep4 "CACHE_GB=4 EP_SHARES=0.25,0.22,0.28,0.25" \
  scripts/ep_launch.sh cold_p4_ep4 speed 20 880 800 960 880

# 5. Matched 64-Request Controlled A/B Part 1: 64 distinct prompts in arrival FIFO waves (24 steps)
run_exp cold_p4_mixed64_fifo "CACHE_GB=4.5 PROMPTS=16 PIPE_DISTINCT_WAVES=1" \
  scripts/pipe_launch.sh cold_p4_mixed64_fifo 0-10,11-21,22-30,31-39 2048 4 24

# 6. Matched 64-Request Controlled A/B Part 2: exact same 64 prompts with AffinityWave packing (24 steps)
run_exp cold_p4_mixed64_aff "CACHE_GB=4.5 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh cold_p4_mixed64_aff 0-10,11-21,22-30,31-39 2048 4 24

# 7 & 8. Memory-envelope large-batch push: pick ROWS=2816 (11,264 seqs) if mixed16 peak < 19.2 GB, else 2560
BIG_ROWS=$(.venv/bin/python - <<'PY'
import glob, json, os
peaks = []
for p in glob.glob(os.path.expanduser("~/runs/cold_p4_mixed16_bal_r*.log")):
    js = [json.loads(x) for x in open(p).read().splitlines() if x.startswith("{")]
    if js:
        peaks.append(js[-1].get("peak_GB", 20.0))
print(2816 if peaks and max(peaks) < 19.2 else 2560)
PY
)
echo "Selected large-batch ROWS=$BIG_ROWS per wave ($((BIG_ROWS * 4)) concurrent sequences)"

run_exp cold_p4_mixed16_big "CACHE_GB=4.5 PROMPTS=16" \
  scripts/pipe_launch.sh cold_p4_mixed16_big 0-10,11-21,22-30,31-39 "$BIG_ROWS" 4 24

run_exp cold_p4_same_big "CACHE_GB=4.2 PROMPTS=1" \
  scripts/pipe_launch.sh cold_p4_same_big 0-9,10-19,20-29,30-39 "$BIG_ROWS" 4 24

echo "==== ALL 8 MOONSHOT 4-MAC EXPERIMENTS COMPLETED $(date '+%Y-%m-%d %H:%M:%S') ===="
