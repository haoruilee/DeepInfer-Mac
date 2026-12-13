#!/bin/bash
# Resume & complete the interrupted 100-step (1,024,000-token, 400-wave) 4-Mac marathon
# with caffeinate -is sleep guards across all 4 ranks, followed by zero-swap 64K 748.5B E2E prefill A/B on AC-powered Rank 3 (.4).

set -u
cd ~/DeepInfer-Mac
mkdir -p ~/runs paper/logs

M4="test-ds-2@192.168.2.1"
M3="deepinfer@192.168.2.2"
M4B="deepinfer@192.168.2.4"
SSH_OPTS=(-o ServerAliveInterval=30 -o ServerAliveCountMax=40)

pull_logs() {
  local tag=$1
  rsync -a "${M4}:runs/${tag}_r*.log" ~/runs/ 2>/dev/null || true
  rsync -a "${M3}:runs/${tag}_r*.log" ~/runs/ 2>/dev/null || true
  rsync -a "${M4B}:runs/${tag}_r*.log" ~/runs/ 2>/dev/null || true
  rsync -a "${M4}:runs/telemetry.jsonl" ~/runs/m4_telemetry.jsonl 2>/dev/null || true
  rsync -a "${M3}:runs/telemetry.jsonl" ~/runs/m3_telemetry.jsonl 2>/dev/null || true
  rsync -a "${M4B}:runs/telemetry.jsonl" ~/runs/m4b_telemetry.jsonl 2>/dev/null || true
  cp -f ~/runs/telemetry.jsonl ~/runs/dev_telemetry.jsonl 2>/dev/null || true
}

start_telemetry() {
  for h in "$M4" "$M3" "$M4B"; do
    rsync -a scripts/sys_telemetry.py "${h}:DeepInfer-Mac/scripts/"
    ssh "${SSH_OPTS[@]}" "$h" "pkill -f '[s]ys_telemetry.py' || true; cd ~/DeepInfer-Mac && nohup caffeinate -is .venv/bin/python scripts/sys_telemetry.py >/dev/null 2>&1 </dev/null &"
  done
  pkill -f '[s]ys_telemetry.py' || true
  nohup caffeinate -is .venv/bin/python scripts/sys_telemetry.py >/dev/null 2>&1 </dev/null &
}

stop_telemetry() {
  for h in "$M4" "$M3" "$M4B"; do
    ssh -o ConnectTimeout=5 "$h" "pkill -f '[s]ys_telemetry.py' || true" 2>/dev/null || true
  done
  pkill -f '[s]ys_telemetry.py' || true
}
trap stop_telemetry EXIT

# Remove incomplete cold_index entry from 06:11 AM interrupted attempt so telemetry window strictly matches the completed marathon
if [ -f ~/runs/cold_index.txt ]; then
  grep -v '^fan_p4_v5_marathon100_mixed64_b2560 ' ~/runs/cold_index.txt > ~/runs/cold_index.txt.tmp && mv ~/runs/cold_index.txt.tmp ~/runs/cold_index.txt
fi

start_telemetry

echo "================================================================"
echo "#### RESUMING 1/2: fan_p4_v5_marathon100_mixed64_b2560 (100 steps = 1,024,000 tokens, 400 waves) START $(date '+%Y-%m-%d %H:%M:%S')"
t0=$(date +%s)
EP_ENV="CACHE_GB=3.9 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh fan_p4_v5_marathon100_mixed64_b2560 0-8,9-17,18-28,29-39 2560 4 100
rc1=$?
t1=$(date +%s)
echo "fan_p4_v5_marathon100_mixed64_b2560 $t0 $t1" >> ~/runs/cold_index.txt
pull_logs fan_p4_v5_marathon100_mixed64_b2560
.venv/bin/python scripts/archive_cluster_runs.py
.venv/bin/python scripts/archive_raw_traces.py
echo "#### fan_p4_v5_marathon100_mixed64_b2560 DONE (rc=$rc1, $((t1 - t0))s) $(date '+%Y-%m-%d %H:%M:%S')"

echo "================================================================"
echo "#### RESUMING 2/2: Zero-Swap 64K 748.5B End-to-End Prefill A/B on AC-powered Rank 3 (.4) START $(date '+%Y-%m-%d %H:%M:%S')"
rsync -a --exclude '__pycache__' ~/DeepInfer-Mac/deepinfer_mac ~/DeepInfer-Mac/scripts "${M4B}:DeepInfer-Mac/"
rsync -a ~/DeepInfer-Mac/paper/logs/e2e_long_prefill_m4.json "${M4B}:DeepInfer-Mac/paper/logs/e2e_long_prefill_m4.json"
ssh "${SSH_OPTS[@]}" "$M4B" "cd ~/DeepInfer-Mac && caffeinate -is .venv/bin/python scripts/bench_e2e_long_prefill.py --contexts 65536 --chunk 8192 --turn-tokens 2048 --decode-tokens 8 --cache-gb 3.4 --out paper/logs/e2e_long_prefill_m4.json > ~/runs/e2e_long_prefill_64k_m4.log 2>&1"
rc2=$?
rsync -a "${M4B}:DeepInfer-Mac/paper/logs/e2e_long_prefill_m4.json" ~/DeepInfer-Mac/paper/logs/ 2>/dev/null || true
rsync -a "${M4B}:runs/e2e_long_prefill_64k_m4.log" ~/runs/ 2>/dev/null || true
echo "#### 64K E2E Prefill A/B DONE (rc=$rc2) $(date '+%Y-%m-%d %H:%M:%S')"
