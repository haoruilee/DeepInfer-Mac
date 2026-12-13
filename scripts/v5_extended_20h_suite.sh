#!/bin/bash
# Extended Stage-2 Experimental Suite (chaining automatically after run_resumed_marathon_and_64k.sh).
#
# 1. Battery-safe 4-Mac Throughput-Interactivity Batch Pareto Sweep (B = 512, 1024, 1536, 2048 x 4 waves,
#    measuring per-stream token latency vs. aggregate cluster tok/s; automatically checks Rank 0 battery >= 30% or AC).
# 2. Parallel AC-powered 748.5B Deep Evaluation on Rank 2 (.3, 70W AC) & Rank 3 (.4, 67W AC):
#    - Rank 2 (.3): Quantitative Low-Bit Quality (16 Math/STEM + 8 executable Python tasks), YOCO Bounded-Replay
#      vs. Full-40-Layer early-context equivalence, and 16K/32K/64K 5-depth Needle-in-a-Haystack (`quality_and_niah_m4.json`).
#    - Rank 3 (.4): Full 128K (131,072 tokens) 40-layer 748.5B SSD-streamed cold prefill TTFT & 8-token greedy
#      exactness A/B (`e2e_long_prefill_m4.json`).

set -u
cd ~/DeepInfer-Mac
mkdir -p ~/runs paper/logs

M4="test-ds-2@192.168.2.1"
M3="deepinfer@192.168.2.2"
M4B="deepinfer@192.168.2.4"
SSH_OPTS=(-o ServerAliveInterval=30 -o ServerAliveCountMax=40)

r0_power_ok() {
  local info
  info=$(ssh -o ConnectTimeout=5 "$M4" "pmset -g batt" 2>/dev/null || true)
  if echo "$info" | grep -q "'AC Power'"; then
    return 0
  fi
  local pct
  pct=$(echo "$info" | grep -Eo '[0-9]+%' | head -n 1 | tr -d '%')
  [ -n "$pct" ] && [ "$pct" -ge 30 ]
}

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

run_4mac_if_powered() {
  local tag=$1 cool=$2 env_str=$3
  shift 3
  if ! r0_power_ok; then
    echo "[skip-4mac] Rank 0 (.1) is on low battery (<30%) without AC; skipping $tag to protect Rank 0."
    return 0
  fi
  local t0=$(date +%s)
  echo "================================================================"
  echo "#### $tag START $(date '+%Y-%m-%d %H:%M:%S')"
  EP_ENV="$env_str" "$@"
  local rc=$?
  local t1=$(date +%s)
  echo "$tag $t0 $t1" >> ~/runs/cold_index.txt
  pull_logs "$tag"
  .venv/bin/python scripts/archive_cluster_runs.py >/dev/null 2>&1 || true
  echo "#### $tag DONE (rc=$rc, $((t1 - t0))s) $(date '+%Y-%m-%d %H:%M:%S')"
  [ "$cool" -gt 0 ] && sleep "$cool"
  return $rc
}

echo "================================================================"
echo "#### EXTENDED STAGE-2A: 4-Mac Throughput-Interactivity Pareto Sweep (B = 512, 1024, 1536, 2048)"
for B in 512 1024 1536 2048; do
  run_4mac_if_powered "fan_p4_v5_pareto_same_b${B}" 15 "CACHE_GB=4.2 PROMPTS=1" \
    scripts/pipe_launch.sh "fan_p4_v5_pareto_same_b${B}" 0-8,9-18,19-29,30-39 "$B" 4 16
done
for B in 512 1024 1536; do
  run_4mac_if_powered "fan_p4_v5_pareto_mixed64_b${B}" 15 "CACHE_GB=4.0 PROMPTS=16 PIPE_AFFINITY=1" \
    scripts/pipe_launch.sh "fan_p4_v5_pareto_mixed64_b${B}" 0-8,9-17,18-28,29-39 "$B" 4 16
done

echo "================================================================"
echo "#### EXTENDED STAGE-2B: Parallel AC-Powered 128K E2E Prefill (.4) & Quality + 16K-64K NIAH (.3)"
rsync -a --exclude '__pycache__' ~/DeepInfer-Mac/deepinfer_mac ~/DeepInfer-Mac/scripts "${M4B}:DeepInfer-Mac/"
rsync -a ~/DeepInfer-Mac/paper/logs/e2e_long_prefill_m4.json "${M4B}:DeepInfer-Mac/paper/logs/e2e_long_prefill_m4.json"

ssh "${SSH_OPTS[@]}" "$M4B" "cd ~/DeepInfer-Mac && caffeinate -is .venv/bin/python scripts/bench_e2e_long_prefill.py --contexts 131072 --chunk 8192 --turn-tokens 2048 --decode-tokens 8 --cache-gb 3.2 --out paper/logs/e2e_long_prefill_m4.json > ~/runs/e2e_long_prefill_128k_m4.log 2>&1" &
PID_128K=$!

caffeinate -is .venv/bin/python scripts/bench_quality_and_niah.py --niah-contexts 16384,32768,65536 --chunk 8192 --cache-gb 3.4 --out paper/logs/quality_and_niah_m4.json > ~/runs/quality_and_niah_m4.log 2>&1
RC_QUAL=$?

wait "$PID_128K"
RC_128K=$?
rsync -a "${M4B}:DeepInfer-Mac/paper/logs/e2e_long_prefill_m4.json" ~/DeepInfer-Mac/paper/logs/ 2>/dev/null || true
rsync -a "${M4B}:runs/e2e_long_prefill_128k_m4.log" ~/runs/ 2>/dev/null || true

echo "#### EXTENDED SUITE COMPLETE (qual_rc=$RC_QUAL, e2e128k_rc=$RC_128K) $(date '+%Y-%m-%d %H:%M:%S')"
.venv/bin/python scripts/archive_cluster_runs.py
.venv/bin/python scripts/archive_raw_traces.py
