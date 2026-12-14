#!/bin/bash
# 100% Offline-Autonomous v7 Breakthrough Suite:
#   1. Single-Node B=1 748.5B Apple PMU Energy & NVMe Read Audit on Headless M4 (.4)
#   2. 4-Node Idle PMU Whole-Board Power Baseline (.1, .2, .3, .4)
#   3. Strictly Controlled 4-Mac Back-to-Back Hardware A/B:
#      v6 Single-Wave Intra-Step Anchors (BT_CROSSWAVE_ANCHORS=0) vs.
#      v7 4-Wave Rolling Bitmask Multiplicity Anchors (BT_CROSSWAVE_ANCHORS=1) at B=2560, W=4
#   4. 3-Way 4-Mac Variable-Length (L in [20, 192]) Serving Comparison at B=1024, W=4:
#      (a) Naive Max-Padded (L=192) Static Drain
#      (b) Zero-Padding Ragged Prefill + RaggedBatchState Static Drain
#      (c) Zero-Padding Ragged + Distributed In-Flight EOS Slot Hot-Swapping (PIPE_CONTINUOUS_EOS=1)
#   5. 4-Mac Shared-Prefix Compute-Asymptote PMU Energy Audit (B=2560, W=4)
#   6. 100% Offline Trace & Energy Compilation (cluster_scaling.json, cluster_step_traces.json.gz,
#      energy_efficiency_cluster.json)

set -u
cd ~/DeepInfer-Mac
mkdir -p ~/runs paper/logs

STATUS_FILE=~/runs/V7_SUITE_STATUS.txt
M4="test-ds-2@192.168.2.1"
M3="deepinfer@192.168.2.2"
M4B="deepinfer@192.168.2.4"
SSH_OPTS=(-o ConnectTimeout=8 -o ServerAliveInterval=30 -o ServerAliveCountMax=40)

log_status() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$STATUS_FILE"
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

start_telemetry() {
  for h in "$M4" "$M3" "$M4B"; do
    rsync -a scripts/sys_telemetry.py "${h}:DeepInfer-Mac/scripts/"
    ssh "${SSH_OPTS[@]}" "$h" "pkill -f '[s]ys_telemetry.py' || true; cd ~/DeepInfer-Mac && nohup .venv/bin/python scripts/sys_telemetry.py >/dev/null 2>&1 </dev/null &"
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
: > "$STATUS_FILE"
log_status "Starting v7 Day Breakthrough Suite (100% offline-autonomous)..."

# Sync updated modules & scripts across all peer nodes upfront
for h in "$M4" "$M3" "$M4B"; do
  rsync -a --exclude '__pycache__' ~/DeepInfer-Mac/deepinfer_mac ~/DeepInfer-Mac/scripts "${h}:DeepInfer-Mac/"
done

# ------------------------------------------------------------------------------
# PHASE 1: Single-Node B=1 748.5B PMU Energy Audit (.4) + 4-Node Idle PMU Baseline
# ------------------------------------------------------------------------------
log_status "PHASE 1A START: Single-Node B=1 748.5B PMU Energy Audit on Headless M4 (.4)"
ssh "${SSH_OPTS[@]}" "$M4B" "cd ~/DeepInfer-Mac && mkdir -p ~/runs && PYTHONPATH=. caffeinate -is .venv/bin/python scripts/bench_energy_efficiency.py --mode single-b1 --cache-gb 4.5 --steps 16 --out ~/runs/v7_pmu_single_b1.json > ~/runs/v7_pmu_single_b1.log 2>&1"
rsync -a "${M4B}:runs/v7_pmu_single_b1.json" ~/runs/ 2>/dev/null || true
rsync -a "${M4B}:runs/v7_pmu_single_b1.log" ~/runs/ 2>/dev/null || true
log_status "PHASE 1A DONE"

sleep 4
log_status "PHASE 1B START: 4-Node Idle PMU Whole-Board Wattage Baseline (12s)"
PYTHONPATH=. .venv/bin/python scripts/bench_energy_efficiency.py \
  --mode sample-cluster \
  --hosts "${M4},${M3},local,${M4B}" \
  --duration 12 --interval 1.5 \
  --out ~/runs/v7_pmu_cluster_idle.json
log_status "PHASE 1B DONE"

start_telemetry

run_4mac_pmu() {
  local tag=$1 cool=$2 pmu_out=$3 pmu_dur=$4 env_str=$5 stages=$6 rows=$7 waves=$8 steps=$9
  local t0=$(date +%s)
  log_status "  -> $tag START (stages=$stages, ${rows}x${waves}, steps=$steps)"
  local pmu_pid=""
  if [ -n "$pmu_out" ]; then
    PYTHONPATH=. .venv/bin/python scripts/bench_energy_efficiency.py \
      --mode sample-cluster \
      --hosts "${M4},${M3},local,${M4B}" \
      --duration "$pmu_dur" --interval 1.8 \
      --out "$pmu_out" >/dev/null 2>&1 &
    pmu_pid=$!
  fi
  PIPE_HOSTS="192.168.2.1,192.168.2.2,192.168.2.3,192.168.2.4" EP_ENV="$env_str" \
    scripts/pipe_launch.sh "$tag" "$stages" "$rows" "$waves" "$steps"
  local rc=$?
  if [ -n "$pmu_pid" ]; then
    kill "$pmu_pid" 2>/dev/null || true
    wait "$pmu_pid" 2>/dev/null || true
  fi
  local t1=$(date +%s)
  echo "$tag $t0 $t1" >> ~/runs/cold_index.txt
  pull_logs "$tag"
  .venv/bin/python scripts/archive_cluster_runs.py >/dev/null 2>&1 || true
  log_status "  -> $tag DONE (rc=$rc, $((t1 - t0))s)"
  [ "$cool" -gt 0 ] && sleep "$cool"
  return $rc
}

# Wait properly for PMU sampler to save JSON by letting its duration fit inside the decode window!
run_4mac_timed_pmu() {
  local tag=$1 cool=$2 pmu_out=$3 pmu_delay=$4 pmu_dur=$5 env_str=$6 stages=$7 rows=$8 waves=$9 steps=${10}
  local t0=$(date +%s)
  log_status "  -> $tag START (stages=$stages, ${rows}x${waves}, steps=$steps)"
  local pmu_pid=""
  if [ -n "$pmu_out" ]; then
    (
      sleep "$pmu_delay"
      PYTHONPATH=. .venv/bin/python scripts/bench_energy_efficiency.py \
        --mode sample-cluster \
        --hosts "${M4},${M3},local,${M4B}" \
        --duration "$pmu_dur" --interval 1.8 \
        --out "$pmu_out" >/dev/null 2>&1
    ) &
    pmu_pid=$!
  fi
  PIPE_HOSTS="192.168.2.1,192.168.2.2,192.168.2.3,192.168.2.4" EP_ENV="$env_str" \
    scripts/pipe_launch.sh "$tag" "$stages" "$rows" "$waves" "$steps"
  local rc=$?
  if [ -n "$pmu_pid" ]; then
    wait "$pmu_pid" 2>/dev/null || true
  fi
  local t1=$(date +%s)
  echo "$tag $t0 $t1" >> ~/runs/cold_index.txt
  pull_logs "$tag"
  .venv/bin/python scripts/archive_cluster_runs.py >/dev/null 2>&1 || true
  log_status "  -> $tag DONE (rc=$rc, $((t1 - t0))s)"
  [ "$cool" -gt 0 ] && sleep "$cool"
  return $rc
}

# ------------------------------------------------------------------------------
# PHASE 2: Strictly Controlled Back-to-Back 4-Mac Cross-Wave Anchoring A/B (B=2560, W=4, 16 steps)
# ------------------------------------------------------------------------------
log_status "PHASE 2 START: Back-to-Back v6 Single-Wave vs v7 Cross-Wave Multiplicity Anchors (B=2560)"

run_4mac_timed_pmu fan_p4_v7_ab0_singlewave_anchors_b2560 15 "" 0 0 \
  "BT_CROSSWAVE_ANCHORS=0 CACHE_GB=4.0 PROMPTS=16 PIPE_AFFINITY=1 DEEPINFER_CACHE_POLICY=cycle STORE_RESERVE=1 STORE_LOOP_CUT=1 BT_HIT_FIRST=1 BT_ASYNC_DB=1 BT_ACTIVE_ATTN=1" \
  "0-8,9-17,18-28,29-39" 2560 4 16

run_4mac_timed_pmu fan_p4_v7_ab1_crosswave_anchors_b2560 15 ~/runs/v7_pmu_mixed64_b2560.json 35 180 \
  "BT_CROSSWAVE_ANCHORS=1 CACHE_GB=4.0 PROMPTS=16 PIPE_AFFINITY=1 DEEPINFER_CACHE_POLICY=cycle STORE_RESERVE=1 STORE_LOOP_CUT=1 BT_HIT_FIRST=1 BT_ASYNC_DB=1 BT_ACTIVE_ATTN=1" \
  "0-8,9-17,18-28,29-39" 2560 4 16

log_status "PHASE 2 DONE"

# ------------------------------------------------------------------------------
# PHASE 3: 3-Way 4-Mac Variable-Length (L in [20, 192]) Ragged & Continuous EOS Serving (B=1024, W=4, 16 steps)
# ------------------------------------------------------------------------------
log_status "PHASE 3 START: 3-Way Variable-Length Ragged & Continuous In-Flight EOS Serving (B=1024)"

run_4mac_timed_pmu fan_p4_v7_varlen_padded192_static_b1024 12 "" 0 0 \
  "PIPE_PADDED_MAX=1 RAGGED_MIN_LEN=20 RAGGED_MAX_LEN=192 BT_CROSSWAVE_ANCHORS=1 CACHE_GB=4.0 PROMPTS=16 PIPE_AFFINITY=1" \
  "0-8,9-17,18-28,29-39" 1024 4 16

run_4mac_timed_pmu fan_p4_v7_varlen_ragged_static_b1024 12 "" 0 0 \
  "PIPE_RAGGED=1 RAGGED_MIN_LEN=20 RAGGED_MAX_LEN=192 BT_CROSSWAVE_ANCHORS=1 CACHE_GB=4.0 PROMPTS=16 PIPE_AFFINITY=1" \
  "0-8,9-17,18-28,29-39" 1024 4 16

run_4mac_timed_pmu fan_p4_v7_varlen_ragged_cont_eos_b1024 12 ~/runs/v7_pmu_ragged_cont_b1024.json 40 140 \
  "PIPE_RAGGED=1 PIPE_CONTINUOUS_EOS=1 RAGGED_MIN_LEN=20 RAGGED_MAX_LEN=192 BT_CROSSWAVE_ANCHORS=1 CACHE_GB=4.0 PROMPTS=16 PIPE_AFFINITY=1" \
  "0-8,9-17,18-28,29-39" 1024 4 16

log_status "PHASE 3 DONE"

# ------------------------------------------------------------------------------
# PHASE 4: 4-Mac Shared-Prefix Compute-Asymptote PMU Energy Audit (B=2560, W=4, 16 steps)
# ------------------------------------------------------------------------------
log_status "PHASE 4 START: 4-Mac Shared-Prefix Peak-Throughput PMU Energy Audit (B=2560)"

run_4mac_timed_pmu fan_p4_v7_energy_same_b2560 5 ~/runs/v7_pmu_same_b2560.json 30 140 \
  "BT_CROSSWAVE_ANCHORS=1 CACHE_GB=4.2 PROMPTS=1" \
  "0-8,9-18,19-29,30-39" 2560 4 16

log_status "PHASE 4 DONE"

# ------------------------------------------------------------------------------
# PHASE 5: 100% Offline Trace & Energy Compilation
# ------------------------------------------------------------------------------
log_status "PHASE 5 START: Offline compilation of cluster_scaling.json, cluster_step_traces.json.gz, energy_efficiency_cluster.json"
.venv/bin/python scripts/archive_cluster_runs.py || true
.venv/bin/python scripts/archive_raw_traces.py || true
.venv/bin/python scripts/compile_energy_report.py || true
log_status "ALL V7 DAY BREAKTHROUGH EXPERIMENTS AND OFFLINE ARCHIVING COMPLETE!"
