#!/bin/bash
# 100% Offline-Autonomous v8 Top-Conference Defense Suite across 1, 2, 3, and 4 Macs:
#   1. Single-Mac (N=1, layers 0-39 on headless M4 .4) Batched Sweep (B in {16, 64, 256, 1024, 2560}
#      for shared-prefix and B in {16, 64, 256, 2560} for 16 distinct prompts) with direct Apple PMU
#      whole-board power & IOBlockStorageDriver NVMe Read/Write byte counters -> decomposes pure
#      batching gains vs. true multi-Mac scaling S(N) = Theta(N,B) / Theta(1,B)!
#   2. Matched v7 Multi-Mac Scaling Sweep across N in {2, 3, 4} Macs at small/interactive &
#      high-throughput batches B in {16, 64, 256, 2560} with live per-node PMU PowerTelemetryData
#      and IOBlockStorageDriver NVMe Read/Write byte counters.
#   3. Live 4-Mac Online Stochastic Poisson Multi-User Ragged + In-Flight EOS Slot Hot-Swapping
#      Serving Benchmark (p50/p95/p99 queueing delay, TPOT, E2E latency, occupancy, & 4-SSD TBW wear audit).

set -u
cd ~/DeepInfer-Mac
mkdir -p ~/runs paper/logs

STATUS_FILE=~/runs/V8_SUITE_STATUS.txt
M4="test-ds-2@192.168.2.1"
M3="deepinfer@192.168.2.2"
M4B="deepinfer@192.168.2.4"
SSH_OPTS=(-o ConnectTimeout=8 -o ServerAliveInterval=30 -o ServerAliveCountMax=40)

log_status() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$STATUS_FILE"
}

snapshot_nvme_counters() {
  local out_file=$1
  shift
  PYTHONPATH=. .venv/bin/python - "$out_file" "$@" << 'PY'
import json, sys, time
from scripts.bench_single_mac_batched import read_nvme_block_counters
from scripts.bench_energy_efficiency import read_pmu_mw
out_path = sys.argv[1]
hosts = sys.argv[2:]
snap = {"ts": time.time(), "hosts": {}}
for h in hosts:
    snap["hosts"][h] = {
        "io": read_nvme_block_counters(h),
        "pmu": read_pmu_mw(h),
    }
with open(out_path, "w") as fp:
    json.dump(snap, fp, indent=2)
PY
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
log_status "Starting v8 Top-Conference Defense Hardware Suite (100% offline-autonomous)..."

for h in "$M4" "$M3" "$M4B"; do
  rsync -a --exclude '__pycache__' ~/DeepInfer-Mac/deepinfer_mac ~/DeepInfer-Mac/scripts "${h}:DeepInfer-Mac/"
done

# ------------------------------------------------------------------------------
# PHASE 1: Single-Mac (N=1) Batched Sweep on Clean Headless 24 GB M4 (.4)
# ------------------------------------------------------------------------------
log_status "PHASE 1 START: 1-Mac Batched Sweep (B=16..2560, P=1 & P=16) on Headless M4 (.4)"
ssh "${SSH_OPTS[@]}" "$M4B" "cd ~/DeepInfer-Mac && mkdir -p ~/runs && PYTHONPATH=. caffeinate -is .venv/bin/python scripts/bench_single_mac_batched.py --cache-gb 3.9 --out ~/runs/v8_single_mac_batched_m4.json > ~/runs/v8_single_mac_batched_m4.log 2>&1"
rsync -a "${M4B}:runs/v8_single_mac_batched_m4.json" paper/logs/single_mac_batched_m4.json
rsync -a "${M4B}:runs/v8_single_mac_batched_m4.log" ~/runs/
log_status "PHASE 1 DONE: paper/logs/single_mac_batched_m4.json saved"
sleep 8

start_telemetry

run_cluster_audited() {
  local tag=$1 cool=$2 pipe_hosts=$3 ssh_hosts_csv=$4 pmu_delay=$5 pmu_dur=$6 env_str=$7 stages=$8 rows=$9 waves=${10} steps=${11}
  local t0=$(date +%s)
  log_status "  -> $tag START (hosts=$pipe_hosts, stages=$stages, ${rows}x${waves}, steps=$steps)"
  IFS=',' read -r -a SSH_ARR <<< "$ssh_hosts_csv"
  snapshot_nvme_counters ~/runs/${tag}_snap_pre.json "${SSH_ARR[@]}"
  (
    sleep "$pmu_delay"
    PYTHONPATH=. .venv/bin/python scripts/bench_energy_efficiency.py \
      --mode sample-cluster \
      --hosts "$ssh_hosts_csv" \
      --duration "$pmu_dur" --interval 1.5 \
      --out ~/runs/${tag}_pmu.json >/dev/null 2>&1
  ) &
  local pmu_sub=$!
  PIPE_HOSTS="$pipe_hosts" EP_ENV="$env_str" \
    scripts/pipe_launch.sh "$tag" "$stages" "$rows" "$waves" "$steps"
  local rc=$?
  wait "$pmu_sub" 2>/dev/null || true
  snapshot_nvme_counters ~/runs/${tag}_snap_post.json "${SSH_ARR[@]}"
  local t1=$(date +%s)
  echo "$tag $t0 $t1" >> ~/runs/cold_index.txt
  pull_logs "$tag"
  log_status "  -> $tag DONE (rc=$rc, $((t1 - t0))s)"
  [ "$cool" -gt 0 ] && sleep "$cool"
  return $rc
}

# ------------------------------------------------------------------------------
# PHASE 2: Matched v7 Scaling Matrix Across N=2, 3, 4 Macs (B in {16, 64, 256, 2560})
# ------------------------------------------------------------------------------
log_status "PHASE 2A START: 2-Mac v7 Scaling & PMU Audit (192.168.2.1 + 192.168.2.4, W=2)"
H2_IP="192.168.2.1,192.168.2.4"
H2_SSH="${M4},${M4B}"
for B in 16 64 256; do
  run_cluster_audited "fan_p2_v8_same_b${B}" 5 "$H2_IP" "$H2_SSH" 8 20 \
    "PROMPTS=1 CACHE_GB=4.2 BT_CROSSWAVE_ANCHORS=1" "0-20,21-39" "$B" 2 10
done
run_cluster_audited "fan_p2_v8_same_b2560" 8 "$H2_IP" "$H2_SSH" 15 45 \
  "PROMPTS=1 CACHE_GB=4.2 BT_CROSSWAVE_ANCHORS=1" "0-20,21-39" 2560 2 12
run_cluster_audited "fan_p2_v8_mixed32_b2560" 10 "$H2_IP" "$H2_SSH" 35 75 \
  "PROMPTS=16 PIPE_AFFINITY=1 CACHE_GB=4.1 BT_CROSSWAVE_ANCHORS=1 PROMPT_SUITE=code64" "0-20,21-39" 2560 2 12

log_status "PHASE 2B START: 3-Mac v7 Scaling & PMU Audit (2xM4 + 1xM3: .1, .2, .4, W=3)"
H3_IP="192.168.2.1,192.168.2.2,192.168.2.4"
H3_SSH="${M4},${M3},${M4B}"
for B in 16 64 256; do
  run_cluster_audited "fan_p3_v8_same_b${B}" 5 "$H3_IP" "$H3_SSH" 8 20 \
    "PROMPTS=1 CACHE_GB=4.2 BT_CROSSWAVE_ANCHORS=1" "0-12,13-23,24-39" "$B" 3 12
done
run_cluster_audited "fan_p3_v8_same_b2560" 8 "$H3_IP" "$H3_SSH" 15 45 \
  "PROMPTS=1 CACHE_GB=4.2 BT_CROSSWAVE_ANCHORS=1" "0-12,13-23,24-39" 2560 3 12
run_cluster_audited "fan_p3_v8_mixed48_b2560" 10 "$H3_IP" "$H3_SSH" 40 75 \
  "PROMPTS=16 PIPE_AFFINITY=1 CACHE_GB=4.1 BT_CROSSWAVE_ANCHORS=1 PROMPT_SUITE=code64" "0-12,13-23,24-39" 2560 3 12

log_status "PHASE 2C START: 4-Mac v7 Small/Interactive-Batch Crossover & PMU Audit (.1,.2,.3,.4, W=4)"
H4_IP="192.168.2.1,192.168.2.2,192.168.2.3,192.168.2.4"
H4_SSH="${M4},${M3},local,${M4B}"
for B in 16 64 256; do
  run_cluster_audited "fan_p4_v8_same_b${B}" 5 "$H4_IP" "$H4_SSH" 8 20 \
    "PROMPTS=1 CACHE_GB=4.2 BT_CROSSWAVE_ANCHORS=1" "0-8,9-18,19-29,30-39" "$B" 4 12
done

# ------------------------------------------------------------------------------
# PHASE 3: Live 4-Mac Online Stochastic Poisson Multi-User Ragged Continuous Serving
#          + 4-SSD IOBlockStorageDriver Hardware Write-Endurance (TBW) Audit
# ------------------------------------------------------------------------------
log_status "PHASE 3 START: 4-Mac Online Poisson Ragged Continuous Serving (lambda=0.35 & lambda=0.65 req-groups/s)"
run_cluster_audited "fan_p4_v8_poisson_lam035_ragged_b1024" 10 "$H4_IP" "$H4_SSH" 120 110 \
  "PROMPTS=16 PIPE_AFFINITY=1 PIPE_RAGGED=1 PIPE_CONTINUOUS_EOS=1 PIPE_POISSON_LAMBDA=0.35 CACHE_GB=4.0 BT_CROSSWAVE_ANCHORS=1" \
  "0-8,9-17,18-28,29-39" 1024 4 20

run_cluster_audited "fan_p4_v8_poisson_lam065_ragged_b1024" 8 "$H4_IP" "$H4_SSH" 120 110 \
  "PROMPTS=16 PIPE_AFFINITY=1 PIPE_RAGGED=1 PIPE_CONTINUOUS_EOS=1 PIPE_POISSON_LAMBDA=0.65 CACHE_GB=4.0 BT_CROSSWAVE_ANCHORS=1" \
  "0-8,9-17,18-28,29-39" 1024 4 20

log_status "ALL V8 HARDWARE EXPERIMENTS COMPLETE!"
