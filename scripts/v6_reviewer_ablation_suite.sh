#!/bin/bash
# 100% Offline-Autonomous Top-Conference Reviewer Ablation & Apple Silicon Mechanism Suite (v6).
# Zero external internet or cloud-session dependency: chains all 4-Mac hardware ablations,
# Thunderbolt multi-hop topology benchmarks, parallel Apple Silicon unified-memory & DVFS
# mechanism micro-ablations, and offline trace archiving inside one local caffeinate session.

set -u
cd ~/DeepInfer-Mac
mkdir -p ~/runs paper/logs

STATUS_FILE=~/runs/V6_ABLATION_STATUS.txt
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
log_status "Starting v6 Reviewer Ablation & Apple Silicon Mechanism Suite (100% offline-autonomous)..."
start_telemetry

# Sync updated scripts across all peer nodes upfront
for h in "$M4" "$M3" "$M4B"; do
  rsync -a --exclude '__pycache__' ~/DeepInfer-Mac/deepinfer_mac ~/DeepInfer-Mac/scripts "${h}:DeepInfer-Mac/"
done

# ------------------------------------------------------------------------------
# PHASE 1: Thunderbolt Multi-Hop Bridge Transport vs Wave/EP Collective Micro-Benchmark (~40s)
# ------------------------------------------------------------------------------
log_status "PHASE 1 START: Thunderbolt 1-hop / 2-hop / 3-hop transport & collective benchmark"
.venv/bin/python scripts/bench_tb_topology.py paper/logs/tb_topology_ablation.json > ~/runs/bench_tb_topology.log 2>&1
log_status "PHASE 1 DONE (rc=$?)"

run_4mac() {
  local tag=$1 cool=$2 hosts_override=$3 env_str=$4 stages=$5 rows=$6 waves=$7 steps=$8
  local t0=$(date +%s)
  log_status "  -> $tag START (stages=$stages, ${rows}x${waves}, steps=$steps, hosts=${hosts_override:-default})"
  if [ -n "$hosts_override" ]; then
    PIPE_HOSTS="$hosts_override" EP_ENV="$env_str" scripts/pipe_launch.sh "$tag" "$stages" "$rows" "$waves" "$steps"
  else
    EP_ENV="$env_str" scripts/pipe_launch.sh "$tag" "$stages" "$rows" "$waves" "$steps"
  fi
  local rc=$?
  local t1=$(date +%s)
  echo "$tag $t0 $t1" >> ~/runs/cold_index.txt
  pull_logs "$tag"
  .venv/bin/python scripts/archive_cluster_runs.py >/dev/null 2>&1 || true
  log_status "  -> $tag DONE (rc=$rc, $((t1 - t0))s)"
  [ "$cool" -gt 0 ] && sleep "$cool"
  return $rc
}

# ------------------------------------------------------------------------------
# PHASE 2: Strictly Controlled 7-Rung Single-Variable 4-Mac Ablation Waterfall (B=2560, CACHE_GB=4.0)
# ------------------------------------------------------------------------------
log_status "PHASE 2 START: 7-Rung Single-Variable 4-Mac Ablation Waterfall + Multi-Hop Topology A/B"

# Rung 0: Prima.cpp / Exo-style 1-Wave Ring + Conventional LRU (no reserve, no loop-cut, no hit-first, no active-attn)
run_4mac fan_p4_abl0_w1_lru_eq_b2560 20 "" \
  "MESH_NO_DIRECT=1 CACHE_GB=4.0 PROMPTS=16 DEEPINFER_CACHE_POLICY=lru STORE_RESERVE=0 STORE_LOOP_CUT=0 BT_HIT_FIRST=0 BT_ASYNC_DB=0 BT_ACTIVE_ATTN=0" \
  "0-9,10-19,20-29,30-39" 2560 1 8

# Rung 1: + 4-Wave Circulation (W=4, 64 distinct prompts FIFO; conventional LRU still suffers cross-wave flush)
run_4mac fan_p4_abl1_w4_lru_fifo_eq_b2560 20 "" \
  "MESH_NO_DIRECT=1 CACHE_GB=4.0 PROMPTS=16 PIPE_DISTINCT_WAVES=1 DEEPINFER_CACHE_POLICY=lru STORE_RESERVE=0 STORE_LOOP_CUT=0 BT_HIT_FIRST=0 BT_ASYNC_DB=0 BT_ACTIVE_ATTN=0" \
  "0-9,10-19,20-29,30-39" 2560 4 16

# Rung 2: + Cyclic Expected-Next-Use + Active-Layer Demand Reservation (Proposition 1(i) unanchored baseline)
run_4mac fan_p4_abl2_w4_cycle_res_fifo_eq_b2560 20 "" \
  "MESH_NO_DIRECT=1 CACHE_GB=4.0 PROMPTS=16 PIPE_DISTINCT_WAVES=1 DEEPINFER_CACHE_POLICY=cycle STORE_RESERVE=1 STORE_LOOP_CUT=0 BT_HIT_FIRST=0 BT_ASYNC_DB=0 BT_ACTIVE_ATTN=0" \
  "0-9,10-19,20-29,30-39" 2560 4 16

# Rung 3: + Proposition 1(ii) Zero-Lookahead Loop-Cut Anchors + Hit-First Double-Buffered Overlap
run_4mac fan_p4_abl3_w4_loopcut_hitfirst_fifo_eq_b2560 20 "" \
  "MESH_NO_DIRECT=1 CACHE_GB=4.0 PROMPTS=16 PIPE_DISTINCT_WAVES=1 DEEPINFER_CACHE_POLICY=cycle STORE_RESERVE=1 STORE_LOOP_CUT=1 BT_HIT_FIRST=1 BT_ASYNC_DB=1 BT_ACTIVE_ATTN=0" \
  "0-9,10-19,20-29,30-39" 2560 4 16

# Rung 4: + Zero-Lookahead Prefill-Signature Expert-Affinity Wave Packing
run_4mac fan_p4_abl4_w4_affinity_eq_b2560 20 "" \
  "MESH_NO_DIRECT=1 CACHE_GB=4.0 PROMPTS=16 PIPE_AFFINITY=1 DEEPINFER_CACHE_POLICY=cycle STORE_RESERVE=1 STORE_LOOP_CUT=1 BT_HIT_FIRST=1 BT_ASYNC_DB=1 BT_ACTIVE_ATTN=0" \
  "0-9,10-19,20-29,30-39" 2560 4 16

# Rung 5: + Active-Key 16-Aligned Sparse-Window Compaction & Hoisted wo_b
run_4mac fan_p4_abl5_w4_active_attn_eq_b2560 20 "" \
  "MESH_NO_DIRECT=1 CACHE_GB=4.0 PROMPTS=16 PIPE_AFFINITY=1 DEEPINFER_CACHE_POLICY=cycle STORE_RESERVE=1 STORE_LOOP_CUT=1 BT_HIT_FIRST=1 BT_ASYNC_DB=1 BT_ACTIVE_ATTN=1" \
  "0-9,10-19,20-29,30-39" 2560 4 16

# Rung 6: + Proposition 2 Coupled YOCO / SoC / Thermal-Storage Asymmetric Stage Rebalancing (Full v5, Topology-Aligned 1-Hop)
run_4mac fan_p4_abl6_w4_full_v5_yoco_1hop_b2560 20 "192.168.2.1,192.168.2.2,192.168.2.3,192.168.2.4" \
  "MESH_NO_DIRECT=1 CACHE_GB=4.0 PROMPTS=16 PIPE_AFFINITY=1 DEEPINFER_CACHE_POLICY=cycle STORE_RESERVE=1 STORE_LOOP_CUT=1 BT_HIT_FIRST=1 BT_ASYNC_DB=1 BT_ACTIVE_ATTN=1" \
  "0-8,9-17,18-28,29-39" 2560 4 16

# Rung 7 (Proposition 3 Topology A/B - 64P): Multi-Hop Folded Chain (.4 -> .2 -> .3 -> .1; swaps identical headless M4s .1 and .4)
run_4mac fan_p4_abl7_w4_full_v5_yoco_multihop_b2560 20 "192.168.2.4,192.168.2.2,192.168.2.3,192.168.2.1" \
  "MESH_NO_DIRECT=1 CACHE_GB=4.0 PROMPTS=16 PIPE_AFFINITY=1 DEEPINFER_CACHE_POLICY=cycle STORE_RESERVE=1 STORE_LOOP_CUT=1 BT_HIT_FIRST=1 BT_ASYNC_DB=1 BT_ACTIVE_ATTN=1" \
  "0-8,9-17,18-28,29-39" 2560 4 16

# Rung 8A & 8B (Proposition 3 Topology A/B - 1P Compute-Bound Fast Cycle): Topology-Aligned 1-Hop vs Multi-Hop Folded Chain
run_4mac fan_p4_abl8a_w4_same_1hop_b2560 20 "192.168.2.1,192.168.2.2,192.168.2.3,192.168.2.4" \
  "MESH_NO_DIRECT=1 CACHE_GB=4.2 PROMPTS=1" \
  "0-8,9-18,19-29,30-39" 2560 4 16

run_4mac fan_p4_abl8b_w4_same_multihop_b2560 20 "192.168.2.4,192.168.2.2,192.168.2.3,192.168.2.1" \
  "MESH_NO_DIRECT=1 CACHE_GB=4.2 PROMPTS=1" \
  "0-8,9-18,19-29,30-39" 2560 4 16

# ------------------------------------------------------------------------------
# PHASE 3: Parallel Single-Node Low-Level Apple Silicon Mechanism Benchmarks (.4 & .1)
# ------------------------------------------------------------------------------
log_status "PHASE 3 START: Parallel Low-Level Unified-Memory Ablation (.4) + Keep-Warm vs Thermal-Slack DVFS (.1)"

ssh "${SSH_OPTS[@]}" "$M4B" "cd ~/DeepInfer-Mac && mkdir -p paper/logs ~/runs && caffeinate -is .venv/bin/python scripts/bench_apple_silicon_lowlevel_ablation.py paper/logs/apple_silicon_lowlevel_ablation_m4.json > ~/runs/apple_silicon_lowlevel_ablation_m4.log 2>&1" &
PID_LOWLEVEL=$!

ssh "${SSH_OPTS[@]}" "$M4" "cd ~/DeepInfer-Mac && mkdir -p paper/logs ~/runs && caffeinate -is .venv/bin/python scripts/bench_keepwarm_vs_slack.py paper/logs/keepwarm_vs_slack_m4.json > ~/runs/keepwarm_vs_slack_m4.log 2>&1" &
PID_KEEPWARM=$!

wait "$PID_LOWLEVEL"
RC_LL=$?
wait "$PID_KEEPWARM"
RC_KW=$?

rsync -a "${M4B}:DeepInfer-Mac/paper/logs/apple_silicon_lowlevel_ablation_m4.json" ~/DeepInfer-Mac/paper/logs/ 2>/dev/null || true
rsync -a "${M4B}:runs/apple_silicon_lowlevel_ablation_m4.log" ~/runs/ 2>/dev/null || true
rsync -a "${M4}:DeepInfer-Mac/paper/logs/keepwarm_vs_slack_m4.json" ~/DeepInfer-Mac/paper/logs/ 2>/dev/null || true
rsync -a "${M4}:runs/keepwarm_vs_slack_m4.log" ~/runs/ 2>/dev/null || true
log_status "PHASE 3 DONE (lowlevel_rc=$RC_LL, keepwarm_rc=$RC_KW)"

# ------------------------------------------------------------------------------
# PHASE 4: 100% Offline Trace Archiving
# ------------------------------------------------------------------------------
log_status "PHASE 4 START: Offline trace archiving (cluster_scaling.json + cluster_step_traces.json.gz)"
.venv/bin/python scripts/archive_cluster_runs.py || true
.venv/bin/python scripts/archive_raw_traces.py || true
log_status "ALL V6 REVIEWER ABLATIONS AND OFFLINE ARCHIVING COMPLETE!"
