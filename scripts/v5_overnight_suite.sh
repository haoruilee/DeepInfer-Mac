#!/bin/bash
# Master Fan-Cooled Overnight Suite (AC-Powered 4-Mac Cluster, ~5.5 Hours Total).
#
# Phase 1 (Parallel Split Cluster, ~1h 55m):
#   - Track 1A on dedicated Rank 3 M4 (.4): Real 748.5B 338 GiB checkpoint end-to-end long-context prefill
#     TTFT & token-exactness A/B across 16K, 32K, 64K, 128K tokens (`paper/logs/e2e_long_prefill_m4.json`).
#   - Track 1B on {.1, .2} and {.1, .2, .3}: Uniform v5 N=2 (1P & 64P) and N=3 (2xM4+1xM3 48P & SoC+YOCO 1P) scaling points.
#   - Join Track 1A -> Homogeneous 3xM4 ({.1, .3, .4}) 1P & 48P scaling points (de-confounding M3 straggler effect).
#
# Phase 2 (All 4 Macs, ~1h 55m):
#   - Statistical significance (n=3 error bars): code64 & stem64 64-prompt suites (B=3328x4, 24 steps)
#     and two independent seeds/prompts for shared-prompt 4-Mac v5 (B=2560x4, 24 steps).
#
# Phase 3 (All 4 Macs, ~1h 50m):
#   - 100-Step (>1,024,000 heterogeneous tokens, 400 consecutive waves, ~14 TB NVMe reads) continuous
#     thermal, storage, and unified-memory stability marathon (`fan_p4_v5_marathon100_mixed64_b2560`).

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

E2E_PID=""
cleanup() {
  if [ -n "$E2E_PID" ] && kill -0 "$E2E_PID" 2>/dev/null; then
    wait "$E2E_PID" 2>/dev/null || true
  fi
  rsync -a "${M4B}:DeepInfer-Mac/paper/logs/e2e_long_prefill_m4.json" ~/DeepInfer-Mac/paper/logs/ 2>/dev/null || true
  stop_telemetry
}
trap cleanup EXIT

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
  .venv/bin/python scripts/archive_cluster_runs.py >/dev/null 2>&1 || true
  echo "#### $tag DONE (rc=$rc, $((t1 - t0))s) $(date '+%Y-%m-%d %H:%M:%S')"
  [ "$cool" -gt 0 ] && sleep "$cool"
  return $rc
}

echo "================================================================"
echo "#### PHASE 1A START: Real 748.5B 16K-128K End-to-End Prefill A/B on Rank 3 (.4) $(date '+%Y-%m-%d %H:%M:%S')"
rsync -a --exclude '__pycache__' ~/DeepInfer-Mac/deepinfer_mac ~/DeepInfer-Mac/scripts "${M4B}:DeepInfer-Mac/"
ssh "${SSH_OPTS[@]}" "$M4B" "rm -f /tmp/smoke_e2e_prefill.json && mkdir -p ~/runs ~/DeepInfer-Mac/paper/logs && cd ~/DeepInfer-Mac && caffeinate -i .venv/bin/python scripts/bench_e2e_long_prefill.py --contexts 16384,32768,65536,131072 --chunk 16384 --turn-tokens 2048 --decode-tokens 8 --cache-gb 3.8 --out paper/logs/e2e_long_prefill_m4.json > ~/runs/e2e_long_prefill_m4.log 2>&1" &
E2E_PID=$!

echo "#### PHASE 1B START: 2-Mac (.1+.2) & 3-Mac (.1+.2+.3) Fan-Cooled v5 Scaling Runs"

# 1. 2-Mac v5 Shared-Prompt (2560 x 2 = 5,120 seqs, 20 steps)
run_exp fan_p2_v5_same_b2560 20 "CACHE_GB=4.0 PROMPTS=1" \
  scripts/pipe_launch.sh fan_p2_v5_same_b2560 0-20,21-39 2560 2 20

# 2. 2-Mac v5 64-Distinct-Prompts (2560 x 2 = 5,120 seqs, PROMPTS=32 per wave -> 64 distinct prompts, 20 steps)
run_exp fan_p2_v5_mixed64_b2560 20 "CACHE_GB=3.9 PROMPTS=32 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh fan_p2_v5_mixed64_b2560 0-20,21-39 2560 2 20

# 3. 3-Mac Heterogeneous (2xM4 + 1xM3) v5 48-Distinct-Prompts (2560 x 3 = 7,680 seqs, 20 steps)
run_exp fan_p3_v5_mixed48_b2560 20 "CACHE_GB=3.9 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh fan_p3_v5_mixed48_b2560 0-13,14-27,28-39 2560 3 20

# 4. 3-Mac Heterogeneous (2xM4 + 1xM3) SoC+YOCO Rebalanced Shared-Prompt (11 layers on M3 vs 13 & 16 YOCO layers on M4, 24 steps)
run_exp fan_p3_v5_het_yoco_same_b2560 20 "CACHE_GB=4.2 PROMPTS=1" \
  scripts/pipe_launch.sh fan_p3_v5_het_yoco_same_b2560 0-12,13-23,24-39 2560 3 24

echo "#### Waiting for Phase 1A (748.5B 16K-128K E2E Prefill on .4) to complete before joining .4..."
wait "$E2E_PID"
E2E_RC=$?
E2E_PID=""
rsync -a "${M4B}:DeepInfer-Mac/paper/logs/e2e_long_prefill_m4.json" ~/DeepInfer-Mac/paper/logs/ 2>/dev/null || true
rsync -a "${M4B}:runs/e2e_long_prefill_m4.log" ~/runs/ 2>/dev/null || true
echo "#### PHASE 1A DONE (rc=$E2E_RC) $(date '+%Y-%m-%d %H:%M:%S')"
sleep 20

# 5. 3-Mac Homogeneous 3xM4 (.1 + .3 + .4, skipping M3 .2) Shared-Prompt (2560 x 3, 24 steps)
PIPE_HOSTS="192.168.2.1,192.168.2.3,192.168.2.4" run_exp fan_p3_v5_hom3m4_same_b2560 20 "CACHE_GB=4.2 PROMPTS=1" \
  scripts/pipe_launch.sh fan_p3_v5_hom3m4_same_b2560 0-11,12-24,25-39 2560 3 24

# 6. 3-Mac Homogeneous 3xM4 (.1 + .3 + .4) 48-Distinct-Prompts (2560 x 3, 20 steps)
PIPE_HOSTS="192.168.2.1,192.168.2.3,192.168.2.4" run_exp fan_p3_v5_hom3m4_mixed48_b2560 25 "CACHE_GB=3.9 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh fan_p3_v5_hom3m4_mixed48_b2560 0-11,12-24,25-39 2560 3 20

echo "================================================================"
echo "#### PHASE 2 START: 4-Mac Statistical Significance (n=3 Workloads & Seeds)"

# 7. 4-Mac v5 64-Prompt Pure Systems/Code Suite (code64, seed=42, 3328 x 4 = 13,312 seqs, 24 steps)
run_exp fan_p4_v5_mixed64_code64_b3328 25 "CACHE_GB=3.9 PROMPTS=16 PIPE_AFFINITY=1 PROMPT_SUITE=code64 PIPE_SEED=42" \
  scripts/pipe_launch.sh fan_p4_v5_mixed64_code64_b3328 0-8,9-17,18-28,29-39 3328 4 24

# 8. 4-Mac v5 64-Prompt Pure Math/Physics/Theory Suite (stem64, seed=101, 3328 x 4 = 13,312 seqs, 24 steps)
run_exp fan_p4_v5_mixed64_stem64_b3328 25 "CACHE_GB=3.9 PROMPTS=16 PIPE_AFFINITY=1 PROMPT_SUITE=stem64 PIPE_SEED=101" \
  scripts/pipe_launch.sh fan_p4_v5_mixed64_stem64_b3328 0-8,9-17,18-28,29-39 3328 4 24

# 9. 4-Mac v5 Shared-Prompt Replicate #2 (Rust lock-free queue prompt, seed=42, 2560 x 4, 24 steps)
run_exp fan_p4_v5_same_s42_b2560 20 "CACHE_GB=4.2 PROMPTS=1 PROMPT_OFFSET=1 PIPE_SEED=42" \
  scripts/pipe_launch.sh fan_p4_v5_same_s42_b2560 0-8,9-18,19-29,30-39 2560 4 24

# 10. 4-Mac v5 Shared-Prompt Replicate #3 (Irrationality proof prompt, seed=101, 2560 x 4, 24 steps)
run_exp fan_p4_v5_same_s101_b2560 25 "CACHE_GB=4.2 PROMPTS=1 PROMPT_OFFSET=3 PIPE_SEED=101" \
  scripts/pipe_launch.sh fan_p4_v5_same_s101_b2560 0-8,9-18,19-29,30-39 2560 4 24

echo "================================================================"
echo "#### PHASE 3 START: 4-Mac 100-Step (>1,024,000 Tokens, 400 Consecutive Waves) Stability Marathon"

# 11. 4-Mac v5 100-Step 64-Prompt Marathon (2560 x 4 = 10,240 seqs x 100 steps = 1,024,000 tokens!)
run_exp fan_p4_v5_marathon100_mixed64_b2560 10 "CACHE_GB=3.9 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh fan_p4_v5_marathon100_mixed64_b2560 0-8,9-17,18-28,29-39 2560 4 100

echo "================================================================"
echo "#### ALL OVERNIGHT EXPERIMENTS COMPLETE $(date '+%Y-%m-%d %H:%M:%S')"
.venv/bin/python scripts/archive_cluster_runs.py
.venv/bin/python scripts/archive_raw_traces.py
