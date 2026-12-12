#!/bin/bash
# Reviewer-Proof Supplemental 4-Mac -> 3-Mac -> 2-Mac Fan-Cooled v5 Suite (driven from dev = Rank 2).
# Every completed run immediately pulls all rank logs + 4-node telemetry to ~/runs/ so partial progress is 100% preserved.
#
# Closes three high-priority Reviewer #2 questions:
#   1. fan_p4_exo_ring1_mixed64_b3328 (~11 min): Strict apples-to-apples Exo 1-Wave baseline with IDENTICAL
#      per-wave batch (B=3328), IDENTICAL 64 distinct prompts, IDENTICAL YOCO split (0-8,9-17,18-28,29-39), and fan cooling.
#   2. fan_p4_v5_mixed64_eq_b3328 (~36 min): Strict 24-step single-variable de-confounding A/B (0-9,10-19,20-29,30-39
#      under fan cooling vs passive cold_p4_v4_mixed64_ultra AND vs fan YOCO-rebalanced fan_p4_v5_mixed64_yoco_b3328).
#   3. Uniform v5 software-stack scaling points on N=3 and N=2 Macs (fan_p3_v5_same_b2560, fan_p3_v5_mixed48_b2560,
#      fan_p2_v5_same_b2560, fan_p2_v5_mixed32_b2560) so N=1->2->3->4 is measured under identical v5 code + fan cooling.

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

# 1. Matched-Batch, Matched-64-Prompt, Matched-YOCO-Split Exo 1-Wave Baseline (3328 x 1, 64 prompts, 8 steps, ~11 min)
run_exp fan_p4_exo_ring1_mixed64_b3328 25 "CACHE_GB=3.9 PROMPTS=64" \
  scripts/pipe_launch.sh fan_p4_exo_ring1_mixed64_b3328 0-8,9-17,18-28,29-39 3328 1 8

# 2. Strict 24-Step De-confounding A/B: Equal-Layer 0-9,10-19,20-29,30-39 under Fan Cooling (3328 x 4, 64 prompts, 24 steps, ~36 min)
run_exp fan_p4_v5_mixed64_eq_b3328 30 "CACHE_GB=3.9 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh fan_p4_v5_mixed64_eq_b3328 0-9,10-19,20-29,30-39 3328 4 24

# 3. 3-Mac Fan-Cooled v5 Shared-Prompt Scaling Point (2560 x 3 = 7,680 seqs, 24 steps -> targeting >127 tok/s = >100x on 3 Macs!)
run_exp fan_p3_v5_same_b2560 25 "CACHE_GB=4.2 PROMPTS=1" \
  scripts/pipe_launch.sh fan_p3_v5_same_b2560 0-12,13-25,26-39 2560 3 24

# 4. 3-Mac Fan-Cooled v5 48-Prompt Affinity Scaling Point (2560 x 3 = 7,680 seqs, 48 distinct prompts, 20 steps)
run_exp fan_p3_v5_mixed48_b2560 25 "CACHE_GB=4.0 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh fan_p3_v5_mixed48_b2560 0-13,14-27,28-39 2560 3 20

# 5. 2-Mac Fan-Cooled v5 Shared-Prompt & 32-Prompt Scaling Points (2560 x 2 = 5,120 seqs, runs on .1 + .2)
run_exp fan_p2_v5_same_b2560 20 "CACHE_GB=4.0 PROMPTS=1" \
  scripts/pipe_launch.sh fan_p2_v5_same_b2560 0-20,21-39 2560 2 20

run_exp fan_p2_v5_mixed32_b2560 10 "CACHE_GB=3.9 PROMPTS=16 PIPE_AFFINITY=1" \
  scripts/pipe_launch.sh fan_p2_v5_mixed32_b2560 0-20,21-39 2560 2 20
