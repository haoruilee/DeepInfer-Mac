#!/bin/bash
# 100% Offline Local Autopilot Daemon (Zero external internet / cloud-session dependency).
#
# Runs entirely on local OS + 192.168.2.0/24 Thunderbolt cables + local .venv + cached Tectonic (-C):
#   1. Waits locally for Stage-2 (`v5_extended_20h_suite.sh`, PID $1) to finish with zero gap.
#   2. Automatically runs Stage-3A: 4-Mac MLA Long-Context Batched Decode Scaling (L = 256, 512, 1024, 2048).
#   3. Automatically runs Stage-3B: 64K FlashIndexer Kernel-Only de-confounding on Rank 3 (.4)
#      in parallel with 128K 5-depth NIAH exact retrieval on Rank 2 (.3).
#   4. Runs 100% offline archiving (`archive_cluster_runs.py`, `archive_raw_traces.py`),
#      offline `.venv` figure generation (`make_scaling.py`, `make_indexer.py`), and
#      offline cached-only LaTeX PDF compilation (`tectonic -X compile -C main.tex`).

set -u
WAIT_PID="${1:-}"
cd ~/DeepInfer-Mac
mkdir -p ~/runs paper/logs

STATUS_FILE=~/runs/AUTOPILOT_STATUS.txt
M4="test-ds-2@192.168.2.1"
M3="deepinfer@192.168.2.2"
M4B="deepinfer@192.168.2.4"
SSH_OPTS=(-o ServerAliveInterval=30 -o ServerAliveCountMax=40)

log_status() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$STATUS_FILE"
}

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

offline_archive_and_build() {
  log_status "Running 100% offline archive, .venv figure build, and cached Tectonic (-C) PDF compile..."
  .venv/bin/python scripts/archive_cluster_runs.py || true
  .venv/bin/python scripts/archive_raw_traces.py || true
  .venv/bin/python paper/figures/make_scaling.py || true
  .venv/bin/python paper/figures/make_indexer.py || true
  rm -rf /tmp/tex-offline-build && mkdir -p /tmp/tex-offline-build && cp -R paper/* /tmp/tex-offline-build/
  if (cd /tmp/tex-offline-build && tectonic -X compile -C --keep-intermediates --keep-logs main.tex > build-tectonic.log 2>&1); then
    cp /tmp/tex-offline-build/main.pdf paper/main.pdf
    cp /tmp/tex-offline-build/build-tectonic.log paper/arxiv/build-tectonic.log
    log_status "Offline PDF build succeeded (paper/main.pdf updated)."
  else
    log_status "Offline PDF build notice: check /tmp/tex-offline-build/build-tectonic.log."
  fi
}

log_status "Offline autopilot online (watching Stage-2 PID=${WAIT_PID}). Zero external internet required."

if [ -n "$WAIT_PID" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 15
  done
fi

log_status "Stage-2 finished! Running immediate offline archive checkpoint before Stage-3..."
offline_archive_and_build

log_status "STAGE-3A START: 4-Mac MLA Long-Context Batched Decode Scaling (L = 256, 512, 1024, 2048, B = 512x4)"
for L in 256 512 1024 2048; do
  TAG="fan_p4_v5_longctx${L}_b512"
  if r0_power_ok; then
    t0=$(date +%s)
    log_status "  -> $TAG START"
    EP_ENV="CACHE_GB=4.0 PROMPTS=1 PROMPT_TOKENS=${L}" \
      scripts/pipe_launch.sh "$TAG" 0-8,9-18,19-29,30-39 512 4 16
    rc=$?
    t1=$(date +%s)
    echo "$TAG $t0 $t1" >> ~/runs/cold_index.txt
    pull_logs "$TAG"
    .venv/bin/python scripts/archive_cluster_runs.py >/dev/null 2>&1 || true
    log_status "  -> $TAG DONE (rc=$rc, $((t1 - t0))s)"
    sleep 15
  else
    log_status "  -> Skipping $TAG (Rank 0 battery < 30% without AC)"
  fi
done

log_status "STAGE-3B START: Parallel 64K Kernel-Only De-confounding (.4) & 128K 5-Depth NIAH (.3)"
rsync -a --exclude '__pycache__' ~/DeepInfer-Mac/deepinfer_mac ~/DeepInfer-Mac/scripts "${M4B}:DeepInfer-Mac/"
ssh "${SSH_OPTS[@]}" "$M4B" "cd ~/DeepInfer-Mac && env DEEPINFER_HOIST_YOCO_MIN_L=999999 caffeinate -is .venv/bin/python scripts/bench_e2e_long_prefill.py --contexts 65536 --chunk 8192 --turn-tokens 2048 --decode-tokens 8 --cache-gb 3.4 --out paper/logs/e2e_long_prefill_64k_kernel_only_m4.json > ~/runs/e2e_64k_kernel_only.log 2>&1" &
PID_K64=$!

caffeinate -is .venv/bin/python scripts/bench_quality_and_niah.py --niah-contexts 131072 --chunk 8192 --cache-gb 3.2 --out paper/logs/niah_128k_m4.json > ~/runs/niah_128k_m4.log 2>&1 || true

wait "$PID_K64" || true
rsync -a "${M4B}:DeepInfer-Mac/paper/logs/e2e_long_prefill_64k_kernel_only_m4.json" ~/DeepInfer-Mac/paper/logs/ 2>/dev/null || true
rsync -a "${M4B}:runs/e2e_64k_kernel_only.log" ~/runs/ 2>/dev/null || true

offline_archive_and_build

for h in "$M4" "$M3" "$M4B"; do
  ssh -o ConnectTimeout=5 "$h" "pkill -f '[s]ys_telemetry.py' || true" 2>/dev/null || true
done
pkill -f '[s]ys_telemetry.py' || true
log_status "ALL STAGE-2 & STAGE-3 OFFLINE EXPERIMENTS AND LOCAL PDF REBUILD COMPLETE!"
