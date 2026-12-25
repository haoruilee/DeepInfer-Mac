#!/bin/bash
# Upstream driver only: experiments/qwen_ssd_decode_ab.py with DEEPINFER_KEEP_WARM unset / =tick / =1, in rotation.
OUT="$HOME/deepinfer-m1/results/repro-tick"; REPO="$HOME/deepinfer-m1/DeepInfer-Mac-keepwarm"; SLAB="$HOME/models/qwen3-30b-a3b-slab"
PY="$HOME/deepinfer-m1/DeepInfer-Mac/.venv/bin/python"
export PYTHONPATH="$REPO:$REPO/scripts"
mkdir -p "$OUT"; rm -f "$OUT"/repro.DONE "$OUT"/c*.jsonl "$OUT"/repro.log "$OUT"/repro.err
cd "$REPO" || exit 1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> "$OUT/repro.log"; }
say "start | cpu_warm.py $(shasum deepinfer_mac/cpu_warm.py | cut -c1-12)"
run() { cache=$1; arm=$2; rep=$3
  case $arm in
    off)  env -u DEEPINFER_KEEP_WARM "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache $cache > "$OUT/c$cache-off-r$rep.jsonl" 2>> "$OUT/repro.err";;
    tick) DEEPINFER_KEEP_WARM=tick "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache $cache > "$OUT/c$cache-tick-r$rep.jsonl" 2>> "$OUT/repro.err";;
    read) DEEPINFER_KEEP_WARM=1 "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache $cache > "$OUT/c$cache-read-r$rep.jsonl" 2>> "$OUT/repro.err";;
  esac
  say "cache $cache $arm r$rep exit $?"; }
for cache in 4 9; do run $cache off 1; run $cache tick 1; run $cache read 1; done
for cache in 4 9; do run $cache read 2; run $cache tick 2; run $cache off 2; done
say "end"; echo done > "$OUT/repro.DONE"
