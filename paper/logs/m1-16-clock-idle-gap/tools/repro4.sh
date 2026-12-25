#!/bin/bash
# Shipped driver at 9 GiB and 4 GiB with the final cpu_warm.py (tick sleeps 20 us): unset, tick, read; mirrored.
OUT="$HOME/deepinfer-m1/results/repro-final"; REPO="$HOME/deepinfer-m1/DeepInfer-Mac-keepwarm"; SLAB="$HOME/models/qwen3-30b-a3b-slab"
PY="$HOME/deepinfer-m1/DeepInfer-Mac/.venv/bin/python"
export PYTHONPATH="$REPO:$REPO/scripts"
mkdir -p "$OUT"; rm -f "$OUT"/repro.DONE "$OUT"/c*.jsonl "$OUT"/repro.log "$OUT"/repro.err
cd "$REPO" || exit 1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> "$OUT/repro.log"; }
say "start | cpu_warm.py $(shasum deepinfer_mac/cpu_warm.py | cut -c1-12) | $(grep -n '^TICK_SECONDS' deepinfer_mac/cpu_warm.py)"
run() { g=$1; arm=$2; rep=$3; f="$OUT/c$g-$arm-r$rep.jsonl"
  case $arm in
    off)  env -u DEEPINFER_KEEP_WARM "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache $g > "$f" 2>> "$OUT/repro.err";;
    tick) DEEPINFER_KEEP_WARM=tick "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache $g > "$f" 2>> "$OUT/repro.err";;
    read) DEEPINFER_KEEP_WARM=1 "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache $g > "$f" 2>> "$OUT/repro.err";;
  esac
  say "c$g $arm r$rep exit $?"; }
for g in 9 4; do for arm in off tick read; do run $g $arm 1; done; done
for g in 4 9; do for arm in read tick off; do run $g $arm 2; done; done
say "end"; echo done > "$OUT/repro.DONE"
