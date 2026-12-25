#!/bin/bash
# Shipped driver at 9 GiB: does a shorter tick close the gap to the reader? Arms: unset, tick 50 us, tick 20 us, read; mirrored.
OUT="$HOME/deepinfer-m1/results/repro-tickperiod"; REPO="$HOME/deepinfer-m1/DeepInfer-Mac-keepwarm"; SLAB="$HOME/models/qwen3-30b-a3b-slab"
PY="$HOME/deepinfer-m1/DeepInfer-Mac/.venv/bin/python"
export PYTHONPATH="$REPO:$REPO/scripts"
mkdir -p "$OUT"; rm -f "$OUT"/repro.DONE "$OUT"/c*.jsonl "$OUT"/repro.log "$OUT"/repro.err
cp "$HOME/m1-kit/cpu_warm_tickexp.py" "$REPO/deepinfer_mac/cpu_warm.py"
cd "$REPO" || exit 1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> "$OUT/repro.log"; }
say "start | cpu_warm.py $(shasum deepinfer_mac/cpu_warm.py | cut -c1-12)"
run() { arm=$1; rep=$2; f="$OUT/c9-$arm-r$rep.jsonl"
  case $arm in
    off)    env -u DEEPINFER_KEEP_WARM "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9 > "$f" 2>> "$OUT/repro.err";;
    tick50) KW_TICK_US=50 DEEPINFER_KEEP_WARM=tick "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9 > "$f" 2>> "$OUT/repro.err";;
    tick20) KW_TICK_US=20 DEEPINFER_KEEP_WARM=tick "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9 > "$f" 2>> "$OUT/repro.err";;
    tick5)  KW_TICK_US=5 DEEPINFER_KEEP_WARM=tick "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9 > "$f" 2>> "$OUT/repro.err";;
    read)   DEEPINFER_KEEP_WARM=1 "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9 > "$f" 2>> "$OUT/repro.err";;
  esac
  say "$arm r$rep exit $?"; }
for arm in off tick50 tick20 tick5 read; do run $arm 1; done
for arm in read tick5 tick20 tick50 off; do run $arm 2; done
say "end"; echo done > "$OUT/repro.DONE"
