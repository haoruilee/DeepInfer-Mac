#!/bin/bash
# A lone BF16 prompt through the worker the HTTP server uses (RollingBatch): default chunk (256) against --prefill-chunk 2048.
OUT="$HOME/deepinfer-m1/results/rolling"; SLAB="$HOME/models/qwen3-30b-a3b-slab"; REPO="$HOME/deepinfer-m1/DeepInfer-Mac"
mkdir -p "$OUT"; rm -f "$OUT/DONE"
cp "$HOME/m1-kit/entry_mac_sweep.py" "$HOME/m1-kit/entry_mac_context.py" "$REPO/experiments/"
cd "$REPO/experiments" || exit 1
unset DEEPINFER_KEEP_WARM
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap: $(sysctl -n vm.swapusage) | load: $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1)" >> "$OUT/run.log"; }
say "start commit=$(git rev-parse --short HEAD) diff=[$(git status --short deepinfer_mac scripts | tr '\n' ' ')]"
for arm in default 2048 2048 default; do
  extra=""; [ "$arm" = default ] || extra="--chunk $arm"
  ../.venv/bin/python entry_mac_context.py run "$SLAB" --rows 640 --cache 4 --kv-bits 16 --rolling $extra --task copy --query 0 --tokens 64 \
    --swap-limit-mb 1024 --out "$OUT/rolling.jsonl" >> "$OUT/run.log" 2>> "$OUT/run.err"
  say "done $arm"; sleep 20
done
say "end"; echo done > "$OUT/DONE"
