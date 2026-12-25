#!/bin/bash
# Lone streamed Q8 prompt: this branch with no flag against --prefill-chunk 256, alternated (8.3K tokens, cache 4 GiB).
OUT="$HOME/deepinfer-m1/results/prefill"; SLAB="$HOME/models/qwen3-30b-a3b-slab"
BASE="$HOME/deepinfer-m1/DeepInfer-Mac"; TREE="$HOME/deepinfer-m1/DeepInfer-Mac-prefill"; PY="$BASE/.venv/bin/python"
mkdir -p "$OUT"; rm -f "$OUT/DONE"
[ -d "$TREE" ] || git -C "$BASE" worktree add -q --detach "$TREE" cfabcb3
cp "$HOME/m1-kit/qwen_server.prefill.py" "$TREE/deepinfer_mac/qwen_server.py"
mkdir -p "$TREE/experiments"; cp "$HOME/m1-kit/entry_mac_sweep.py" "$HOME/m1-kit/entry_mac_context.py" "$TREE/experiments/"
export PYTHONPATH="$TREE:$TREE/scripts"; unset DEEPINFER_KEEP_WARM
cd "$TREE/experiments" || exit 1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap: $(sysctl -n vm.swapusage) | load: $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1)" >> "$OUT/run.log"; }
say "start base=$(git -C "$TREE" rev-parse --short HEAD) diff: $(git -C "$TREE" diff --stat | tail -1) | engine: $("$PY" -c 'import deepinfer_mac.qwen_server as q; print(q.__file__)')"
for arm in default 256 256 default; do
  extra=""; [ "$arm" = default ] || extra="--chunk $arm"
  "$PY" entry_mac_context.py run "$SLAB" --rows 640 --cache 4 --kv-bits 8 $extra --task copy --query 0 --tokens 64 \
    --swap-limit-mb 1024 --out "$OUT/default.jsonl" >> "$OUT/run.log" 2>> "$OUT/run.err"
  say "done $arm"; sleep 20
done
say "end"; echo done > "$OUT/DONE"
