#!/bin/bash
# Streamed decode at 9 GiB with the tick helper, with and without a second process that keeps the GPU busy.
K="$HOME/m1-kit"; REPO="$HOME/deepinfer-m1/DeepInfer-Mac"; OUT="$HOME/deepinfer-m1/results/gpuwarm"; SLAB="$HOME/models/qwen3-30b-a3b-slab"
mkdir -p "$OUT"; rm -f "$OUT"/gpuwarm.DONE "$OUT"/*.jsonl "$OUT"/gpuwarm.log "$OUT"/gpuwarm.err; cd "$REPO" || exit 1
TICK="--spin 1 --spin-kind sleep --spin-gate gpu --spin-sleep-us 50"
say() { echo "[$(date '+%H:%M:%S')] $* | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | load $(sysctl -n vm.loadavg) | swap used $(sysctl -n vm.swapusage | awk '{print $6}')" >> "$OUT/gpuwarm.log"; }
run() {  # name, rep, "decode arguments", [gpu job size, sleep us]
  name=$1; rep=$2; extra=$3; wpid=""
  if [ -n "$4" ]; then
    .venv/bin/python "$K/gpu_warm.py" "$4" "$5" 120 >> "$OUT/$name-r$rep.warm.jsonl" 2>> "$OUT/gpuwarm.err" &
    wpid=$!; sleep 3
  fi
  .venv/bin/python "$K/decode_sections_op.py" "$SLAB" 9 explain 2 --tag "ssh-$name" $extra >> "$OUT/$name.jsonl" 2>> "$OUT/gpuwarm.err"
  rc=$?
  if [ -n "$wpid" ]; then kill -TERM "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null; fi
  say "$name r$rep exit $rc"; }
say "start $(git rev-parse --short HEAD)"
run tick 1 "$TICK"
run tick-gpu256 1 "$TICK" 256 0
run tick-gpu256s200 1 "$TICK" 256 200
run tick-gpu1024 1 "$TICK" 1024 0
run none-gpu256 1 "" 256 0
run none 1 ""
run none 2 ""
run none-gpu256 2 "" 256 0
run tick-gpu1024 2 "$TICK" 1024 0
run tick-gpu256s200 2 "$TICK" 256 200
run tick-gpu256 2 "$TICK" 256 0
run tick 2 "$TICK"
say "end"; echo done > "$OUT/gpuwarm.DONE"
