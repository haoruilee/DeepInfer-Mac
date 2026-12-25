#!/bin/bash
# Usage: sections3.sh <name> -- one line of <name>.plan: <launcher> <cache GiB> [probe arguments]
# launcher: plain | termreader (a reader process started from Terminal.app reads the SSD while the probe runs)
NAME="$1"
K="$HOME/m1-kit"; REPO="$HOME/deepinfer-m1/DeepInfer-Mac"; OUT="$HOME/deepinfer-m1/results/ctl"; SLAB="$HOME/models/qwen3-30b-a3b-slab"
mkdir -p "$OUT"; rm -f "$OUT/$NAME.DONE"; cd "$REPO" || exit 1
CTX="${LAUNCH_CTX:-ssh}"
front() { lsappinfo info -only name "$(lsappinfo front)" 2>/dev/null | sed 's/.*=//; s/"//g'; }
while read -r how g extra; do
  [ -z "$how" ] && continue
  extra="${extra//BLOB/$OUT/blob/blob.bin}"
  extra="${extra//RAMDEV/$(cat "$OUT/ramdev" 2>/dev/null)}"
  if [ "$how" = termreader ]; then
    rm -f "$OUT/termreader.started" "$OUT/termreader.finished"
    open -a Terminal "$K/gui-reader.command"
    for i in $(seq 1 40); do [ -f "$OUT/termreader.started" ] && break; sleep 0.5; done
  fi
  .venv/bin/python "$K/decode_sections_ctl.py" "$SLAB" "$g" explain 2 --tag "$CTX-$how" $extra >> "$OUT/$NAME.jsonl" 2>> "$OUT/$NAME.err"
  rc=$?
  if [ "$how" = termreader ]; then
    pkill -TERM -f "ssd_reader.py .*L47.bin 16 120"
    for i in $(seq 1 40); do [ -f "$OUT/termreader.finished" ] && break; sleep 0.5; done
  fi
  echo "[$(date '+%H:%M:%S')] $CTX $how $g $extra exit $rc | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | load $(sysctl -n vm.loadavg) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | front app: $(front)" >> "$OUT/$NAME.log"
done < "$K/$NAME.plan"
echo done > "$OUT/$NAME.DONE"
