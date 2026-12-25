#!/bin/bash
# DeepSeek index captures on the 16 GiB M1: every exact dense mode, alone and with the memory the model would hold.
# Arms run once in order and once mirrored. No model weights are loaded; the captures ship in the repo.
R=~/deepinfer-m1/results/tier1c; mkdir -p $R; cd ~/deepinfer-m1/DeepInfer-Mac
PY=.venv/bin/python; T=~/m1-kit/index_modes.py
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | cut -d"'" -f2) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> $R/tier1c.log; }
arm() {  # name, rep, then arguments of index_modes.py
  local name=$1 rep=$2; shift 2
  $PY $T . --reps 6 "$@" > $R/$name-r$rep.jsonl 2>> $R/tier1c.err
  log "$name r$rep exit $?"
}
log "start $(git rev-parse --short HEAD)"
FREE="--mode tiled --mode block --mode block_recompute --mode chunked --mode default"
HELD="--mode block --mode block_recompute --mode chunked --mode default"
arm free 1 $FREE
arm held87 1 --ballast-gib 8.7 $HELD
arm held96 1 --ballast-gib 9.6 $HELD
arm free-scan4 1 --scan4 $FREE
arm held87-scan4 1 --scan4 --ballast-gib 8.7 $HELD
arm held87-scan4 2 --scan4 --ballast-gib 8.7 $HELD
arm free-scan4 2 --scan4 $FREE
arm held96 2 --ballast-gib 9.6 $HELD
arm held87 2 --ballast-gib 8.7 $HELD
arm free 2 $FREE
log "end"
touch $R/tier1c.DONE
