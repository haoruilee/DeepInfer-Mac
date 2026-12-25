#!/bin/bash
# The held-memory arms of tier1c.sh again (their first start failed on an array-shape limit in index_modes.py).
R=~/deepinfer-m1/results/tier1c; cd ~/deepinfer-m1/DeepInfer-Mac
PY=.venv/bin/python; T=~/m1-kit/index_modes.py
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | cut -d"'" -f2) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> $R/tier1d.log; }
arm() { local name=$1 rep=$2; shift 2
  $PY $T . --reps 6 "$@" > $R/$name-r$rep.jsonl 2>> $R/tier1d.err
  log "$name r$rep exit $?"; }
log "start $(git rev-parse --short HEAD)"
HELD="--mode block --mode block_recompute --mode chunked --mode default"
arm held87 1 --ballast-gib 8.7 $HELD
arm held96 1 --ballast-gib 9.6 $HELD
arm held87-scan4 1 --scan4 --ballast-gib 8.7 $HELD
arm held87-scan4 2 --scan4 --ballast-gib 8.7 $HELD
arm held96 2 --ballast-gib 9.6 $HELD
arm held87 2 --ballast-gib 8.7 $HELD
log "end"; touch $R/tier1d.DONE
