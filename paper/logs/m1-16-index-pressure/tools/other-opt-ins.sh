#!/bin/bash
# The other exact opt-ins on the base M1, unmodified engine: PR #15 (queue) and PR #22 (radix bands), beside tiled and block.
R=~/deepinfer-m1/results/tier1k; mkdir -p $R; rm -f $R/*.jsonl $R/tier1k.log $R/tier1k.err $R/tier1k.DONE
cd ~/deepinfer-m1/DeepInfer-Mac
PY=.venv/bin/python; T=~/m1-kit/index_modes.py
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | cut -d"'" -f2) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> $R/tier1k.log; }
arm() { local name=$1 rep=$2; shift 2
  $PY $T . --reps 6 --capture m4-layer2-262144.npz --capture m4-layer2-393216.npz --capture m4-layer2-524288.npz "$@" > $R/$name-r$rep.jsonl 2>> $R/tier1k.err
  log "$name r$rep exit $?"; }
one() { case $2 in
  free)   arm free $1 --mode tiled --mode block --mode queue --mode bands;;
  held92) arm held92 $1 --ballast-gib 9.2 --mode block --mode queue;;
  esac; }
log "start $(git rev-parse --short HEAD) | indexer $(shasum deepinfer_mac/model/flash_indexer_mlx.py | cut -c1-12)"
for a in free held92; do one 1 $a; done
for a in held92 free; do one 2 $a; done
log "end"; touch $R/tier1k.DONE
