#!/bin/bash
# DeepSeek index captures on the 16 GiB M1: how much memory is already held, chunk size, and what else is in the mix.
R=~/deepinfer-m1/results/tier1e; mkdir -p $R; rm -f $R/*.jsonl $R/tier1e.log $R/tier1e.err $R/tier1e.DONE
cd ~/deepinfer-m1/DeepInfer-Mac
PY=.venv/bin/python; T=~/m1-kit/index_modes.py
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | cut -d"'" -f2) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> $R/tier1e.log; }
arm() { local name=$1 rep=$2; shift 2
  $PY $T . --reps 6 "$@" > $R/$name-r$rep.jsonl 2>> $R/tier1e.err
  log "$name r$rep exit $?"; }
BIG="--capture m4-layer2-262144.npz --capture m4-layer2-393216.npz --capture m4-layer2-524288.npz"
PRESS="--mode block --mode chunked --mode chunked@8192 --mode default"
one() { rep=$1; case $2 in
  parts)       $PY ~/m1-kit/index_parts.py . --reps 8 > $R/parts-r$rep.jsonl 2>> $R/tier1e.err; log "parts r$rep exit $?";;
  free)        arm free $rep $BIG --mode tiled --mode block --mode chunked --mode chunked@8192 --mode chunked@16384 --mode pairs --mode default;;
  free-nt)     arm free-nt $rep $BIG --mode block --mode chunked --mode chunked@8192;;
  held40)      arm held40 $rep $BIG --ballast-gib 4.0 --mode block --mode chunked --mode chunked@8192;;
  held70)      arm held70 $rep $BIG --ballast-gib 7.0 $PRESS;;
  held87)      arm held87 $rep $BIG --ballast-gib 8.7 $PRESS --mode chunked@2048;;
  held92)      arm held92 $rep $BIG --ballast-gib 9.2 $PRESS;;
  held96)      arm held96 $rep $BIG --ballast-gib 9.6 $PRESS --mode chunked@2048;;
  free-tick)   arm free-tick $rep $BIG --tick-us 20 --mode tiled --mode block --mode chunked --mode default;;
  held87-tick) arm held87-tick $rep $BIG --tick-us 20 --ballast-gib 8.7 $PRESS;;
  esac; }
log "start $(git rev-parse --short HEAD)"
for a in parts free free-nt held40 held70 held87 held92 held96 free-tick held87-tick; do one 1 $a; done
for a in held87-tick free-tick held96 held92 held87 held70 held40 free-nt free parts; do one 2 $a; done
log "end"; touch $R/tier1e.DONE
