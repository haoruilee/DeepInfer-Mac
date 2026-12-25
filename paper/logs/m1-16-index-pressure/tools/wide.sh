#!/bin/bash
# DEEPINFER_BLOCK_WIDE_REDUCE=1 as submitted (overlay: cfabcb3's deepinfer_mac with the patched flash_indexer_mlx.py).
# stages/: the kernel's stages and its three users. solo/: one path per process. mix/: the paths interleaved in one process.
R=~/deepinfer-m1/results/tier1n; mkdir -p $R/stages $R/mix $R/solo; rm -f $R/stages/*.jsonl $R/mix/*.jsonl $R/solo/*.jsonl $R/tier1n.log $R/tier1n.err $R/tier1n.DONE
cd ~/deepinfer-m1/DeepInfer-Mac
O=~/m1-kit/overlay-wide; rm -rf $O; mkdir -p $O; cp -R deepinfer_mac $O/; find $O -name __pycache__ -type d -prune -exec rm -rf {} +
cp ~/m1-kit/flash_indexer_mlx.wide.py $O/deepinfer_mac/model/flash_indexer_mlx.py
PY=.venv/bin/python; T=~/m1-kit/index_modes.py
CAPS="--capture m4-layer2-262144.npz --capture m4-layer2-393216.npz --capture m4-layer2-524288.npz"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | cut -d"'" -f2) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> $R/tier1n.log; }
stages() { for c in 262144 393216 524288; do
  $PY ~/m1-kit/block_stages.py . --overlay $O --reps 6 --capture m4-layer2-$c.npz > $R/stages/$c-r$1.jsonl 2>> $R/tier1n.err
  log "stages $c r$1 exit $?"; done; }
mix() { local name=$1 rep=$2; shift 2
  $PY $T . --overlay $O --reps 6 $CAPS "$@" > $R/mix/$name-r$rep.jsonl 2>> $R/tier1n.err
  log "mix $name r$rep exit $?"; }
M="--mode block --mode block+wide --mode chunked@8192 --mode default --mode default+wide"
mixone() { case $2 in
  free)    mix free $1 --mode tiled --mode block --mode block+wide --mode default --mode default+wide;;
  held87)  mix held87 $1 --ballast-gib 8.7 $M;;
  held92)  mix held92 $1 --ballast-gib 9.2 $M;;
  held96)  mix held96 $1 --ballast-gib 9.6 $M;;
  held100) mix held100 $1 --ballast-gib 10.0 --mode block --mode block+wide --mode default --mode default+wide;;
  esac; }
solo() { local held=$1 mode=$2 cache=$3 rep=$4; local name="c${cache}-h${held}-$(echo $mode | tr '+@' '__')"
  $PY $T . --overlay $O --reps 6 $CAPS --ballast-gib $held --cache-limit-gib $cache --mode $mode > $R/solo/$name-r$rep.jsonl 2>> $R/tier1n.err
  log "solo $name r$rep exit $?"; }
LIST="0:default:0.5 0:default+wide:0.5 8.7:default:0.5 8.7:default+wide:0.5 9.2:default:0.5 9.2:default+wide:0.5
9.6:default:0.5 9.6:default+wide:0.5 10.0:default:0.5 10.0:default+wide:0.5
8.7:default:1.0 8.7:default+wide:1.0 9.2:default:1.0 9.2:default+wide:1.0 9.6:default:1.0 9.6:default+wide:1.0"
log "start $(git rev-parse --short HEAD) | patched indexer $(shasum $O/deepinfer_mac/model/flash_indexer_mlx.py | cut -c1-12) | repo indexer $(shasum deepinfer_mac/model/flash_indexer_mlx.py | cut -c1-12)"
stages 1
for a in free held87 held92 held96 held100; do mixone 1 $a; done
for x in $LIST; do IFS=: read held mode cache <<< "$x"; solo $held $mode $cache 1; done
for x in $(echo $LIST | tr ' ' '\n' | tail -r); do IFS=: read held mode cache <<< "$x"; solo $held $mode $cache 2; done
for a in held100 held96 held92 held87 free; do mixone 2 $a; done
stages 2
log "end"; touch $R/tier1n.DONE
