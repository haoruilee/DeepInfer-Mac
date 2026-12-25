#!/bin/bash
# Whole-board power with DEEPINFER_KEEP_WARM unset, 1 (read), tick and spin, one fresh process per arm.
# Usage: kwpower.sh <name> <cache GiB> "<arms in order>" [tokens] [timed seconds] [idle seconds] [output folder]
NAME="$1"; CACHE="$2"; ORDER="$3"; TOKENS="${4:-256}"; TIMED="${5:-300}"; IDLE="${6:-150}"
OUT="${7:-$HOME/deepinfer-m1/results/kwpower}"; REPO=~/deepinfer-m1/DeepInfer-Mac-keepwarm; SLAB=~/models/qwen3-30b-a3b-slab
BASE=~/deepinfer-m1/DeepInfer-Mac; PY=$BASE/.venv/bin/python
export PYTHONPATH="$REPO:$REPO/scripts"
mkdir -p $OUT; rm -f $OUT/$NAME.DONE
cp ~/m1-kit/kw_power_tick.py $REPO/experiments/kw_power.py
cd $REPO || exit 1
log() { local busy; busy=$(ps -Ao pcpu,comm -r | sed -n 2p | sed 's|^ *||; s| .*/| |'); echo "[$(date '+%m-%d %H:%M:%S')] $* | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | lid closed $(ioreg -r -k AppleClamshellState -d 4 | grep -m1 AppleClamshellState | awk '{print $NF}') | busiest process: $busy" >> $OUT/$NAME.log; }
$PY $BASE/scripts/sys_telemetry.py $OUT/telemetry-$NAME.jsonl 5 > /dev/null 2>&1 &
TEL=$!
log "start $NAME cache $CACHE order [$ORDER] tokens $TOKENS timed $TIMED idle $IDLE"
sleep $IDLE
for arm in $ORDER; do
  case $arm in off) KW=0;; read) KW=1;; spin) KW=spin;; tick) KW=tick;; *) continue;; esac
  log "arm $arm begin"
  DEEPINFER_KEEP_WARM=$KW $PY experiments/kw_power.py $SLAB --cache $CACHE --tokens $TOKENS --timed-s $TIMED --arm $NAME-$arm >> $OUT/$NAME-$arm.jsonl 2>> $OUT/$NAME.err
  log "arm $arm exit $?"
  sleep 45
done
kill $TEL 2>/dev/null; wait $TEL 2>/dev/null
log "end"
touch $OUT/$NAME.DONE
