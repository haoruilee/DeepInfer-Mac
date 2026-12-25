#!/bin/bash
# After chain13: the model-free clock probe again, with the final script, then the 34.8K repeats unless held.
K="$HOME/m1-kit"; G="$HOME/deepinfer-m1/results/gap2"; X="$HOME/deepinfer-m1/results/ctx32"
PY="$HOME/deepinfer-m1/DeepInfer-Mac/.venv/bin/python"
mkdir -p "$G"; LOG="$G/chain14.log"; rm -f "$G/chain14.DONE"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | load $(sysctl -n vm.loadavg) | swap used $(sysctl -n vm.swapusage | awk '{print $6}')" >> "$LOG"; }
front() { lsappinfo info -only name "$(lsappinfo front)" 2>/dev/null | sed 's/.*=//; s/"//g'; }
say "waiting for chain13"
while pgrep -f "m1-kit/chain13.sh" >/dev/null; do sleep 5; done
while pgrep -f "kwpower2.sh|kw_power.py|sys_telemetry.py" >/dev/null; do sleep 5; done
sleep 20
gap() { name="$1"; shift; "$PY" "$K/clock_gap_probe.py" --json --label "$name" "$@" > "$G/$name.md" 2> "$G/$name.err"; say "$name exit $? front app: $(front)"; sleep 5; }
gap ssh-none-1
gap ssh-tick50 --tick 50
gap ssh-tick100 --tick 100
gap ssh-tick150 --tick 150
gap ssh-tick200 --tick 200
gap ssh-tick50-utility --tick 50 --tick-qos utility
gap ssh-tick50-background --tick 50 --tick-qos background
gap ssh-tick50-process --tick 50 --tick-process
gap ssh-grid --grid
gap ssh-grid-tick50 --grid --tick 50
for pair in "term-front-1 front" "term-back-1 back" "term-back-2 back" "term-front-2 front"; do
  set -- $pair
  echo "$1" > "$G/gui-name"; echo "$1" > "$G/gui-label"; echo "" > "$G/gui-args"; rm -f "$G/$1.DONE"
  open -a Terminal "$K/gui-gap2.command" >> "$LOG" 2>&1
  if [ "$2" = back ]; then sleep 3; open -a Finder; fi
  sleep 12; say "$1 launched ($2), front app now: $(front)"
  for i in $(seq 1 40); do [ -f "$G/$1.DONE" ] && break; sleep 3; done
  say "$1 $([ -f "$G/$1.DONE" ] && echo done || echo MISSING), front app: $(front)"; sleep 5
done
gap ssh-none-2
echo done > "$G/chain14.DONE"
if [ -f "$K/HOLD-DEEP" ]; then say "deep held"; exit 0; fi
[ -f "$K/ctxcache3.sh.hold3" ] && mv "$K/ctxcache3.sh.hold3" "$K/ctxcache3.sh"
rm -f "$X/deep.ALL.DONE"
/bin/bash "$K/ctxcache3.sh" deep "2560:16:2 2560:16:4 2560:16:4 2560:16:2"; say "deep exit $?"
touch "$X/deep.ALL.DONE"
