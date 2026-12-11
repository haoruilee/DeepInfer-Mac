#!/bin/bash
# Launch an expert-parallel run from the dev Mac. Ranks: 0 = M4, 1 = M3, 2 = this Mac (optional).
#   scripts/ep_launch.sh TAG MODE STEPS B0 B1 [B2]     extra environment passes through EP_ENV="K=V K=V"
# Logs: ~/runs/TAG_rN.log on each machine; this script waits and prints every rank's summary.
set -u
TAG=$1 MODE=$2 STEPS=$3 B0=$4 B1=$5 B2=${6:-}
M4=test-ds-2@192.168.2.1 M3=deepinfer@192.168.2.2
HOSTS=192.168.2.1,192.168.2.2
[ -n "$B2" ] && HOSTS=$HOSTS,192.168.2.3
ENVS="${EP_ENV:-}"
run() { echo "cd ~/DeepInfer-Mac && env $ENVS .venv/bin/python scripts/batch_ep.py $1 $HOSTS $MODE $2 $STEPS > ~/runs/${TAG}_r$1.log 2>&1"; }
ssh $M4 "pkill -f batch_ep.py; nohup sh -c '$(run 0 $B0)' > /dev/null 2>&1 < /dev/null &"
ssh $M3 "pkill -f batch_ep.py; nohup sh -c '$(run 1 $B1)' > /dev/null 2>&1 < /dev/null &"
if [ -n "$B2" ]; then
  mkdir -p ~/runs
  (cd ~/DeepInfer-Mac && env $ENVS caffeinate -i .venv/bin/python scripts/batch_ep.py 2 $HOSTS $MODE $B2 $STEPS > ~/runs/${TAG}_r2.log 2>&1)
fi
while ssh $M4 "pgrep -f '[b]atch_ep.py' > /dev/null" || ssh $M3 "pgrep -f '[b]atch_ep.py' > /dev/null"; do sleep 10; done
echo "== rank 0 (M4)"; ssh $M4 "grep -E '^\{|Error|error' ~/runs/${TAG}_r0.log | cut -c1-600; grep -c step ~/runs/${TAG}_r0.log"
echo "== rank 1 (M3)"; ssh $M3 "grep -E '^\{|Error|error' ~/runs/${TAG}_r1.log | cut -c1-600"
[ -n "$B2" ] && { echo "== rank 2 (dev)"; grep -E '^\{|Error|error' ~/runs/${TAG}_r2.log | cut -c1-600; }
exit 0
