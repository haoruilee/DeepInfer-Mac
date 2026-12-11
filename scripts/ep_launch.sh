#!/bin/bash
# Launch an expert-parallel run from the dev Mac.
# Ranks: 0 = M4 (.1), 1 = M3 (.2), 2 = this Mac (.3, optional), 3 = second M4 (.4, optional).
# Keeps SSH sessions attached so macOS 26 sshd Local Network attribution is preserved.
#   scripts/ep_launch.sh TAG MODE STEPS B0 B1 [B2 [B3]]     extra environment passes through EP_ENV="K=V K=V"
set -u
TAG=$1 MODE=$2 STEPS=$3 B0=$4 B1=$5 B2=${6:-} B3=${7:-}
M4=test-ds-2@192.168.2.1 M3=deepinfer@192.168.2.2 M4B=deepinfer@192.168.2.4
HOSTS=192.168.2.1,192.168.2.2
[ -n "$B2" ] && HOSTS=$HOSTS,192.168.2.3
[ -n "$B3" ] && HOSTS=$HOSTS,192.168.2.4
ENVS="${EP_ENV:-}"
SSH_OPTS=(-o ServerAliveInterval=30 -o ServerAliveCountMax=20)
run() { echo "mkdir -p ~/runs && cd ~/DeepInfer-Mac && env $ENVS .venv/bin/python scripts/batch_ep.py $1 $HOSTS $MODE $2 $STEPS > ~/runs/${TAG}_r$1.log 2>&1"; }

for h in $M4 $M3 $([ -n "$B3" ] && echo $M4B); do
  ssh "${SSH_OPTS[@]}" "$h" "pkill -f 'batch_(ep|pipe).py' || true"
done
pkill -f 'batch_(ep|pipe).py' || true

ssh "${SSH_OPTS[@]}" $M4 "$(run 0 $B0)" &
P0=$!
ssh "${SSH_OPTS[@]}" $M3 "$(run 1 $B1)" &
P1=$!
if [ -n "$B3" ]; then
  ssh "${SSH_OPTS[@]}" $M4B "$(run 3 $B3)" &
  P3=$!
fi
if [ -n "$B2" ]; then
  mkdir -p ~/runs
  (cd ~/DeepInfer-Mac && env $ENVS caffeinate -i .venv/bin/python scripts/batch_ep.py 2 $HOSTS $MODE $B2 $STEPS > ~/runs/${TAG}_r2.log 2>&1)
fi
wait $P0 $P1 ${P3:-}

echo "== rank 0 (M4)"; ssh "${SSH_OPTS[@]}" $M4 "grep -E '^\{|Error|error|Traceback' ~/runs/${TAG}_r0.log | cut -c1-600; grep -c step ~/runs/${TAG}_r0.log || true"
echo "== rank 1 (M3)"; ssh "${SSH_OPTS[@]}" $M3 "grep -E '^\{|Error|error|Traceback' ~/runs/${TAG}_r1.log | cut -c1-600"
[ -n "$B2" ] && { echo "== rank 2 (dev)"; grep -E '^\{|Error|error|Traceback' ~/runs/${TAG}_r2.log | cut -c1-600; }
[ -n "$B3" ] && { echo "== rank 3 (M4-2)"; ssh "${SSH_OPTS[@]}" $M4B "grep -E '^\{|Error|error|Traceback' ~/runs/${TAG}_r3.log | cut -c1-600"; }
exit 0
