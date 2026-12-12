#!/bin/bash
# Launch a layer-pipeline run from the dev Mac.
# Ranks: 0 = M4 (.1), 1 = M3 (.2), 2 = this dev Mac (.3, if >=3 stages), 3 = second M4 (.4, if 4 stages).
# Keeps SSH sessions attached (no nohup detach) so macOS 26 sshd Local Network attribution is preserved
# and zero ssh-pgrep polling disturbs the machines while decoding.
#   scripts/pipe_launch.sh TAG STAGES ROWS WAVES STEPS      environment: EP_ENV="CACHE_GB=5"
set -u
TAG=$1 STAGES=$2 ROWS=$3 WAVES=$4 STEPS=$5
M4=test-ds-2@192.168.2.1 M3=deepinfer@192.168.2.2 M4B=deepinfer@192.168.2.4
if [[ "$STAGES" == auto* ]]; then
  N=$WAVES
else
  N=$(echo "$STAGES" | tr ',' '\n' | wc -l | tr -d ' ')
fi
HOSTS=192.168.2.1,192.168.2.2
[ "$N" -ge 3 ] && HOSTS=$HOSTS,192.168.2.3
[ "$N" -ge 4 ] && HOSTS=$HOSTS,192.168.2.4
ENVS="${EP_ENV:-}"
SSH_OPTS=(-o ServerAliveInterval=30 -o ServerAliveCountMax=20)
if [ "$N" -eq 4 ] && [[ "$ENVS" != *MESH_DIRECT=* ]]; then
  DIRECT_TARGET=$(
    r0_st=$(ssh "${SSH_OPTS[@]}" "$M4" "ifconfig en1 2>/dev/null | awk '/status:/{print \$2; exit}'")
    r3_st=$(ssh "${SSH_OPTS[@]}" "$M4B" "ifconfig en1 2>/dev/null | awk '/status:/{print \$2; exit}'")
    if [ "$r0_st" = "active" ] && [ "$r3_st" = "active" ]; then
      if ssh "${SSH_OPTS[@]}" "$M4B" "route -n get 10.77.30.1 2>/dev/null | grep -q 'interface: en1' && ping -b en1 -c 1 -W 200 10.77.30.1 >/dev/null 2>&1"; then
        echo "10.77.30.1"
      else
        ll6=$(ssh "${SSH_OPTS[@]}" "$M4" "ifconfig en1 2>/dev/null | awk '/inet6 fe80:/{sub(/%.*/,\"\",\$2); print \$2; exit}'")
        if [ -n "$ll6" ] && ssh "${SSH_OPTS[@]}" "$M4B" "ping6 -c 1 -W 200 '${ll6}%en1' >/dev/null 2>&1"; then
          echo "${ll6}%en1"
        fi
      fi
    fi
  )
  if [ -n "$DIRECT_TARGET" ]; then
    echo "[ring] 1-hop direct Thunderbolt link M4-3 <-> M4-0 ($DIRECT_TARGET) detected and enabled"
    ENVS="MESH_DIRECT=3-0:${DIRECT_TARGET} $ENVS"
  fi
fi
run() { echo "mkdir -p ~/runs && cd ~/DeepInfer-Mac && env $ENVS .venv/bin/python scripts/batch_pipe.py $1 $HOSTS $STAGES $ROWS $WAVES $STEPS > ~/runs/${TAG}_r$1.log 2>&1"; }

for h in $M4 $M3 $([ "$N" -ge 4 ] && echo $M4B); do
  rsync -a --exclude '__pycache__' ~/DeepInfer-Mac/deepinfer_mac ~/DeepInfer-Mac/scripts "${h}:DeepInfer-Mac/"
  ssh "${SSH_OPTS[@]}" "$h" "pkill -f 'batch_(ep|pipe).py' || true"
done
pkill -f 'batch_(ep|pipe).py' || true

ssh "${SSH_OPTS[@]}" $M4 "$(run 0)" &
P0=$!
ssh "${SSH_OPTS[@]}" $M3 "$(run 1)" &
P1=$!
if [ "$N" -ge 4 ]; then
  ssh "${SSH_OPTS[@]}" $M4B "$(run 3)" &
  P3=$!
fi
if [ "$N" -ge 3 ]; then
  mkdir -p ~/runs
  (cd ~/DeepInfer-Mac && env $ENVS caffeinate -i .venv/bin/python scripts/batch_pipe.py 2 $HOSTS $STAGES $ROWS $WAVES $STEPS > ~/runs/${TAG}_r2.log 2>&1)
fi
wait $P0 $P1 ${P3:-}

summ() { grep -E '^\{|Error|error|Traceback|^rank [0-9]: layers|^auto stages' | cut -c1-500; }
echo "== rank 0 (M4)"; ssh "${SSH_OPTS[@]}" $M4 "cat ~/runs/${TAG}_r0.log" | summ
echo "== rank 1 (M3)"; ssh "${SSH_OPTS[@]}" $M3 "cat ~/runs/${TAG}_r1.log" | summ
[ "$N" -ge 3 ] && { echo "== rank 2 (dev)"; summ < ~/runs/${TAG}_r2.log; }
[ "$N" -ge 4 ] && { echo "== rank 3 (M4-2)"; ssh "${SSH_OPTS[@]}" $M4B "cat ~/runs/${TAG}_r3.log" | summ; }
exit 0
