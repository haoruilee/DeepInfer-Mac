#!/bin/bash
# Launch a layer-pipeline run from the dev Mac. Ranks: 0 = M4, 1 = M3, 2 = this Mac (if 3 stages).
#   scripts/pipe_launch.sh TAG STAGES ROWS WAVES STEPS      environment: EP_ENV="CACHE_GB=4"
set -u
TAG=$1 STAGES=$2 ROWS=$3 WAVES=$4 STEPS=$5
M4=test-ds-2@192.168.2.1 M3=deepinfer@192.168.2.2
N=$(echo "$STAGES" | tr ',' '\n' | wc -l | tr -d ' ')
HOSTS=192.168.2.1,192.168.2.2
[ "$N" = 3 ] && HOSTS=$HOSTS,192.168.2.3
ENVS="${EP_ENV:-}"
run() { echo "cd ~/DeepInfer-Mac && env $ENVS .venv/bin/python scripts/batch_pipe.py $1 $HOSTS $STAGES $ROWS $WAVES $STEPS > ~/runs/${TAG}_r$1.log 2>&1"; }
ssh $M4 "pkill -f 'batch_(ep|pipe).py'; nohup sh -c '$(run 0)' > /dev/null 2>&1 < /dev/null &"
ssh $M3 "pkill -f 'batch_(ep|pipe).py'; nohup sh -c '$(run 1)' > /dev/null 2>&1 < /dev/null &"
if [ "$N" = 3 ]; then
  (cd ~/DeepInfer-Mac && env $ENVS caffeinate -i .venv/bin/python scripts/batch_pipe.py 2 $HOSTS $STAGES $ROWS $WAVES $STEPS > ~/runs/${TAG}_r2.log 2>&1)
fi
while ssh $M4 "pgrep -f '[b]atch_pipe.py' > /dev/null" || ssh $M3 "pgrep -f '[b]atch_pipe.py' > /dev/null"; do sleep 10; done
summ() { grep -E '^\{|Error|error|^rank [0-9]: layers' | cut -c1-500; }
echo "== rank 0 (M4)"; ssh $M4 "cat ~/runs/${TAG}_r0.log" | summ
echo "== rank 1 (M3)"; ssh $M3 "cat ~/runs/${TAG}_r1.log" | summ
[ "$N" = 3 ] && { echo "== rank 2 (dev)"; summ < ~/runs/${TAG}_r2.log; }
exit 0
