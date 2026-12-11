#!/bin/bash
# The cold-room session on battery or AC, driven from the dev Mac (rank 2).
# Ranks: 0 = M4 (.1), 1 = M3 (.2), 2 = dev (.3), 3 = second M4 (.4, optional via NODES=4).
#   scripts/cold_night.sh prep        sync code, start telemetry, print the state of every machine
#   scripts/cold_night.sh run [N..]   run the queued experiments (all, or the numbered ones)
#   scripts/cold_night.sh status      battery and thermal state now
# Each run appends "tag start end" (epoch seconds) to ~/runs/cold_index.txt for scripts/energy.py.
# A run does not start if any machine is below MIN_BATT percent (default 20).
set -u
cd ~/DeepInfer-Mac
M4=test-ds-2@192.168.2.1 M3=deepinfer@192.168.2.2 M4B=deepinfer@192.168.2.4
NODES=${NODES:-3}
PEERS=("$M4" "$M3")
[ "$NODES" -ge 4 ] && PEERS+=("$M4B")
MIN_BATT=${MIN_BATT:-20}
STEPS=${STEPS:-30}
QUEUE=(
  "pipe cold_p3_same_bal  PROMPTS=1                   0-12,13-25,26-39       2048 3 $STEPS"
  "pipe cold_p3_mixed_bal PROMPTS=16                  0-13,14-27,28-39       2048 3 $STEPS"
  "pipe cold_p2_mixed     PROMPTS=16                  0-20,21-39             2048 2 $((STEPS * 2 / 3))"
  "ep   cold_ep3          -                           880 950 1240           $STEPS"
  "pipe cold_p2_same      PROMPTS=1                   0-20,21-39             2048 2 $((STEPS * 2 / 3))"
  "pipe cold_p4_same_bal  PROMPTS=1                   0-9,10-19,20-30,31-39  2048 4 $STEPS"
  "pipe cold_p4_mixed_bal PROMPTS=16                  0-10,11-21,22-30,31-39 2048 4 $STEPS"
  "pipe cold_p4_mixed_aff PROMPTS=16,PIPE_AFFINITY=1  0-9,10-20,21-30,31-39  2048 4 $STEPS"
)
each() { for h in "${PEERS[@]}"; do echo "== $h"; ssh -o ConnectTimeout=5 "$h" "$1"; done; echo "== dev"; sh -c "$1"; }
batt() { pmset -g batt | grep -Eo '[0-9]+%' | tr -d '%'; }
low() { for h in "${PEERS[@]}"; do b=$(ssh -o ConnectTimeout=5 "$h" "pmset -g batt | grep -Eo '[0-9]+%' | tr -d '%'"); [ "${b:-0}" -lt "$MIN_BATT" ] && return 0; done; [ "$(batt)" -lt "$MIN_BATT" ]; }

case "${1:-}" in
prep)
  for h in "${PEERS[@]}"; do
    rsync -a deepinfer_mac/batch.py deepinfer_mac/pipeline.py deepinfer_mac/scaling.py deepinfer_mac/store.py "$h:DeepInfer-Mac/deepinfer_mac/"
    rsync -a scripts/batch_pipe.py scripts/batch_ep.py scripts/prompts.py scripts/power_log.sh "$h:DeepInfer-Mac/scripts/"
  done
  each 'cd ~/DeepInfer-Mac; mkdir -p ~/runs
    pgrep -f "[p]ower_log.sh" > /dev/null || nohup scripts/power_log.sh > /dev/null 2>&1 < /dev/null &
    pgrep -f "[c]affeinate -i .*-m" > /dev/null || nohup caffeinate -i -m -t 43200 > /dev/null 2>&1 < /dev/null &
    sleep 1
    echo "code $(cat deepinfer_mac/batch.py deepinfer_mac/pipeline.py deepinfer_mac/scaling.py deepinfer_mac/store.py scripts/batch_pipe.py scripts/batch_ep.py scripts/prompts.py | md5 -q)"
    pmset -g batt | tail -1 | cut -f2; pmset -g | grep lowpowermode
    echo "keep-awake: $(pgrep -f "[c]affeinate -i .*-m" | wc -l | tr -d " ")  power log: $(pgrep -f "[p]ower_log.sh" | wc -l | tr -d " ")  thermal log: $(pgrep -x powermetrics | wc -l | tr -d " ")"
    pmset -g therm | grep -E "CPU_Speed_Limit|No thermal" | head -1'
  for ip in 192.168.2.1 192.168.2.2 $([ "$NODES" -ge 4 ] && echo 192.168.2.4); do ping -c 2 -q $ip | tail -1; done
  ;;
status)
  each 'pmset -g batt | tail -1 | cut -f2; tail -1 ~/runs/power.log 2>/dev/null; grep pressure ~/runs/therm.log 2>/dev/null | tail -1'
  ;;
run)
  shift
  [ $# -eq 0 ] && set -- 1 2 3 4 5
  for n in "$@"; do
    set -f; q=(${QUEUE[$((n - 1))]}); set +f
    kind=${q[0]} tag=${q[1]} env=${q[2]//,/ }
    if low; then echo "battery below $MIN_BATT% on some machine: stopping before $tag"; break; fi
    [ "$env" = "-" ] && env=""
    t0=$(date +%s)
    echo "#### $tag ($(date +%H:%M))"
    if [ "$kind" = pipe ]; then
      EP_ENV="CACHE_GB=4 $env" scripts/pipe_launch.sh "$tag" "${q[3]}" "${q[4]}" "${q[5]}" "${q[6]}"
    else
      EP_ENV="CACHE_GB=4 EP_SHARES=0.285,0.31,0.405" scripts/ep_launch.sh "$tag" speed "${q[6]}" "${q[3]}" "${q[4]}" "${q[5]}"
    fi
    echo "$tag $t0 $(date +%s)" >> ~/runs/cold_index.txt
    .venv/bin/python scripts/energy.py "$tag"
  done
  ;;
*) sed -n 2,8p "$0" ;;
esac
