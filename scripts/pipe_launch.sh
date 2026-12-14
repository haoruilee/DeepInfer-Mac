#!/bin/bash
# Launch a layer-pipeline run from the dev Mac (192.168.2.3).
# Default ranks: 0 = M4 (.1), 1 = M3 (.2), 2 = this dev Mac (.3, if >=3 stages), 3 = second M4 (.4, if 4 stages).
# Optional PIPE_HOSTS override (e.g. PIPE_HOSTS=192.168.2.1,192.168.2.3,192.168.2.4 for homogeneous 3xM4)
# launches ONLY on the specified hosts without disturbing idle nodes.
#   scripts/pipe_launch.sh TAG STAGES ROWS WAVES STEPS      environment: EP_ENV="CACHE_GB=4.0"
set -u
TAG=$1 STAGES=$2 ROWS=$3 WAVES=$4 STEPS=$5
M4=test-ds-2@192.168.2.1 M3=deepinfer@192.168.2.2 M4B=deepinfer@192.168.2.4
if [[ "$STAGES" == auto* ]]; then
  N=$WAVES
else
  N=$(echo "$STAGES" | tr ',' '\n' | wc -l | tr -d ' ')
fi
if [ -n "${PIPE_HOSTS:-}" ]; then
  HOSTS="$PIPE_HOSTS"
else
  HOSTS=192.168.2.1,192.168.2.2
  [ "$N" -ge 3 ] && HOSTS=$HOSTS,192.168.2.3
  [ "$N" -ge 4 ] && HOSTS=$HOSTS,192.168.2.4
fi

ssh_for_ip() {
  case "$1" in
    192.168.2.1) echo "$M4" ;;
    192.168.2.2) echo "$M3" ;;
    192.168.2.3) echo "LOCAL" ;;
    192.168.2.4) echo "$M4B" ;;
    *) echo "$1" ;;
  esac
}

IFS=',' read -r -a HOST_IPS <<< "$HOSTS"
ENVS="${EP_ENV:-}"
SSH_OPTS=(-o ServerAliveInterval=30 -o ServerAliveCountMax=30)

if [ "$N" -eq 4 ] && [ "${HOST_IPS[0]}" = "192.168.2.1" ] && [ "${HOST_IPS[3]}" = "192.168.2.4" ] && [[ "$ENVS" != *MESH_DIRECT=* ]] && [[ "$ENVS" != *MESH_NO_DIRECT=1* ]]; then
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

run() { echo "mkdir -p ~/runs && cd ~/DeepInfer-Mac && env $ENVS caffeinate -is .venv/bin/python scripts/batch_pipe.py $1 $HOSTS $STAGES $ROWS $WAVES $STEPS > ~/runs/${TAG}_r$1.log 2>&1"; }

for ip in "${HOST_IPS[@]}"; do
  target=$(ssh_for_ip "$ip")
  if [ "$target" = "LOCAL" ]; then
    pkill -f 'batch_(ep|pipe).py' || true
  else
    rsync -a --exclude '__pycache__' ~/DeepInfer-Mac/deepinfer_mac ~/DeepInfer-Mac/scripts "${target}:DeepInfer-Mac/"
    ssh "${SSH_OPTS[@]}" "$target" "pkill -f 'batch_(ep|pipe).py' || true"
  fi
done

PIDS=()
LOCAL_RANK=""
for r in "${!HOST_IPS[@]}"; do
  target=$(ssh_for_ip "${HOST_IPS[$r]}")
  if [ "$target" = "LOCAL" ]; then
    LOCAL_RANK="$r"
  else
    ssh "${SSH_OPTS[@]}" "$target" "$(run "$r")" &
    PIDS+=($!)
  fi
done

if [ -n "$LOCAL_RANK" ]; then
  mkdir -p ~/runs
  (cd ~/DeepInfer-Mac && env $ENVS caffeinate -i .venv/bin/python scripts/batch_pipe.py "$LOCAL_RANK" "$HOSTS" "$STAGES" "$ROWS" "$WAVES" "$STEPS" > ~/runs/${TAG}_r${LOCAL_RANK}.log 2>&1)
fi
if [ "${#PIDS[@]}" -gt 0 ]; then
  wait "${PIDS[@]}"
fi

mkdir -p ~/runs
summ() { grep -E '^\{|Error|error|Traceback|^rank [0-9]: layers|^auto stages' | cut -c1-500; }
for r in "${!HOST_IPS[@]}"; do
  target=$(ssh_for_ip "${HOST_IPS[$r]}")
  echo "== rank $r (${HOST_IPS[$r]})"
  if [ "$target" = "LOCAL" ]; then
    summ < ~/runs/${TAG}_r${r}.log
  else
    rsync -a "${target}:runs/${TAG}_r${r}.log" ~/runs/ 2>/dev/null || true
    [ -f ~/runs/${TAG}_r${r}.log ] && summ < ~/runs/${TAG}_r${r}.log || ssh "${SSH_OPTS[@]}" "$target" "cat ~/runs/${TAG}_r${r}.log" | summ
  fi
done
exit 0
