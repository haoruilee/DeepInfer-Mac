# Launchers shared by experiments/e*.sh (source this file, do not run it). They start single-Mac,
# data-parallel, pipeline and hybrid jobs on the Macs of config.sh, wait for them, and pull logs,
# token dumps and routing traces into $RESULTS/<tag>/h<mac index>/, with a manifest.json per tag.
#
# Workload vocabulary used throughout:
#   C   concurrent sequences (rows decoded per step, summed over the whole cluster)
#   SIB sibling samples per prompt (1 = every row is a distinct prompt)
#   P   distinct prompts = C / SIB

source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
set -u
mkdir -p "$RESULTS"
PY="$REPO_DIR/.venv/bin/python"
PIDS=()

log() { echo "[$(date '+%F %T')] $*" | tee -a "$RESULTS/SUITE.log"; }

on() {  # on IDX CMD: run CMD in the repo on Mac IDX and wait
  local i=$1
  shift
  if [ "${HSSH[$i]}" = LOCAL ]; then
    (cd "$REPO_DIR" && bash -c "$*")
  else
    ssh "${SSH_OPTS[@]}" "${HSSH[$i]}" "cd ~/$REMOTE_REPO && $*"
  fi
}

base_env() {
  echo "PYTHONPATH=. CACHE_GB=$CACHE_GB PIPE_PREFILL_CHUNK=$PREFILL_CHUNK PROMPT_MAX_TOKENS=$PROMPT_MAX_TOKENS" \
       "${MODEL_DIR:+DEEPINFER_HF_MODEL_DIR=$MODEL_DIR} $EXTRA_ENV"
}

launch() {  # launch TAG IDX NAME ENV_AND_CMD: start a job on Mac IDX in the background (pid -> PIDS)
  local tag=$1 i=$2 name=$3
  shift 3
  local dir="\$HOME/$REMOTE_RUNS/$tag"
  local cmd="mkdir -p $dir && env $(base_env) $* > $dir/$name.log 2>&1"
  if [ "${HSSH[$i]}" = LOCAL ]; then
    (cd "$REPO_DIR" && bash -c "$cmd") &
  else
    ssh "${SSH_OPTS[@]}" "${HSSH[$i]}" "cd ~/$REMOTE_REPO && $cmd" &
  fi
  PIDS+=($!)
}

wait_all() {  # -> number of failed jobs
  local bad=0
  for p in "${PIDS[@]}"; do
    wait "$p" || bad=$((bad + 1))
  done
  PIDS=()
  return $bad
}

sync_code() {
  for i in "${!HSSH[@]}"; do
    [ "${HSSH[$i]}" = LOCAL ] && continue
    rsync -a --exclude __pycache__ "$REPO_DIR/deepinfer_mac" "$REPO_DIR/scripts" "${HSSH[$i]}:$REMOTE_REPO/"
    rsync -a --exclude __pycache__ --exclude results "$EXP_DIR" "${HSSH[$i]}:$REMOTE_REPO/"
  done
}

kill_runs() {
  for i in "${!HSSH[@]}"; do
    on "$i" "pkill -f 'scripts/batch_(single|pipe|ep).py|experiments/baseline_harness.py' || true" 2>/dev/null
  done
}

telemetry_start() {
  for i in "${!HSSH[@]}"; do
    on "$i" "mkdir -p \$HOME/$REMOTE_RUNS && (pkill -f '[s]ys_telemetry.py' || true); nohup .venv/bin/python scripts/sys_telemetry.py \$HOME/$REMOTE_RUNS/telemetry.jsonl 5 >/dev/null 2>&1 </dev/null &"
  done
}

telemetry_stop() {
  for i in "${!HSSH[@]}"; do
    on "$i" "pkill -f '[s]ys_telemetry.py' || true" 2>/dev/null
  done
  pull_telemetry
}

pull_telemetry() {
  mkdir -p "$RESULTS/telemetry"
  for i in "${!HSSH[@]}"; do
    if [ "${HSSH[$i]}" = LOCAL ]; then
      cp -f "$HOME/$REMOTE_RUNS/telemetry.jsonl" "$RESULTS/telemetry/h$i.jsonl" 2>/dev/null || true
    else
      rsync -a "${HSSH[$i]}:$REMOTE_RUNS/telemetry.jsonl" "$RESULTS/telemetry/h$i.jsonl" 2>/dev/null || true
    fi
  done
}

temp_of() {  # battery-sensor temperature of Mac IDX in C (sys_telemetry's reading)
  on "$1" ".venv/bin/python -c 'import sys; sys.path.insert(0, \"scripts\"); import sys_telemetry as s; print(s.sample(lambda: 0).get(\"chassis_temp_c\", 0))'" 2>/dev/null
}

wait_cool() {  # wait_cool IDX...: until every listed Mac is below COOL_TEMP_C (or COOL_MAX_S passes)
  local t0=$SECONDS temps hot
  while :; do
    temps="" hot=0
    for i in "$@"; do
      local t
      t=$(temp_of "$i")
      temps="$temps h$i=${t:-?}"
      awk -v t="${t:-99}" -v c="$COOL_TEMP_C" 'BEGIN{exit !(t >= c)}' && hot=1
    done
    if [ "$hot" -eq 0 ] || [ $((SECONDS - t0)) -ge "$COOL_MAX_S" ]; then
      break
    fi
    sleep 30
  done
  COOL_TEMPS="$temps"
  log "  cool after $((SECONDS - t0))s:$temps"
}

manifest() {  # manifest TAG KEY=VALUE ...
  local d="$RESULTS/$1"
  shift
  mkdir -p "$d"
  "$PY" - "$d/manifest.json" "$REPO_DIR" "$@" <<'PY'
import json, subprocess, sys, time
path, repo, kv = sys.argv[1], sys.argv[2], sys.argv[3:]
m = json.load(open(path)) if __import__("os").path.exists(path) else {}
m.update(dict(x.split("=", 1) for x in kv))
m.setdefault("git", subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
m.setdefault("git_dirty", bool(subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()))
m.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S"))
json.dump(m, open(path, "w"), indent=2)
PY
}

pull() {  # pull TAG: every Mac's ~/REMOTE_RUNS/TAG -> $RESULTS/TAG/h<i>/
  local tag=$1
  for i in "${!HSSH[@]}"; do
    mkdir -p "$RESULTS/$tag/h$i"
    if [ "${HSSH[$i]}" = LOCAL ]; then
      rsync -a "$HOME/$REMOTE_RUNS/$tag/" "$RESULTS/$tag/h$i/" 2>/dev/null || true
    else
      rsync -a "${HSSH[$i]}:$REMOTE_RUNS/$tag/" "$RESULTS/$tag/h$i/" 2>/dev/null || true
    fi
    rmdir "$RESULTS/$tag/h$i" 2>/dev/null || true
  done
  grep -h '^{' "$RESULTS/$tag"/h*/*.log 2>/dev/null | cut -c1-240
  grep -l -E 'Traceback|Error' "$RESULTS/$tag"/h*/*.log 2>/dev/null | sed 's/^/  ERROR in /'
}

done_tag() { [ -f "$RESULTS/$1/manifest.json" ] && grep -q '"status": "ok"' "$RESULTS/$1/manifest.json"; }

finish() {  # finish TAG RC
  local st=ok
  [ "$2" -ne 0 ] && st=failed
  manifest "$1" "status=$st" "ended=$(date '+%FT%T')"
  pull "$1"
  log "  $1 $st"
}

# ---------------------------------------------------------------------------- job shapes

single_cmd() {  # single_cmd TAG IDX ROWS STEPS PROMPTS OFFSET [ENV...]
  local tag=$1 i=$2 rows=$3 steps=$4 prompts=$5 off=$6
  shift 6
  echo "PROMPTS=$prompts PROMPT_OFFSET=$off PIPE_TOKEN_DUMP=\$HOME/$REMOTE_RUNS/$tag/tokens_h$i" \
       "$(_trace_env "$tag" "h$i") $* caffeinate -is .venv/bin/python scripts/batch_single.py $rows $steps"
}

_trace_env() {  # ROUTE=1 in the caller's env records routing traces next to the token dumps
  if [ "${ROUTE:-0}" = 1 ]; then echo "PIPE_ROUTE_TRACE=\$HOME/$REMOTE_RUNS/$1/route_$2"; fi
}

run_single() {  # run_single TAG IDX ROWS STEPS PROMPTS OFFSET [ENV...]  (one Mac, all layers)
  local tag=$1 i=$2
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  wait_cool "$i"
  manifest "$tag" arm=single "hosts=$i" "rows=$3" "steps=$4" "prompts=$5" "offset=$6" "env=${*:7}" "temps=$COOL_TEMPS" \
    "started=$(date '+%FT%T')"
  log "start $tag (single on h$i: rows=$3 steps=$4 prompts=$5 offset=$6 ${*:7})"
  local cmd
  cmd=$(single_cmd "$@")
  launch "$tag" "$i" "single_h$i" "$cmd"
  wait_all
  finish "$tag" $?
}

run_dp() {  # run_dp TAG C SIB STEPS [ENV...]: every Mac decodes C/N rows of its own prompts
  local tag=$1 C=$2 sib=$3 steps=$4
  shift 4
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  local n=$NHOSTS rows=$((C / NHOSTS))
  local prompts=$((rows / sib))
  wait_cool $(seq 0 $((n - 1)))
  manifest "$tag" arm=dp "nodes=$n" "C=$C" "sib=$sib" "steps=$steps" "rows_per_node=$rows" "env=$*" "temps=$COOL_TEMPS" \
    "started=$(date '+%FT%T')"
  log "start $tag (dp x$n: C=$C sib=$sib steps=$steps $*)"
  for i in $(seq 0 $((n - 1))); do
    local cmd
    cmd=$(single_cmd "$tag" "$i" "$rows" "$steps" "$prompts" $((BASE_OFFSET + i * prompts)) "$@")
    launch "$tag" "$i" "single_h$i" "$cmd"
  done
  wait_all
  finish "$tag" $?
}

pp_launch() {  # pp_launch TAG IDX_CSV STAGES WAVES ROWS PROMPTS_PER_WAVE OFFSET STEPS [ENV...] (no wait)
  local tag=$1 idx_csv=$2 stages=$3 waves=$4 rows=$5 npw=$6 off=$7 steps=$8
  shift 8
  local idx ips=""
  IFS=',' read -r -a idx <<< "$idx_csv"
  for i in "${idx[@]}"; do ips="${ips:+$ips,}${HIP[$i]}"; done
  local distinct=0  # every wave its own prompts (a caller's PIPE_DISTINCT_WAVES=0 restores shared waves)
  [ "$waves" -gt 1 ] && distinct=1
  for r in "${!idx[@]}"; do
    local i=${idx[$r]}
    launch "$tag" "$i" "pipe_o${off}_r$r" \
      "PROMPTS=$npw PROMPT_OFFSET=$off PIPE_DISTINCT_WAVES=$distinct PIPE_SHARDED_PREFILL=1" \
      "PIPE_TOKEN_DUMP=\$HOME/$REMOTE_RUNS/$tag/tokens_o$off $(_trace_env "$tag" "o$off")" \
      "$* caffeinate -is .venv/bin/python scripts/batch_pipe.py $r $ips $stages $rows $waves $steps"
  done
}

run_pp() {  # run_pp TAG C SIB STEPS [ENV...]: one pipeline over all Macs, NHOSTS waves of C/N rows
  local tag=$1 C=$2 sib=$3 steps=$4
  shift 4
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  local n=$NHOSTS waves=${PP_WAVES:-$NHOSTS}
  local rows=$((C / waves))
  wait_cool $(seq 0 $((n - 1)))
  manifest "$tag" arm=pp "nodes=$n" "C=$C" "sib=$sib" "steps=$steps" "waves=$waves" "rows_per_wave=$rows" \
    "stages=$PP_STAGES_4" "env=$*" "temps=$COOL_TEMPS" "started=$(date '+%FT%T')"
  log "start $tag (pp x$n: C=$C sib=$sib steps=$steps waves=$waves $*)"
  pp_launch "$tag" "$(seq -s, 0 $((n - 1)))" "$PP_STAGES_4" "$waves" "$rows" $((rows / sib)) "$BASE_OFFSET" "$steps" "$@"
  wait_all
  finish "$tag" $?
}

run_hybrid() {  # run_hybrid TAG C SIB STEPS [ENV...]: N/2 two-Mac pipelines, each 2 waves of C/N rows
  local tag=$1 C=$2 sib=$3 steps=$4
  shift 4
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  local groups=$((NHOSTS / 2)) rows=$((C / NHOSTS))
  local npw=$((rows / sib))
  wait_cool $(seq 0 $((NHOSTS - 1)))
  manifest "$tag" arm=hybrid "nodes=$NHOSTS" "groups=$groups" "C=$C" "sib=$sib" "steps=$steps" "waves=2" \
    "rows_per_wave=$rows" "stages=$PP_STAGES_2" "env=$*" "temps=$COOL_TEMPS" "started=$(date '+%FT%T')"
  log "start $tag (hybrid ${groups}x2: C=$C sib=$sib steps=$steps $*)"
  for g in $(seq 0 $((groups - 1))); do
    pp_launch "$tag" "$((2 * g)),$((2 * g + 1))" "$PP_STAGES_2" 2 "$rows" "$npw" $((BASE_OFFSET + g * 2 * npw)) "$steps" "$@"
  done
  wait_all
  finish "$tag" $?
}

run_pipe() {  # run_pipe TAG IDX_CSV STAGES WAVES ROWS PROMPTS_PER_WAVE STEPS [ENV...]: one pipeline on chosen Macs
  local tag=$1 idx_csv=$2 stages=$3 waves=$4 rows=$5 npw=$6 steps=$7
  shift 7
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  local idx
  IFS=',' read -r -a idx <<< "$idx_csv"
  wait_cool "${idx[@]}"
  manifest "$tag" arm=pp "nodes=${#idx[@]}" "hosts=$idx_csv" "C=$((rows * waves))" "sib=$((rows / npw))" "steps=$steps" \
    "waves=$waves" "rows_per_wave=$rows" "stages=$stages" "env=$*" "temps=$COOL_TEMPS" "started=$(date '+%FT%T')"
  log "start $tag (pipe on h${idx_csv//,/,h}: stages=$stages waves=$waves rows=$rows steps=$steps $*)"
  pp_launch "$tag" "$idx_csv" "$stages" "$waves" "$rows" "$npw" "$BASE_OFFSET" "$steps" "$@"
  wait_all
  finish "$tag" $?
}

run_round() {  # run_round "TAG|IDX|ROWS|STEPS|PROMPTS|OFFSET|ENV" ...: these single-Mac jobs at once, each on its Mac
  local specs=("$@") batch=() s used=" "
  for s in "${specs[@]}"; do
    local tag i rows steps prompts off envs
    IFS='|' read -r tag i rows steps prompts off envs <<< "$s"
    done_tag "$tag" && { log "skip $tag (done)"; continue; }
    case "$used" in *" $i "*) log "run_round: h$i twice in one round" >&2; return 1 ;; esac
    used="$used$i "
    batch+=("$s")
  done
  [ ${#batch[@]} -eq 0 ] && return 0
  wait_cool $(seq 0 $((NHOSTS - 1)))
  for s in "${batch[@]}"; do
    local tag i rows steps prompts off envs
    IFS='|' read -r tag i rows steps prompts off envs <<< "$s"
    manifest "$tag" arm=single "hosts=$i" "rows=$rows" "steps=$steps" "prompts=$prompts" "offset=$off" "env=$envs" \
      "temps=$COOL_TEMPS" "started=$(date '+%FT%T')"
    log "start $tag (single on h$i: rows=$rows steps=$steps prompts=$prompts $envs)"
    local cmd
    cmd=$(single_cmd "$tag" "$i" "$rows" "$steps" "$prompts" "$off" $envs)
    launch "$tag" "$i" "single_h$i" "$cmd"
  done
  local k
  for k in "${!PIDS[@]}"; do
    local rc=0 tag
    wait "${PIDS[$k]}" || rc=$?
    tag=${batch[$k]%%|*}
    finish "$tag" $rc
  done
  PIDS=()
}

local_idx() {  # index of the Mac this controller runs on (HOSTS_SSH entry LOCAL)
  local i
  for i in "${!HSSH[@]}"; do
    [ "${HSSH[$i]}" = LOCAL ] && { echo "$i"; return 0; }
  done
  echo "no LOCAL entry in HOSTS_SSH: run this on one of the Macs" >&2
  exit 1
}

swap_mb() {  # swap in use on Mac IDX, MB
  on "$1" "sysctl -n vm.swapusage" 2>/dev/null | sed -E 's/.*used = ([0-9.]+)M.*/\1/'
}

require_preregistration() {  # refuse to start a validation run unless the model's predictions are committed
  local f="experiments/model/predictions_e1.json"
  if [ "${FORCE:-0}" = 1 ]; then
    log "FORCE=1: running without checking that $f is committed"
    return 0
  fi
  if ! git -C "$REPO_DIR" ls-files --error-unmatch "$f" >/dev/null 2>&1 || ! git -C "$REPO_DIR" diff --quiet HEAD -- "$f"; then
    echo "$f is missing or not committed: run experiments/e0_smoke.sh cal, commit it, then rerun (FORCE=1 skips this)" >&2
    exit 1
  fi
  log "pre-registration: $f at $(git -C "$REPO_DIR" log -1 --format='%h %cs' -- "$f")"
}

predicted_stages() {  # predicted_stages N: the stage split predictions_e1.json was made with (N = 4 or 2)
  "$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['stages'][sys.argv[2]])" \
    "$REPO_DIR/experiments/model/predictions_e1.json" "$1"
}

run_singles_parallel() {  # run_singles_parallel "TAG|ROWS|STEPS|PROMPTS|OFFSET|ENV" ...: one job per Mac at a time
  local jobs=("$@") j=0
  while [ $j -lt ${#jobs[@]} ]; do
    local batch=() i
    for i in $(seq 0 $((NHOSTS - 1))); do
      [ $j -ge ${#jobs[@]} ] && break
      local tag rows steps prompts off envs
      IFS='|' read -r tag rows steps prompts off envs <<< "${jobs[$j]}"
      j=$((j + 1))
      done_tag "$tag" && { log "skip $tag (done)"; continue; }
      batch+=("$i|$tag")
      manifest "$tag" arm=single "hosts=$i" "rows=$rows" "steps=$steps" "prompts=$prompts" "offset=$off" "env=$envs" \
        "started=$(date '+%FT%T')"
      log "start $tag (single on h$i: rows=$rows steps=$steps prompts=$prompts $envs)"
      local cmd
      cmd=$(single_cmd "$tag" "$i" "$rows" "$steps" "$prompts" "$off" $envs)
      launch "$tag" "$i" "single_h$i" "$cmd"
    done
    local k
    for k in "${!PIDS[@]}"; do
      local rc=0
      wait "${PIDS[$k]}" || rc=$?
      finish "${batch[$k]#*|}" $rc
    done
    PIDS=()
    [ ${#batch[@]} -gt 0 ] && wait_cool $(seq 0 $((NHOSTS - 1)))
  done
}

: "${BASE_OFFSET:=0}"
