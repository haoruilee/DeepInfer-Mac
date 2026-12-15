#!/usr/bin/env bash
# E5: against what else could be done with the same laptops, or with the same money.
#
#   experiments/e5_baselines.sh [setup|small|smallmajk|h2h|h2hs|analyze|all]   (default: all, about 4 h for
#                                                                    the small model + 6-8 h for h2h + 3-4 h for h2hs)
#
#   setup      .venv-baseline with mlx-lm on every Mac (kept apart from the engine's mlx) and the small
#              model (SMALL_MODEL, default Qwen3-30B-A3B 4-bit, fits in RAM): downloaded here, copied over
#              the mesh
#   small      the small model over the whole graded suite, one quarter per Mac, greedy, thinking off,
#              the same output budget as E3 -> accuracy, makespan, energy next to E3
#   smallmajk  the small model on E3's GSM8K + MATH-500 subset, 8 samples at T = 0.6 (needs e3 majk):
#              is the small model sampled 8 times as good as the big model's single greedy answer?
#   h2h        head to head with the other DeepSeek-V4.1-Flash engines, every run on prefixes of one file of
#              distinct GSM8K prompts, H2H_TOKENS new tokens, greedy, thinking off:
#                ours on Mac E5_HOST at batch 1 (LLM.stream) and at each H2H_BATCHES (`deepinfer-mac batch`
#                through the harness's ours_batch backend: rows finish at EOS, end to end);
#                ours on all Macs, dp and pp, at each H2H_CLUSTER_C;
#                every engine in experiments/e5_engines.json (see e5_engines.example.json) at each of its
#                "concurrency" levels: the script starts its "server" ({batched} -> --batched-session N for
#                N > 1), waits until it answers, runs the harness, stops it. An engine with "host" runs on
#                that cluster Mac (board power measured); one with "ssh" runs on a Mac outside the cluster
#                (e.g. a 128 GB Mac for the same-money comparison) and the harness runs here, without power.
#                A server that exits or never answers is recorded as a failed run with its log.
#   h2hs       sampling head to head: the first H2HS_PROMPTS prompts of the same file, H2HS_SAMPLES samples each at
#              H2HS_TEMP, H2H_TOKENS new tokens: ours (`deepinfer-mac batch`, H2HS_ROWS rows) on E5_HOST, then every
#              engine in e5_engines.json at each of its "concurrency" levels (an engine stops starting requests
#              after H2H_MAX_WALL_S; its tok/s covers the requests it finished)
#   analyze    -> results/e5_baselines.json
#
# Pass criteria: none; the tables are reported whatever they show. If an external engine is
# faster per request, the paper says so: the engine's claim is aggregate throughput, not latency.
source "$(dirname "$0")/lib.sh"
STAGE=${1:-all}
SMALL_MODEL=${SMALL_MODEL:-mlx-community/Qwen3-30B-A3B-4bit}
SMALL_BATCH=${SMALL_BATCH:-16}             # KV of 16 x ~1.3K tokens fits next to a 17 GB model in 24 GB
E5_HOST=${E5_HOST:-$(local_idx)}
MAJK=experiments/data/e3_majk.jsonl
H2H=experiments/data/e5_h2h.jsonl
H2H_TOKENS=${H2H_TOKENS:-256}              # new tokens per request (batch runs decode H2H_TOKENS - 1 steps)
H2H_BATCHES=${H2H_BATCHES:-"8 64 256${QUALITY_ROWS:+ $QUALITY_ROWS}"}   # ours on one Mac
H2H_CLUSTER_C=${H2H_CLUSTER_C:-"256 1024"} # ours on all Macs, dp and pp
H2H_EXT_PROMPTS=${H2H_EXT_PROMPTS:-8}      # prompts per external run and for ours at batch 1 (spec "prompts" wins)
H2H_MAX_WALL_S=${H2H_MAX_WALL_S:-5400}     # a harness run starts no new request after this
H2H_READY_S=${H2H_READY_S:-1800}           # an engine's server gets this long to load
H2H_ENV="PROMPT_FILE=$H2H PROMPT_MAX_TOKENS=0 PIPE_TEMP=0"
H2HS_PROMPTS=${H2HS_PROMPTS:-16}           # sampling head to head: prompts ...
H2HS_SAMPLES=${H2HS_SAMPLES:-64}           # ... times samples each ...
H2HS_TEMP=${H2HS_TEMP:-0.6}                # ... at this temperature (E3's maj@k setting)
H2HS_ROWS=${H2HS_ROWS:-$((H2HS_PROMPTS * H2HS_SAMPLES))}   # ours: rows in flight
ENGINES="$EXP_DIR/e5_engines.json"
SRV_WHERE="" SRV_TAG=""
trap 'kill_runs; [ -n "$SRV_TAG" ] && server_stop "$SRV_WHERE" "$SRV_TAG"; telemetry_stop; exit 130' INT TERM

setup() {
  sync_code
  local i hub me
  me=$(local_idx)
  for i in "${!HSSH[@]}"; do
    log "h$i: .venv-baseline"
    on "$i" "export PATH=\$HOME/.local/bin:/opt/homebrew/bin:\$PATH
      if command -v uv >/dev/null; then
        [ -x .venv-baseline/bin/python ] || uv venv -q .venv-baseline
        uv pip install -q --python .venv-baseline/bin/python mlx-lm tokenizers
      else
        [ -x .venv-baseline/bin/python ] || .venv/bin/python -m venv .venv-baseline
        .venv-baseline/bin/pip install -q mlx-lm tokenizers
      fi"
  done
  on "$me" ".venv-baseline/bin/python -c 'from huggingface_hub import snapshot_download as s; print(s(\"$SMALL_MODEL\"))'"
  hub="models--${SMALL_MODEL//\//--}"
  for i in "${!HSSH[@]}"; do
    [ "$i" = "$me" ] && continue
    on "$i" "mkdir -p \$HOME/.cache/huggingface/hub"
    rsync -a "$HOME/.cache/huggingface/hub/$hub" "${HSSH[$i]}:.cache/huggingface/hub/"
  done
}

harness_dp() {  # harness_dp TAG PROMPT_FILE SAMPLES TEMP: the small model on every Mac, one slice of prompts each
  local tag=$1 pf=$2 samples=$3 temp=$4 n cs i
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  n=$(grep -c . "$REPO_DIR/$pf")
  cs=$(((n + NHOSTS - 1) / NHOSTS))
  wait_cool $(seq 0 $((NHOSTS - 1)))
  manifest "$tag" arm=baseline "model=$SMALL_MODEL" "nodes=$NHOSTS" "prompts=$n" "samples=$samples" "temp=$temp" \
    "steps=$QUALITY_STEPS" "temps=$COOL_TEMPS" "started=$(date '+%FT%T')"
  log "start $tag ($SMALL_MODEL on $NHOSTS Macs: $n prompts x $samples, T=$temp)"
  for i in $(seq 0 $((NHOSTS - 1))); do
    launch "$tag" "$i" "harness_h$i" "caffeinate -is .venv-baseline/bin/python experiments/baseline_harness.py mlx" \
      "--model $SMALL_MODEL --prompts $pf --offset $((i * cs)) --n $cs --max-tokens $((QUALITY_STEPS + 1))" \
      "--samples $samples --temperature $temp --batch $SMALL_BATCH --out \$HOME/$REMOTE_RUNS/$tag/gen_h$i.jsonl"
  done
  wait_all
  finish "$tag" $?
}

small() {
  telemetry_start
  harness_dp e5_small "$EVAL" 1 0
  telemetry_stop
  local ref=()
  [ -s "$RESULTS/e3_ref/ref.jsonl" ] && ref=(--ref "$RESULTS/e3_ref/ref.jsonl")
  "$PY" experiments/analysis/score.py --merge "$RESULTS/e5_small" "$RESULTS"/e5_small/h*/gen_h*.jsonl \
    --prompts "$EVAL" "${ref[@]}" > /dev/null
}

smallmajk() {
  [ -s "$REPO_DIR/$MAJK" ] || { echo "$MAJK missing: run experiments/e3_quality.sh majk first" >&2; exit 1; }
  telemetry_start
  harness_dp e5_small_majk "$MAJK" 8 0.6
  telemetry_stop
  "$PY" experiments/analysis/score.py --merge "$RESULTS/e5_small_majk" "$RESULTS"/e5_small_majk/h*/gen_h*.jsonl \
    --prompts "$MAJK" > /dev/null
}

# ---------------------------------------------------------------------------- h2h

h2h_batches() { tr ' ' '\n' <<< "$H2H_BATCHES" | grep . | sort -un; }

h2h_prompts() {  # the first N records of the graded suite, GSM8K first: N covers the largest run
  local need
  need=$(printf '%s\n' $(h2h_batches) $H2H_CLUSTER_C 64 | sort -n | tail -1)
  "$PY" - "$REPO_DIR/$EVAL" "$REPO_DIR/$H2H" "$need" <<'PY'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
recs.sort(key=lambda r: r["dataset"] != "gsm8k")  # stable: GSM8K in file order, then the rest
need = int(sys.argv[3])
if len(recs) < need:
    sys.exit(f"{sys.argv[1]} has {len(recs)} records, the largest h2h run needs {need}")
with open(sys.argv[2], "w") as fp:
    for r in recs[:need]:
        fp.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{sys.argv[2]}: {need} prompts ({sum(r['dataset'] == 'gsm8k' for r in recs[:need])} GSM8K)")
PY
}

engine_names() { "$PY" -c "import json, sys; print(' '.join(e['name'] for e in json.load(open(sys.argv[1]))['engines']))" "$ENGINES"; }

engine_field() {  # engine_field NAME KEY [DEFAULT]: one field of an engine in e5_engines.json (a list prints space-separated)
  "$PY" - "$ENGINES" "$@" <<'PY'
import json, sys
path, name, key = sys.argv[1:4]
e = next(e for e in json.load(open(path))["engines"] if e["name"] == name)
v = e.get(key)
if v is None:
    print(sys.argv[4] if len(sys.argv) > 4 else "")
else:
    print(" ".join(map(str, v)) if isinstance(v, list) else v)
PY
}

ext_on() {  # ext_on WHERE CMD: like `on`, but WHERE may also be user@host of a Mac outside the cluster (CMD runs in its $HOME)
  local w=$1
  shift
  if [[ $w =~ ^[0-9]+$ ]]; then on "$w" "$*"; else ssh "${SSH_OPTS[@]}" "$w" "$*"; fi
}

server_start() {  # server_start WHERE TAG CMD: CMD in the background on WHERE; log and pid in its run dir
  local d="\$HOME/$REMOTE_RUNS/$2" q
  q=$(printf %q "$3")
  ext_on "$1" "mkdir -p $d; nohup bash -c $q > $d/server.log 2>&1 < /dev/null & echo \$! > $d/server.pid"
  SRV_WHERE=$1 SRV_TAG=$2
}

server_wait() {  # server_wait WHERE TAG RUNNER URL: until URL/models answers from RUNNER; fails if the server exits first
  local w=$1 tag=$2 runner=$3 url=$4 t0=$SECONDS
  while :; do
    if on "$runner" "curl -sf -m 5 $url/models > /dev/null" 2>/dev/null; then
      log "  server ready after $((SECONDS - t0))s"
      return 0
    fi
    if ! ext_on "$w" "kill -0 \$(cat \$HOME/$REMOTE_RUNS/$tag/server.pid) 2>/dev/null"; then
      log "  server exited while loading (see $tag/server.log)"
      return 1
    fi
    if [ $((SECONDS - t0)) -ge "$H2H_READY_S" ]; then
      log "  server not ready after ${H2H_READY_S}s"
      return 1
    fi
    sleep 15
  done
}

server_stop() {  # server_stop WHERE TAG: the server and its children; the log of an outside Mac comes here
  local d="\$HOME/$REMOTE_RUNS/$2"
  ext_on "$1" "p=\$(cat $d/server.pid 2>/dev/null); [ -n \"\$p\" ] && { pkill -TERM -P \$p; kill \$p; sleep 10; pkill -KILL -P \$p; kill -9 \$p; } 2>/dev/null; true"
  if ! [[ $1 =~ ^[0-9]+$ ]]; then
    mkdir -p "$RESULTS/$2"
    ssh "${SSH_OPTS[@]}" "$1" "cat $d/server.log" > "$RESULTS/$2/server.log" 2>/dev/null || true
  fi
  SRV_WHERE="" SRV_TAG=""
  sleep 20  # the OS takes a moment to hand a large mapping back before the next run loads
}

h2h_engine() {  # h2h_engine NAME C [s]: the engine's server for C sessions, its harness with C requests in flight
                #   (s: the sampling workload, H2HS_SAMPLES per prompt at H2HS_TEMP)
  local name=$1 c=$2 kind=${3:-} tag="e5_h2h${3:-}_$1_c$2"
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  local host ssh server base n where runner flag work extra="" rc=0
  host=$(engine_field "$name" host "$E5_HOST")
  ssh=$(engine_field "$name" ssh)
  server=$(engine_field "$name" server)
  base=$(engine_field "$name" base_url)
  n=$(engine_field "$name" prompts "$H2H_EXT_PROMPTS")
  work="--n $n"
  if [ "$kind" = s ]; then
    n=$H2HS_PROMPTS
    work="--n $n --samples $H2HS_SAMPLES --temperature $H2HS_TEMP"
  fi
  if [ -n "$ssh" ]; then
    where=$ssh runner=$(local_idx) extra="--no-power --server-host $ssh"
    COOL_TEMPS=""
  else
    where=$host runner=$host
    wait_cool "$host"
  fi
  flag=""
  [ "$c" -gt 1 ] && flag="--batched-session $c"
  server=${server//\{batched\}/$flag}
  manifest "$tag" arm=baseline "engine=$name" "server_host=$where" "concurrency=$c" "prompts=$n" "work=$work" \
    "max_tokens=$H2H_TOKENS" "server=$server" "temps=$COOL_TEMPS" "started=$(date '+%FT%T')"
  log "start $tag ($name: $c in flight, $work, server on $where)"
  if [ -n "$server" ]; then
    server_start "$where" "$tag" "$server"
    if ! server_wait "$where" "$tag" "$runner" "$base"; then
      server_stop "$where" "$tag"
      manifest "$tag" "error=server did not come up, see server.log"
      finish "$tag" 1
      return 0
    fi
  fi
  launch "$tag" "$runner" "harness_$name" "caffeinate -is .venv/bin/python experiments/baseline_harness.py" \
    "--engine-file experiments/e5_engines.json --engine $name --prompts $H2H $work --max-tokens $H2H_TOKENS" \
    "--concurrency $c --fresh --wait-ready 120 --warmup-tokens 16 --max-wall-s $H2H_MAX_WALL_S $extra" \
    "--out \$HOME/$REMOTE_RUNS/$tag/gen_$name.jsonl"
  wait_all || rc=$?
  [ -n "$server" ] && server_stop "$where" "$tag"
  finish "$tag" $rc
}

h2h_ours_batch() {  # h2h_ours_batch TAG ROWS HARNESS_ARGS...: `deepinfer-mac batch` on E5_HOST, through the harness
  local tag=$1 rows=$2 h=$E5_HOST
  shift 2
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  wait_cool "$h"
  manifest "$tag" arm=baseline engine=ours_batch "server_host=$h" "concurrency=$rows" "work=$*" \
    "max_tokens=$H2H_TOKENS" "temps=$COOL_TEMPS" "started=$(date '+%FT%T')"
  log "start $tag (deepinfer-mac batch on h$h: $rows rows, $*)"
  launch "$tag" "$h" "harness_ours_batch" "caffeinate -is .venv/bin/python experiments/baseline_harness.py ours_batch" \
    "--prompts $H2H --rows $rows --max-tokens $H2H_TOKENS --fresh $*" \
    "--out \$HOME/$REMOTE_RUNS/$tag/gen_ours_batch.jsonl"
  wait_all
  finish "$tag" $?
}

h2h_externals() {  # h2h_externals [s]: every engine in e5_engines.json at each of its concurrency levels
  if [ ! -f "$ENGINES" ]; then
    log "no experiments/e5_engines.json: external engines skipped (see e5_engines.example.json)"
    return 0
  fi
  cp "$ENGINES" "$RESULTS/e5_engines.json"  # prices and notes for the analysis
  local name c
  for name in $(engine_names); do
    for c in $(engine_field "$name" concurrency 1); do
      h2h_engine "$name" "$c" "$@"
    done
  done
}

h2h() {
  local h=$E5_HOST b c name steps=$((H2H_TOKENS - 1))
  if [ -z "$QUALITY_ROWS" ] && [ "$(h2h_batches | tail -1)" -lt 1024 ]; then
    echo "set QUALITY_ROWS in experiments/config.local.sh (E0 limits) or put a batch >= 1024 in H2H_BATCHES:" \
      "the comparison needs the largest batch one Mac holds; with distinct prompts batch <= 256 is only ~3x one stream" >&2
    exit 1
  fi
  h2h_prompts
  sync_code
  if ! done_tag e5_h2h_ours_b1; then
    wait_cool "$h"
    manifest e5_h2h_ours_b1 arm=baseline engine=ours "server_host=$h" concurrency=1 "prompts=$H2H_EXT_PROMPTS" \
      "max_tokens=$H2H_TOKENS" "temps=$COOL_TEMPS" "started=$(date '+%FT%T')"
    log "start e5_h2h_ours_b1 (LLM.stream on h$h)"
    launch e5_h2h_ours_b1 "$h" "harness_ours" "caffeinate -is .venv/bin/python experiments/baseline_harness.py ours" \
      "--prompts $H2H --n $H2H_EXT_PROMPTS --max-tokens $H2H_TOKENS --fresh --max-wall-s $H2H_MAX_WALL_S" \
      "--out \$HOME/$REMOTE_RUNS/e5_h2h_ours_b1/gen_ours.jsonl"
    wait_all
    finish e5_h2h_ours_b1 $?
  fi
  for b in $(h2h_batches); do
    h2h_ours_batch "e5_h2h_ours_b$b" "$b" --n "$b" --temperature 0
  done
  for c in $H2H_CLUSTER_C; do
    BASE_OFFSET=0 run_dp "e5_h2h_dp_c$c" "$c" 1 "$steps" $H2H_ENV
    BASE_OFFSET=0 run_pp "e5_h2h_pp_c$c" "$c" 1 "$steps" $H2H_ENV
  done
  h2h_externals
}

h2hs() {
  h2h_prompts
  sync_code
  h2h_ours_batch "e5_h2hs_ours_r$H2HS_ROWS" "$H2HS_ROWS" --n "$H2HS_PROMPTS" --samples "$H2HS_SAMPLES" \
    --temperature "$H2HS_TEMP"
  h2h_externals s
}

analyze() {
  "$PY" experiments/analysis/baselines.py "$RESULTS"
}

case "$STAGE" in
  setup) setup ;;
  small) small ;;
  smallmajk) smallmajk ;;
  h2h) telemetry_start; h2h; telemetry_stop ;;
  h2hs) telemetry_start; h2hs; telemetry_stop ;;
  analyze) analyze ;;
  all)
    setup
    small
    [ -s "$REPO_DIR/$MAJK" ] && smallmajk
    telemetry_start; h2h; h2hs; telemetry_stop
    analyze ;;
  *) echo "usage: $0 [setup|small|smallmajk|h2h|h2hs|analyze|all]" >&2; exit 2 ;;
esac
