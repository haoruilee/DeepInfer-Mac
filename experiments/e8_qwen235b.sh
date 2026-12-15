#!/usr/bin/env bash
# E8: does the pool-or-replicate rule hold on a second model that really does not fit in RAM?
# Qwen3-235B-A22B 4-bit (~124 GiB; 94 layers, 128 experts, top-8) through scripts/qwen_slab_engine.py, no cap on
# the cache to force streaming: the model is five times the Mac's memory.
#
#   experiments/e8_qwen235b.sh [space|download|convert|distribute|run|analyze|all]
#
#   space       free disk: the converting Mac (QWEN_HOST, default this controller) needs the raw checkpoint and
#               the slabs at once (~260 GB) unless QWEN_RAW is on an external disk; every other Mac ~40 GB
#   download    the MLX checkpoint -> QWEN_RAW (scripts/download_qwen_models.py, resumable)
#   convert     -> ~/models/qwen235-slab (scripts/convert_qwen_slabs.py), then the raw files are deleted
#               (QWEN_KEEP_RAW=1 keeps them)
#   distribute  each pipeline rank gets the slab files of its own layers (stage split QWEN_STAGES)
#   run         distinct pool prompts cut to 128 tokens, greedy, 32 steps: one Mac at batch 16, 64, 256
#               (the replicate arm is 4 x one Mac at C/4, scaled by E0's host factors: no Mac but
#               QWEN_HOST holds the whole model) and the 4-stage pipeline at C = 64, 256, 1024
#   analyze     -> results/e8_qwen235b.json: pooled / replicated throughput per C, next to DeepSeek's (E1)
#
# Pass criteria (PLAN.md, E8): none; the paper reports whether the crossover direction matches E1.
source "$(dirname "$0")/lib.sh"
STAGE=${1:-all}
QWEN_HOST=${QWEN_HOST:-$(local_idx)}
QWEN_RAW=${QWEN_RAW:-'$HOME/models/qwen_raw'}       # expanded on QWEN_HOST
SLAB_REL=${SLAB_REL:-models/qwen235-slab}           # under each Mac's $HOME
QWEN_STAGES=${QWEN_STAGES:-"0-23,24-47,48-71,72-93"}
NAME=Qwen3-235B-A22B-4bit
GREEDY_Q="QWEN_PROMPT_FILE=$POOL PIPE_TEMP=0"
trap 'kill_runs; on_all_kill_qwen; telemetry_stop; exit 130' INT TERM

on_all_kill_qwen() {
  local i
  for i in "${!HSSH[@]}"; do on "$i" "pkill -f 'scripts/qwen_slab_engine.py' || true" 2>/dev/null; done
}

free_gb() { on "$1" "df -k \$HOME | awk 'NR==2{print int(\$4/1048576)}'"; }

space() {
  local i f need bad=0
  for i in "${!HSSH[@]}"; do
    f=$(free_gb "$i")
    need=40
    if [ "$i" = "$QWEN_HOST" ]; then
      need=140
      case $QWEN_RAW in '$HOME'*) need=270 ;; esac
    fi
    if on "$i" "test -f \$HOME/$SLAB_REL/layout.json"; then
      log "h$i: slab present, $f GB free"
    elif [ "${f:-0}" -lt "$need" ]; then
      log "h$i: $f GB free, need $need"
      bad=1
    else
      log "h$i: $f GB free (need $need)"
    fi
  done
  [ $bad -eq 0 ] || exit 1
}

download() {
  on "$QWEN_HOST" "caffeinate -is .venv/bin/python -u scripts/download_qwen_models.py $QWEN_RAW $NAME"
}

convert() {
  on "$QWEN_HOST" "set -e
    caffeinate -is .venv/bin/python -u scripts/convert_qwen_slabs.py $QWEN_RAW/$NAME \$HOME/$SLAB_REL
    test -f \$HOME/$SLAB_REL/layout.json
    if [ '${QWEN_KEEP_RAW:-0}' != 1 ]; then rm -rf $QWEN_RAW/$NAME; echo raw checkpoint deleted; fi"
}

distribute() {
  local stages r i lo hi files
  IFS=',' read -r -a stages <<< "$QWEN_STAGES"
  for r in "${!stages[@]}"; do
    i=$r
    [ "$i" = "$QWEN_HOST" ] && continue
    lo=${stages[$r]%-*}
    hi=${stages[$r]#*-}
    files=$(for l in $(seq "$lo" "$hi"); do printf 'dense/L%02d.safetensors\nexperts/L%02d.bin\n' "$l" "$l"; done)
    log "distribute layers $lo-$hi -> h$i"
    on "$i" "mkdir -p \$HOME/$SLAB_REL/dense \$HOME/$SLAB_REL/experts"
    on "$QWEN_HOST" "cd \$HOME/$SLAB_REL && ls *.json dense/globals.safetensors" > /tmp/e8_meta.$$ || true
    if [ "${HSSH[$QWEN_HOST]}" = LOCAL ]; then
      (cd "$HOME/$SLAB_REL" && { cat /tmp/e8_meta.$$; echo "$files"; } | rsync -a -W --files-from=- . "${HSSH[$i]}:$SLAB_REL/")
    else
      echo "distribute runs on the converting Mac: set QWEN_HOST to this controller's index" >&2
      exit 1
    fi
    rm -f /tmp/e8_meta.$$
  done
}

qwen_single() {  # qwen_single TAG ROWS
  local tag=$1 rows=$2 h=$QWEN_HOST
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  wait_cool "$h"
  manifest "$tag" arm=qwen_single "hosts=$h" "C=$rows" "steps=32" "temps=$COOL_TEMPS" "started=$(date '+%FT%T')"
  log "start $tag"
  launch "$tag" "$h" "qwen_h$h" "$GREEDY_Q QWEN_PROMPT_OFFSET=0 caffeinate -is .venv/bin/python scripts/qwen_slab_engine.py" \
    "single \$HOME/$SLAB_REL --rows $rows --prompts $rows --prompt-len 128 --steps 32 --cache-gb $CACHE_GB"
  wait_all
  finish "$tag" $?
}

qwen_pipe() {  # qwen_pipe TAG C
  local tag=$1 C=$2 n=$NHOSTS ips="" r
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  local rows=$((C / n))
  for r in $(seq 0 $((n - 1))); do ips="${ips:+$ips,}${HIP[$r]}"; done
  wait_cool $(seq 0 $((n - 1)))
  manifest "$tag" arm=qwen_pp "nodes=$n" "C=$C" "steps=32" "waves=$n" "stages=$QWEN_STAGES" "temps=$COOL_TEMPS" \
    "started=$(date '+%FT%T')"
  log "start $tag"
  for r in $(seq 0 $((n - 1))); do
    launch "$tag" "$r" "qwen_r$r" "$GREEDY_Q QWEN_PROMPT_OFFSET=0 caffeinate -is .venv/bin/python scripts/qwen_slab_engine.py" \
      "pipe \$HOME/$SLAB_REL $r $ips $QWEN_STAGES $rows $n 32 --prompts $rows --prompt-len 128" \
      "--distinct-waves 1 --cache-gb $CACHE_GB"
  done
  wait_all
  finish "$tag" $?
}

run() {
  sync_code
  telemetry_start
  local b C
  for b in 16 64 256; do qwen_single "e8_single_b$b" "$b"; done
  for C in 64 256 1024; do qwen_pipe "e8_pp_c$C" "$C"; done
  telemetry_stop
}

analyze() {
  "$PY" - "$RESULTS" "$QWEN_HOST" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "experiments/analysis")
from common import load_run
res, qh = Path(sys.argv[1]), int(sys.argv[2])
def tok_s(tag):
    d = res / tag
    if not (d / "manifest.json").exists():
        return None
    vals = [o.get("tok_s_second_half") for o in load_run(d).outputs if o.get("tok_s_second_half")]
    return max(vals) if vals else None  # pipelines: the last rank reports the cluster's rate
hosts = json.loads((res / "e0_hosts.json").read_text()) if (res / "e0_hosts.json").exists() else None
f = hosts["factors"] if hosts else None
scale = sum(f[qh] / x for x in f) if f else 4.0  # sum of the 4 Macs' speeds relative to QWEN_HOST
e1 = {}
if (res / "summary_e1.jsonl").exists():
    for line in (res / "summary_e1.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("status") == "ok" and r["tag"].endswith("_s0") and "_max" not in r["tag"]:
            e1[(r["arm"], r["C"])] = r.get("tok_s")
rows = {}
for C in (64, 256, 1024):
    single = tok_s(f"e8_single_b{C // 4}")
    pp = tok_s(f"e8_pp_c{C}")
    dp = None if single is None else single * scale
    ds = (e1.get(("pp", C)) / e1[("dp", C)]) if e1.get(("pp", C)) and e1.get(("dp", C)) else None
    rows[C] = {"qwen_pp_tok_s": pp, "qwen_dp_est_tok_s": dp, "qwen_pp_over_dp": round(pp / dp, 3) if pp and dp else None,
               "deepseek_pp_over_dp_e1": round(ds, 3) if ds else None}
    print(f"C={C:5d}  Qwen3-235B pool {pp}  replicate (est.) {dp and round(dp, 2)}  pool/replicate "
          f"{rows[C]['qwen_pp_over_dp']}   DeepSeek (E1) {rows[C]['deepseek_pp_over_dp_e1']}")
out = {"replicate_estimate": f"one-Mac batch C/4 on h{qh} x sum of host speed factors ({scale:.2f})", "by_C": rows}
(res / "e8_qwen235b.json").write_text(json.dumps(out, indent=1))
print(f"-> {res / 'e8_qwen235b.json'}")
PY
}

case "$STAGE" in
  space) space ;;
  download) download ;;
  convert) convert ;;
  distribute) distribute ;;
  run) run ;;
  analyze) analyze ;;
  all) space; download; convert; distribute; run; analyze ;;
  *) echo "usage: $0 [space|download|convert|distribute|run|analyze|all]" >&2; exit 2 ;;
esac
