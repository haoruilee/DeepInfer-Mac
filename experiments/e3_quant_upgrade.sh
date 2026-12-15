#!/usr/bin/env bash
# K3 fallback for E3: the 15 expert layers stored at 2/2/3 bits (w1/w3 2-bit, w2 3-bit: layers 4-7, 9-13,
# 15-19) re-converted at 3/3/3 into a copy of the checkpoint, so that E3 can be rerun on it (VARIANT=q3).
# The copy is an APFS clone: only the re-converted layer files take new space (15 x 384 x 15.5 MB = 89 GB
# per Mac). E1/E2 stay on the original checkpoint; the q3 pass's own makespan shows the throughput cost.
#
#   experiments/e3_quant_upgrade.sh [space|convert|distribute|verify|all]     (default: all)
#
#   space       every Mac has the source checkpoint and NEED_GB free (default 100)
#   convert     on this controller: clone ~/models/dsv41-mac -> ~/models/dsv41-mac-q3, drop the layers'
#               progress entries and files, stream them again from the Hub at the new layout
#               (deepinfer_mac.convert.remote; bandwidth-bound, hours; rerun to resume)
#   distribute  every other Mac clones its own checkpoint and receives layout.json, progress.log and the
#               15 new layer files from this controller over the mesh
#   verify      preflight on every Mac against the copy (layout.json identical, file sizes match the
#               layout, the layers at 333), then the same short greedy job on every Mac -> cross-Mac
#               token agreement and tok/s (results/e3q3_hosts.json)
#
# Then:  VARIANT=q3 MODEL_DIR='~/models/dsv41-mac-q3' experiments/e3_quality.sh run
#        VARIANT=q3 experiments/e3_quality.sh score
source "$(dirname "$0")/lib.sh"
STAGE=${1:-all}
SRC_REL=${SRC_REL:-models/dsv41-mac}       # under each Mac's $HOME
DST_REL=${DST_REL:-models/dsv41-mac-q3}
LAYERS=${LAYERS:-"4 5 6 7 9 10 11 12 13 15 16 17 18 19"}
OVERRIDE=${OVERRIDE:-"4-7,9-13,15-19:3,3,3"}
NEED_GB=${NEED_GB:-100}
REGEX="^XL-($(echo $LAYERS | tr ' ' '|'))-"

space() {
  local i bad=0 free
  for i in "${!HSSH[@]}"; do
    free=$(on "$i" "df -k \$HOME | awk 'NR==2{print int(\$4/1048576)}'")
    if ! on "$i" "test -f \$HOME/$SRC_REL/layout.json"; then
      log "h$i: no ~/$SRC_REL/layout.json"
      bad=1
    fi
    if on "$i" "test -d \$HOME/$DST_REL"; then
      log "h$i: ~/$DST_REL exists (resuming), $free GB free"
    elif [ "${free:-0}" -lt "$NEED_GB" ]; then
      log "h$i: only ${free:-?} GB free, need $NEED_GB"
      bad=1
    else
      log "h$i: $free GB free"
    fi
  done
  [ $bad -eq 0 ] || exit 1
}

convert() {
  local me
  me=$(local_idx)
  log "convert on h$me: layers $LAYERS -> $OVERRIDE"
  on "$me" "set -e
    SRC=\$HOME/$SRC_REL DST=\$HOME/$DST_REL
    [ -d \"\$DST\" ] || { echo cloning \$SRC; cp -c -R \"\$SRC\" \"\$DST\"; }
    if [ ! -f \"\$DST/.q3_prepared\" ]; then
      grep -v -E '$REGEX' \"\$DST/progress.log\" > \"\$DST/progress.tmp\" || true
      mv \"\$DST/progress.tmp\" \"\$DST/progress.log\"
      for L in $LAYERS; do rm -f \"\$DST/experts/\$(printf L%02d \$L).bin\"; done
      touch \"\$DST/.q3_prepared\"
    fi
    DEEPINFER_LAYOUT_OVERRIDE='$OVERRIDE' caffeinate -is .venv/bin/python -u -m deepinfer_mac.convert.remote \
      --out \"\$DST\" --workers 6 --only '$REGEX'"
  log "convert done"
}

distribute() {
  local me i L files=()
  me=$(local_idx)
  for L in $LAYERS; do files+=("$HOME/$DST_REL/experts/$(printf L%02d "$L").bin"); done
  for i in "${!HSSH[@]}"; do
    [ "$i" = "$me" ] && continue
    log "distribute -> h$i"
    on "$i" "[ -d \$HOME/$DST_REL ] || cp -c -R \$HOME/$SRC_REL \$HOME/$DST_REL"
    rsync -a -W "$HOME/$DST_REL/layout.json" "$HOME/$DST_REL/progress.log" "${HSSH[$i]}:$DST_REL/"
    rsync -a -W "${files[@]}" "${HSSH[$i]}:$DST_REL/experts/"
  done
  log "distribute done"
}

verify() {
  local i bad=0 out
  : > "$RESULTS/e3q3_preflight.jsonl"
  for i in "${!HSSH[@]}"; do
    out=$(on "$i" ".venv/bin/python experiments/preflight.py --model-dir '~/$DST_REL' --min-free-gb 10" 2>&1 | tail -1) || bad=1
    echo "$out" >> "$RESULTS/e3q3_preflight.jsonl"
  done
  "$PY" - "$RESULTS/e3q3_preflight.jsonl" "$LAYERS" <<'PY' || bad=1
import json, sys
layers = [f"L{int(x):02d}" for x in sys.argv[2].split()]
bad = False
shas = set()
for i, line in enumerate(open(sys.argv[1])):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        print(f"h{i}: no report: {line.strip()[:200]}"); bad = True; continue
    shas.add(r.get("layout_sha"))
    wrong = [l for l in layers if r.get("layer_bits", {}).get(l) != "333"]
    probs = [p for p in r.get("problems", []) if not p.startswith("on battery")]
    print(f"h{i} {r.get('host', '?')}: layout {r.get('layout_sha')}  not 333: {wrong or 'none'}  problems: {probs or 'none'}")
    bad |= bool(wrong or probs)
if len(shas) != 1:
    print(f"layout.json differs between Macs: {shas}"); bad = True
sys.exit(1 if bad else 0)
PY
  [ $bad -eq 0 ] || { log "verify FAILED (results/e3q3_preflight.jsonl)"; exit 1; }
  local jobs=()
  for i in $(seq 0 $((NHOSTS - 1))); do
    jobs+=("e3q3_smoke_h$i|$i|64|24|64|0|PROMPT_FILE=$EVAL PROMPT_MAX_TOKENS=0 PIPE_TEMP=0")
  done
  MODEL_DIR="~/$DST_REL" run_round "${jobs[@]}"
  "$PY" experiments/analysis/hosts.py "$RESULTS" --pattern 'e3q3_smoke_h*' --out "$RESULTS/e3q3_hosts.json"
  log "q3 checkpoint ready: VARIANT=q3 MODEL_DIR='~/$DST_REL' experiments/e3_quality.sh run"
}

case "$STAGE" in
  space) space ;;
  convert) convert ;;
  distribute) distribute ;;
  verify) verify ;;
  all) space; convert; distribute; verify ;;
  *) echo "usage: $0 [space|convert|distribute|verify|all]" >&2; exit 2 ;;
esac
