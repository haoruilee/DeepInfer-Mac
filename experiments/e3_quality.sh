#!/usr/bin/env bash
# E3: are the answers still right, and what does a full benchmark pass cost on four laptops?
# Every graded prompt of data/eval_mix.jsonl (GSM8K, MMLU-Pro subset, GPQA Diamond, MATH-500, HumanEval;
# about 3.2K) decoded on the Macs as data-parallel replicas: greedy, untruncated prompts, QUALITY_STEPS
# tokens, graded against the same prompts sent to the vendor API.
#
#   experiments/e3_quality.sh [run|reference|score|majk|all]       (default: all; run is about 7 h)
#
#   run        eval_mix split into NHOSTS x rounds contiguous chunks of at most QUALITY_ROWS rows (E0
#              limit); each round runs one chunk per Mac at once
#   reference  experiments/api_reference.py on the same prompts (DEEPSEEK_API_KEY from the environment,
#              never stored), then the reference scored on its own
#   score      score.py over every chunk as one run, paired against the reference
#              -> results/e3_<variant>.score.json; quality_cost.py -> makespan, kWh, J/token, K3
#   majk       128 GSM8K + 128 MATH-500 prompts x 8 samples at T = 0.6 -> maj@8 / pass@8 next to greedy
#              (sibling sampling as a quality lever: the workload E2 measures)
#
# VARIANT=q3 MODEL_DIR='~/models/dsv41-mac-q3' (quoted: each Mac expands it) reruns run + score on the
# checkpoint e3_quant_upgrade.sh writes. SCORE_EXEC_CODE=1 grades HumanEval by running model-written code.
# Pass criteria (PLAN.md, E3): prompt-weighted accuracy within 3 points of the reference (K3 otherwise);
# per-dataset paired differences and finish rates reported whatever they are.
source "$(dirname "$0")/lib.sh"
STAGE=${1:-all}
VARIANT=${VARIANT:-base}
QENV="PROMPT_FILE=$EVAL PROMPT_MAX_TOKENS=0 PIPE_TEMP=0"
MAJK=experiments/data/e3_majk.jsonl
trap 'kill_runs; telemetry_stop; exit 130' INT TERM

exec_flag() { [ "${SCORE_EXEC_CODE:-0}" = 1 ] && echo --exec-code; }

run() {
  [ -n "$QUALITY_ROWS" ] || { echo "set QUALITY_ROWS in experiments/config.local.sh (E0 limits)" >&2; exit 1; }
  local n rounds cs r h k off rows
  n=$(grep -c . "$REPO_DIR/$EVAL")
  rounds=$(((n + NHOSTS * QUALITY_ROWS - 1) / (NHOSTS * QUALITY_ROWS)))
  cs=$(((n + NHOSTS * rounds - 1) / (NHOSTS * rounds)))
  log "E3 $VARIANT: $n prompts in $rounds round(s) of $NHOSTS chunks of <= $cs rows, $QUALITY_STEPS steps${MODEL_DIR:+, model $MODEL_DIR}"
  sync_code
  telemetry_start
  for r in $(seq 0 $((rounds - 1))); do
    local jobs=()
    for h in $(seq 0 $((NHOSTS - 1))); do
      k=$((r * NHOSTS + h))
      off=$((k * cs))
      rows=$((n - off < cs ? n - off : cs))
      [ "$rows" -gt 0 ] && jobs+=("e3_${VARIANT}_r${r}_h${h}|$h|$rows|$QUALITY_STEPS|$rows|$off|$QENV")
    done
    run_round "${jobs[@]}"
  done
  telemetry_stop
}

reference() {
  mkdir -p "$RESULTS/e3_ref"
  QUALITY_STEPS=$QUALITY_STEPS "$PY" experiments/api_reference.py "$REPO_DIR/$EVAL" --out "$RESULTS/e3_ref/ref.jsonl"
  "$PY" experiments/analysis/score.py "$RESULTS/e3_ref/ref.jsonl" $(exec_flag) > /dev/null
  log "reference scored -> results/e3_ref/ref.score.json"
}

score() {
  local ref=()
  if [ -s "$RESULTS/e3_ref/ref.jsonl" ]; then
    ref=(--ref "$RESULTS/e3_ref/ref.jsonl")
  else
    log "no reference yet (e3_quality.sh reference): scoring without the paired comparison"
  fi
  "$PY" experiments/analysis/score.py --merge "$RESULTS/e3_$VARIANT" "$RESULTS"/e3_"${VARIANT}"_r*_h* \
    --prompts "$EVAL" "${ref[@]}" $(exec_flag) > /dev/null
  "$PY" experiments/analysis/quality_cost.py "$RESULTS" --variant "$VARIANT"
}

majk() {
  local sib=8 ppm passes total p
  ppm=$((QUALITY_ROWS / sib))
  [ "$ppm" -gt 64 ] && ppm=64
  [ "$ppm" -ge 1 ] || { echo "set QUALITY_ROWS (E0 limits) >= $sib" >&2; exit 1; }
  passes=$(((256 + NHOSTS * ppm - 1) / (NHOSTS * ppm)))
  total=$((passes * NHOSTS * ppm))
  "$PY" - "$REPO_DIR/$EVAL" "$REPO_DIR/$MAJK" "$total" <<'PY'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
n = int(sys.argv[3])
gsm = [r for r in recs if r["dataset"] == "gsm8k"][: n - n // 2]
mth = [r for r in recs if r["dataset"] == "math500"][: n // 2]
mix = [r for pair in zip(gsm, mth) for r in pair] + gsm[len(mth):]
with open(sys.argv[2], "w") as fp:
    for r in mix[:n]:
        fp.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{sys.argv[2]}: {len(gsm)} GSM8K + {len(mth)} MATH-500 prompts")
PY
  sync_code
  telemetry_start
  for p in $(seq 0 $((passes - 1))); do
    BASE_OFFSET=$((p * NHOSTS * ppm)) run_dp "e3_majk_p$p" $((NHOSTS * ppm * sib)) $sib "$QUALITY_STEPS" \
      PROMPT_FILE=$MAJK PROMPT_MAX_TOKENS=0 PIPE_TEMP=0.6
  done
  telemetry_stop
  "$PY" experiments/analysis/score.py --merge "$RESULTS/e3_majk" "$RESULTS"/e3_majk_p* --prompts "$MAJK" > /dev/null
  if [ -n "${DEEPSEEK_API_KEY:-}${REF_API_KEY:-}" ]; then
    "$PY" experiments/api_reference.py "$REPO_DIR/$MAJK" --samples $sib --temperature 0.6 --out "$RESULTS/e3_ref/majk.jsonl"
    "$PY" experiments/analysis/score.py "$RESULTS/e3_ref/majk.jsonl" > /dev/null
  fi
  "$PY" - "$RESULTS" "$REPO_DIR/$MAJK" <<'PY'
import json, sys
from pathlib import Path
res = Path(sys.argv[1])
ids = {json.loads(l)["id"]: json.loads(l)["dataset"] for l in open(sys.argv[2]) if l.strip()}
def table(p):
    return json.loads(p.read_text())["by_dataset"] if p.exists() else {}
ours, ref = table(res / "e3_majk.score.json"), table(res / "e3_ref" / "majk.score.json")
greedy = {}
rows = res / "e3_base.score_rows.jsonl"
if rows.exists():
    for line in rows.read_text().splitlines():
        r = json.loads(line)
        if r.get("id") in ids and r.get("correct") is not None:
            greedy.setdefault(ids[r["id"]], {}).setdefault(r["id"], float(r["correct"]))
out = {}
for ds, v in ours.items():
    g = greedy.get(ds)
    g = round(sum(g.values()) / len(g), 4) if g else None
    r = ref.get(ds, {}).get("maj@8", {}).get("mean")
    out[ds] = {"greedy_same_prompts": g, "mean@1_t0.6": v["mean@1"], "maj@8": v["maj@8"], "pass@8": v["pass@8"],
               "ref_maj@8": r}
    print(f"{ds:8s} greedy {g if g is not None else '-'}  T=0.6 mean@1 {v['mean@1']['mean']}  maj@8 {v['maj@8']['mean']} "
          f"[{v['maj@8']['lo']}, {v['maj@8']['hi']}]  pass@8 {v['pass@8']['mean']}  ref maj@8 {r if r is not None else '-'}")
(res / "e3_majk.summary.json").write_text(json.dumps(out, indent=2))
print(f"-> {res / 'e3_majk.summary.json'} (greedy = the E3 base pass on the same prompts)")
PY
}

case "$STAGE" in
  run) run ;;
  reference) reference ;;
  score) score ;;
  majk) majk ;;
  all)
    run
    [ -n "${DEEPSEEK_API_KEY:-}${REF_API_KEY:-}" ] && reference
    score
    majk ;;
  *) echo "usage: $0 [run|reference|score|majk|all]" >&2; exit 2 ;;
esac
