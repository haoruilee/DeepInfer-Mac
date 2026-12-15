#!/usr/bin/env bash
# E7: the long-context indexer on real documents (one Mac, E7_HOST; can run while the others are idle).
#
#   experiments/e7_indexer.sh [data|capture|bench|summary|all]        (default: all, about 3 h)
#
#   data     4 LongBench-v2 documents of >= 600K characters -> experiments/data/long_docs.jsonl
#   capture  real prefills with time to first token: document 0 at 32K and 64K tokens with FlashIndexer on
#            and off (interleaved), at 128K with it on; documents 1-2 at 64K on. The "on" runs save every
#            indexer layer's inputs from the last prefill chunk
#   bench    exhaustive indexer vs FlashIndexer on every capture, exactness checked, plus the same queries
#            on Gaussian keys fitted to each capture -> results/e7_bench/h*/bench.json
#   summary  -> results/e7_summary.json: TTFT on/off, indexer speedup real vs Gaussian
#
# Pass criteria (PLAN.md, E7): every selected index matches the exhaustive indexer on real inputs; the
# paper quotes the real-key speedup and TTFT, and the Gaussian/real ratio as the old benchmark's bias.
source "$(dirname "$0")/lib.sh"
STAGE=${1:-all}
E7_HOST=${E7_HOST:-$(local_idx)}
DOCS=experiments/data/long_docs.jsonl
trap 'kill_runs; exit 130' INT TERM

data() {
  "$PY" experiments/datasets.py --only '' --long 4 --long-min-chars 600000
  sync_code
}

cap() {  # cap DOC TOKENS on|off
  local tag="e7_cap_d$1_$(($2 / 1024))k_$3" h=$E7_HOST flag=""
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  [ "$3" = off ] && flag="DEEPINFER_FLASH_INDEXER=0"
  wait_cool "$h"
  manifest "$tag" arm=indexer "hosts=$h" "doc=$1" "tokens=$2" "flash=$3" "temps=$COOL_TEMPS" "started=$(date '+%FT%T')"
  log "start $tag"
  launch "$tag" "$h" capture "$flag caffeinate -is .venv/bin/python experiments/e7_indexer_real.py capture" \
    "--docs $DOCS --doc $1 --tokens $2 --out \$HOME/$REMOTE_RUNS/$tag/cap.npz"
  wait_all
  finish "$tag" $?
}

capture() {
  [ -s "$REPO_DIR/$DOCS" ] || { echo "$DOCS missing: experiments/e7_indexer.sh data" >&2; exit 1; }
  cap 0 32768 on
  cap 0 32768 off
  cap 0 65536 off
  cap 0 65536 on
  cap 0 131072 on
  cap 1 65536 on
  cap 2 65536 on
}

bench() {
  local h=$E7_HOST tag=e7_bench
  done_tag "$tag" && { log "skip $tag (done)"; return 0; }
  wait_cool "$h"
  manifest "$tag" arm=indexer "hosts=$h" "started=$(date '+%FT%T')"
  log "start $tag"
  launch "$tag" "$h" bench "caffeinate -is .venv/bin/python experiments/e7_indexer_real.py bench" \
    "\$HOME/$REMOTE_RUNS/e7_cap_*_on/cap.npz --out \$HOME/$REMOTE_RUNS/$tag/bench.json"
  wait_all
  finish "$tag" $?
}

summary() {
  "$PY" - "$RESULTS" <<'PY'
import glob, json, os, sys
res = sys.argv[1]
ttft = {}
for f in sorted(glob.glob(os.path.join(res, "e7_cap_*", "h*", "cap.json"))):
    r = json.load(open(f))
    ttft.setdefault(f"{r['doc']} @ {r['tokens'] // 1024}K", {})["flash" if r["flash"] else "exhaustive"] = r["prefill_s"]
bench = {}
for f in glob.glob(os.path.join(res, "e7_bench", "h*", "bench.json")):
    for cap, r in json.load(open(f))["captures"].items():
        bench[cap] = {"exact": r["real"]["exact"], "speedup_real": r["real"]["speedup"],
                      "speedup_gaussian": r["gaussian"]["speedup"],
                      "gaussian_overstates_by": r.get("gaussian_overstates_speedup_by"),
                      "indexer_ms_real": r["real"]["total_ms"], "doc": r["meta"]["doc"], "tokens": r["meta"]["tokens"]}
print("time to first token (prefill), s")
for k, v in ttft.items():
    sp = f"  x{v['exhaustive'] / v['flash']:.2f}" if "flash" in v and "exhaustive" in v else ""
    print(f"  {k:40s} flash {v.get('flash', '-')}  exhaustive {v.get('exhaustive', '-')}{sp}")
print("indexer only, last prefill chunk, 8 layers")
for k, v in bench.items():
    print(f"  {k:28s} exact {v['exact']}  real x{v['speedup_real']}  gaussian x{v['speedup_gaussian']}  "
          f"(gaussian / real = {v['gaussian_overstates_by']})")
json.dump({"ttft_s": ttft, "indexer": bench}, open(os.path.join(res, "e7_summary.json"), "w"), indent=1)
print(f"-> {os.path.join(res, 'e7_summary.json')}")
PY
}

case "$STAGE" in
  data) data ;;
  capture) capture ;;
  bench) bench ;;
  summary) summary ;;
  all) [ -s "$REPO_DIR/$DOCS" ] || data; capture; bench; summary ;;
  *) echo "usage: $0 [data|capture|bench|summary|all]" >&2; exit 2 ;;
esac
