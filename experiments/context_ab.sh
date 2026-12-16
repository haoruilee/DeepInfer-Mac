#!/bin/bash
# bash experiments/context_ab.sh NEW_RUN_DIR ssh0 ssh1 LOCAL ssh3
set -eu
dest=$1
shift
mkdir -p "$dest"
export COPYFILE_DISABLE=1
replica() {
  local rank=$1 host=$2 mode dir py order
  local -a transport
  order="baseline anchor"
  if (( rank % 2 )); then order="anchor baseline"; fi
  if [[ $host == LOCAL ]]; then
    transport=(bash -c)
    dir=.
    py=.venv/bin/python
  else
    transport=("${PREFIX_SSH:-ssh}" "$host")
    dir="runs/context_$(date +%Y%m%d_%H%M%S)_$rank"
    py='$HOME/DeepInfer-Mac/.venv/bin/python'
    tar --exclude=__pycache__ -cf - deepinfer_mac experiments/context_bench.py |
      "${transport[@]}" "mkdir -p $dir && cd $dir && tar xf -"
  fi
  for mode in $order; do
    local file="$dest/r${rank}_$mode.jsonl"
    "${transport[@]}" "cd $dir && caffeinate -is $py -u -m experiments.context_bench $mode" > "$file"
    .venv/bin/python -c 'import sys,json; from experiments.context_bench import summarize; summarize([json.loads(line) for line in sys.stdin])' < "$file" > "$file.summary"
  done
}
pids=()
for host in "$@"; do
  replica "${#pids[@]}" "$host" &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
