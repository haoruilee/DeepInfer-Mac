#!/bin/bash
# Usage: bash experiments/prefix_sweep.sh NEW_DIRECTORY ssh0 ssh1 LOCAL ssh3
# Runs are serial across conditions; replicas inside a condition start together.
set -eu
root=$1
shift
hosts=("$@")
mkdir "$root"
printf '%s\n' '{"id":"code","prompt":"Write a Python function to merge overlapping intervals. Start with a code block."}' > "$root/code.jsonl"
printf '%s\n' '{"id":"ideas","prompt":"Invent one vivid opening sentence for a novel. Surprise me with the setting and the narrator."}' > "$root/ideas.jsonl"
deadline=$((SECONDS + 6*3600))
run() {
  local label=$1
  shift
  if (( SECONDS >= deadline )); then exit 0; fi
  echo "$(date) $label"
  .venv/bin/python experiments/prefix_cluster.py "$root/$label" "${hosts[@]}" "$@"
  .venv/bin/python experiments/analysis/prefix_report.py "$root/$label" > "$root/$label/report.csv"
  tail -1 "$root/$label/report.csv" >> "$root/summary.csv"
  .venv/bin/python experiments/analysis/prefix_pairs.py "$root"
}
echo 'run,replicas,samples,tokens,seconds,tok_s,distinct,distinct_s,top_count,logical_rows,physical_rows,read_gb,peak_gib' > "$root/summary.csv"
run flat_awake
run wide_awake --samples 65536 --tokens 8 --coalesce
for seed in 101 201 301; do
  for task in code story ideas; do
    case $task in
      code) args=(--prompt "$root/code.jsonl" --temperature 0.6);;
      story) args=(--temperature 0.6);;
      ideas) args=(--prompt "$root/ideas.jsonl" --temperature 1.0);;
    esac
    args+=(--tokens 24 --samples 512 --seed "$seed")
    if (( (seed / 100) % 2 )); then
      run "${task}_tree_$seed" "${args[@]}" --coalesce
      run "${task}_flat_$seed" "${args[@]}"
    else
      run "${task}_flat_$seed" "${args[@]}"
      run "${task}_tree_$seed" "${args[@]}" --coalesce
    fi
  done
  run "wide_$seed" --seed "$seed" --tokens 12 --samples 32768 --coalesce
  run "long_$seed" --seed "$seed" --tokens 64 --samples 1024 --coalesce
done
