#!/bin/bash
# Started with `open -a Terminal`: the clock probe from a process that Terminal.app launched.
OUT="$HOME/deepinfer-m1/results/gap2"
NAME="$(cat "$OUT/gui-name")"
"$HOME/deepinfer-m1/DeepInfer-Mac/.venv/bin/python" "$HOME/m1-kit/clock_gap_probe.py" --json --label "$(cat "$OUT/gui-label")" $(cat "$OUT/gui-args") > "$OUT/$NAME.md" 2> "$OUT/$NAME.err"
touch "$OUT/$NAME.DONE"
