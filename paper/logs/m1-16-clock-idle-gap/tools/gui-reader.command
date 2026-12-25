#!/bin/bash
# Started with `open -a Terminal`: the same SSD reads as the probe's helper, from a process that Terminal.app launched.
OUT="$HOME/deepinfer-m1/results/ctl"
touch "$OUT/termreader.started"
"$HOME/deepinfer-m1/DeepInfer-Mac/.venv/bin/python" "$HOME/m1-kit/ssd_reader.py" "$HOME/models/qwen3-30b-a3b-slab/experts/L47.bin" 16 120 >> "$OUT/termreader.jsonl"
touch "$OUT/termreader.finished"
