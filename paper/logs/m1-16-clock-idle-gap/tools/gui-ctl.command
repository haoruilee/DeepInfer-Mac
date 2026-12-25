#!/bin/bash
# Started with `open -a Terminal`: runs the plan named in ctl/gui-name with the launch label in ctl/gui-ctx.
OUT="$HOME/deepinfer-m1/results/ctl"
LAUNCH_CTX="$(cat "$OUT/gui-ctx")" /bin/bash "$HOME/m1-kit/sections3.sh" "$(cat "$OUT/gui-name")"
