#!/bin/bash
# Copy a working DeepInfer-Mac setup from this Mac to a fresh peer Mac, without the internet.
#
# Run on the source Mac (the one holding ~/models/dsv41-mac and a working .venv):
#   scripts/provision_peer.sh USER@HOST [MANIFEST]
#
# Copies uv and its managed CPython, the repository with its .venv, the reference code
# (~/dl/dsv41-ref) and the converted weights, then fixes absolute paths if the peer's home
# differs, verifies every weight file against MANIFEST (blake2b, as written by hashall.py;
# default ~/models/weights.blake2b.txt) and runs an import check. rsync resumes on rerun.
set -euo pipefail
PEER=${1:?usage: provision_peer.sh USER@HOST [MANIFEST]}
MANIFEST=${2:-$HOME/models/weights.blake2b.txt}
SSH=(ssh -o ServerAliveInterval=15)
RSYNC=(rsync -a --partial --progress -e "ssh -o ServerAliveInterval=15")
[ -f "$MANIFEST" ] || { echo "missing manifest $MANIFEST"; exit 1; }

PHOME=$("${SSH[@]}" "$PEER" 'echo $HOME')
NEED_KB=$(( $(du -sk "$HOME/models/dsv41-mac" | cut -f1) + 4 * 1024 * 1024 ))
FREE_KB=$("${SSH[@]}" "$PEER" 'df -k "$HOME" | tail -1 | awk "{print \$4}"')
HAVE_KB=$("${SSH[@]}" "$PEER" 'du -sk "$HOME/models/dsv41-mac" 2>/dev/null | cut -f1 || echo 0')
AVAIL_KB=$(( FREE_KB + ${HAVE_KB:-0} ))
echo "peer home $PHOME; free $((FREE_KB / 1048576)) GiB (+ $(( ${HAVE_KB:-0} / 1048576 )) GiB already copied); need $((NEED_KB / 1048576)) GiB"
[ "$AVAIL_KB" -gt "$NEED_KB" ] || { echo "not enough space on the peer"; exit 1; }

echo "== uv and CPython"
"${SSH[@]}" "$PEER" 'mkdir -p ~/.local/bin ~/.local/share/uv ~/dl ~/models ~/runs'
"${RSYNC[@]}" "$HOME/.local/bin/" "$PEER:.local/bin/"
"${RSYNC[@]}" --exclude 'cpython-3.15*' "$HOME/.local/share/uv/python" "$PEER:.local/share/uv/"

echo "== repository, .venv and reference code"
# an interrupted openrsync run can leave empty symlinks that later runs refuse to replace
"${SSH[@]}" "$PEER" 'sh -c '\''for l in "$HOME"/DeepInfer-Mac/.venv/bin/python*; do [ -L "$l" ] && [ -z "$(readlink "$l")" ] && rm "$l"; done; true'\'''
"${RSYNC[@]}" --exclude .git --exclude __pycache__ --exclude .DS_Store --exclude paper "$HOME/DeepInfer-Mac" "$PEER:"
"${RSYNC[@]}" "$HOME/dl/dsv41-ref" "$PEER:dl/"
if [ "$PHOME" != "$HOME" ]; then
  echo "== rewriting $HOME -> $PHOME in uv's Python links and the venv"
  "${SSH[@]}" "$PEER" "for l in ~/.local/share/uv/python/*; do [ -L \"\$l\" ] && t=\$(readlink \"\$l\") && ln -sfn \"\${t##*/}\" \"\$l\"; done
    cd ~/DeepInfer-Mac/.venv && grep -rlI '$HOME' . | while read -r f; do sed -i '' 's#$HOME#$PHOME#g' \"\$f\"; done
    py=\$(ls -d $PHOME/.local/share/uv/python/cpython-3.12-macos-aarch64-none/bin/python3.12)
    for l in bin/python bin/python3 bin/python3.12; do ln -sf \"\$py\" \"\$l\"; done"
fi

echo "== weights (resumable)"
"${RSYNC[@]}" "$HOME/models/dsv41-mac" "$HOME/models/api-vectors" "$PEER:models/"
scp -q "$MANIFEST" "$PEER:models/weights.blake2b.txt"

echo "== verifying weights against the manifest"
"${SSH[@]}" "$PEER" 'cd ~/models && ~/DeepInfer-Mac/.venv/bin/python - <<"EOF"
import hashlib, os
from concurrent.futures import ThreadPoolExecutor
want = {}
for line in open("weights.blake2b.txt"):
    h, p = line.rstrip("\n").split(" ", 1)
    if p.startswith(("dsv41-mac/", "api-vectors/")):
        want[p] = h
def digest(p):
    d = hashlib.blake2b(digest_size=16)
    with open(p, "rb", buffering=0) as f:
        while b := f.read(1 << 24):
            d.update(b)
    return p, d.hexdigest()
if __name__ == "__main__":
    present = [p for p in want if os.path.exists(p)]
    with ThreadPoolExecutor(8) as ex:
        bad = [p for p, h in ex.map(digest, present) if h != want[p]]
    missing = sorted(set(want) - set(present))
    print(f"{len(present) - len(bad)} of {len(want)} files match; missing {len(missing)}; mismatched {len(bad)}")
    for p in missing[:5] + bad[:5]:
        print("  ", p)
    raise SystemExit(1 if bad or missing else 0)
EOF'

echo "== import check"
"${SSH[@]}" "$PEER" 'cd ~/DeepInfer-Mac && .venv/bin/python -c "import mlx.core as mx, deepinfer_mac; print(\"mlx\", mx.__version__, \"device\", mx.default_device())"'
echo "done: $PEER"
