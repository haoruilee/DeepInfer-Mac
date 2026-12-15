"""Write the tiny random parity model (tests/test_parity.py) as a converted checkpoint, for smoke_tiny.sh.

  DSV41_REF=~/dl/dsv41-ref/inference .venv/bin/python experiments/tests/make_tiny.py OUT_DIR

Needs torch and the reference code (tests/test_parity.py skips without them). 6 layers, 8 experts, top-2;
every attention mechanism of the full model, so the batch and pipeline paths run end to end in seconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    import test_parity as T
    import tiny_ckpt

    rm, _ = T.build()
    out = tiny_ckpt.write(rm, T.tiny_args(), Path(sys.argv[1]).expanduser(), T.TOKENIZER, bits=(8, 8, 8))
    print(f"tiny checkpoint -> {out} ({T.tiny_args().n_layers} layers)")


if __name__ == "__main__":
    main()
