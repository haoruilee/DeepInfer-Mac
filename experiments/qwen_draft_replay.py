"""Compare resident greedy and model-drafted decoding with identical target weights."""
import json
from pathlib import Path
import sys
from time import perf_counter

from mlx_lm.utils import load_model
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qwen_slab_engine import QwenSession, QwenSlabModel  # noqa: E402


def main(root, draft_root, output):
    assert Tokenizer.from_file(str(root / "tokenizer.json")).get_vocab() == Tokenizer.from_file(
        str(draft_root / "tokenizer.json")).get_vocab()
    draft, _ = load_model(draft_root)
    model = QwenSlabModel(root, cache_gb=16)
    try:
        session = QwenSession(model, [])
        rows = []
        prompts = json.loads(Path("paper/logs/qwen_h2h/session/metal.json").read_text())["runs"]
        for i, prompt in enumerate(prompts):
            for window in ([0, 4] if i % 2 == 0 else [4, 0]):
                before = session.accepted, session.verified, session.blocks
                start = perf_counter()
                ids = list(session.steps(prompt["input_ids"], 64 if i else 6, draft_tokens=window,
                                         draft_model=draft))
                elapsed = perf_counter() - start
                counts = session.accepted, session.verified, session.blocks
                rows.append(dict(prompt=i, window=window, tokens=ids, seconds=elapsed,
                                 counts=[b-a for a, b in zip(before, counts)]))
                print(i, window, elapsed, rows[-1]["counts"], flush=True)
        output.write_text(json.dumps(rows, indent=2) + "\n")
    finally:
        model.close()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
