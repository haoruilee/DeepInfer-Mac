"""Score repeated document lookups with and without prompt lookup speculation."""
import json
from pathlib import Path
import sys
from time import perf_counter

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qwen_slab_engine import QwenSession, QwenSlabModel, slab_greedy_steps  # noqa: E402


def main(root, output):
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    records = [f"Receipt {i}: confirmation code {193217 + 173 * i}-XR-{836031 - 213 * i}." for i in range(20)]
    prefix = "<|im_start|>user\n" + "\n".join(records) + "\n"
    shared = tokenizer.encode(prefix).ids
    model = QwenSlabModel(root, cache_gb=16)
    try:
        list(slab_greedy_steps(model, shared[:24], 2, resident=True))
        start = perf_counter()
        session = QwenSession(model, shared)
        result = dict(prefix_tokens=len(shared), build_s=perf_counter() - start, runs=[])
        for j, i in enumerate([7, 14, 3, 18]):
            suffix = (f"Copy the entire line for receipt {i} verbatim. Return only the line."
                      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            ids = tokenizer.encode(prefix + suffix).ids
            assert ids[:len(shared)] == shared
            for mode in ([0, 1, 2] if j % 2 == 0 else [2, 1, 0]):
                start = perf_counter()
                if mode:
                    stream = session.steps(ids[len(shared):], 32, draft_tokens=12 if mode == 2 else 0)
                else:
                    stream = (t for t, _ in slab_greedy_steps(model, ids, 32, resident=True))
                tokens = []
                for token in stream:
                    if token == tokenizer.token_to_id("<|im_end|>"):
                        break
                    tokens.append(token)
                stream.close()
                elapsed = perf_counter() - start
                answer = tokenizer.decode(tokens)
                row = dict(mode=["full", "cached", "lookup"][mode], receipt=i, seconds=elapsed,
                           answer=answer, correct=answer.strip() == records[i])
                print(row, flush=True)
                result["runs"].append(row)
        result.update(accepted=session.accepted, proposed=session.verified, blocks=session.blocks)
        output.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        model.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
