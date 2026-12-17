"""Measure first visible text and completion latency for shared user documents.

PYTHONPATH=. python experiments/qwen_prompt_reuse.py ~/models/qwen3-30b-a3b-slab
"""
from pathlib import Path
import sys
from time import perf_counter

from deepinfer_mac.qwen_server import Backend, Chat


def main(root):
    backend = Backend(root, 16, 0, None)
    document = "".join(f"Order {i}: {17230 + i}.\n" for i in range(96))

    def ask(i, reset):
        if reset:
            backend.session = None
        content = document + f"Return only the number for order {i}."
        chat = Chat(messages=[dict(role="user", content=content)], max_tokens=8)
        start = perf_counter()
        stream = backend.generate(chat)
        first = next(stream)[0]
        visible = perf_counter() - start
        answer = first + "".join(piece for piece, _ in stream)
        elapsed = perf_counter() - start
        print(i, reset, backend.reused, round(visible, 4), round(elapsed, 4), answer, flush=True)
        assert answer.strip() == str(17230 + i)
        return visible, elapsed

    try:
        print("order reset reused_tokens first_text_s total_s answer")
        ask(11, True)
        pairs = [(ask(i, False), ask(i, True)) for i in (25, 52, 83)]
        for j, name in enumerate(("first_text", "total")):
            print(name, sum(full[j] for _, full in pairs) / sum(hit[j] for hit, _ in pairs))
    finally:
        backend.model.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
