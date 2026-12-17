"""Run with PYTHONPATH=. python experiments/qwen_paged_replay.py SLAB."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import mlx.core as mx
from deepinfer_mac.qwen_server import Backend, Chat, Row


def main(root, document_rows, count, modes):
    mx.set_cache_limit(128 << 20)
    backend = Backend(root, 16, 0, None)
    doc = "".join(f"Order {i}: {17230+i}.\n" for i in range(document_rows))
    chats = []
    for i, n in enumerate([8, 12, 24, 32] if count is None else [count] * 4):
        numbers = " ".join(str(i+j) for j in range(16))
        content = doc + "Copy only the following numbers: " + numbers
        chats.append(Chat(messages=[dict(role="user", content=content)], max_tokens=n))
    emit = Row.emit

    def record(self, row, token, backend, events):
        if not ids[row]:
            first_tokens[row] = perf_counter() - start
        ids[row].append(token)
        return emit(self, row, token, backend, events)

    Row.emit = record
    reference = None
    try:
        for mode in modes:
            # Match prefill chunk boundaries instead of carrying the previous prompt.
            backend.session = None
            ids = [[] for _ in chats]
            first_tokens = [None] * len(chats)
            mx.reset_peak_memory()
            backend.paged = mode == "B"
            backend.peak_shared_pages = 0
            strings = [""] * len(chats)
            swap_before = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
            start = perf_counter()
            first = None
            for events in backend.batch(chats):
                if first is None:
                    first = perf_counter()
                for row, text, _ in events:
                    strings[row] += text
            end = perf_counter()
            if reference is None:
                reference = ids
            print(json.dumps(dict(mode=mode, after_first=end-first, wall=end-start,
                                  shared=backend.peak_shared_pages, strings=strings,
                                  ids=ids, match=ids == reference, peak_bytes=mx.get_peak_memory(),
                                  first_tokens_s=first_tokens, document_rows=document_rows,
                                  swap_before=swap_before,
                                  swap_after=subprocess.check_output(
                                      ["sysctl", "-n", "vm.swapusage"], text=True).strip())), flush=True)
    finally:
        Row.emit = emit
        backend.model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--document-rows", type=int, default=36)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--modes", choices=("ABABBA", "AABBAA", "BB"), default="ABABBA")
    args = parser.parse_args()
    main(args.root.expanduser(), args.document_rows, args.max_tokens, args.modes)
