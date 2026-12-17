"""Compare four serial requests with four concurrent ones on the same Qwen replica."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

from fastapi.testclient import TestClient

from deepinfer_mac.qwen_server import create_qwen_app


def main(model):
    app = create_qwen_app(model, 16)
    with TestClient(app) as client, ThreadPoolExecutor(4) as pool:
        def ask(i):
            text = "Copy the following numbers exactly, without explanation: " + " ".join(
                str(x + i) for x in range(12)
            )
            response = client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": text}], "max_tokens": 24
            })
            response.raise_for_status()
            return response.json()["choices"][0]

        ask(8)
        seconds = {"serial": 0., "concurrent": 0.}
        reference = None
        for mode in ("serial", "concurrent", "concurrent", "serial"):
            run = pool.map if mode == "concurrent" else map
            start = perf_counter()
            outputs = list(run(ask, range(4)))
            elapsed = perf_counter() - start
            seconds[mode] += elapsed
            if reference is None:
                reference = outputs
            assert outputs == reference
            print(mode, elapsed, client.get("/stats").json()["scheduler"], flush=True)
        print("Throughput ratio:", seconds["serial"] / seconds["concurrent"])


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
