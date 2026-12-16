"""The OpenAI-compatible server on the tiny checkpoint (protocol plumbing, not text quality)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_parity as T  # noqa: E402
import tiny_ckpt  # noqa: E402

from deepinfer_mac.engine import LLM  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from deepinfer_mac.server import create_app

    rm, _ = T.build()
    root = tiny_ckpt.write(rm, T.tiny_args(), tmp_path_factory.mktemp("tiny"), T.TOKENIZER)
    return TestClient(create_app(LLM(root, expert_cache_gb=0.05)))


def test_chat_completion(client):
    r = client.post("/v1/chat/completions", json={
        "model": "deepseek-flash", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "temperature": 0,
        "thinking": {"type": "disabled"},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    print(json.dumps(body)[:400])
    assert body["object"] == "chat.completion" and body["usage"]["completion_tokens"] >= 1


def test_streaming_and_prefix_cache(client):
    msgs = [{"role": "user", "content": "hello there"}]
    with client.stream("POST", "/v1/chat/completions", json={"model": "deepseek-flash", "messages": msgs, "max_tokens": 5, "stream": True,
                                                             "temperature": 0, "thinking": {"type": "disabled"}}) as r:
        lines = [l for l in r.iter_lines() if l.startswith("data:")]
    assert lines[-1].strip() == "data: [DONE]"
    stats = client.get("/stats").json()
    print(stats)
    assert stats["output_tokens"] >= 1


def test_logprobs(client):
    r = client.post("/v1/chat/completions", json={
        "model": "deepseek-flash", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "temperature": 0.8,
        "logprobs": True, "top_logprobs": 3, "thinking": {"type": "disabled"}, "seed": 1,
    })
    assert r.status_code == 200, r.text
    lp = r.json()["choices"][0]["logprobs"]["content"]
    print(json.dumps(lp[0])[:300])
    assert len(lp) >= 1 and len(lp[0]["top_logprobs"]) == 3 and lp[0]["logprob"] <= 0


def test_shared_document_cache(client):
    doc = "Use the following catalog. " + "SKU 101 maps to bin 9. " * 18
    for i, item in enumerate(("apples", "oranges", "pears")):
        response = client.post("/v1/chat/completions", json={
            "model": "deepseek-flash", "max_tokens": 1, "temperature": 0, "thinking": {"type": "disabled"},
            "messages": [{"role": "system", "content": doc}, {"role": "user", "content": item}],
        })
        assert response.status_code == 200
        stats = client.get("/stats").json()
        assert (stats["reused_tokens"] >= 140) == (i == 2)
        assert stats["prefill_expert_bytes"] >= 0


def test_online_refill_and_isolated_sampling(tmp_path):
    """Compare with independent ragged decodes: refill must not mix histories or RNGs."""
    import numpy as np
    from deepinfer_mac import batch as bt
    from deepinfer_mac.engine import sample_lp
    from threading import Event
    from deepinfer_mac.engine import SamplingParams
    from deepinfer_mac.serving import Request, Scheduler

    rm, _ = T.build()
    root = tiny_ckpt.write(rm, T.tiny_args(), tmp_path, T.TOKENIZER)
    llm = LLM(root, expert_cache_gb=0.02)
    scheduler = Scheduler(llm, 2)
    outputs = [[] for _ in range(4)]
    finished = [Event() for _ in outputs]
    errors = []

    def make(i, length):
        def send(kind, value):
            if kind == "tok":
                outputs[i].append(value[0])
            elif kind == "err":
                errors.append(value)
                finished[i].set()
            elif kind == "end":
                finished[i].set()
        return Request(list(range(130 + i, 141 + 2*i)), SamplingParams(
            max_tokens=length, temperature=0.8, top_k=8, top_p=0.9, seed=i), None, send)

    requests = [make(i, length) for i, length in enumerate([5, 2, 3, 1])]
    expected = []
    try:
        for req in requests[:3]:
            rng = np.random.default_rng(req.sp.seed)
            states, scores, _ = bt.prefill_ragged_prompts(llm.model, [req.ids])
            state = bt.RaggedBatchState(llm.model, states, 8, repeats=[2], fp8=False)
            tokens = []
            for i in range(req.sp.max_tokens):
                if i:
                    scores = bt.step(llm.model, state, [tokens[-1]] * 2)
                tokens.append(sample_lp(np.array(scores[0]), req.sp, rng)[0])
            expected.append(tokens)
        requests[3].cancelled.set()
        with scheduler.lock:
            for req in requests:
                scheduler.submit(req)
        assert all(e.wait(15) for e in finished[:3])
        assert not errors
        assert list(map(len, outputs)) == [5, 2, 3, 0]
        assert scheduler.snapshot()["refills"] == 1
        assert outputs[:3] == expected
    finally:
        llm.close()


def test_parallel_http_stream_and_logprobs(tmp_path):
    import asyncio
    import httpx
    from deepinfer_mac.server import create_app

    rm, _ = T.build()
    root = tiny_ckpt.write(rm, T.tiny_args(), tmp_path, T.TOKENIZER)
    llm = LLM(root, expert_cache_gb=0.02)
    app = create_app(llm, rows=2)

    async def burst():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
            async def ask(i):
                return await api.post("/v1/chat/completions", json={
                    "model": "deepseek-flash", "max_tokens": (4, 2, 3)[i], "seed": 101 + i,
                    "stream": i == 1, "logprobs": True, "top_logprobs": 2, "temperature": 0.7,
                    "messages": [{"role": "user", "content": ("Hello", "Explain recursion", "Write a haiku")[i]}],
                    "thinking": {"type": "disabled"},
                })
            a, b, c = await asyncio.gather(*(ask(i) for i in range(3)))
            assert a.status_code == b.status_code == c.status_code == 200
            assert b.text.strip().endswith("data: [DONE]")
            for res, n in [(a, 4), (c, 3)]:
                assert res.json()["usage"]["completion_tokens"] == n
                lp = res.json()["choices"][0]["logprobs"]["content"]
                assert len(lp[0]["top_logprobs"]) == 2
            status = (await api.get("/stats")).json()["scheduler"]
            assert status["completed"] == 3 and status["peak_rows"] == 2
            assert status["refills"] == 1 and status["last_ttft_ms"] >= status["last_queue_ms"]
    try:
        asyncio.run(burst())
    finally:
        llm.close()


def test_late_arrivals_promote_and_grow(tmp_path):
    from threading import Event
    from deepinfer_mac.engine import SamplingParams
    from deepinfer_mac.serving import Request, Scheduler

    rm, _ = T.build()
    root = tiny_ckpt.write(rm, T.tiny_args(), tmp_path, T.TOKENIZER)
    llm = LLM(root, expert_cache_gb=0.02)
    scheduler = Scheduler(llm, 3)
    outputs = [[], [], []]
    ended = [Event() for _ in outputs]
    errors = []

    def make(i):
        def send(kind, value):
            if kind == "tok":
                outputs[i].append(value[0])
                if i < 2 and len(outputs[i]) == 1:
                    scheduler.submit(requests[i + 1])
            elif kind == "end":
                ended[i].set()
            elif kind == "err":
                errors.append(value)
                ended[i].set()

        return Request([100 + i, 201, 302, 403, 504], SamplingParams(
            temperature=0, max_tokens=5-i, ignore_eos=True), None, send)

    requests = [make(i) for i in range(3)]
    try:
        scheduler.submit(requests[0])
        assert all(e.wait(10) for e in ended)
        assert not errors and list(map(len, outputs)) == [5, 4, 3]
        assert scheduler.snapshot()["peak_rows"] == 3
    finally:
        llm.close()
