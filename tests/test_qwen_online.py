"""Resident Qwen scheduling, page lifetime and fairness."""
import asyncio
from collections import deque

import httpx
import pytest
import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

from test_cross_model_generality import _make_synthetic_qwen_checkpoint, convert_checkpoint
from deepinfer_mac import qwen_server, qwen_quantized_kv as Q8
from deepinfer_mac.qwen_pages import PromptPages
from deepinfer_mac.qwen_server import Backend, Chat, ReplyQueue, choose_request, create_qwen_app, qwen


def test_pages_share_ancestors_and_evict_leaves():
    def kv(tokens):
        x = mx.array(tokens).reshape(1, 1, -1, 1)
        return qwen.SeqKV(len(tokens), {0: x}, {0: -x})

    cache = PromptPages(page_size=2, budget=48)
    for i in range(3):
        tokens = [10, 11, i, i]
        cache.store(None, tokens, kv(tokens))
    assert len(cache.pages) == 3 and cache.used == 48
    assert len(cache.lookup(None, [10, 11, 0, 0, 9])) == 1
    assert not cache.lookup("other", [10, 11, 1, 1, 9])
    for i in (1, 2):
        tokens = [10, 11, i, i]
        restored = cache.restore(cache.lookup(None, tokens + [9]))
        assert restored.k[0].reshape(-1).tolist() == tokens
        assert restored.v[0].reshape(-1).tolist() == [-t for t in tokens]


def test_completed_prompt_pages_reuse_tail_and_first_token():
    cache = PromptPages(page_size=2, budget=32)

    def store(last, first):
        x = mx.array([10, 11, last]).reshape(1, 1, -1, 1)
        cache.store(None, [10, 11, last], qwen.SeqKV(3, {0: x}, {0: -x}), first)

    store(12, 42)
    store(13, 43)
    first, pages = cache.lookup_complete(None, [10, 11, 12])
    restored = cache.restore(pages)
    assert first == 42
    assert restored.length == 3
    assert restored.k[0].reshape(-1).tolist() == [10, 11, 12]
    assert restored.v[0].reshape(-1).tolist() == [-10, -11, -12]
    assert cache.used == 32
    store(14, 44)
    assert cache.lookup_complete(None, [10, 11, 13]) is None
    assert cache.lookup_complete(None, [10, 11, 12])[0] == 42
    assert cache.lookup_complete(None, [10, 11, 14])[0] == 44
    assert len(cache.lookup(None, [10, 11, 14, 15])) == 1


def test_expert_affinity_has_bounded_bypass():
    jobs = [(Chat(messages=[dict(role="user", content=str(n))]), ReplyQueue()) for n in range(3)]
    history = {Backend.family(chat): {i} for i, (chat, _) in enumerate(jobs)}
    assert [choose_request(jobs, history, {2}) for _ in range(3)] == [2, 2, 0]


def test_eight_row_router_coalesces_experts_without_changing_weights():
    logits = mx.linspace(-3, 3, 128)[None, :] * mx.arange(1, 9)[:, None]
    slots = 356 - mx.arange(128, dtype=mx.uint32)
    weights, pairs = qwen._route_eight(logits, slots, True)
    mixed, physical, owners, inverse = qwen._route_sorted_eight(logits, slots, True)
    assert mx.array_equal(weights, mixed).item()
    assert mx.array_equal(physical, mx.sort(pairs.reshape(-1))).item()
    assert mx.array_equal(physical[inverse], pairs.reshape(-1)).item()
    assert mx.array_equal(owners[inverse], mx.arange(64, dtype=mx.uint32) // 8).item()


def test_resident_prefill_uses_only_its_layer_experts(tmp_path):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = qwen.QwenSlabModel(root, cache_gb=0.1, cold_start=False)
    try:
        slots = model.resident_slot_table()
        for i, layer in model.layers.items():
            dim = model.a.dim
            compact, local = layer.resident_projections(mx.zeros((128, dim)), slots[i])
            physical, full = layer.resident_projections(mx.zeros((1, dim)), slots[i], True)
            assert local[0][0].shape[0] == model.a.n_experts
            assert mx.array_equal(local[0][0][compact], full[0][0][physical]).item()
    finally:
        model.close()


@pytest.mark.parametrize("packed", [False, True])
def test_forked_resident_prefill_keeps_ragged_branches_private(tmp_path, packed):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = qwen.QwenSlabModel(root, cache_gb=0.1, cold_start=False)
    try:
        slots = model.resident_slot_table()
        _, prefix = qwen._extend_resident(model, slots, [3, 7, 4] * 22)
        suffixes = [[12], [15, 17, 21], [33, 23]]
        h, branches = qwen._fork_resident(model, slots, prefix, suffixes, pack_shared_prefix=packed)
        for i, suffix in enumerate(suffixes):
            ref, standalone = qwen._extend_resident(model, slots, suffix, prefix)
            assert branches[i].base is prefix
            assert branches[i].length == standalone.length
            assert all(k.shape[2] == len(suffix) for k in branches[i].k.values())
            assert mx.allclose(h[i], ref[-1], rtol=0.025, atol=0.005).item()
    finally:
        model.close()


def test_grouped_prefill_restores_prompt_order_and_private_kv(tmp_path):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = qwen.QwenSlabModel(root, cache_gb=0.1, cold_start=False)
    try:
        slots = model.resident_slot_table()
        _, past = qwen._extend_resident(model, slots, [11, 24, 31, 17])
        prompts = [[3, 21, 47], [57, 72], [51, 23, 9], [12, 8, 62]]
        histories = [None, None, past, None]
        ids = model.embed([token for prompt in prompts for token in prompt])
        lengths = [len(p) for p in prompts]
        expected, reference, _ = qwen.prefill_stage_batch(
            model, ids, lengths, resident_slots=slots, histories=histories)
        actual, caches, _ = qwen.prefill_stage_batch(
            model, ids, lengths, resident_slots=slots, histories=histories, group_fresh=True)
        assert mx.allclose(actual, expected, rtol=0.025, atol=0.005).item()
        for stored, separate in zip(caches, reference, strict=True):
            assert stored.length == separate.length
            for i in model.layers:
                assert mx.allclose(stored.k[i], separate.k[i], rtol=0.025, atol=0.005).item()
                assert mx.allclose(stored.v[i], separate.v[i], rtol=0.025, atol=0.005).item()
    finally:
        model.close()


def test_mixed_sweep_keeps_independent_prompt_and_decode_histories(tmp_path):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = qwen.QwenSlabModel(root, cache_gb=262144 / 2**30, cold_start=False)
    try:
        _, caches, _ = qwen.prefill_stage_batch(model, model.embed([3, 7, 9, 24, 25, 26, 27, 28]), [3, 5])
        _, prior, _ = qwen.prefill_stage_batch(model, model.embed([12, 20]), [2])

        def wave():
            return qwen.WaveKVState(model.a, caches, [1, 1], model.lo, model.hi, 4, ragged=True)

        ref, joint = wave(), wave()
        prompt = model.embed([6, 11, 32, 56, 62])
        decode = model.embed([13, 43])
        lengths, histories = [3, 2], [None, prior[0]]
        hp, kv, _ = qwen.prefill_stage_batch(model, prompt, lengths, histories=histories)
        hd = qwen.step_stage_wave(model, ref, decode)
        actual, appended, _, continued = qwen.mixed_prefill_decode_stage(
            model, prompt, lengths, histories, joint, decode)
        for x, y in ((hp, actual), (hd, continued)):
            assert mx.allclose(x, y, rtol=0.025, atol=0.005).item()
            logits = lambda h: model.head(mx.fast.rms_norm(h, model.norm, model.a.rms_norm_eps))
            assert mx.array_equal(mx.argmax(logits(x), axis=-1), mx.argmax(logits(y), axis=-1)).item()
        assert joint.pos.tolist() == ref.pos.tolist() == [4, 6]
        for a, b in zip(appended, kv, strict=True):
            assert a.length == b.length
            for i in model.layers:
                assert mx.allclose(a.k[i], b.k[i], rtol=0.025, atol=0.005).item()
                assert mx.allclose(a.v[i], b.v[i], rtol=0.025, atol=0.005).item()
        for a, b in ((joint.k_cache, ref.k_cache), (joint.v_cache, ref.v_cache)):
            for i in model.layers:
                for row, length in enumerate(joint.pos):
                    assert mx.allclose(a[i][row, :, :length], b[i][row, :, :length],
                                       rtol=0.025, atol=0.005).item()
    finally:
        model.close()


def test_rolling_arena_reuses_physical_slots_and_grows_at_the_write_boundary(tmp_path):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = qwen.QwenSlabModel(root, cache_gb=0.01, cold_start=False)
    try:
        slots = model.resident_slot_table()
        prompts = [[5] * 31, [7] * 20, [9] * 12]
        _, kvs, _ = qwen.prefill_stage_batch(model, model.embed(sum(prompts, [])),
                                              list(map(len, prompts)), resident_slots=slots)
        wave = qwen.RollingKVState(model.a, model.lo, model.hi)
        assert wave.rebind(kvs, [31, 20, 12]) == [0, 1, 2]
        fixed = qwen.WaveKVState(model.a, kvs, [1, 1, 1], model.lo, model.hi, 100, ragged=True)
        # Leave a hole between two live rows, then reuse it for a new prompt.
        assert wave.rebind([0, 2], [31, 12]) == [0, 1]
        assert wave.slots == [0, 2]
        assert wave.retained_copy_bytes == 0
        x = model.embed([51, 53])
        actual = qwen.step_stage_wave(model, wave, x, resident_slots=slots)
        control = qwen.WaveKVState(model.a, [kvs[0], kvs[2]], [1, 1], model.lo, model.hi, 100, ragged=True)
        ref = qwen.step_stage_wave(model, control, x, resident_slots=slots)
        assert mx.array_equal(actual, ref).item()
        assert wave.rebind([0, 1, kvs[1]], [32, 13, 20]) == [0, 2, 1]
        assert wave.slots == [0, 1, 2]
        assert wave.retained_copy_bytes == 0
        # Rebuild the fixed reference in the same physical order at the
        # committed cursor, then decode past the growing arena's boundary.
        for row, src in ((0, 0), (2, 1)):
            for i in model.layers:
                n = int(control.pos[src])
                fixed.k_cache[i][row:row+1, :, :n] = control.k_cache[i][src:src+1, :, :n]
                fixed.v_cache[i][row:row+1, :, :n] = control.v_cache[i][src:src+1, :, :n]
            fixed.pos[row] += 1
        initial = wave.max_cap
        for _ in range(initial - 32 + 2):
            hx = model.embed([13, 17, 19])
            a = qwen.step_stage_wave(model, wave, hx, resident_slots=slots)
            b = qwen.step_stage_wave(model, fixed, hx, resident_slots=slots)
            assert mx.array_equal(a, b).item()
        assert wave.max_cap > initial
        assert wave.retained_copy_bytes > 0
        assert wave.positions.tolist() == fixed.pos.tolist()
        for i in model.layers:
            for j, n in enumerate(wave.positions):
                assert mx.array_equal(wave.k_cache[i][j, :, :n], fixed.k_cache[i][j, :, :n]).item()
                assert mx.array_equal(wave.v_cache[i][j, :, :n], fixed.v_cache[i][j, :, :n]).item()
    finally:
        model.close()


def test_q8_direct_attention_matches_dequantized_reference_for_ragged_slots():
    mx.random.seed(42)
    q = mx.random.normal((2, 32, 1, 128)).astype(mx.bfloat16)
    k = mx.random.normal((3, 4, 2080, 128)).astype(mx.bfloat16)
    v = mx.random.normal(k.shape).astype(mx.bfloat16)
    keys, values = Q8.quantize_pair(k, v)
    slots = mx.array([0, 2], mx.int32)
    positions = mx.array([1003, 2048], mx.int32)
    mask = mx.arange(2049)[None, None, None, :] <= positions[:, None, None, None]
    for original, packed in ((k, keys), (v, values)):
        assert all(mx.array_equal(a, b).item() for a, b in zip(
            Q8.unpack(packed), mx.quantize(original, group_size=Q8.GROUP, bits=8), strict=True))
    unpacked_k, unpacked_v = (mx.dequantize(*Q8.unpack(c), group_size=Q8.GROUP, bits=8)[slots, :, :2049]
                              for c in (keys, values))
    ref = mx.fast.scaled_dot_product_attention(q, unpacked_k, unpacked_v, scale=128**-0.5, mask=mask)
    actual = Q8.attention(q, keys, values, positions, slots, 2049)
    assert mx.allclose(actual, ref, rtol=0.025, atol=0.003).item()
    assert keys.nbytes * 16 == k.nbytes * 9


def test_q8_rolling_growth_preserves_quantized_prefix(tmp_path):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = qwen.QwenSlabModel(root, cache_gb=0.01, cold_start=False)
    try:
        slots = model.resident_slot_table()
        _, kvs, _ = qwen.prefill_stage_batch(model, model.embed([3] * 29 + [5] * 19), [29, 19],
                                              resident_slots=slots)
        wave = qwen.RollingKVState(model.a, model.lo, model.hi, kv_bits=8)
        wave.rebind(kvs, [29, 19])
        before = [Q8.quantize_pair(kv.k[i], kv.v[i]) for kv in kvs for i in model.layers]
        initial = wave.max_cap
        for _ in range(initial - 29 + 2):
            h = qwen.step_stage_wave(model, wave, model.embed([11, 13]), resident_slots=slots)
            mx.eval(h)
        assert wave.max_cap > initial
        assert wave.retained_copy_bytes > 0
        for row, kv in enumerate(kvs):
            for i in model.layers:
                for ref, actual in zip(before[row * len(model.layers) + i],
                                       (wave.k_cache[i], wave.v_cache[i]), strict=True):
                    assert mx.array_equal(ref, actual[row:row+1, :, :kv.length]).item()
    finally:
        model.close()


@pytest.fixture
def tokenized_slab(tmp_path):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    vocab = {str(i): i for i in range(255)}
    vocab["unk"] = 255
    tok = Tokenizer(models.WordLevel(vocab, unk_token="unk"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(root / "tokenizer.json"))
    return root


@pytest.mark.parametrize("prompts_per_wave", [1, 2])
def test_benchmark_pipeline_dumps_align_across_schedules(tokenized_slab, tmp_path, prompts_per_wave):
    import os
    from pathlib import Path
    import socket
    import subprocess
    import sys

    from experiments.four_mac.report import compare_pipeline, pipeline_tokens

    repo = Path(__file__).resolve().parents[1]
    common = ["--cache-gb", ".01", "--prompt-len", "8", "--seed", "7"]
    base_env = dict(os.environ, PIPE_TEMP="0", MESH_DIRECT="")

    def start(args, directory):
        directory.mkdir()
        env = base_env | {"PIPE_TOKEN_DUMP": str(directory/"tokens_qwen")}
        with (directory/"raw.log").open("w") as log:
            return subprocess.Popen([sys.executable, str(repo/"scripts/qwen_slab_engine.py"),
                                     *map(str, args)], cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)

    def finish(process, directory):
        try:
            assert process.wait(timeout=90) == 0, (directory/"raw.log").read_text()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    single = tmp_path/"single"
    finish(start(["single", tokenized_slab, "--rows", 8, "--prompts", 2*prompts_per_wave,
                  "--steps", 4, *common], single), single)
    control = pipeline_tokens([single])
    for schedule in ("wave", "flexgen"):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        dirs = [tmp_path/f"{schedule}-{r}" for r in range(2)]
        procs = [start(["pipe", tokenized_slab, r, "127.0.0.1,127.0.0.1", "0-2,3-6", 4, 2, 4,
                        "--prompts", prompts_per_wave, "--distinct-waves", 1, "--schedule", schedule, "--port", port,
                        *common], d) for r, d in enumerate(dirs)]
        try:
            for process, d in zip(procs, dirs):
                finish(process, d)
        finally:
            for process in procs:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        comparison = compare_pipeline(control, pipeline_tokens(dirs))
        assert comparison["matched"] and comparison["exact_ids"]
        assert comparison["total_rows"] == 8
        assert comparison["total_ids"] == 40


def test_continuation_benchmark_records_actual_paged_growth(tokenized_slab):
    from experiments.qwen_shared_document_ab import run

    args = dict(rows=20, mlx_width=4, prefill_chunk=16, task="continuation", requests=4,
                decode_tokens=70, cache_gb=.01)
    control = run(tokenized_slab, "contiguous", **args)
    paged = run(tokenized_slab, "paged", **args)
    assert control["input_ids"] == paged["input_ids"]
    assert control["ids"] == paged["ids"]
    assert paged["generated_tokens"] == 4*70
    assert any(g["before"] > 0 for g in paged["page_growth"])
    assert all(len(ts) == len(ids) for ts, ids in zip(paged["token_times_s"], paged["ids"]))


def test_http_benchmark_records_actual_generated_ids(tokenized_slab, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"experiments"))
    from experiments.qwen_resident_http_burst import replay

    result = asyncio.run(replay(tokenized_slab, "long", 4, 4, tokens=8, cache_gb=.01))
    assert result["generated_counts"] == [8]*4
    assert len(result["input_ids"]) == len(result["ids"]) == 4
    assert all(len(ids) == 8 for ids in result["ids"])


def test_live_completed_prompt_replay_beyond_page_budget(tokenized_slab, monkeypatch):
    monkeypatch.setattr(qwen_server, "PromptPages", lambda: PromptPages(budget=1))
    backend = Backend(tokenized_slab, 0.01, 0, None)
    chat = Chat(messages=[dict(role="user", content="29 " * 140)], max_tokens=3)
    try:
        expected = list(backend.generate(chat))
        assert backend.pages.used == 0
        _, ids = backend.encode(chat)
        # A repeat uses the existing prompt and first token even if every
        # shared page was excluded by the budget.
        def prefill(*args, **kwargs):
            raise AssertionError("an exact completed prompt must enter decode directly")
        monkeypatch.setattr(qwen, "_extend_resident", prefill)
        assert list(backend.generate(chat)) == expected
        assert backend.reused == len(ids)
    finally:
        backend.model.close()


@pytest.mark.parametrize("paged,streamed,kv_bits", [
    (False, False, 16), (True, False, 16), (False, True, 16), (False, False, 8)])
def test_online_refill_preserves_independent_streams(tokenized_slab, paged, streamed, kv_bits):
    root = tokenized_slab
    app = create_qwen_app(root, 262144 / 2**30 if streamed else 0.01, paged=paged, kv_bits=kv_bits)

    async def run():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            async def ask(n, limit, repeat=4):
                content = (str(n) + " ") * repeat
                response = await client.post("/v1/chat/completions", json={
                    "messages": [dict(role="user", content=content)], "max_tokens": limit})
                response.raise_for_status()
                return response.json()["choices"][0]

            jobs = [(1, 2), (2, 12), (3, 5), (4, 8), (5, 4), (6, 3, 268), (7, 1)]
            expected = [await ask(*job) for job in jobs]
            actual = await asyncio.gather(*(ask(*job) for job in jobs))
            assert actual == expected
            stats = (await client.get("/stats")).json()
            assert stats["scheduler"]["refills"] >= 2
            assert stats["scheduler"]["completed"] == 14
            assert stats["resident"] == (not streamed)
            assert stats["kv_bits"] == kv_bits
            assert stats["scheduler"]["max_rows"] == 4
            if streamed:
                assert stats["prefix_bytes"] == 0
                assert stats["scheduler"]["store_bytes"] > 0
                assert stats["expert_io"]["bytes"] == stats["scheduler"]["store_bytes"]
                assert stats["expert_io"]["io_requests"] > 0
                assert stats["scheduler"]["mixed_steps"] > 0
                # The ninth, long request arrives behind a full eight-row
                # wave and must not replace a still-live high-numbered slot.
                short = [(n, 2 + n % 4) for n in range(8)] + [(11, 3, 268)]
                expected = [await ask(*job) for job in short]
                actual = await asyncio.gather(*(ask(*job) for job in short))
                assert actual == expected
                assert (await client.get("/stats")).json()["scheduler"]["max_rows"] == 8
                expected = [await ask(n, 4) for n in range(16)]
                actual = await asyncio.gather(*(ask(n, 4) for n in range(16)))
                assert actual == expected
                assert (await client.get("/stats")).json()["scheduler"]["max_rows"] == 16
                return
            assert stats["prefix_bytes"] > 0
            assert await ask(6, 3, 268) == expected[5]
            assert (await client.get("/stats")).json()["reused_tokens"] >= 256

    asyncio.run(run())


def test_streamed_q8_refills_preserve_logits_on_equal_token_histories(tokenized_slab, monkeypatch):
    app = create_qwen_app(tokenized_slab, 262144 / 2**30, kv_bits=8)

    async def run():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            backend = app.state.backend
            head, emit = backend.model.head, qwen_server.Row.emit
            waiting = deque()
            captured = {}
            phase = "serial"

            def record_head(h):
                logits = head(h)
                waiting.extend(np.array(logits.astype(mx.float32)))
                return logits

            def record_emit(state, row, token, backend, events):
                key = (phase, state.chat.messages[0].content)
                captured.setdefault(key, []).append((token, waiting.popleft()))
                return emit(state, row, token, backend, events)

            monkeypatch.setattr(backend.model, "head", record_head)
            monkeypatch.setattr(qwen_server.Row, "emit", record_emit)
            jobs = [(1, 2, 4), (2, 12, 4), (3, 5, 4), (4, 8, 4),
                    (5, 4, 4), (6, 3, 268), (7, 1, 4)]

            async def ask(n, limit, repeat):
                res = await client.post("/v1/chat/completions", json={
                    "messages": [dict(role="user", content=(str(n)+" ")*repeat)], "max_tokens": limit})
                res.raise_for_status()
                assert res.json()["choices"][0]["finish_reason"] == "length"

            for job in jobs:
                await ask(*job)
            phase = "mixed"
            await asyncio.gather(*(ask(*job) for job in jobs))
            for n, limit, repeat in jobs:
                prompt = (str(n)+" ")*repeat
                separate, mixed = captured["serial", prompt], captured["mixed", prompt]
                assert len(separate) == len(mixed) == limit
                for (a, left), (b, right) in zip(separate, mixed, strict=True):
                    # Different FFN shapes may move a near-tied BF16 logit
                    # by one ULP. Compare the logits for equal token histories;
                    # the two greedy continuations then have distinct inputs.
                    assert np.linalg.norm(left - right) <= 0.04 * np.linalg.norm(left)
                    if a != b:
                        assert left[a] - left[b] <= 0.025
                        assert right[b] - right[a] <= 0.025
                        break
            stats = (await client.get("/stats")).json()
            assert stats["kv_bits"] == 8
            assert stats["scheduler"]["mixed_steps"] > 0
            assert stats["scheduler"]["refills"] >= 2
            assert stats["scheduler"]["completed"] == 14

    asyncio.run(run())


def test_streamed_qwen_lookup_serves_with_a_small_expert_cache(tokenized_slab):
    app = create_qwen_app(tokenized_slab, 262144 / 2**30, draft_tokens=4)

    async def run():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post("/v1/chat/completions", json={
                "messages": [dict(role="user", content="19 19 19 19 19 19 19 19")], "max_tokens": 14})
            response.raise_for_status()
            assert response.json()["choices"][0]["finish_reason"] == "length"
            stats = (await client.get("/stats")).json()
            assert stats["resident"] is False
            lookup = stats["streamed_lookup"]
            assert lookup["emitted"] == 14
            assert lookup["direct_steps"] + lookup["block_tokens"] == 13
            assert lookup["blocks"] > 0

    asyncio.run(run())


def test_isolated_streamed_q8_prompt_prefills_in_one_wide_chunk(tokenized_slab, monkeypatch):
    backend = Backend(tokenized_slab, 262144 / 2**30, 0, None, kv_bits=8)
    chat = Chat(messages=[dict(role="user", content="29 " * 300)], max_tokens=3)
    prompt = len(backend.encode(chat)[1])
    assert not backend.resident and 256 < prompt <= 2048
    chunks, stage = [], qwen.prefill_stage_batch

    def record(model, h, lengths, **kwargs):
        chunks.append(list(lengths))
        return stage(model, h, lengths, **kwargs)

    monkeypatch.setattr(qwen, "prefill_stage_batch", record)
    try:
        wide = list(backend.batch([chat]))
        assert chunks == [[prompt]]
        chunks.clear()
        backend.prefill_chunk = 256
        assert list(backend.batch([chat])) == wide
        assert chunks == [[256], [prompt - 256]]
    finally:
        backend.model.close()


def test_isolated_streamed_q8_chunk_stays_at_2048(tokenized_slab, monkeypatch):
    backend = Backend(tokenized_slab, 262144 / 2**30, 0, None, kv_bits=8)
    chat = Chat(messages=[dict(role="user", content="29 " * 2300)], max_tokens=2)
    prompt = len(backend.encode(chat)[1])
    assert 2048 < prompt <= 4096
    chunks, stage = [], qwen.prefill_stage_batch

    def record(model, h, lengths, **kwargs):
        chunks.append(list(lengths))
        return stage(model, h, lengths, **kwargs)

    monkeypatch.setattr(qwen, "prefill_stage_batch", record)
    try:
        list(backend.batch([chat]))
        assert chunks == [[2048], [prompt - 2048]]
        # Two requests in one call are not isolated: each keeps the shared worker's chunks.
        chunks.clear()
        list(backend.batch([chat, chat]))
        assert chunks and max(sum(lengths) for lengths in chunks) <= 256
    finally:
        backend.model.close()


def test_shared_worker_keeps_256_token_chunks_for_a_lone_streamed_q8_prompt(tokenized_slab, monkeypatch):
    chat = dict(messages=[dict(role="user", content="29 " * 2300)], max_tokens=2)
    chunks, stage = [], qwen.prefill_stage_batch

    def record(model, h, lengths, **kwargs):
        chunks.append(list(lengths))
        return stage(model, h, lengths, **kwargs)

    monkeypatch.setattr(qwen, "prefill_stage_batch", record)

    async def served(**kwargs):
        # --compact-rows 512 raises the wave limit to 32 * 512 = 16,384 tokens.
        app = create_qwen_app(tokenized_slab, 262144 / 2**30, compact_rows=512, kv_bits=8, **kwargs)
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            prompt = len(app.state.backend.encode(Chat(**chat))[1])
            chunks.clear()
            (await client.post("/v1/chat/completions", json=chat)).raise_for_status()
            return prompt, list(chunks)

    prompt, seen = asyncio.run(served())
    assert 2048 < prompt <= 4096
    # The server cannot know that no request will arrive behind this one.
    assert seen == [[256]] * (prompt // 256) + ([[prompt % 256]] if prompt % 256 else [])
    # An explicit --prefill-chunk is used as given: the throughput choice on a shared server.
    assert asyncio.run(served(prefill_chunk=2048)) == (prompt, [[2048], [prompt - 2048]])
    assert asyncio.run(served(prefill_chunk=4096)) == (prompt, [[prompt]])


def test_streamed_q8_prompt_keeps_256_token_chunks_beside_a_decoding_row(tokenized_slab, monkeypatch):
    backend = Backend(tokenized_slab, 262144 / 2**30, 0, None, kv_bits=8)
    decoding = Chat(messages=[dict(role="user", content="2 2 2 2 ")], max_tokens=12)
    arriving = Chat(messages=[dict(role="user", content="29 " * 600)], max_tokens=2)
    prompt = len(backend.encode(arriving)[1])
    assert prompt > 512 and prompt % 256
    lone, mixed = [], []
    stage, mixed_stage = qwen.prefill_stage_batch, qwen.mixed_prefill_decode_stage

    def record(model, h, lengths, **kwargs):
        lone.append(list(lengths))
        return stage(model, h, lengths, **kwargs)

    def record_mixed(model, h, lengths, *args, **kwargs):
        mixed.append(list(lengths))
        return mixed_stage(model, h, lengths, *args, **kwargs)

    monkeypatch.setattr(qwen, "prefill_stage_batch", record)
    monkeypatch.setattr(qwen, "mixed_prefill_decode_stage", record_mixed)
    # The wave limit create_qwen_app passes for --compact-rows 512.
    batch = qwen_server.RollingBatch(backend, streamed_prefill_limit=max(2048, 32 * 512))
    try:
        batch.advance([(0, decoding)], [])
        assert 0 in batch.rows and not batch.prefills  # row 0 has its first token and decodes
        lone.clear()
        batch.advance([(1, arriving)], [])
        while batch.prefills:
            assert 0 in batch.rows  # every chunk of the new prompt shares its step with row 0
            batch.advance([], [])
        assert lone == []
        assert mixed == [[256]] * (prompt // 256) + [[prompt % 256]]
    finally:
        batch.close()
        backend.model.close()


@pytest.mark.parametrize("width", [32, 64, 128, 512])
def test_online_wider_streamed_wave_drains_for_long_prompt(tokenized_slab, width):
    app = create_qwen_app(tokenized_slab, 262144 / 2**30, compact_rows=width)
    jobs = [(n, 2 + n % 4, 4) for n in range(width)]
    long = (83, 3, 268)

    async def run():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            async def ask(n, limit, repeat):
                response = await client.post("/v1/chat/completions", json={
                    "messages": [dict(role="user", content=(str(n) + " ") * repeat)],
                    "max_tokens": limit})
                response.raise_for_status()
                return response.json()["choices"][0]

            # A longer request must get the same independent KV after the wave drains.
            expected = await ask(*long)
            first = await asyncio.gather(*(ask(*job) for job in jobs), ask(*long))
            second = await asyncio.gather(*(ask(*job) for job in jobs), ask(*long))
            assert first == second
            assert first[-1] == expected
            stats = (await client.get("/stats")).json()["scheduler"]
            assert stats["max_rows"] == width
            assert stats["completed"] == 2 * (width + 1) + 1

    asyncio.run(run())


@pytest.mark.parametrize("width", [16, 32])
def test_resident_compact_wave_refills_and_drains_for_long_prompt(tokenized_slab, width):
    app = create_qwen_app(tokenized_slab, 0.01, resident_compact_rows=width)
    jobs = [(n, 3 + n % 5, 1 + n % 8) for n in range(width + 8)]
    jobs.append((100, 140, 3))

    async def run():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            async def ask(n, repeat, limit):
                response = await client.post("/v1/chat/completions", json={
                    "messages": [dict(role="user", content=(str(n) + " ") * repeat)], "max_tokens": limit})
                response.raise_for_status()
                return response.json()["choices"][0]

            expected = await ask(*jobs[-1])
            first = await asyncio.gather(*(ask(*job) for job in jobs))
            second = await asyncio.gather(*(ask(*job) for job in jobs))
            assert first == second
            assert first[-1] == expected
            stats = (await client.get("/stats")).json()["scheduler"]
            assert stats["max_rows"] == width
            assert stats["refills"] >= 2
            assert stats["completed"] == 2 * len(jobs) + 1
            assert (await client.get("/stats")).json()["reused_tokens"] >= jobs[-1][1]

    asyncio.run(run())


def test_online_wide_fork_requires_eight_short_branches_of_cached_document(tokenized_slab, monkeypatch):
    monkeypatch.setattr(qwen_server, "_FORK_MIN_CONTEXT", 48)
    monkeypatch.setattr(qwen_server, "_PACKED_FORK_CONTEXT", 64)
    app = create_qwen_app(tokenized_slab, 0.01, paged=True)
    stem = "10 20 30 40 " * 20

    async def run():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            async def ask(content, length=3):
                response = await client.post("/v1/chat/completions", json={
                    "messages": [dict(role="user", content=content)], "max_tokens": length})
                response.raise_for_status()
                return response.json()["choices"][0]

            await ask(stem + "1", 1)
            prompts = [stem + str(i) for i in range(8)]
            unrelated = ["19 " * 80] + prompts[1:]
            await asyncio.gather(*(ask(prompt) for prompt in unrelated))
            assert (await client.get("/stats")).json()["scheduler"]["max_rows"] == 4
            expected = [await ask(prompt) for prompt in prompts]
            actual = await asyncio.gather(*(ask(prompt) for prompt in prompts))
            assert actual == expected
            stats = (await client.get("/stats")).json()
            assert stats["scheduler"]["max_rows"] == 8
            assert stats["reused_tokens"] >= 64

    asyncio.run(run())


def test_streaming_contiguous_rebind_consumes_private_prefill_kvs(tmp_path):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = qwen.QwenSlabModel(root, cache_gb=0.01, cold_start=False)
    try:
        slots = model.resident_slot_table()
        prompts = [[3] * 25, [5] * 21, [7] * 17, [9] * 13]
        flat = sum(prompts, [])
        lens = list(map(len, prompts))
        _, ref_kvs, _ = qwen.prefill_stage_batch(model, model.embed(flat), lens, resident_slots=slots)
        _, consume_kvs, _ = qwen.prefill_stage_batch(model, model.embed(flat), lens, resident_slots=slots)

        ref_wave = qwen.RollingKVState(model.a, model.lo, model.hi)
        got_wave = qwen.RollingKVState(model.a, model.lo, model.hi)
        assert ref_wave.rebind(ref_kvs, lens) == got_wave.rebind(consume_kvs, lens, consume={0, 1, 2})
        assert all(not consume_kvs[j].k and not consume_kvs[j].v for j in (0, 1, 2))
        assert len(consume_kvs[3].k) == len(model.layers)
        for i in model.layers:
            assert mx.array_equal(got_wave.k_cache[i], ref_wave.k_cache[i]).item()
            assert mx.array_equal(got_wave.v_cache[i], ref_wave.v_cache[i]).item()
    finally:
        model.close()
