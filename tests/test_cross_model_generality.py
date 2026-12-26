"""Unit tests for cross-model generality (`qwen3` Dense and `qwen3_moe` Sparse MoE):
verifies exact 4-bit slab conversion, zero-copy `F_NOCACHE` `ExpertStore` bit parity,
OS `mmap` reader parity, ragged variable-length GQA KV hot-swapping, and Proposition 2
`(E, k) = (1, 1)` dense-to-MoE unification in `plan_thermal_io_stages`."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

from deepinfer_mac import scaling as SC  # noqa: E402
from convert_qwen_slabs import convert_checkpoint  # noqa: E402
from qwen_slab_engine import (  # noqa: E402
    QwenRawReference,
    QwenSlabModel,
    WaveKVState,
    prefill_stage_batch,
    slab_greedy_generate,
    step_stage_wave,
)


def _quant_4bit(rows: int, cols: int, seed: int) -> tuple[mx.array, mx.array, mx.array]:
    mx.random.seed(seed)
    w_fp = mx.random.normal((rows, cols)).astype(mx.bfloat16) * 0.04
    q, s, b = mx.quantize(w_fp, group_size=64, bits=4)
    mx.eval(q, s, b)
    return q, s, b


def _make_synthetic_qwen_checkpoint(
    tmp_path: Path, is_moe: bool, n_layers: int = 7, *,
    n_heads: int = 4, n_kv_heads: int = 2, head_dim: int = 32,
) -> Path:
    raw = tmp_path / ("raw_moe" if is_moe else "raw_dense")
    raw.mkdir(parents=True, exist_ok=True)
    dim = n_heads * head_dim
    inter = 64 if is_moe else 192
    vocab = 256
    n_experts = 16 if is_moe else None
    top_k = 4 if is_moe else None

    cfg = {
        "model_type": "qwen3_moe" if is_moe else "qwen3",
        "vocab_size": vocab,
        "hidden_size": dim,
        "intermediate_size": inter,
        "moe_intermediate_size": inter if is_moe else None,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "num_experts": n_experts,
        "num_experts_per_tok": top_k,
        "norm_topk_prob": True,
        "tie_word_embeddings": False,
        "quantization": {"group_size": 64, "bits": 4},
    }
    (raw / "config.json").write_text(json.dumps(cfg))

    tensors: dict[str, mx.array] = {}
    eq, es, eb = _quant_4bit(vocab, dim, 1)
    tensors["model.embed_tokens.weight"] = eq
    tensors["model.embed_tokens.scales"] = es
    tensors["model.embed_tokens.biases"] = eb
    hq, hs, hb = _quant_4bit(vocab, dim, 2)
    tensors["lm_head.weight"] = hq
    tensors["lm_head.scales"] = hs
    tensors["lm_head.biases"] = hb
    tensors["model.norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)

    for l_idx in range(n_layers):
        p = f"model.layers.{l_idx}"
        tensors[f"{p}.input_layernorm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)
        tensors[f"{p}.self_attn.q_norm.weight"] = mx.ones((head_dim,), dtype=mx.bfloat16)
        tensors[f"{p}.self_attn.k_norm.weight"] = mx.ones((head_dim,), dtype=mx.bfloat16)

        for proj_idx, (pname, out_d) in enumerate(
            [
                ("q_proj", n_heads * head_dim),
                ("k_proj", n_kv_heads * head_dim),
                ("v_proj", n_kv_heads * head_dim),
                ("o_proj", dim),
            ]
        ):
            q, s, b = _quant_4bit(out_d, dim, 100 + l_idx * 10 + proj_idx)
            tensors[f"{p}.self_attn.{pname}.weight"] = q
            tensors[f"{p}.self_attn.{pname}.scales"] = s
            tensors[f"{p}.self_attn.{pname}.biases"] = b

        if is_moe:
            assert n_experts is not None
            gq, gs, gb = _quant_4bit(n_experts, dim, 300 + l_idx)
            tensors[f"{p}.mlp.gate.weight"] = gq
            tensors[f"{p}.mlp.gate.scales"] = gs
            tensors[f"{p}.mlp.gate.biases"] = gb
            for sw_idx, (sname, r_d, c_d) in enumerate(
                [("gate_proj", inter, dim), ("up_proj", inter, dim), ("down_proj", dim, inter)]
            ):
                qs, ss, bs = [], [], []
                for e in range(n_experts):
                    qe, se, be = _quant_4bit(r_d, c_d, 1000 + l_idx * 200 + sw_idx * 50 + e)
                    qs.append(qe)
                    ss.append(se)
                    bs.append(be)
                tensors[f"{p}.mlp.switch_mlp.{sname}.weight"] = mx.stack(qs, axis=0)
                tensors[f"{p}.mlp.switch_mlp.{sname}.scales"] = mx.stack(ss, axis=0)
                tensors[f"{p}.mlp.switch_mlp.{sname}.biases"] = mx.stack(bs, axis=0)
        else:
            for sw_idx, (sname, r_d, c_d) in enumerate(
                [("gate_proj", inter, dim), ("up_proj", inter, dim), ("down_proj", dim, inter)]
            ):
                q, s, b = _quant_4bit(r_d, c_d, 500 + l_idx * 20 + sw_idx)
                tensors[f"{p}.mlp.{sname}.weight"] = q
                tensors[f"{p}.mlp.{sname}.scales"] = s
                tensors[f"{p}.mlp.{sname}.biases"] = b

    mx.save_safetensors(str(raw / "model.safetensors"), tensors)
    return raw


def test_qwen3_dense_slab_and_mmap_exact_parity(tmp_path: Path):
    raw = _make_synthetic_qwen_checkpoint(tmp_path, is_moe=False)
    slab = tmp_path / "slab_dense"
    convert_checkpoint(raw, slab)

    ref = QwenRawReference(raw)
    prompt = [5, 19, 42, 7, 88, 13]
    ref_logits, ref_toks = ref.greedy_generate(prompt, max_new=8)

    for io_mode in ("fnocache", "mmap"):
        # Budget 4 * 49152 = 196608 bytes forces exactly 4 slab slots across 7 layers (evictions every decode step!)
        m = QwenSlabModel(slab, cache_gb=196608 / (2**30), io_mode=io_mode)
        sl_logits, sl_toks = slab_greedy_generate(m, prompt, max_new=8)
        m.close()
        diff = float(mx.max(mx.abs(sl_logits - ref_logits)).item())
        assert diff == 0.0, f"dense {io_mode} logit diff {diff}"
        assert sl_toks == ref_toks, f"dense {io_mode} tokens {sl_toks} != {ref_toks}"


def test_qwen3_moe_slab_and_mmap_exact_parity_plus_ragged_swap(tmp_path: Path):
    raw = _make_synthetic_qwen_checkpoint(tmp_path, is_moe=True)
    slab = tmp_path / "slab_moe"
    convert_checkpoint(raw, slab)

    ref = QwenRawReference(raw)
    prompt_a = [3, 14, 15, 92, 65]
    prompt_b = [2, 71, 82, 81, 82, 84, 59, 4]
    ref_logits_a, ref_toks_a = ref.greedy_generate(prompt_a, max_new=6)
    ref_logits_b, ref_toks_b = ref.greedy_generate(prompt_b, max_new=6)

    for io_mode in ("fnocache", "mmap"):
        # Budget 16 * 16384 = 262144 bytes forces 16 slab slots across 7 * 16 = 112 experts
        m = QwenSlabModel(slab, cache_gb=262144 / (2**30), io_mode=io_mode)
        sl_logits_a, sl_toks_a = slab_greedy_generate(m, prompt_a, max_new=6)
        m.close()
        diff = float(mx.max(mx.abs(sl_logits_a - ref_logits_a)).item())
        assert diff <= 1e-4, f"moe {io_mode} logit diff {diff}"
        assert sl_toks_a == ref_toks_a, f"moe {io_mode} tokens {sl_toks_a} != {ref_toks_a}"

    # Verify zero-padding ragged decode + in-flight EOS slot hot-swapping matches single-sequence reference!
    m = QwenSlabModel(slab, cache_gb=0.01, io_mode="fnocache")
    flat = prompt_a + prompt_b
    h_out, kvs, _ = prefill_stage_batch(m, m.embed(flat), [len(prompt_a), len(prompt_b)])
    ws = WaveKVState(m.a, [kvs[0], kvs[1]], [1, 1], 0, m.a.n_layers, max_new=10, ragged=True)
    hd = m.embed([ref_toks_a[0], ref_toks_b[0]])
    hd = step_stage_wave(m, ws, hd)
    lg = m.head(mx.fast.rms_norm(hd, m.norm, m.a.rms_norm_eps)).astype(mx.float32)
    mx.eval(lg)
    assert int(mx.argmax(lg[0]).item()) == ref_toks_a[1]
    assert int(mx.argmax(lg[1]).item()) == ref_toks_b[1]

    # Hot-swap slot 0 with prompt_b's fresh KV state mid-flight without draining slot 1
    ws.swap_slot(0, 1, kvs[1], m.a)
    hd2 = m.embed([ref_toks_b[0], ref_toks_b[1]])
    hd2 = step_stage_wave(m, ws, hd2)
    lg2 = m.head(mx.fast.rms_norm(hd2, m.norm, m.a.rms_norm_eps)).astype(mx.float32)
    mx.eval(lg2)
    assert int(mx.argmax(lg2[0]).item()) == ref_toks_b[1]
    assert int(mx.argmax(lg2[1]).item()) == ref_toks_b[2]
    m.close()


def test_proposition2_dense_and_non_deepseek_moe_dp_unification():
    nodes = [
        SC.preset_node("m4", "cold", "r0-m4"),
        SC.preset_node("m3", "cold", "r1-m3"),
        SC.preset_node("m4_dev", "cold", "r2-m4dev"),
        SC.preset_node("m4", "cold", "r3-m4"),
    ]
    # 1. Dense (E, k) = (1, 1) 40-layer Qwen3-14B profile: u_exp == 1.0 identically, M3 gets fewer layers
    assert SC.expected_expert_fraction(1.0, n_experts=1, top_k=1) == 1.0
    assert SC.expected_expert_fraction(512.0, n_experts=1, top_k=1) == 1.0
    dense_layers = [SC.LayerSpec(i, expert_bytes=150_405_120, n_experts=1, top_k=1) for i in range(40)]
    plan_dense = SC.plan_thermal_io_stages(nodes, dense_layers, rows=256, eff_streams=32.0, cache_gb=0.85)
    cnts_dense = [b - a for a, b in plan_dense["stages"]]
    assert sum(cnts_dense) == 40 and cnts_dense[1] < max(cnts_dense)

    # 2. Non-DeepSeek 48-layer 128-expert Top-8 Qwen3-30B-A3B MoE profile: M3 straggler shifted down
    moe_layers = [SC.LayerSpec(i, expert_bytes=2_654_208, n_experts=128, top_k=8) for i in range(48)]
    plan_moe = SC.plan_thermal_io_stages(nodes, moe_layers, rows=256, eff_streams=48.0, cache_gb=0.60, affinity_reduction=0.15)
    cnts_moe = [b - a for a, b in plan_moe["stages"]]
    assert sum(cnts_moe) == 48 and cnts_moe[1] < max(cnts_moe)


def test_scheme2_non_yoco_and_large_dense_modes(tmp_path: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_parity as T
    import tiny_ckpt
    from deepinfer_mac import batch as BT
    from deepinfer_mac.engine import LLM
    from scheme2_pipe import apply_large_dense_ffn_mode, apply_non_yoco_independent_kv

    rm, _ = T.build()
    root = tiny_ckpt.write(rm, T.tiny_args(), tmp_path / "tiny_s2", T.TOKENIZER, bits=(4, 4, 4))

    # 1. Non-YOCO independent-KV mode across all layers >= first source
    llm_ny = LLM(root, expert_cache_gb=0.01, bounded_replay=False, prefill_chunk=16)
    first_src = min(llm_ny.model.a.kv_source_layers)
    apply_non_yoco_independent_kv(llm_ny.model)
    sts, lg, _ = BT.prefill_equal_prompts(llm_ny.model, [[5, 9, 3, 7, 11, 4, 8, 6]])
    assert set(sts[0].comp.keys()) == set(range(first_src, len(llm_ny.model.layers)))
    llm_ny.model.a.kv_source_layers = ()
    bs = BT.BatchState(llm_ny.model, sts[0], 4, 4)
    out_tok = BT.step(llm_ny.model, bs, [5, 6, 7, 8], sampler=mx.random.categorical)
    mx.eval(out_tok)
    assert out_tok.shape == (4,)
    llm_ny.close()

    # 2. Deterministic fixed-slab Dense-FFN streaming mode
    llm_dn = LLM(root, expert_cache_gb=0.01, bounded_replay=False, prefill_chunk=16)
    k_d = min(4, llm_dn.model.a.n_routed_experts)
    apply_large_dense_ffn_mode(llm_dn.model, k_dense=k_d)
    sts2, _, sigs2 = BT.prefill_equal_prompts(llm_dn.model, [[5, 9, 3, 7, 11, 4, 8, 6]])
    assert all(sorted(s) == list(range(k_d)) for s in sigs2[0])
    bs2 = BT.BatchState(llm_dn.model, sts2[0], 4, 4)
    out_tok2 = BT.step(llm_dn.model, bs2, [5, 6, 7, 8], sampler=mx.random.categorical)
    mx.eval(out_tok2)
    assert out_tok2.shape == (4,)
    llm_dn.close()


def test_resident_greedy_routes_on_device(tmp_path):
    from qwen_slab_engine import slab_greedy_steps

    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    m = QwenSlabModel(root, cache_gb=112 * 16384 / 2**30)
    try:
        for repeats in (1, 27, 53):
            prompt = [3, 14, 15, 92, 65] * repeats
            expected = list(slab_greedy_steps(m, prompt, 8))
            # Enter with mixed residency: slots are not in expert ID order.
            actual = list(slab_greedy_steps(m, prompt, 8, resident=True))
            assert [t for t, _ in actual] == [t for t, _ in expected]
            for (_, a), (_, b) in zip(actual, expected):
                np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-4, rtol=0)
            loaded = m.store.stats["bytes"]
            short = list(slab_greedy_steps(m, prompt, 1, resident=True))
            assert [t for t, _ in short] == [expected[0][0]]
            stream = slab_greedy_steps(m, prompt, 4, resident=True)
            assert [next(stream)[0] for _ in range(2)] == [t for t, _ in expected[:2]]
            stream.close()
            assert [t for t, _ in slab_greedy_steps(m, prompt, 2, resident=True)] == [t for t, _ in expected[:2]]
            assert m.store.stats["bytes"] == loaded
            m.store.clear_cache()
    finally:
        m.close()


def test_resident_batch_matches_streamed_batch(tmp_path):
    from qwen_slab_engine import slab_greedy_batch_steps

    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = QwenSlabModel(root, cache_gb=0.01)
    rng = np.random.default_rng(42)
    try:
        assert model.store.slabs["L00"].slots == 112
        for lengths in ([30] * 8, [3, 5, 7], [90] * 3, [4] * 17):
            prompts = [rng.integers(3, 256, n).tolist() for n in lengths]
            expected = list(slab_greedy_batch_steps(model, prompts, 8))
            actual = list(slab_greedy_batch_steps(model, prompts, 8, resident=True))
            replay = list(slab_greedy_batch_steps(model, prompts, 8, resident=True))
            assert len(actual) == len(expected) == len(replay) == 8
            for (ids, logits), (again, repeated) in zip(actual, replay):
                assert ids == again
                np.testing.assert_array_equal(np.array(logits), np.array(repeated))
            for (ids, logits), (ref_ids, ref_logits) in zip(actual, expected):
                assert ids == ref_ids
                assert logits.shape == (len(lengths), 256)
                np.testing.assert_allclose(np.array(logits), np.array(ref_logits), atol=1e-4, rtol=0)
    finally:
        model.close()


def test_document_cache_and_speculative_rollback(tmp_path, monkeypatch):
    import qwen_slab_engine as q

    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = QwenSlabModel(root, cache_gb=0.01)
    try:
        prefix = [5, 9, 3, 7] * 5
        suffix = [11, 4, 8, 6] * 4
        session = q.QwenSession(model, prefix)
        ref = list(session.steps(suffix, 8))
        assert ref == [t for t, _ in q.slab_greedy_steps(model, prefix + suffix, 8, resident=True)]
        assert q._LookupDraft().propose([9, 3, 8, 5, 9, 3], 2) == [8, 5]
        # One accepted proposal, a wrong proposal and a discarded tail.
        def propose(self, history, limit):
            if len(history) == len(prefix + suffix) + 1:
                return [ref[1], (ref[2] + 1) % 256, 42]
            return []

        monkeypatch.setattr(q._LookupDraft, "propose", propose)
        assert list(session.steps(suffix, 8, draft_tokens=3)) == ref
        assert (session.verified, session.accepted) == (3, 1)
        assert session.kv.length == len(prefix)
        list(session.steps([1, 2, 3], 3))
        assert list(session.steps(suffix, 8)) == ref
    finally:
        model.close()


def test_qwen_chat_prefix_and_stream(tmp_path):
    from fastapi.testclient import TestClient
    from tokenizers import Tokenizer, models, pre_tokenizers
    from deepinfer_mac.qwen_server import create_qwen_app

    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    vocab = {str(i): i for i in range(254)}
    vocab.update({"<|im_end|>": 254, "unk": 255})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="unk"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(root / "tokenizer.json"))
    body = dict(messages=[dict(role="system", content="1 2 3"), dict(role="user", content="4")],
                max_tokens=4, temperature=0)
    with TestClient(create_qwen_app(root, 0.01, 3)) as client:
        response = client.post("/v1/chat/completions", json=body)
        assert response.status_code == 200
        text = response.json()["choices"][0]["message"]["content"]
        assert text
        response = client.post("/v1/chat/completions", json=dict(body, stream=True))
        assert response.text.endswith("data: [DONE]\n\n")
        parts = [json.loads(line[6:])["choices"][0]["delta"]["content"]
                 for line in response.text.splitlines() if line.startswith("data: {")]
        assert "".join(parts) == text
        assert client.get("/stats").json()["reused_tokens"] > 0
        body["messages"][0]["content"] = "9 8 7"
        assert client.post("/v1/chat/completions", json=body).status_code == 200
        assert client.get("/stats").json()["reused_tokens"] == 0


def test_route_slots_matches_topk_with_ties():
    import qwen_slab_engine as q

    logits = mx.arange(4 * 128).reshape(4, 128) % 11
    slots = mx.arange(127, -1, -1).astype(mx.uint32)
    probs = mx.softmax(logits.astype(mx.float32), axis=-1)
    w, physical = q._route_slots_kernel()(
        inputs=[probs, slots], grid=(128, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(4, 8), (4, 8)], output_dtypes=[mx.float32, mx.uint32])
    expected, idx = q._route_topk(logits, 8, False)
    assert mx.array_equal(w, expected).item()
    assert mx.array_equal(physical, slots[idx]).item()


def test_qwen_ragged_chat_batch(tmp_path):
    import asyncio
    import httpx
    from tokenizers import Tokenizer, models, pre_tokenizers
    from deepinfer_mac.qwen_server import create_qwen_app

    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    tok = Tokenizer(models.WordLevel({"1": 1, "2": 2, "unk": 3}, unk_token="unk"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(root / "tokenizer.json"))
    app = create_qwen_app(root, 0.01)

    async def run():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            async def ask(n):
                body = dict(messages=[dict(role="user", content="1 " * n + "2")], max_tokens=n)
                response = await client.post("/v1/chat/completions", json=body)
                return response.json()["choices"][0]

            expected = [await ask(n) for n in (1, 3, 5)]
            assert await asyncio.gather(*(ask(n) for n in (1, 3, 5))) == expected
            stats = (await client.get("/stats")).json()["scheduler"]
            assert (stats["max_rows"], stats["completed"], stats["batches"]) == (3, 6, 4)

    asyncio.run(run())


def test_shared_q4_gate_up_preserves_router_order():
    import qwen_slab_engine as q

    mx.random.seed(17)
    weights = mx.random.normal((32, 128, 2048)).astype(mx.bfloat16) * 0.02
    packed = mx.quantize(weights, group_size=64, bits=4)
    for rows, stride in [(1, 8), (2, 4), (3, 1), (4, 8), (4, 0), (8, 3), (8, 0)]:
        x = mx.random.normal((rows, 1, 1, 2048)).astype(mx.bfloat16)
        slots = mx.array([[i * stride + (j + i) % 8 for j in range(8)]
                          for i in range(rows)], dtype=mx.uint32)
        both = mx.gather_qmm(x, *packed, rhs_indices=slots, transpose=True, group_size=64, bits=4)
        gate, up = mx.split(both, 2, axis=-1)
        actual = q._shared_gate_up(x, slots, (*packed, 4))
        assert mx.array_equal(actual, q.nn.silu(gate) * up).item()


def test_shared_down_weighting_matches_gather_mix():
    import qwen_slab_engine as q

    mx.random.seed(19)
    down = mx.random.normal((32, 2048, 768)).astype(mx.bfloat16) * 0.02
    packed = mx.quantize(down, group_size=64, bits=4)
    x = mx.random.normal((8, 8, 1, 768)).astype(mx.bfloat16)
    w = mx.softmax(mx.random.normal((8, 8)), axis=-1)
    for stride in (0, 4, 8):
        slots = mx.array([[(i * stride + (i + j) % 8) % 32 for j in range(8)] for i in range(8)], mx.uint32)
        o = mx.gather_qmm(x, *packed, rhs_indices=slots, transpose=True, group_size=64, bits=4)
        assert mx.array_equal(q._down_mix(x, slots, None, (*packed, 4)), o.reshape(8, 8, 2048)).item()
        expected = q._moe_mix_kernel()(
            inputs=[o[:4].reshape(4, 8, 2048), w[:4]], grid=(2048, 4, 1),
            threadgroup=(256, 1, 1), output_shapes=[(4, 2048)], output_dtypes=[mx.bfloat16])[0]
        for n in (2, 3, 4):
            assert mx.array_equal(q._down_mix(x[:n], slots[:n], w[:n], (*packed, 4)), expected[:n]).item()
        single = q._single_down_mix(x[:1], slots[:1], w[:1], (*packed, 4))
        assert mx.array_equal(single, expected[:1]).item()
