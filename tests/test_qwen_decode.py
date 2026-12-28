"""Single-row Q4 residual, sampled routing, and hybrid draft policy."""
import json
import math
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.paged_attention import PagedWave
from test_cross_model_generality import _make_synthetic_qwen_checkpoint, convert_checkpoint
import qwen_slab_engine as q


@pytest.mark.parametrize("dim,head_dim", [(128, 32), (1024, 64)])
def test_short_q4_prefill_matches_individual_projections(dim, head_dim, monkeypatch):
    """PR #18: M5 short Q4 prefill matches individual prompt projections across batch shapes."""
    monkeypatch.setattr(q, "_m5_short_prefill_limit", lambda: 32)
    args = q.QwenArgs("qwen3", 256, dim, dim, 1, dim // head_dim, 2, head_dim, 1e-6, 1e6)
    weights = {}
    for key in ("q", "k"):
        weights[f"self_attn.{key}_norm.weight"] = mx.ones((head_dim,), dtype=mx.bfloat16)
    for seed, name in enumerate(("q", "k", "v", "o")):
        width = 2 * head_dim if name in ("k", "v") else dim
        w = mx.random.normal((width, dim), key=mx.random.key(seed)) * 0.03
        packed = mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=4)
        for suffix, value in zip(("weight", "scales", "biases"), packed, strict=True):
            weights[f"self_attn.{name}_proj.{suffix}"] = value
    attn = q.QwenGQA(args, weights)
    for length in (16, 30, 32):
        x = mx.random.normal((4, length, dim), key=mx.random.key(length)).astype(mx.bfloat16)
        together = attn.prefill_seq(x.reshape(-1, dim), rows=4)
        separate = [attn.prefill_seq(row) for row in x]
        for got, parts in zip(together, zip(*separate, strict=True), strict=True):
            ref = mx.concatenate(parts, axis=0)
            if mx.device_info().get("device_name", "").startswith("Apple M5"):
                assert mx.array_equal(got, ref).item()
            else:
                # On M4 / MLX 0.32.4, batched K/V (N < 512) picks a slightly different Q4 kernel (1 BF16 ULP).
                assert mx.allclose(got, ref, rtol=1e-2, atol=1e-2).item()


def test_packed_qkv_decode_preserves_original_matvec_and_wide_projections(tmp_path):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True, n_layers=1), root)
    args = q.QwenArgs.from_config(json.loads((root / "config.json").read_text()))
    weights = mx.load(str(root / "dense/L00.safetensors"))
    attn = q.QwenGQA(args, weights)
    separate = [q.QwenLinear(weights, f"self_attn.{name}_proj") for name in ("q", "k", "v")]
    assert attn.qkv_proj.w.shape[0] == (args.n_heads + 2 * args.n_kv_heads) * args.head_dim
    for rows in (1, 8, 32):
        x = mx.random.normal((rows, args.dim), key=mx.random.key(rows)).astype(mx.bfloat16)
        for expected, actual in zip((p(x) for p in separate), attn.project_qkv(x, decode=True), strict=True):
            assert mx.array_equal(expected, actual).item()


def test_fused_decode_normalization_matches_native_operations():
    mx.random.seed(22)
    w, kw = [mx.random.normal((128,)).astype(mx.bfloat16) for _ in range(2)]
    for pos in (0, 1, 23, 1024, 32767):
        raw_q = mx.random.normal((1, 4096)).astype(mx.bfloat16)
        raw_k = mx.random.normal((1, 512)).astype(mx.bfloat16)
        offset = mx.array([pos], mx.int32)
        qx, kx = q._decode_qk_norm_rope(raw_q, raw_k, w, kw, offset,
                                        mx.array(math.log2(1e6), mx.float32), 1e-6)
        for actual, raw, weight, heads in ((qx, raw_q, w, 32), (kx, raw_k, kw, 4)):
            normed = mx.fast.rms_norm(raw.reshape(1, 1, heads, 128), weight, 1e-6).transpose(0, 2, 1, 3)
            for native_offset in (pos, offset):
                reference = mx.fast.rope(normed, 128, traditional=False, base=1e6, scale=1.0,
                                         offset=native_offset)
                assert mx.array_equal(actual, reference).item()
    h = mx.random.normal((8, 2048)).astype(mx.bfloat16)
    attn = mx.random.normal(h.shape).astype(mx.bfloat16)
    weight = mx.random.normal((2048,)).astype(mx.bfloat16)
    residual, normed = q._residual_rms(h, attn, weight, 1e-6)
    assert mx.array_equal(residual, h + attn).item()
    assert mx.array_equal(normed, mx.fast.rms_norm(h + attn, weight, 1e-6)).item()


def test_down_residual_rounding():
    mx.random.seed(133)
    down = mx.random.normal((8, 2048, 768)).astype(mx.bfloat16) * 0.02
    projection = (*mx.quantize(down, group_size=64, bits=4), 4)
    x = mx.random.normal((1, 8, 1, 768)).astype(mx.bfloat16)
    slots = mx.arange(8, dtype=mx.uint32)[None, :]
    weights = mx.softmax(mx.random.normal((1, 8)))
    residual = mx.random.normal((1, 2048)).astype(mx.bfloat16)
    expected = residual + q._single_down_mix(x, slots, weights, projection)
    got = q._single_down_mix(x, slots, weights, projection, residual=residual)
    assert mx.array_equal(got, expected).item()


@pytest.mark.parametrize("rows", [2, 5, 9])
def test_shared_verify_ffn_preserves_single_row_rounding(rows):
    def projection(shape, seed):
        w = mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16) * 0.02
        return (*mx.quantize(w, group_size=64, bits=4), 4)

    gate = projection((12, 1536, 512), 44)
    down = projection((12, 2048, 768), 65)
    slab = SimpleNamespace(moe_projections=lambda: (gate, None, down))
    h = mx.random.normal((rows, 512), key=mx.random.key(13)).astype(mx.bfloat16)
    w = mx.softmax(mx.random.normal((rows, 8), key=mx.random.key(53)))
    slots = [np.random.default_rng(i).choice(12, 8, replace=False).tolist() for i in range(rows)]
    expected = mx.concatenate([q.QwenSlabLayer.single_stream_ffn(h[j:j+1], w[j:j+1], slots[j], slab)
                               for j in range(rows)])
    actual = q.QwenSlabLayer.exact_stream_ffn_rows(h, w, slots, slab)
    assert mx.array_equal(actual, expected).item()


def test_streamed_pair_reduction_keeps_fp32_router_weights():
    values = mx.random.normal((256, 8, 128), key=mx.random.key(819)).astype(mx.bfloat16)
    weights = mx.softmax(mx.random.normal((256, 8), key=mx.random.key(203)))
    weighted = weights[..., None] * values.astype(mx.float32)
    expected = weighted.sum(axis=1).astype(mx.bfloat16)
    assert mx.array_equal(q._reduce_streamed_pairs(values, weights), expected).item()


@pytest.mark.parametrize("rows", [12, 16, 24, 32])
def test_q4_decode_plan_splits_expert_fanout_without_changing_products(rows):
    slots = mx.broadcast_to(mx.arange(8, dtype=mx.uint32)[None, :], (rows, 8))
    plan = q._q4_decode_plan(slots)
    for expert in range(8):
        for row in range(0, rows, 4):
            first = row * 8 + expert
            assert plan[first].tolist() == [first + step * 8 for step in range(4)]
    assert int(mx.sum(plan < rows * 8).item()) == rows * 8

    def projection(shape, seed):
        values = mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16) * 0.02
        return (*mx.quantize(values, group_size=64, bits=4), 4)

    x = mx.random.normal((rows, 512), key=mx.random.key(4)).astype(mx.bfloat16)
    gate_up, down = projection((8, 1536, 512), 8), projection((8, 2048, 768), 9)
    full = q._shared_gate_up(x, slots, gate_up, plan=plan)
    parts = [q._shared_gate_up(x[i:i+8], slots[i:i+8], gate_up) for i in range(0, rows, 8)]
    assert mx.array_equal(full, mx.concatenate(parts)).item()
    actual = q._down_mix(full, slots, None, down, plan=plan)
    expected = mx.concatenate([q._down_mix(part, slots[:part.shape[0]], None, down) for part in parts])
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("rows", [9, 12, 16, 17, 24, 31, 32])
def test_vector_plan_preserves_partial_groups_and_original_pair_order(rows, monkeypatch):
    # Experts 0..3 leave groups of length 1..4, expert 4 spans multiple groups.
    rng = np.random.default_rng(103 + rows)
    routes = []
    for row in range(rows):
        fixed = [i for i in range(4) if row <= i] + [4]
        others = rng.choice(np.arange(5, 24), 8 - len(fixed), replace=False)
        routes.append(rng.permutation(fixed + others.tolist()))
    slots = mx.array(np.array(routes, dtype=np.uint32))
    plan = q._q4_decode_plan(slots)
    sizes = set(mx.sum(plan < rows * 8, axis=1).tolist())
    assert sizes == {0, 1, 2, 3, 4}

    def projection(shape, seed):
        values = mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16) * 0.02
        return (*mx.quantize(values, group_size=64, bits=4), 4)

    x = mx.random.normal((rows, 1, 1, 2048), key=mx.random.key(4)).astype(mx.bfloat16)
    w = mx.softmax(mx.random.normal((rows, 8), key=mx.random.key(5)))
    gate, down = projection((24, 1536, 2048), 8), projection((24, 2048, 768), 9)

    def products():
        act = q._shared_gate_up(x, slots, gate, plan)
        mixed = q._qwen_moe_group_ffn(x, slots, w, gate, None, down, grouped=False, decode=True)
        weighted = q._down_mix(act, slots, w, down, plan=plan, ordered=True)
        mx.eval(act, mixed, weighted)
        return act, mixed, weighted

    monkeypatch.delenv("DEEPINFER_QWEN_VECTOR_PLAN", raising=False)
    assert not q._vector_plan(plan)
    expected = products()
    monkeypatch.setenv("DEEPINFER_QWEN_VECTOR_PLAN", "1")
    assert q._vector_plan(plan) and not q._vector_plan(None)
    for actual, reference in zip(products(), expected, strict=True):
        assert mx.array_equal(actual.view(mx.uint16), reference.view(mx.uint16)).item()


@pytest.mark.parametrize("rows", [8, 9, 16, 17, 32])
def test_vector_plan_keeps_small_wave_and_four_column_down_paths(rows, monkeypatch):
    # Capture the launch geometry separately. A numerics-only check would
    # also pass if the opt-in were ignored or if a wide down tile regressed.
    monkeypatch.setenv("DEEPINFER_QWEN_VECTOR_PLAN", "on")
    launches = []

    def record(*flags):
        def launch(**kwargs):
            launches.append((flags, kwargs["threadgroup"][0], dict(kwargs["template"]).get("TILE")))
            return [mx.zeros(kwargs["output_shapes"][0], dtype=mx.bfloat16)]
        return launch

    monkeypatch.setattr(q, "_shared_gate_up_kernel", record)
    monkeypatch.setattr(q, "_shared_down_kernel", record)
    slots = mx.broadcast_to(mx.arange(8, dtype=mx.uint32), (rows, 8))
    x = mx.zeros((rows, 1, 1, 2048), dtype=mx.bfloat16)
    gate = (mx.zeros((1, 1536, 1)), None, None, 4)
    down = (mx.zeros((1, 2048, 1)), None, None, 4)
    q._qwen_moe_group_ffn(x, slots, mx.ones((rows, 8)), gate, None, down, grouped=False, decode=True)
    assert launches == [
        ((rows > 8, rows > 8), 128 if rows > 8 else 64, None),
        ((False, rows > 8, 8 < rows <= 16), 128 if 8 < rows <= 16 else 64, 4 if rows > 16 else 8),
    ]


def test_single_row_q4_reads_borrowed_prefix():
    n = 8192
    values = mx.ones((1, 1, n, 32), dtype=mx.bfloat16)
    base = q.SeqKV(n, {0: values}, {0: values})
    tail = values[:, :, :1]
    branch = q.SeqKV(n + 1, {0: tail}, {0: tail}, base=base)
    state = SimpleNamespace(position=n + 1, prompt_tokens=[3] * (n + 1), kv=branch)
    args = SimpleNamespace(n_kv_heads=1, head_dim=32, rms_norm_eps=1e-6, norm_topk_prob=True)

    wave = PagedWave(SimpleNamespace(lo=0, hi=1, a=args))
    wave.bind([state])
    assert wave.borrowed == 128

    def attend(hidden, in_norm, keys, values, pos, *, prefix):
        query = mx.zeros((1, 1, 1, 32), mx.bfloat16)
        new = mx.ones_like(query)
        return pos.attend(query, new, new, keys, values, prefix).reshape(1, 32)

    layer = SimpleNamespace(attn=SimpleNamespace(resident_decode_step=attend), in_norm=mx.ones(32),
                            resident_single_decode=lambda h, attention, slots, projections: h + attention)
    result = q._single_step([(0, layer, None, None)], wave, mx.zeros((1, 32), mx.bfloat16), args)
    assert mx.array_equal(result, mx.ones_like(result)).item()


@pytest.mark.parametrize("moe", [True, False])
@pytest.mark.parametrize("prefill_chunk", [None, 3])
def test_streamed_lookup_keeps_only_verified_inputs(tmp_path, monkeypatch, moe, prefill_chunk):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=moe), root)
    model = q.QwenSlabModel(root, cache_gb=(262144 if moe else 196608) / 2**30, cold_start=False)
    try:
        prompt = [17, 21, 8, 51, 36, 42]
        length = 20
        expected = list(q.slab_greedy_steps(model, prompt, length))
        tokens = [t for t, _ in expected]
        calls = []

        def propose(self, history, limit):
            n = len(history) - len(prompt)
            calls.append(n)
            draft = tokens[n:n+limit]
            if len(calls) == 1:
                return []
            if len(calls) == 2:
                draft[1] = (draft[1]+1) % model.a.vocab_size
            elif len(calls) == 3:
                draft[0] = (draft[0]+1) % model.a.vocab_size
            return draft

        monkeypatch.setattr(q._LookupDraft, "propose", propose)
        stats = q.StreamLookupStats()
        actual = list(q.slab_lookup_steps(model, prompt, length, 8, prefill_chunk=prefill_chunk, stats=stats))
        assert [t for t, _ in actual] == tokens
        for (_, a), (_, b) in zip(actual, expected, strict=True):
            assert mx.allclose(a, b, rtol=0.025, atol=0.015).item()
        assert stats.emitted == length
        assert stats.blocks >= 3
        assert stats.verified > stats.accepted > 0
        assert stats.verify_bytes > 0 and stats.direct_steps > 0
    finally:
        model.close()


def test_route_transport_uses_previous_visit_only():
    state = q._RouteTransport()
    base = np.array([1., 2., 3.], dtype=np.float32)
    assert np.array_equal(state.predict("L01", 1, base), base)
    state.observe("L01", np.array([2., 1., 4.], dtype=np.float32))
    later = np.array([3., 4., 5.], dtype=np.float32)
    assert np.array_equal(state.predict("L01", 1, later), later + np.array([.5, -.5, .5]))
    assert np.array_equal(state.predict("L01", 2, later), later)
    state.clear()
    assert not state.pending and not state.drift


def test_streamed_neural_verification_reanchors_after_rejection(tmp_path, monkeypatch):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = q.QwenSlabModel(root, cache_gb=262144 / 2**30, cold_start=False)
    try:
        prompt, length = [17, 21, 8, 51, 36, 42], 18
        expected = list(q.slab_greedy_steps(model, prompt, length))
        tokens = [t for t, _ in expected]
        trims = []
        probes = []

        class Draft:
            attempts = 0

            def propose_adaptive(self, history, limit, permits, eos):
                self.attempts += 1
                probes.append(len(history))
                if self.attempts == 1:
                    return [], []
                n = len(history) - len(prompt)
                draft = tokens[n:n+min(2, limit)]
                if self.attempts == 2:
                    draft[0] = (draft[0] + 1) % model.a.vocab_size
                return draft, [0.99] * len(draft)

            def trim_to(self, length):
                trims.append(length)

        monkeypatch.setattr(q, "_ModelDraft", lambda _: Draft())
        monkeypatch.setattr(q._LookupDraft, "propose", lambda *args: [])
        stats = q.StreamLookupStats()
        actual = list(q.slab_lookup_steps(model, prompt, length, 4, draft_model=object(), stats=stats))
        assert [t for t, _ in actual] == tokens
        assert probes[1] == probes[0] + 1
        assert trims and stats.neural_blocks >= 2 and stats.neural_accepted > 0
    finally:
        model.close()


def test_route_sample_and_cost_based_draft_exit(tmp_path, monkeypatch):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = q.QwenSlabModel(root, cache_gb=0.01)
    try:
        slots = model.resident_slot_table()
        prompt = list(range(20))
        samples = []
        sampled, _ = q._extend_resident(model, slots, prompt, route_sample=samples)
        normal, _ = q._extend_resident(model, slots, prompt)
        assert mx.array_equal(sampled, normal).item()
        assert [s.shape for s in samples] == [(16, 4)]

        session = q.QwenSession(model, [])
        expected = list(session.steps(prompt, 12))
        clock = iter([0, 1, 1, 7, 7, 13, 13])
        monkeypatch.setattr(q, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
        monkeypatch.setattr(q._LookupDraft, "propose", lambda self, history, limit: [])
        calls = []

        def costly_draft(history, limit):
            calls.append(limit)
            offset = len(history) - len(prompt)
            return expected[offset:offset + limit]

        monkeypatch.setattr(q, "_ModelDraft", lambda model: SimpleNamespace(propose=costly_draft))
        got = list(session.steps(prompt, 12, draft_tokens=2, draft_model=object()))
        assert got == expected
        assert calls == [2, 2] and session.accepted == 4
    finally:
        model.close()


def test_rejected_neural_inputs_trimmed_before_lookup(tmp_path, monkeypatch):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = q.QwenSlabModel(root, cache_gb=0.01)
    try:
        prompt = list(range(20))
        session = q.QwenSession(model, [])
        expected = list(session.steps(prompt, 8))
        trims = []

        def lookup(self, history, limit):
            n = len(history) - len(prompt)
            if n >= 3:
                assert trims == [len(prompt) + 2]
                return expected[n:n+limit]
            return []

        monkeypatch.setattr(q._LookupDraft, "propose", lookup)
        monkeypatch.setattr(q, "_ModelDraft", lambda model: SimpleNamespace(
            propose=lambda history, limit: [(expected[2] + 1) % 256] * limit,
            trim_to=trims.append))
        actual = list(session.steps(prompt, 8, draft_tokens=2, draft_model=object()))
        assert actual == expected and trims == [22]
    finally:
        model.close()


def test_fused_normalized_routes_and_recurrent_priority():
    mx.random.seed(291)
    slots = mx.arange(127, -1, -1).astype(mx.uint32)
    logits_cases = [mx.zeros((1, 128))]
    for rows in (8, 16, 24, 32):
        logits_cases.extend((mx.random.normal((rows, 128)),
                             mx.random.normal((rows, 128)).astype(mx.bfloat16),
                             mx.zeros((rows, 128))))
    for logits in logits_cases:
        for normalize in (False, True):
            weights, physical = q._route_eight(logits, slots, normalize)
            ref, idx = q._route_topk(logits, 8, normalize)
            assert mx.array_equal(physical, slots[idx]).item()
            assert mx.array_equal(weights, ref).item()
    recurrent = q._predict_routes([7, 3, 2], [1, 2, 4, 7])
    assert recurrent == [2, 7]


def test_streamed_demand_precedes_lookahead(tmp_path, monkeypatch):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = q.QwenSlabModel(root, cache_gb=262144 / 2**30)
    try:
        store = model.store
        requests = []
        prefetch = store.prefetch

        def record(key, ids, optional=False, cold=False):
            requests.append((list(ids), optional))
            prefetch(key, ids, optional, cold)

        monkeypatch.setattr(store, "prefetch", record)
        layer = model.layers[0]
        h = model.embed(list(range(32)))
        result, routes = layer.ffn_forward(h)
        mx.eval(result)
        width = store.batch_size(layer.key, 16)
        ordered = sorted(set(routes.flatten().tolist()))
        assert len(ordered) > width
        assert requests[0] == (ordered[:width], False)
        assert requests[1] == (ordered[width:2 * width], True)
    finally:
        model.close()



def test_sorted_expert_mix_restores_router_order():
    mx.random.seed(97)
    rows, k, dim = 8, 8, 128
    values = mx.random.normal((rows * k, dim)).astype(mx.bfloat16)
    weights = mx.softmax(mx.random.normal((rows, k)), axis=-1)
    order = mx.argsort(mx.random.uniform(shape=(rows * k,)))
    inverse = mx.zeros_like(order)
    inverse[order] = mx.arange(order.size, dtype=order.dtype)
    expected = (values[inverse].reshape(rows, k, dim).astype(mx.float32) * weights[..., None])
    expected = expected.sum(axis=1).astype(mx.bfloat16)
    mixed = q._moe_mix_kernel(True)(
        inputs=[values.reshape(rows, k, dim), weights, inverse],
        grid=(dim, rows, 1), threadgroup=(dim, 1, 1),
        output_shapes=[(rows, dim)], output_dtypes=[mx.bfloat16])[0]
    assert mx.array_equal(mixed, expected).item()
