"""Direct writes into the BF16 prefill inputs should not change the stored KV or the causal boundary."""

import mlx.core as mx
import pytest

from deepinfer_mac.paged_attention import PagedQ8PrefixKV
from deepinfer_mac import qwen_quantized_kv as kv


def test_slab_sweep_keeps_four_arms_balanced(monkeypatch, capsys):
    import json
    import os
    from collections import Counter
    from statistics import median
    from experiments import qwen_q8_join_ab as bench
    from experiments.qwen_q8_join_report import report

    monkeypatch.setattr(bench, "sleep", lambda _: None)
    monkeypatch.setenv("DEEPINFER_Q8_JOIN", "untouched")
    for slab_tokens, count in [(128, 2), (64, 4), (64, 4)]:
        bench.measure(193, 16, 4, 731, four_way=True, slab_tokens=slab_tokens)
        row = json.loads(capsys.readouterr().out)
        assert row["slabs"] == count
        assert os.environ["DEEPINFER_Q8_JOIN"] == "untouched"
        cost = row["join_cost"]
        assert cost["first_ns"] == cost["factory_ns"] + cost["first_eval_ns"]
        assert len(cost["hot_ns"]) == 4 and median(cost["hot_ns"]) == cost["median_hot_ns"]
        trials = row["trials"]
        assert len(trials) == 16 and all(t["bit_mismatches"] == 0 for t in trials)
        orders = ["".join(t["arm"] for t in trials if t["rep"] == i) for i in range(4)]
        assert all(sorted(column) == list("ABCD") for column in zip(*orders))
        edges = Counter((a, b) for seq in orders for a, b in zip(seq, seq[1:]))
        assert edges == {(a, b): 1 for a in "ABCD" for b in "ABCD" if a != b}
    assert not cost["factory_miss"]  # same specialization reused within this process
    with pytest.raises(ValueError, match="fresh process"):
        report([row])
    # A cache miss is needed for the first-use column. Check that malformed
    # timing records cannot produce an apparently valid summary.
    cost["factory_miss"] = True
    report([row])
    assert "193 + 16 | 4 |" in capsys.readouterr().out
    trials[0]["bit_mismatches"] = 1
    with pytest.raises(ValueError, match="trial"):
        report([row])
    trials[0]["bit_mismatches"] = 0
    trials.pop()
    with pytest.raises(ValueError, match="incomplete cycle"):
        report([row])


def _tensor(n, dim, heads=2):
    # The current values are normally transposed views of the projection.
    return mx.random.normal((1, n, heads, dim)).astype(mx.bfloat16).transpose(0, 2, 1, 3)


def _same_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == mx.bfloat16
    assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


@pytest.mark.parametrize("dim", [32, 64, 128])
@pytest.mark.parametrize("batch,heads,length", [(1, 1, 1), (2, 3, 67)])
def test_dequantize_pair_matches_mlx_bits(batch, heads, length, dim):
    mx.random.seed(813)
    # Exercise a partial threadgroup and strided slabs spanning batches and heads.
    shape = (batch, heads, length * 2, dim)
    pk, pv = kv.quantize_pair(mx.random.normal(shape), mx.random.normal(shape))
    slab = pk[:, :, 1::2], pv[:, :, 1::2]
    for packed, actual in zip(slab, kv.dequantize_q8_pair_bf16(*slab, dim), strict=True):
        expected = mx.dequantize(*kv.unpack(packed), group_size=kv.GROUP, bits=8)
        _same_bits(actual, expected)


@pytest.mark.parametrize("dim", [32, 64, 128])
@pytest.mark.parametrize("lengths,tail", [([1], 1), ([63, 65, 7], 17), ([4] * 15 + [3], 65)])
def test_join_preserves_packed_history_and_bf16_tail(monkeypatch, dim, lengths, tail):
    mx.random.seed(124)
    slabs = [kv.quantize_pair(_tensor(n, dim), _tensor(n, dim)) for n in lengths]
    current = _tensor(tail, dim), _tensor(tail, dim)
    before = [kv.dequantize_q8_pair_bf16(k, v, dim) for k, v in slabs]
    for i, actual in enumerate(kv._join_q8_prefill(slabs, *current)):
        _same_bits(actual, mx.concatenate([pair[i] for pair in before] + [current[i]], axis=2))

    # Include an empty slice without adding it to the Metal argument list.
    slabs.insert(0, tuple(t[:, :, :0] for t in slabs[0]))
    q = _tensor(tail, dim, heads=8)
    monkeypatch.delenv("DEEPINFER_Q8_JOIN", raising=False)
    reference = kv.direct_read_q8_prefill(q, *current, slabs)
    monkeypatch.setenv("DEEPINFER_Q8_JOIN", "1")
    _same_bits(kv.direct_read_q8_prefill(q, *current, slabs), reference)


def test_paged_join_is_causal_at_partial_page(monkeypatch):
    monkeypatch.setenv("DEEPINFER_Q8_JOIN", "1")
    mx.random.seed(67)
    with PagedQ8PrefixKV(128, slab_tokens=128) as cache:
        for length in (55, 74):
            cache.append_bf16_layer(0, _tensor(length, 128), _tensor(length, 128))
            cache.commit(cache.length + length)
        slabs = cache.q8_slab_chunks(0)
        assert [k.shape[2] for k, _ in slabs] == [128, 1]
        q, k, v = _tensor(19, 128, 8), _tensor(19, 128), _tensor(19, 128)
        out = kv.direct_read_q8_prefill(q, k, v, slabs)
        altered = mx.concatenate([v[:, :, :9], v[:, :, 9:] + 50], axis=2).astype(mx.bfloat16)
        changed = kv.direct_read_q8_prefill(q, k, altered, slabs)
        _same_bits(out[:, :, :9], changed[:, :, :9])
        assert not mx.array_equal(out[:, :, 9:], changed[:, :, 9:]).item()
    assert cache.ledger.live_pages == 0


def test_join_dispatch_boundaries(monkeypatch):
    mx.random.seed(42)
    q, k, v = _tensor(8, 64, 8), _tensor(8, 64), _tensor(8, 64)
    slab = kv.quantize_pair(_tensor(4, 64), _tensor(4, 64))
    original = kv._join_q8_prefill
    calls = []

    def spy(slabs, *args):
        calls.append(len(slabs))
        return original(slabs, *args)

    monkeypatch.setattr(kv, "_join_q8_prefill", spy)
    monkeypatch.delenv("DEEPINFER_Q8_JOIN", raising=False)
    baseline = kv.direct_read_q8_prefill(q, k, v, [slab] * 17)
    kv.direct_read_q8_prefill(q, k, v, [slab])
    assert not calls
    monkeypatch.setenv("DEEPINFER_Q8_JOIN", "1")
    _same_bits(kv.direct_read_q8_prefill(q, k, v, [slab] * 17), baseline)
    kv.direct_read_q8_prefill(q, k, v, [])
    kv.direct_read_q8_prefill(q, k, v, [slab], backend="scalar_metal")
    kv.direct_read_q8_prefill(q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), [slab])
    assert not calls
    kv.direct_read_q8_prefill(q, k, v, [slab] * 16)
    assert calls == [16]


def test_join_across_resident_layers_and_forks(tmp_path, monkeypatch):
    from scripts import qwen_slab_engine as qwen
    from test_cross_model_generality import _make_synthetic_qwen_checkpoint, convert_checkpoint

    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = qwen.QwenSlabModel(root, cache_gb=0.1, cold_start=False)
    original = kv._join_q8_prefill
    calls = []

    def spy(slabs, *args):
        calls.append([k.shape[2] for k, _ in slabs])
        return original(slabs, *args)

    monkeypatch.setattr(kv, "_join_q8_prefill", spy)
    try:
        slots = model.resident_slot_table()
        prefix = [5, 17, 24, 9] * 64 + [68]
        _, past = qwen._extend_resident(model, slots, prefix, q8_mode="direct_read", q8_slab_tokens=128)

        def append(enabled):
            monkeypatch.setenv("DEEPINFER_Q8_JOIN", enabled)
            return qwen._extend_resident(model, slots, [3, 5, 11, 17] * 4 + [27], past, split_prefix=True)

        with past:
            ref, off = append("0")
            with off:
                out, on = append("1")
                with on:
                    assert calls == [[128, 128, 1]] * len(model.layers)
                    assert past.length == 257 and off.length == on.length == 274
                    assert mx.array_equal(ref, out).item()
                    for i in model.layers:
                        for a, b in zip(off.q8_layer(i), on.q8_layer(i)):
                            assert mx.array_equal(a, b).item()
                    ids = [mx.argmax(model.head(mx.fast.rms_norm(h[-1:], model.norm, model.a.rms_norm_eps)),
                                     axis=-1).item() for h in (ref, out)]
                    assert ids[0] == ids[1]
        assert past.ledger.live_pages == 0
    finally:
        model.close()
