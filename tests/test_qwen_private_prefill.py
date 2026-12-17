"""Keep the committed document state separate from an in-progress private prompt."""
import mlx.core as mx
import pytest

from test_cross_model_generality import _make_synthetic_qwen_checkpoint, convert_checkpoint
from scripts import qwen_slab_engine as qwen


@pytest.mark.parametrize("split", [False, True])
def test_extend_private_document_releases_each_old_layer(tmp_path, split):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = qwen.QwenSlabModel(root, cache_gb=0.1, cold_start=False)
    try:
        slots = model.resident_slot_table()
        prompt, suffix = [5, 17, 24] * 30, [68, 41, 22, 44, 31]
        _, past = qwen._extend_resident(model, slots, prompt)
        reference, keep = qwen._extend_resident(model, slots, suffix, past, split_prefix=split)
        mx.eval(reference, *keep.k.values(), *keep.v.values())
        old = past.length
        actual, got = qwen._extend_resident(model, slots, suffix, past, split_prefix=split, reclaim_private=True)
        assert got.length == keep.length == old + len(suffix)
        assert (got is past) == (not split)
        if split:
            assert past.length == old
            assert got.base is past
        assert mx.array_equal(actual, reference).item()
        for i in model.layers:
            assert mx.array_equal(got.k[i], keep.k[i]).item()
            assert mx.array_equal(got.v[i], keep.v[i]).item()
    finally:
        model.close()
