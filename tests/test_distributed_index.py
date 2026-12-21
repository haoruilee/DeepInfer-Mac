"""Exercise full greedy generation on independent LLM processes over TCP."""
import json
import subprocess
import sys

import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import test_parity as T  # noqa: E402
import tiny_ckpt  # noqa: E402
from deepinfer_mac.engine import LLM, SamplingParams  # noqa: E402


@pytest.mark.parametrize("world,shard,packed", [(2, False, False), (2, True, False), (4, True, False), (4, True, True)])
def test_distributed_generation(tmp_path, world, shard, packed):
    config = dict(index_n_heads=32, index_head_dim=128)
    model, _ = T.build(**config)
    root = tiny_ckpt.write(model, T.tiny_args(**config), tmp_path, T.TOKENIZER, bits=(8, 8, 8))
    prompt = "Explain the relationship between light, energy and momentum. " * 3
    baseline = LLM(root, expert_cache_gb=0.01, speculative=False)
    try:
        params = SamplingParams(temperature=0, max_tokens=5)
        expected = [token.token_id for token in baseline.generate(prompt, params)[0]]
    finally:
        baseline.close()

    workers = [subprocess.Popen(
        [sys.executable, "-m", "deepinfer_mac.distributed_index", "--model", str(root),
         "--cache-gb", "0.01", "--rank", str(rank), "--hosts", ",".join(["127.0.0.1"] * world),
         "--port", "19631", "--max-tokens", "5", *(["--shard-kv"] if shard else []),
         *(["--packed-kv"] if packed else []), prompt], stdout=subprocess.PIPE, text=True)
        for rank in range(world)]
    try:
        for worker in workers:
            stdout, _ = worker.communicate(timeout=45)
            assert worker.returncode == 0
            result = json.loads(stdout.strip().splitlines()[-1])
            assert result["ids"] == expected
            assert result["index_payload_bytes"] > 0
            assert (result["kv_payload_bytes"] > 0) == shard
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()


@pytest.mark.parametrize("keys", [2049, 65537])
def test_query_sharding_gathers_final_ragged_rows(keys):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    import mlx.core as mx
    from deepinfer_mac.batch import Mesh
    from deepinfer_mac.model.flash_indexer_mlx import distributed_query_topk, run_flash_indexer
    from deepinfer_mac.model.ops import fp4_act_quant

    rows, world, top = 36, 4, 32
    a = SimpleNamespace(index_n_heads=32, index_head_dim=128,
                        index_topk=top, candidate_block_size=8, candidate_topk_blocks=2048)
    attn = SimpleNamespace(a=a, uses_candidates=False, is_candidate_source=False)
    q = fp4_act_quant(mx.random.normal((rows, 32, 128), key=mx.random.key(99)).astype(mx.bfloat16))
    w = mx.random.normal((rows, 32), key=mx.random.key(32)).astype(mx.bfloat16)
    k = fp4_act_quant(mx.random.normal((keys, 128), key=mx.random.key(71)).astype(mx.bfloat16))
    visible = (mx.arange(rows, dtype=mx.int32) * keys + rows - 2) // (rows - 1)
    expected = run_flash_indexer(attn, q, w, visible, k, keys, None)
    mx.eval(q, w, k, visible, expected)

    def run(rank):
        mesh = Mesh(rank, ["127.0.0.1"] * world, 19637)
        try:
            actual = distributed_query_topk(attn, q, w, visible, k, mesh)
            assert mx.array_equal(actual, expected).item()
            return mesh.sent
        finally:
            for sock in mesh.socks.values():
                sock.close()

    with ThreadPoolExecutor(world) as pool:
        sent = list(pool.map(run, range(world)))
    assert sum(sent) == rows * (world - 1) * top * (2 if keys <= 65535 else 4)


@pytest.mark.parametrize("packed", [False, True])
def test_striped_kv_rollback_and_sparse_transfer(packed):
    from concurrent.futures import ThreadPoolExecutor
    import mlx.core as mx
    from deepinfer_mac.batch import Mesh
    from deepinfer_mac.model.model import CompressorState, Shared, StripedKV
    from deepinfer_mac.model.ops import fp4_act_quant
    from deepinfer_mac.model import packed_kv

    def run(rank):
        mesh = Mesh(rank, ["127.0.0.1"] * 4, 19633)
        try:
            kv = StripedKV(128, mesh, packed=packed)
            data = (mx.arange(8192 * 128).reshape(8192, 128) % 71 - 35).astype(mx.bfloat16)
            payload = packed_kv.pack(data) if packed else data
            data = fp4_act_quant(data, block=16, e4m3_scale=True) if packed else data
            row_bytes = 72 if packed else 256
            kv.append(payload[:17])
            kv.append(packed_kv.pack(-data[17:128]) if packed else -data[17:128])
            kv.truncate(17)
            kv.append(payload[17:])
            sh = Shared()
            sh.comp = CompressorState(2, kv, None)
            sh.topk = mx.array([[rank, 16 + rank, 32 + rank, 8191, 8191, -1]])
            got = sh.gather(sh.topk)
            assert sh.gather(sh.topk) is got
            expected = data[sh.topk[:, :-1]]
            tile, valid = sh.attention_tile(data, mx.array([[2, -1]]), sh.topk)
            assert valid.tolist() == [[True, False, True, True, True, True, True, False]]
            assert mx.array_equal(tile[:, 2:-1], expected).item()
            assert kv.local.buf.nbytes == 2048 * row_bytes
            assert mesh.kv_sent == 3 * (4 + row_bytes)
            before = mesh.kv_sent
            sh.collective = True
            sh.topk = mx.array([[0, 16, 32, 8191, 8191, -1]])
            tile, _ = sh.attention_tile(data, mx.array([[2]]), sh.topk)
            assert mx.array_equal(tile[:, 1:-1], data[sh.topk[:, :-1]]).item()
            assert mesh.kv_sent - before == 3 * row_bytes
            before = mesh.kv_sent
            sh.recent_kv = (8160, payload[8160:])
            sh.topk = mx.array([[0, 16, 32, 8191, 8191, -1]])
            tile, _ = sh.attention_tile(data, mx.array([[2]]), sh.topk)
            assert mx.array_equal(tile[:, 1:-1], data[sh.topk[:, :-1]]).item()
            assert mesh.kv_sent - before == (3 * row_bytes if rank < 3 else 0)
            before = mesh.kv_sent
            sh.topk = mx.array([[8170, 8191, -1]])
            tile, _ = sh.attention_tile(data, mx.array([[2]]), sh.topk)
            assert mx.array_equal(tile[:, 1:-1], data[sh.topk[:, :-1]]).item()
            assert mesh.kv_sent == before
        finally:
            for sock in mesh.socks.values():
                sock.close()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, range(4)))


def test_select_distributed_index_axis_and_empty_shard_ties(monkeypatch):
    """#27: split selector routes L20->query, short/long->key, wide->query, and handles empty shards & cross-rank ties."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    import mlx.core as mx
    from deepinfer_mac.batch import Mesh
    from deepinfer_mac.model.flash_indexer_mlx import (
        distributed_index_topk,
        run_flash_indexer,
        select_distributed_index_axis,
    )

    monkeypatch.setenv("DEEPINFER_INDEX_SHARD_AXIS", "auto")
    # Small batch long history -> key split
    ax_dec, _ = select_distributed_index_axis(1, [262144], 262144, 4, 512)
    assert ax_dec == "key"
    # Wide prefill with replicated keys -> query split
    ax_pre, _ = select_distributed_index_axis(256, list(range(1000, 1256)), 131072, 4, 512, keys_replicated=True)
    assert ax_pre == "query"
    # Non-replicated keys -> must pick key split
    ax_nr, _ = select_distributed_index_axis(256, [131072] * 256, 131072, 4, 512, keys_replicated=False)
    assert ax_nr == "key"
    # L20 candidate source -> query split (cannot key-shard dual output)
    ax_l20, _ = select_distributed_index_axis(64, [65536] * 64, 65536, 4, 512, is_candidate_source=True)
    assert ax_l20 == "query"
    monkeypatch.setenv("DEEPINFER_INDEX_SHARD_AXIS", "key")
    with pytest.raises(ValueError):
        select_distributed_index_axis(64, [65536] * 64, 65536, 4, 512, is_candidate_source=True)

    # Empty shards + non-uniform partition + exact cross-shard ties
    a = SimpleNamespace(index_n_heads=32, index_head_dim=128,
                        index_topk=16, candidate_block_size=8, candidate_topk_blocks=2048)
    attn = SimpleNamespace(a=a, uses_candidates=False, is_candidate_source=False)
    T = 100
    q = mx.ones((2, 32, 128), dtype=mx.bfloat16)
    w = mx.ones((2, 32), dtype=mx.bfloat16)
    k = mx.ones((T, 128), dtype=mx.bfloat16)  # all keys tied identically across all ranks!
    vis = mx.array([0, T], dtype=mx.int32)
    ref = run_flash_indexer(attn, q, w, vis, k, T, None)
    mx.eval(q, w, k, vis, ref)
    spans = [(0, 17), (17, 17), (17, 17), (17, 100)]  # two empty middle shards!

    def worker(rank):
        mesh = Mesh(rank, ["127.0.0.1"] * 4, 19649)
        try:
            lo, hi = spans[rank]
            got = distributed_index_topk(attn, q, w, vis, k[lo:hi], lo, mesh)
            assert mx.array_equal(got, ref).item()
        finally:
            for sock in mesh.socks.values():
                sock.close()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, range(4)))
