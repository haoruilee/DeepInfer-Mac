"""Scheme 2 large-scale structural ablations on the 40-layer `dim=5120` `dsv41-mac` (338 GiB) cluster:
  1. `SCHEME2_MODE=non_yoco_moe`: Disables YOCO cross-layer KV sharing across all layers `2..39` so
     every layer executes independent global KV compression, independent key indexing, independent
     per-layer KV storage, and 384-expert Top-6 MoE routing (emulating non-YOCO 700B-scale MoEs such
     as DeepSeek-V3-671B without modifying `deepinfer_mac/`).
  2. `SCHEME2_MODE=large_dense_ffn`: Disables dynamic MoE routing sparsity across all 40 layers,
     deterministically streaming a fixed `K_DENSE`-block (`16 x ~14.8 MB = ~237 MB/layer`, `9.48 GB/step`)
     dense SwiGLU FFN slab per layer under constrained unified-memory slab budgets (`(E, k) = (1, 1)`
     dense reduction of Proposition 2, emulating 405B-class out-of-core Dense Transformer streaming).
"""

from __future__ import annotations

from dataclasses import replace
import gc
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

from deepinfer_mac import LLM  # noqa: E402
from deepinfer_mac import batch as BT  # noqa: E402
from deepinfer_mac import pipeline as PL  # noqa: E402
from deepinfer_mac import scaling as SC  # noqa: E402
from deepinfer_mac.model.ops import act_quant  # noqa: E402
from deepinfer_mac.model.model import swiglu  # noqa: E402
from hw_profiler import HardwareProfiler  # noqa: E402
from prompts import equal_length_ids  # noqa: E402


def apply_non_yoco_independent_kv(model) -> None:
    """Upgrade every layer `>= first_src` to an independent KV + index source (zero YOCO KV sharing)."""
    a = model.a
    orig_sources = sorted(a.kv_source_layers)
    first_src = orig_sources[0]
    for i in range(first_src, len(model.layers)):
        at = model.layers[i].attn
        src_id = max(s for s in orig_sources if s <= i)
        src_at = model.layers[src_id].attn
        if not at.is_kv_source:
            at.c_wkv = src_at.c_wkv
            at.c_wgate = src_at.c_wgate
            at.c_norm = src_at.c_norm
            at.ratio = src_at.ratio
            at.is_kv_source = True
        for attr in ("i_wq_b", "i_weights_proj", "i_wk", "i_k_norm"):
            if getattr(at, attr, None) is None:
                setattr(at, attr, getattr(src_at, attr))
        at.is_index_source = True
        at.owns_index_k = True
        at.is_candidate_source = False
        at.uses_candidates = False
    ratios = list(a.compress_ratios)
    for i in range(first_src, len(model.layers)):
        if ratios[i] == 0:
            src_id = max(s for s in orig_sources if s <= i)
            ratios[i] = ratios[src_id]
    a.compress_ratios = tuple(ratios)
    a.kv_source_layers = tuple(range(first_src, len(model.layers)))
    a.index_source_layers = tuple(range(first_src, len(model.layers)))


def apply_large_dense_ffn_mode(model, k_dense: int = 16) -> None:
    """Replace sparse Top-6 MoE routing with deterministic `k_dense`-block Dense FFN streaming."""
    for blk in model.layers:
        ffn = blk.ffn
        ffn.topk = k_dense

        def _make_dense_rs(f_obj, kd: int):
            idx_base = mx.arange(kd, dtype=mx.uint32)[None, :]
            w_val = float(f_obj.a.route_scale) / float(kd)

            def _dense_route_shared(x, _bias):
                n_rows = x.shape[0]
                idx = mx.broadcast_to(idx_base, (n_rows, kd))
                w = mx.full((n_rows, kd), w_val, dtype=mx.float32)
                w1, w2, w3 = f_obj.shared
                xq = act_quant(x)
                y = w2(swiglu(w1(x), w3(x), f_obj.a.swiglu_limit).astype(x.dtype)).astype(mx.float32)
                return w, idx, xq, y

            return _dense_route_shared

        fn = _make_dense_rs(ffn, k_dense)
        ffn._route_shared = fn
        ffn._rs_c = fn


def main() -> None:
    rank = int(sys.argv[1])
    hosts = sys.argv[2].split(",")
    spec = sys.argv[3]
    rows, waves, steps = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])

    mode = os.environ.get("SCHEME2_MODE", "non_yoco_moe").strip().lower()
    assert mode in ("non_yoco_moe", "large_dense_ffn"), mode
    k_dense = int(os.environ.get("SCHEME2_K_DENSE", "16"))
    np_wave = int(os.environ.get("PROMPTS", "16"))
    affinity = os.environ.get("PIPE_AFFINITY", "0") == "1" and np_wave > 1 and waves > 1 and mode == "non_yoco_moe"
    distinct_waves = affinity or (os.environ.get("PIPE_DISTINCT_WAVES", "0") == "1" and np_wave > 1 and waves > 1)
    schedule = os.environ.get("PIPE_SCHEDULE", "wave").lower()
    cache_gb = float(os.environ.get("CACHE_GB", "4.0" if mode == "non_yoco_moe" else "1.5"))
    seed = int(os.environ.get("PIPE_SEED", "7"))

    llm = LLM(expert_cache_gb=cache_gb)
    if mode == "non_yoco_moe":
        apply_non_yoco_independent_kv(llm.model)
    else:
        apply_large_dense_ffn_mode(llm.model, k_dense=k_dense)

    if spec.startswith("auto"):
        amb = spec.split(":", 1)[1] if ":" in spec else "cold"
        kinds = ["m3" if h.endswith(".2") else ("m4_dev" if h.endswith(".3") else "m4") for h in hosts]
        nodes = [SC.preset_node(k, amb, f"r{i}-{k}") for i, k in enumerate(kinds)]
        if os.environ.get("SCHEME2_CAL_SSD", "0") == "1" and len(nodes) == 4:
            # W=1 calibrated per-node APFS random-preadv rates (.1 is at 94% SSD fill, 27 GiB free / 460 GiB)
            for idx_n, gbs_cal in ((0, 2.70), (1, 3.32), (2, 3.22)):
                nodes[idx_n] = replace(nodes[idx_n], ssd_gbs=gbs_cal)
        base_specs = SC.layers_from_checkpoint(llm.root)
        if mode == "large_dense_ffn":
            lay_specs = [
                SC.LayerSpec(ls.index, expert_bytes=k_dense * ls.expert_bytes, n_experts=1, top_k=1, has_engram=ls.has_engram)
                for ls in base_specs
            ]
            eff = float(rows)
            aff_red = 0.0
        else:
            lay_specs = base_specs
            eff = SC.effective_streams(np_wave, rows, steps * 0.7)
            aff_red = 0.17 if affinity else 0.0
        planned = SC.plan_thermal_io_stages(nodes, lay_specs, rows, eff, cache_gb, aff_red)
        spec = planned["spec"]
        if rank == 0:
            print(f"[scheme2:{mode}] auto stages ({amb}): {spec} -> predicted {planned['tok_s']:.1f} tok/s", flush=True)

    nl = len(llm.model.layers)
    stages = PL.parse_stages(spec, nl)
    lo_r, hi_r = stages[rank]
    keep_rings = range(lo_r, hi_r)
    mx.random.seed(seed)
    mesh = BT.Mesh(rank, hosts, port=int(os.environ.get("PIPE_PORT", "5620")))

    n_total_prompts = waves * np_wave if distinct_waves else np_wave
    prompt_list = equal_length_ids(llm, n_total_prompts)
    t0 = time.perf_counter()
    raw_states, logits_all, signatures = BT.prefill_equal_prompts(
        llm.model, prompt_list, keep_rings=keep_rings, want_logits=(rank == 0)
    )
    if mode == "non_yoco_moe":
        # Drop unowned layers' independent global KV states and disable cross-stage YOCO replication
        own_set = set(keep_rings)
        for st in raw_states:
            for lk in list(st.comp.keys()):
                if lk not in own_set:
                    del st.comp[lk]
        llm.model.a.kv_source_layers = ()
    prefill_s = time.perf_counter() - t0

    prefilled_first = []
    if rank == 0:
        for pi in range(n_total_prompts):
            lg = logits_all[pi : pi + 1]
            if distinct_waves:
                prefilled_first.append(
                    np.array(mx.random.categorical(mx.broadcast_to(lg, (rows // np_wave, lg.shape[-1])))).tolist()
                )
            else:
                if not prefilled_first:
                    prefilled_first = [[] for _ in range(waves)]
                for w in range(waves):
                    prefilled_first[w] += np.array(
                        mx.random.categorical(mx.broadcast_to(lg, (rows // np_wave, lg.shape[-1])))
                    ).tolist()
    del logits_all

    groups = None
    if distinct_waves:
        if affinity:
            if rank == 0:
                rbytes = [lay.expert_bytes for lay in SC.layers_from_checkpoint(llm.root)]
                groups = SC.group_waves_by_affinity(signatures, waves, rbytes)
                for r in mesh.peers:
                    mesh.send(r, [("groups", groups)])
            else:
                groups = mesh.recv(0)[0][1]
        else:
            groups = [list(range(w * np_wave, (w + 1) * np_wave)) for w in range(waves)]
        wave_prompt_idxs = list(groups)
        first = [[tok for i in g for tok in prefilled_first[i]] for g in groups] if rank == 0 else None
    else:
        wave_prompt_idxs = [list(range(np_wave)) for _ in range(waves)]
        first = prefilled_first if rank == 0 else None

    def _make_state(layers):
        idxs = wave_prompt_idxs.pop(0)
        parts = [BT.BatchState(llm.model, raw_states[i], rows // np_wave, steps + 2, layers=layers) for i in idxs]
        if distinct_waves:
            for i in idxs:
                raw_states[i] = None
        return BT.concat_states(parts)

    stage = PL.Stage(llm.model, None, mesh, stages, rows, waves, steps + 2, mx.random.categorical, make_state=_make_state)
    raw_states.clear()
    gc.collect()
    mx.clear_cache()

    st_dec0 = dict(llm.model.w.experts.stats)
    sent_dec0 = mesh.sent
    hw_prof = HardwareProfiler(interval_s=0.4).start()

    def on_step(r):
        print(
            f"[scheme2:{mode}] rank {rank} wave {r['wave']} tok {r['k']:2d}: layers {r['range'][0]}-{r['range'][1]-1} "
            f"stage {r['s']:5.2f}s idle {r['idle_s']:5.2f}s SSD {r['GB']:4.2f} GB wait {r['ssd_wait_s']:4.2f}s "
            f"peak {mx.get_peak_memory()/2**30:4.2f} GiB",
            flush=True,
        )

    if schedule == "flexgen":
        stage.run_flexgen(steps, first, on_step)
    else:
        stage.run(steps, first, on_step)

    hw_summary = hw_prof.stop()
    st_dec1 = dict(llm.model.w.experts.stats)
    r_hits = st_dec1.get("hits", 0) - st_dec0.get("hits", 0)
    p_hits = st_dec1.get("prefetch_hits", 0) - st_dec0.get("prefetch_hits", 0)
    d_miss = st_dec1.get("misses", 0) - st_dec0.get("misses", 0)
    tot_req = max(1, r_hits + p_hits + d_miss)
    dec_wire = max(0, mesh.sent - sent_dec0)

    half = stage.log[len(stage.log) // 2 :]
    out = {
        "scheme2_mode": mode,
        "k_dense": k_dense if mode == "large_dense_ffn" else None,
        "rank": rank,
        "host": hosts[rank],
        "hosts": hosts,
        "schedule": schedule,
        "stages_spec": spec,
        "layers": f"{stages[rank][0]}-{stages[rank][1] - 1}",
        "rows": rows,
        "waves": waves,
        "prompts_per_wave": np_wave,
        "steps": steps,
        "cache_gb": cache_gb,
        "crosswave_anchors": int(BT.CROSSWAVE_ANCHORS),
        "affinity": bool(affinity),
        "prefill_s": round(prefill_s, 3),
        "stage_s": round(float(np.mean([r["s"] for r in half])), 4),
        "idle_s": round(float(np.mean([r["idle_s"] for r in half])), 4),
        "GB_per_stage": round(float(np.mean([r["GB"] for r in half])), 4),
        "ssd_wait_s": round(float(np.mean([r["ssd_wait_s"] for r in half])), 4),
        "slab_hit_rate": round((r_hits + p_hits) / float(tot_req), 4),
        "store_breakdown": {
            "resident_hits": int(r_hits),
            "async_prefetch_hits": int(p_hits),
            "blocking_misses": int(d_miss),
            "resident_hit_pct": round(100.0 * r_hits / tot_req, 2),
            "async_prefetch_hit_pct": round(100.0 * p_hits / tot_req, 2),
            "blocking_miss_pct": round(100.0 * d_miss / tot_req, 2),
        },
        "tb4_network": {
            "decode_sent_mb": round(dec_wire / 1e6, 3),
            "wire_mb_per_wave": round((dec_wire / 1e6) / max(1, len(stage.log)), 3),
        },
        "peak_GB": round(float(mx.get_peak_memory() / (2**30)), 3),
        "compressor_GB": round(float(BT.compressor_gb()), 3),
        "hw_profile": hw_summary,
    }
    if stage.last:
        if schedule == "flexgen":
            by_step = sorted({k: ts for ts, _, k in stage.done_at}.items())
            ts_list = [ts for _, ts in by_step]
            out["tok_s_all"] = round(float((rows * waves) * (len(ts_list) - 1) / (ts_list[-1] - ts_list[0])), 2)
            h2_ts = ts_list[len(ts_list) // 2 :]
            out["tok_s_second_half"] = round(float((rows * waves) * (len(h2_ts) - 1) / (h2_ts[-1] - h2_ts[0])), 2)
        else:
            d = stage.done_at
            out["tok_s_all"] = round(float(rows * (len(d) - 1) / (d[-1][0] - d[0][0])), 2)
            h2 = d[len(d) // 2 :]
            out["tok_s_second_half"] = round(float(rows * (len(h2) - 1) / (h2[-1][0] - h2[0][0])), 2)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
