"""Unit tests of the analysis code the paper's numbers go through, on synthetic inputs.

  .venv/bin/python -m pytest -q experiments/tests/test_analysis.py
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "analysis"))
sys.path.insert(0, str(EXP / "model"))

import baselines  # noqa: E402
import divergence  # noqa: E402
import limits  # noqa: E402
import paired  # noqa: E402
import quality_cost  # noqa: E402
import same_tokens  # noqa: E402


# ------------------------------------------------------------------------------ paired.py


def _rows(group, cfg, values):
    return [{"tag": f"{group}_{cfg}_h{h}", "tok_s": v} for h, v in enumerate(values)]


def test_paired_ratio_and_noise():
    rows = (_rows("e4", "base", [10, 12, 9, 11]) + _rows("e4", "lru", [8.0, 9.6, 7.2, 8.8])
            + _rows("e4", "noisy", [11, 11, 9.5, 10]))
    res = paired.paired(rows, "base", "tok_s", paired.DEFAULT_RE)["e4"]
    assert res["base"]["n"] == 4
    assert res["lru"]["ratio"] == pytest.approx(0.8, rel=1e-9)
    assert res["lru"]["within_noise"] is False and res["lru"]["hi"] < 1
    assert res["noisy"]["within_noise"] is True


def test_paired_parses_groups_and_skips_groups_without_base():
    rows = (_rows("e6_dist_c30", "lru", [10, 10]) + _rows("e6_dist_c30", "cycle", [12, 13])
            + _rows("e6_sib16_c45", "cycle", [5, 5]))
    res = paired.paired(rows, "lru", "tok_s", paired.DEFAULT_RE)
    assert list(res) == ["e6_dist_c30"]
    assert res["e6_dist_c30"]["cycle"]["ratio"] == pytest.approx(np.sqrt(1.2 * 1.3))
    assert res["e6_dist_c30"]["cycle"]["pairs"] == 2


def test_paired_one_pair_has_no_interval():
    res = paired.paired(_rows("g", "base", [10]) + _rows("g", "x", [12]), "base", "tok_s", paired.DEFAULT_RE)["g"]
    assert res["x"]["lo"] is None and res["x"]["within_noise"] is None


# ------------------------------------------------------------------------------ limits.py


def test_limits_fits():
    args = Namespace(budget_gib=20.0, max_compressor_gb=0.5, max_swap_mb=256.0)
    ok = {"status": "ok", "peak_gib": 19.5, "compressor_gb": 0.1, "swap_mb": 10}
    assert limits.fits(ok, args)
    assert not limits.fits({**ok, "peak_gib": 20.5}, args)
    assert not limits.fits({**ok, "compressor_gb": 1.0}, args)
    assert not limits.fits({**ok, "swap_mb": 300}, args)
    assert not limits.fits({**ok, "status": "failed"}, args)
    assert limits.fits({"status": "ok", "prefill_peak_gib": 12, "prefill_compressor_gb": None}, args,
                       "prefill_peak_gib", "prefill_compressor_gb")


def test_limits_swap_growth_takes_the_worst_mac(tmp_path):
    (tmp_path / "e0_swap.tsv").write_text("t1\th0\t100\t150\nt1\th1\t0\t400\nt2\th0\tx\t5\nbad line\n")
    assert limits.swap_growth(tmp_path) == {"t1": 400.0}


# ------------------------------------------------------------------------------ same_tokens.py


def _agree(first, prefix_sd=0.0, rows=64, prefix=None):
    return {"rows": rows, "first_token": first, "mean_prefix_frac": first if prefix is None else prefix,
            "prefix_frac_sd": prefix_sd}


def test_floor_of_identical_repeats_allows_only_tol():
    chk = same_tokens.within_floor(_agree(0.98), _agree(1.0), tol=0.02)
    assert chk["first_token"]["ok"] and chk["first_token"]["allowed"] == pytest.approx(0.02)
    assert not same_tokens.within_floor(_agree(0.95), _agree(1.0), tol=0.02)["first_token"]["ok"]


def test_floor_allowance_grows_with_floor_noise():
    chk = same_tokens.within_floor(_agree(0.85, 0.3), _agree(0.9, 0.3), tol=0.02)
    assert chk["first_token"]["allowed"] == pytest.approx(2 * np.sqrt(2 * 0.9 * 0.1 / 64), rel=1e-3)
    assert all(c["ok"] for c in chk.values())
    assert not same_tokens.within_floor(_agree(0.6, 0.3), _agree(0.9, 0.3), tol=0.02)["first_token"]["ok"]


def test_agreement_counts_prefixes():
    a = {("q", 0): np.array([1, 2, 3, 4]), ("r", 0): np.array([5, 6, 7, 8])}
    b = {("q", 0): np.array([1, 2, 3, 4]), ("r", 0): np.array([5, 6, 0, 0]), ("s", 0): np.array([1])}
    g = same_tokens.agreement(a, b)
    assert g["rows"] == 2 and g["only_b"] == 1
    assert g["first_token"] == 1.0 and g["identical_rows"] == 0.5
    assert g["mean_prefix_frac"] == pytest.approx((1.0 + 0.5) / 2)


# ------------------------------------------------------------------------------ quality_cost.py


def _e3_run(res: Path, tag: str, host: int, t0: float, prefill_s: float, decode_s: float, rows=64, steps=767):
    d = res / tag / f"h{host}"
    d.mkdir(parents=True)
    js = {"mode": "single", "rows": rows, "prompts": rows, "steps": steps, "prefill_s": prefill_s,
          "decode_s": decode_s, "wall_decode": [t0 + prefill_s, t0 + prefill_s + decode_s], "board_watts": 20.0}
    (d / f"single_h{host}.log").write_text(f"LLM loaded in 10.0s\nprefilled 64/64\n{json.dumps(js)}\n")
    iso = lambda t: __import__("datetime").datetime.fromtimestamp(t).isoformat(timespec="seconds")  # noqa: E731
    (res / tag / "manifest.json").write_text(json.dumps({"arm": "single", "status": "ok", "started": iso(t0 - 10),
                                                         "ended": iso(t0 + prefill_s + decode_s + 5)}))


def _score(res: Path, diff: float):
    by = {"gsm8k": {"prompts": 100, "mean@1": {"mean": 0.9, "lo": 0.84, "hi": 0.95}, "finish_rate": 0.97, "mean_tokens": 300},
          "mmlu_pro": {"prompts": 300, "mean@1": {"mean": 0.7, "lo": 0.65, "hi": 0.75}, "finish_rate": 0.9, "mean_tokens": 500}}
    vs = {ds: {"prompts": v["prompts"], "ours": v["mean@1"]["mean"], "ref": v["mean@1"]["mean"] - diff,
               "diff_ours_minus_ref": {"mean_diff": diff, "lo": diff - 0.01, "hi": diff + 0.01}, "same_answer_rate": 0.8}
          for ds, v in by.items()}
    (res / "e3_base.score.json").write_text(json.dumps({"by_dataset": by, "vs_ref": vs, "useful_token_fraction": 0.5}))
    (res / "e3_base.score_rows.jsonl").write_text("".join(json.dumps({"n_tokens": 100}) + "\n" for _ in range(400)))


@pytest.mark.parametrize("diff,triggered", [(-0.05, True), (-0.01, False)])
def test_quality_cost(tmp_path, diff, triggered):
    t = 1_800_000_000.0
    _e3_run(tmp_path, "e3_base_r0_h0", 0, t, 100, 1000)
    _e3_run(tmp_path, "e3_base_r0_h1", 1, t, 120, 1100)
    _e3_run(tmp_path, "e3_base_r1_h0", 0, t + 2000, 100, 900)
    _score(tmp_path, diff)
    c = quality_cost.cost(tmp_path, "base")
    assert c["runs"] == 3 and c["rounds"] == 2 and c["prompts"] == 192
    assert c["makespan_busy_h"] == pytest.approx((10 + 120 + 1100 + 10 + 100 + 900) / 3600, abs=1e-3)
    assert c["makespan_wall_h"] == pytest.approx((2000 + 1000 + 5 + 10) / 3600, abs=1e-3)
    assert c["decoded_tokens"] == 3 * 64 * 768
    assert c["j_per_decoded_token"] == pytest.approx(20 * 3000 / (3 * 64 * 768), abs=1e-4)
    assert c["energy_kwh"] == pytest.approx(20 * (3000 + 320) / 3.6e6, abs=1e-4)
    assert c["useful_tokens"] == 40000
    assert c["accuracy_micro"] == pytest.approx((0.9 * 100 + 0.7 * 300) / 400)
    assert c["K3"]["triggered"] is triggered
    assert c["K3"]["datasets_significantly_worse"] == (["gsm8k", "mmlu_pro"] if triggered else [])


# ------------------------------------------------------------------------------ baselines.py (E5 head to head)


def _h2h_dir(res: Path, tag: str, **man) -> Path:
    d = res / tag
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps(man))
    return d


def _dump(path: Path, meta: dict, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def test_head_to_head(tmp_path):
    (tmp_path / "e5_engines.json").write_text(json.dumps({"mac_price_usd": 1500, "engines": [
        {"name": "ds4_air", "host": 2}, {"name": "ds4_128g", "ssh": "u@m", "price_usd": 5000}]}))
    meta = {"group_rows": 1, "wave_prompt_ids": [list(range(8))]}

    d = _h2h_dir(tmp_path, "e5_h2h_ours_b8", arm="single", status="ok")
    js = {"mode": "single", "rows": 8, "steps": 3, "prefill_s": 10.0, "decode_s": 30.0, "board_watts": 20.0}
    (d / "h2").mkdir()
    (d / "h2" / "single_h2.log").write_text(json.dumps(js) + "\n")
    tokens = np.full((1, 3, 8), 7, dtype=np.int32)
    tokens[0, 0, 0] = 1  # row 0 stops at its second token
    _dump(d / "h2" / "tokens_h2.r0.npz", meta, first=np.full((1, 8), 5, dtype=np.int32), tokens=tokens)

    d = _h2h_dir(tmp_path, "e5_h2h_pp_c8", arm="pp", status="ok")
    for r, h in ((0, "h0"), (1, "h1")):
        o = {"rank": r, "hosts": ["a", "b"], "rows": 4, "waves": 2, "steps": 3, "prefill_s": 5.0 + r,
             "wall_decode": [100.0 + r, 120.0 + r]}
        (d / h).mkdir()
        (d / h / f"pipe_o0_r{r}.log").write_text(json.dumps(o) + "\n")
    pm = {"group_rows": 1, "wave_prompt_ids": [[0, 1, 2, 3], [4, 5, 6, 7]]}
    _dump(d / "h0" / "tokens_o0.r0.npz", pm, first=np.full((2, 4), 5, dtype=np.int32))
    _dump(d / "h1" / "tokens_o0.r1.npz", pm, tokens=np.full((2, 3, 4), 7, dtype=np.int32))

    d = _h2h_dir(tmp_path, "e5_h2h_ds4_air_c8", arm="baseline", status="ok", server_host="2")
    (d / "h2").mkdir()
    (d / "h2" / "gen_ds4_air.summary.json").write_text(json.dumps({
        "engine": "ds4_air", "backend": "openai", "concurrency": 8, "sequences": 8, "wall_s": 100.0, "gen_tokens": 1000,
        "tok_s": 10.0, "decode_tok_s_median": 1.5, "ttft_median_s": 4.0, "j_per_token": 2.0, "token_count": "backend"}))

    d = _h2h_dir(tmp_path, "e5_h2h_ds4_128g_c1", arm="baseline", status="failed", error="server did not come up")
    (d / "server.log").write_text("loading\nerror: not enough memory\n")

    for tag, js in (("e5_h2h_ours_b16", {"engine": "ours_batch", "backend": "ours_batch", "concurrency": 16, "sequences": 16,
                                         "samples": 1, "temperature": 0.0, "wall_s": 50.0, "gen_tokens": 900, "tok_s": 18.0}),
                    ("e5_h2hs_ours_r64", {"engine": "ours_batch", "backend": "ours_batch", "concurrency": 64, "sequences": 64,
                                          "samples": 16, "temperature": 0.6, "wall_s": 40.0, "gen_tokens": 4000, "tok_s": 100.0}),
                    ("e5_h2hs_ds4_air_c8", {"engine": "ds4_air", "backend": "openai", "concurrency": 8, "sequences": 9,
                                            "samples": 16, "temperature": 0.6, "wall_s": 90.0, "gen_tokens": 180, "tok_s": 2.0})):
        d = _h2h_dir(tmp_path, tag, arm="baseline", status="ok")
        (d / "h2").mkdir()
        (d / "h2" / f"gen_{js['engine']}.summary.json").write_text(json.dumps(js))

    sampling = baselines.head_to_head(tmp_path, "e5_h2hs_")
    assert [(r["system"], r["arm"], r["concurrency"], r["samples"]) for r in sampling] == [
        ("ours", "batch", 64, 16), ("ds4_air", "server", 8, 16)]
    assert sampling[0]["price_usd"] == 1500 and sampling[0]["tok_s_per_kusd"] == pytest.approx(100 / 1.5, abs=1e-3)

    rows = {r["run"]: r for r in baselines.head_to_head(tmp_path)}
    assert not any(k.startswith("e5_h2hs_") for k in rows)
    b16 = rows["e5_h2h_ours_b16"]
    assert b16["system"] == "ours" and b16["arm"] == "batch" and b16["tok_s"] == 18.0 and b16["price_usd"] == 1500
    b8 = rows["e5_h2h_ours_b8"]
    assert b8["tokens"] == 2 + 7 * 4 and b8["wall_s"] == 40.0
    assert b8["tok_s"] == pytest.approx(30 / 40, abs=1e-3) and b8["tok_s_fixed_budget"] == pytest.approx(32 / 40, abs=1e-3)
    assert b8["request_tok_s"] == pytest.approx(0.1) and b8["ttft_s"] == 10.0
    assert b8["j_per_token"] == pytest.approx(20 * 40 / 30, abs=1e-3)
    assert b8["price_usd"] == 1500 and b8["tok_s_per_kusd"] == pytest.approx(0.5, abs=1e-3)
    pp = rows["e5_h2h_pp_c8"]
    assert pp["macs"] == 2 and pp["concurrency"] == 8 and pp["tokens"] == 32
    assert pp["wall_s"] == pytest.approx(6 + 21) and pp["request_tok_s"] == pytest.approx(3 / 21, abs=1e-3)
    assert pp["price_usd"] == 3000
    air = rows["e5_h2h_ds4_air_c8"]
    assert air["system"] == "ds4_air" and air["arm"] == "server" and air["tok_s"] == 10.0 and air["price_usd"] == 1500
    bad = rows["e5_h2h_ds4_128g_c1"]
    assert bad["system"] == "ds4_128g" and bad["error"] == "server did not come up" and "not enough memory" in bad["log"]
    assert list(rows)[:2] == ["e5_h2h_ours_b8", "e5_h2h_ours_b16"]  # ours first, one Mac before the cluster


# ------------------------------------------------------------------------------ divergence.py


def test_contexts_count_distinct_prefixes():
    a = [[7, 2, 3], [7, 2, 4], [7, 5, 6], [7, 5, 6]]
    b = [[1, 1], [1, 1]]  # a second prompt, stopped after 2 tokens
    assert divergence.contexts_per_step([a], 3) == [1.0, 2.0, 3.0]
    assert divergence.contexts_per_step([a, b], 3) == [1.0, 1.5, 3.0]


def test_lam_fit_recovers_the_heaps_form():
    S, lam = 1024, 0.93
    D = [S ** (1 - lam ** t) for t in range(1, 33)]
    assert divergence.fit_lam(D, S) == pytest.approx(lam, rel=1e-9)


# ------------------------------------------------------------------------------ working_set.py


@pytest.fixture(scope="module")
def model():
    import working_set as WS

    e = json.loads((WS.HERE / "existing_fit.json").read_text())
    pr = WS.Params.from_dict(e["fits"][e["chosen"]]["params"])
    return WS, pr, WS.load_popularity(None, pr.beta)


CASES = [("single", 256, 1), ("dp", 1024, 4), ("pp", 1024, 4), ("hybrid", 1024, 4), ("dp", 1024, 16), ("pp", 64, 1)]


@pytest.mark.parametrize("arm,C,sib", CASES)
def test_unit_host_speed_changes_nothing(model, arm, C, sib):
    WS, pr, pop = model
    a = WS.predict(pr, pop, arm, C, sib, 4, 4.0, 64)
    b = WS.predict(replace(pr, host_speed=(1.0, 1.0, 1.0, 1.0)), pop, arm, C, sib, 4, 4.0, 64)
    for k in ("tok_s", "tpot_s", "read_mb_tok", "makespan_s"):
        assert a[k] == pytest.approx(b[k], rel=1e-12), k


def test_siblings_drift_toward_distinct_contexts(model):
    WS, pr, pop = model
    early = WS.predict(pr, pop, "single", 1024, 1024, 1, 4.0, 256, window=(1, 8))
    late = WS.predict(pr, pop, "single", 1024, 1024, 1, 4.0, 256)
    apart = WS.predict(pr, pop, "single", 1024, 1024, 1, 4.0, 256, contexts_per_step=[1024.0] * 256)
    distinct = WS.predict(pr, pop, "single", 1024, 1, 1, 4.0, 256, window=(1, 8))
    assert early["read_mb_tok"] < late["read_mb_tok"] <= apart["read_mb_tok"] * (1 + 1e-9) < distinct["read_mb_tok"]
    assert early["tok_s"] > late["tok_s"]
    assert WS.predict(pr, pop, "single", 1024, 1, 1, 4.0, 256)["read_mb_tok"] == pytest.approx(distinct["read_mb_tok"], rel=1e-12)


def test_kv_state_matches_the_cli_run(model):
    WS, pr, _ = model
    ALL = tuple(range(40))
    # paper/logs/batch_cli_1024x32_m4: 1024 rows, KV for a 22-token prompt + 32 tokens + 4 positions -> 2.853 GiB
    assert 1024 * WS.kv_mib(ALL, 58) / 1024 == pytest.approx(2.853, rel=0.01)
    last = tuple(range(30, 40))  # owns no KV source but keeps a replica of layer 20's (ratio 1: one group per position)
    assert (WS.kv_mib(last, 1000) - WS.kv_mib(last, 0)) * 2**20 == pytest.approx(1000 * WS.GROUP_BYTES)
    for layers, W in ((ALL, 1), (last, 4)):
        b = WS.max_rows(pr, layers, W, 4.0, 1068)
        assert WS.memory_gib(pr, layers, W * b, b, 4.0, 1068) <= pr.budget_gib < WS.memory_gib(pr, layers, W * (b + 1), b + 1, 4.0, 1068)


def _slow(i, f=1.3):
    return tuple(f if h == i else 1.0 for h in range(4))


def test_slow_replica_costs_its_share(model):
    WS, pr, pop = model
    a = WS.predict(pr, pop, "dp", 1024, 1, 4, 4.0, 64)["tok_s"]
    b = WS.predict(replace(pr, host_speed=_slow(1)), pop, "dp", 1024, 1, 4, 4.0, 64)["tok_s"]
    assert a * (3 + 1 / 1.3) / 4 * (1 - 1e-9) <= b < a


@pytest.mark.parametrize("arm,stages", [("pp", [(0, 10), (10, 20), (20, 30), (30, 40)]), ("hybrid", [(0, 20), (20, 40)])])
def test_slow_stage_costs_only_at_the_bottleneck(model, arm, stages):
    WS, pr, pop = model
    st = [tuple(range(*s)) for s in stages]
    a = WS.predict(pr, pop, arm, 1024, 1, 4, 4.0, 64, stages=st)
    worst = int(np.argmax(a["stage_s"]))
    slack = min(a["stage_s"]) / max(a["stage_s"])
    best = int(np.argmin(a["stage_s"]))
    b = WS.predict(replace(pr, host_speed=_slow(worst)), pop, arm, 1024, 1, 4, 4.0, 64, stages=st)
    assert a["tok_s"] / 1.3 * (1 - 1e-9) <= b["tok_s"] < a["tok_s"]
    if slack < 1 / 1.05:  # the fastest stage can slow down halfway to the slowest one's time and stay off the critical path
        c = WS.predict(replace(pr, host_speed=_slow(best, 1 + 0.5 * (1 / slack - 1))), pop, arm, 1024, 1, 4, 4.0, 64, stages=st)
        assert c["tok_s"] == pytest.approx(a["tok_s"], rel=1e-6)
