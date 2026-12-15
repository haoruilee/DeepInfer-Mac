"""Hardware Verification of Active-vs-Passive DVFS Control Law Inversion on M4 MacBook Air:
MiniMesh-Style GPU Keep-Warm Spin vs. Fanless Thermal-Slack Resting.

Tests BOTH physical regimes on the same 24 GB M4 MacBook Air:
  1. Sub-millisecond B=1 micro-burst regime (~1 ms active Metal burst after 20 ms idle wait, cool chassis):
     Reproduces MiniMesh's observation that macOS idle GPU governor downclocking adds ramp-up latency
     to ultra-short single-token bursts when thermal budget is not saturated.
  2. Multi-second wave-stage regime (~2.2 s active Metal compute burst + 1.6 s I/O-wait slack, u ≈ 0.58,
     sustained over 32 cycles):
     Verifies Corollary 1's inversion on fanless laptops (P_th < P_0): spinning dummy Metal work during
     I/O wait drives effective GPU thermal duty cycle u_eff -> 1.0, elevating chassis temperature /
     thermal throttling and degrading steady-state active compute throughput instead of improving it.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sys_telemetry as ST  # noqa: E402

OUT_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper" / "logs" / "keepwarm_vs_slack_m4.json"


def run_microburst_governor_regime(trials: int = 60, idle_s: float = 0.020) -> dict:
    """B=1 single-token-scale Metal burst (~0.8-1.2 ms) separated by 20 ms gaps."""
    print("=== Regime 1: Sub-ms Single-Token Micro-Burst Governor Test (Cool Chassis) ===", flush=True)
    x = mx.random.normal((8, 5120)).astype(mx.bfloat16) * 0.02
    w1 = mx.random.normal((5120, 4608)).astype(mx.bfloat16) * 0.02
    w2 = mx.random.normal((4608, 5120)).astype(mx.bfloat16) * 0.02
    spin_a = mx.random.normal((1024, 1024)).astype(mx.bfloat16) * 0.02
    spin_b = mx.random.normal((1024, 1024)).astype(mx.bfloat16) * 0.02
    mx.eval(x, w1, w2, spin_a, spin_b)

    def _micro_burst():
        h = (x @ w1) @ w2
        h = (h @ w1) @ w2
        mx.eval(h)

    res = {}
    for mode in ("idle_sleep_between_microbursts", "gpu_keep_warm_between_microbursts"):
        time.sleep(2.0)
        _micro_burst()
        dts_ms = []
        for i in range(trials + 5):
            if mode == "idle_sleep_between_microbursts":
                time.sleep(idle_s)
            else:
                t_end = time.perf_counter() + idle_s
                while time.perf_counter() < t_end:
                    s = spin_a @ spin_b
                    mx.eval(s)
            t0 = time.perf_counter()
            _micro_burst()
            dt_ms = (time.perf_counter() - t0) * 1e3
            if i >= 5:
                dts_ms.append(dt_ms)
        arr = np.array(dts_ms, dtype=np.float64)
        res[mode] = {
            "trials": trials,
            "gap_ms": round(idle_s * 1e3, 1),
            "mean_ms": round(float(arr.mean()), 3),
            "p50_ms": round(float(np.median(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
        }
        print(f"  [{mode}] mean={arr.mean():.3f}ms, p50={np.median(arr):.3f}ms, p95={np.percentile(arr,95):.3f}ms", flush=True)

    res["keep_warm_microburst_speedup_x"] = round(
        res["idle_sleep_between_microbursts"]["mean_ms"] / res["gpu_keep_warm_between_microbursts"]["mean_ms"], 3
    )
    x = w1 = w2 = spin_a = spin_b = None
    gc.collect()
    mx.clear_cache()
    return res


def run_sustained_fanless_stage_regime(cycles: int = 34, wait_s: float = 1.6) -> dict:
    """Multi-second B=2560 wave-stage Metal compute bursts (~2.3 s active) + 1.6 s wait window (u ≈ 0.59)."""
    print("=== Regime 2: Sustained Multi-Second Wave-Stage Regime on Fanless M4 MacBook Air ===", flush=True)
    get_thermal = ST._init_objc_thermal()
    m_rows, k_dim, n_dim = 2560, 5120, 4608
    n_gemms = 24
    flops_per_cycle = n_gemms * 2.0 * m_rows * k_dim * n_dim

    a_act = mx.random.normal((m_rows, k_dim)).astype(mx.bfloat16) * 0.02
    b_act = mx.random.normal((k_dim, n_dim)).astype(mx.bfloat16) * 0.02
    spin_a = mx.random.normal((2048, 2048)).astype(mx.bfloat16) * 0.02
    spin_b = mx.random.normal((2048, 2048)).astype(mx.bfloat16) * 0.02
    mx.eval(a_act, b_act, spin_a, spin_b)

    def _active_stage_work():
        acc = None
        for _ in range(n_gemms):
            c = a_act @ b_act
            acc = c if acc is None else (acc + c * 1e-4)
        mx.eval(acc)

    out = {}
    for idx_m, (mode, keep_warm) in enumerate((
        ("thermal_slack_rest", False),
        ("minimesh_gpu_keep_warm", True),
    )):
        cool_s = 40 if idx_m == 0 else 80
        print(f"  Cooling {cool_s}s before {mode}...", flush=True)
        time.sleep(cool_s)
        _active_stage_work()  # 1 compile/cache warmup

        snap_start = ST.sample(get_thermal)
        records = []
        for cyc in range(cycles):
            t0 = time.perf_counter()
            _active_stage_work()
            act_s = time.perf_counter() - t0
            tflops = (flops_per_cycle / act_s) / 1e12

            if keep_warm:
                t_end = time.perf_counter() + wait_s
                spin_iters = 0
                while time.perf_counter() < t_end:
                    s = spin_a @ spin_b
                    mx.eval(s)
                    spin_iters += 1
            else:
                spin_iters = 0
                time.sleep(wait_s)

            tel = ST.sample(get_thermal) if (cyc % 2 == 1 or cyc == 0 or cyc == cycles - 1) else {}
            records.append({
                "cycle": cyc,
                "active_s": round(act_s, 4),
                "active_tflops": round(tflops, 3),
                "spin_iters": spin_iters,
                "thermal_state": tel.get("thermal_state"),
                "chassis_temp_c": tel.get("chassis_temp_c"),
            })
            if (cyc + 1) % 8 == 0 or cyc == 0:
                print(f"    [{mode}] cycle {cyc+1:2d}/{cycles}: active={act_s:.3f}s ({tflops:.2f} TFLOP/s) "
                      f"temp={tel.get('chassis_temp_c')}C state={tel.get('thermal_state')}", flush=True)

        snap_end = ST.sample(get_thermal)
        first4 = np.array([r["active_s"] for r in records[:4]], dtype=np.float64)
        steady_half = np.array([r["active_s"] for r in records[cycles // 2 :]], dtype=np.float64)
        last8 = np.array([r["active_s"] for r in records[-8:]], dtype=np.float64)
        temps = [r["chassis_temp_c"] for r in records if r.get("chassis_temp_c") is not None]
        states = [r["thermal_state"] for r in records if r.get("thermal_state")]

        out[mode] = {
            "keep_warm": keep_warm,
            "cycles": cycles,
            "wait_window_s": wait_s,
            "flops_per_active_burst_tflop": round(flops_per_cycle / 1e12, 3),
            "first4_mean_active_s": round(float(first4.mean()), 4),
            "steady_second_half_mean_active_s": round(float(steady_half.mean()), 4),
            "last8_mean_active_s": round(float(last8.mean()), 4),
            "steady_second_half_tflops": round(float((flops_per_cycle / 1e12) / steady_half.mean()), 3),
            "last8_tflops": round(float((flops_per_cycle / 1e12) / last8.mean()), 3),
            "mean_duty_cycle_u": round(float(steady_half.mean() / (steady_half.mean() + wait_s)), 3),
            "temp_start_c": snap_start.get("chassis_temp_c"),
            "temp_end_c": snap_end.get("chassis_temp_c"),
            "temp_max_c": max(temps) if temps else None,
            "temp_delta_c": round((snap_end.get("chassis_temp_c") or 0.0) - (snap_start.get("chassis_temp_c") or 0.0), 2)
            if (snap_start.get("chassis_temp_c") is not None and snap_end.get("chassis_temp_c") is not None) else None,
            "nominal_pct": round(100.0 * sum(1 for s in states if s == "Nominal") / max(1, len(states)), 1),
            "fair_or_higher_pct": round(100.0 * sum(1 for s in states if s != "Nominal") / max(1, len(states)), 1),
            "trace": records,
        }

    sl_steady = out["thermal_slack_rest"]["steady_second_half_mean_active_s"]
    kw_steady = out["minimesh_gpu_keep_warm"]["steady_second_half_mean_active_s"]
    sl_last8 = out["thermal_slack_rest"]["last8_mean_active_s"]
    kw_last8 = out["minimesh_gpu_keep_warm"]["last8_mean_active_s"]
    out["comparison"] = {
        "keep_warm_steady_slowdown_pct": round(100.0 * (kw_steady / sl_steady - 1.0), 2),
        "keep_warm_last8_slowdown_pct": round(100.0 * (kw_last8 / sl_last8 - 1.0), 2),
        "thermal_slack_speedup_over_keep_warm_x": round(kw_steady / sl_steady, 3),
    }
    print(f"  ==> Steady-state active burst: thermal_slack={sl_steady:.3f}s vs keep_warm={kw_steady:.3f}s "
          f"(keep-warm slowdown: {out['comparison']['keep_warm_steady_slowdown_pct']:+.2f}%, "
          f"last-8: {out['comparison']['keep_warm_last8_slowdown_pct']:+.2f}%)", flush=True)
    return out


def main():
    t0 = time.perf_counter()
    micro = run_microburst_governor_regime()
    sustained = run_sustained_fanless_stage_regime()
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": "Apple M4 MacBook Air (24 GB, fanless chassis)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "regime1_subms_microburst_governor": micro,
        "regime2_sustained_fanless_stage": sustained,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved DVFS control-law verification to {OUT_PATH} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
