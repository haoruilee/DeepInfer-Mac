"""Confidence intervals without scipy: bootstrap over prompts for accuracies, Student t over repeated
runs (seeds) for throughput, and a paired bootstrap for A/B differences on the same prompts."""

from __future__ import annotations

import numpy as np

# two-sided 95% Student t critical values by degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def t95(df: int) -> float:
    if df <= 0:
        return float("nan")
    keys = sorted(T95)
    return T95[max(k for k in keys if k <= df)] if df < 30 else 1.96


def bootstrap_mean(values, n_boot: int = 2000, seed: int = 0) -> dict:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return {"mean": round(float(v.mean()), 4), "lo": round(float(np.percentile(bs, 2.5)), 4),
            "hi": round(float(np.percentile(bs, 97.5)), 4), "n": int(v.size)}


def paired_bootstrap(a, b, n_boot: int = 2000, seed: int = 0) -> dict:
    """mean(a - b) over paired items with a 95% bootstrap interval."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    out = bootstrap_mean(d, n_boot, seed)
    return {"mean_diff": out["mean"], "lo": out["lo"], "hi": out["hi"], "n": out["n"]}


def mean_t(values) -> dict:
    """Mean of repeated runs with a Student-t 95% half-width (None with fewer than two runs)."""
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return {"mean": None, "half": None, "n": 0}
    half = float(t95(v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None
    return {"mean": float(v.mean()), "half": half, "n": int(v.size)}


def ratio_t(num, den) -> dict:
    """Ratio of two arms' means with a delta-method 95% interval (independent repeats)."""
    a, b = mean_t(num), mean_t(den)
    if not a["mean"] or not b["mean"]:
        return {"ratio": None, "lo": None, "hi": None}
    r = a["mean"] / b["mean"]
    if a["half"] is None or b["half"] is None:
        return {"ratio": r, "lo": None, "hi": None}
    rel = np.sqrt((a["half"] / a["mean"]) ** 2 + (b["half"] / b["mean"]) ** 2)
    return {"ratio": r, "lo": r * (1 - rel), "hi": r * (1 + rel)}
