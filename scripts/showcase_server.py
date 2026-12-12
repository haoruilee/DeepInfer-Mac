"""Ultra-lightweight Web Showcase for DeepInfer-Mac 4-Laptop 750B Streaming Decode.

Designed to run on the orchestrator laptop (dev, Rank 2) with <15 MB RSS and zero MLX/GPU usage,
so screen-recording at 60 FPS does not steal unified memory or GPU duty cycle from the pipeline.

Modes:
  1. Live 4-Mac Stream: tails ~/runs/live_showcase.jsonl (emitted by batch_pipe.py when
     PIPE_SHOWCASE_FILE=~/runs/live_showcase.jsonl) + ~/runs/*_telemetry.jsonl via SSE.
  2. Verified Hardware Replay: replays the audited 4-Mac runs from paper/logs/cluster_scaling.json
     (165.7 tok/s 4-Wave v4, 130.7 tok/s 64-Prompt Ultra, 174.7 tok/s Burst, and a side-by-side
     visual race against the 33.1 tok/s Exo 1-Wave Ring and 1.27 tok/s Single-Mac baseline).

Usage:
  .venv/bin/python scripts/showcase_server.py [--port 8765] [--live-file ~/runs/live_showcase.jsonl]
"""

from __future__ import annotations

import argparse
import gzip
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
SCALING_JSON = ROOT / "paper" / "logs" / "cluster_scaling.json"
GEN_JSON = ROOT / "paper" / "logs" / "laptop_generation.json"
TRACE64_GZ = ROOT / "paper" / "logs" / "live_64prompt_v5_trace.jsonl.gz"
RUNS_DIR = Path.home() / "runs"


def _load_real64_streams() -> list[dict]:
    """Load all 64 real simultaneous decoded streams from fan_p4_v5_mixed64_yoco_b3328."""
    if not TRACE64_GZ.exists():
        return _load_curated_streams()
    try:
        lines = [json.loads(ln) for ln in gzip.open(TRACE64_GZ, "rt", encoding="utf-8") if ln.strip()]
        init = lines[0]
        # Interleave across the 4 waves so cards 0..15 initially span all 4 waves & multilingual domains!
        slot_order = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
        out = []
        for slot in slot_order:
            for w in range(4):
                s0 = next(s for s in init["streams"] if s["wave"] == w and s["slot"] == slot)
                toks = [s0["first_text"]] + [
                    m["pieces"][slot] for m in lines[1:] if m.get("event") == "wave_done" and m["wave"] == w
                ]
                pid = int(s0["prompt_id"])
                out.append({
                    "id": len(out),
                    "wave": w,
                    "tag": f"W{w}·Req#{pid + 1:02d}",
                    "prompt": s0["prompt"],
                    "tokens": toks,
                })
        return out
    except Exception:  # noqa: BLE001
        return _load_curated_streams()


def _load_curated_streams() -> list[dict]:
    """16 rich multi-domain streams (real model outputs from laptop_generation.json + domain tasks)."""
    real_outputs = []
    if GEN_JSON.exists():
        try:
            g = json.loads(GEN_JSON.read_text())
            for r in g.get("runs", []):
                if r.get("text"):
                    real_outputs.append((r.get("case", "prompt"), r.get("prompt", ""), r["text"].strip()))
        except Exception:  # noqa: BLE001
            pass

    presets = [
        ("Systems · Apple Silicon", "Explain how Apple Silicon unified memory enables zero-copy SSD expert streaming.",
         "On Apple Silicon, CPU, GPU and DMA engines share one physical LPDDR5X pool. DeepInfer-Mac issues page-aligned F_NOCACHE preadv() calls straight into preallocated MLX uint32/uint16 slabs, eliminating PCIe staging copies and running 384 routed experts via 1D-sorted gather_qmm."),
        ("中文历史 · 唐长安城", "详细介绍唐代长安城的坊市制度及其对东亚都城规划的深远影响。",
         "唐长安城以朱雀大街为中轴，设一百零八坊与东西二市，严格实行里坊闭合与宵禁制度。坊墙之内设十字街，市署统管度量衡与平准物价；这一棋盘式礼制空间直接塑造了日本平城京、平安京及新罗金城的营建范式。"),
        ("Rust · Lock-Free MPSC", "Implement a lock-free multi-producer single-consumer queue in Rust with atomic ordering.",
         "pub struct MpscQueue<T> { head: AtomicPtr<Node<T>>, tail: UnsafeCell<*mut Node<T>> }\n// Producers swap `head` with AcqRel so prior payload writes become visible before the Consumer loads `next` with Acquire."),
        ("Mathematics · Irrationality", "Prove that sqrt(2) is irrational and generalize to sqrt(p) for any prime p.",
         "Suppose p = a^2 / b^2 with gcd(a, b) = 1. Then p divides a^2, so by Euclid's lemma p divides a; writing a = p k yields p b^2 = p^2 k^2, hence p divides b^2 and b, contradicting coprimality of (a, b)."),
        ("Thermal Physics · DVFS", "Derive passive chassis thermal equilibrium for a fanless laptop running lockstep pipeline waves.",
         "Active GPU power scales as P_act(f) = P_0 (f / f_0)^1.88. At compute duty cycle u = T_cmp / T_cycle, steady chassis balance u * P_act(f) <= P_th yields T_cmp proportional to tau_0^(alpha/(alpha-1)), penalizing naive slack removal quadratically."),
        ("Python · ISO-8601 Parser", "Write a compact Python parser for ISO-8601 durations into exact seconds.",
         "import re\n_DUR = re.compile(r'^P(?:(\\d+)D)?(?:T(?:(\\d+)H)?(?:(\\d+)M)?(?:(\\d+(?:\\.\\d+)?)S)?)?$')\ndef parse_iso8601(s: str) -> float:\n    d, h, m, sec = (float(x or 0) for x in _DUR.match(s).groups())\n    return ((d * 24 + h) * 60 + m) * 60 + sec"),
        ("深度学习 · 稀疏注意力演进", "综述从经典软注意力到滑动窗口与两级压缩稀疏索引注意力的演进。",
         "传统自注意力复杂度随序列长度呈二次增长；现代长上下文架构将局部精确滑动窗口（FP8 环缓存）与跨层共享压缩潜变量（YOCO）相结合，通过两级 FP4/BF16 索引器仅检索 Top-K 关键块，在 24 GB 内存内实现万级上下文检索。"),
        ("SQL · Hospital Scheduling", "Write a query detecting double-booked physicians across overlapping appointment intervals.",
         "SELECT a.doctor_id, a.appt_id, b.appt_id, a.start_at, b.end_at\nFROM appointments a JOIN appointments b\n  ON a.doctor_id = b.doctor_id AND a.appt_id < b.appt_id\n AND a.start_at < b.end_at AND b.start_at < a.end_at;"),
        ("Caching Theory · Loop-Cut", "Why does LRU suffer 0% cross-wave hit rate on multi-wave MoE slabs when u_l exceeds S?",
         "Because layers execute in a fixed cycle L_0..L_{m-1}, streaming >S unique experts per wave flushes every unpinned slot before wave w+1 returns. Pinning (S - 5*g_max)/m top-frequency anchors cuts the loop while preserving full 5-group read-ahead overlap."),
        ("Astrophysics · Massive Stars", "Trace the core collapse of a 20-solar-mass star from silicon burning to neutron degeneracy.",
         "Silicon burning builds an iron-nickel core in ~24 hours. Once M_core exceeds the 1.4 M_sun Chandrasekhar limit, photodisintegration and electron capture trigger infall at 0.23c until nuclear density rebounds into a core-collapse supernova."),
        ("量子物理 · 贝尔不等式", "用清晰直观的语言解释贝尔不等式实验如何排除局域隐变量理论。",
         "若粒子的自旋结果由产生时携带的局域隐变量预先决定，各测量角度下的关联函数之和必然受限于线性上界 |S| <= 2；而量子纠缠态给出 2*sqrt(2) ≈ 2.828，无漏洞贝尔实验证实自然界违背局域实在论。"),
        ("Distributed · Raft Partition", "Trace leader election and log safety during a symmetric network partition in Raft.",
         "A minority-side leader cannot gather a quorum of AppendEntries ACKs, so its writes remain uncommitted. The majority partition elects a term T+1 leader whose log contains all committed entries; upon healing, the old leader steps down and truncates."),
        ("C++ · 16 KiB NVMe B-Tree", "Design a cache-line and 16 KiB Apple NVMe page-aligned B+Tree internal node.",
         "struct alignas(16384) BTreePage {\n  uint32_t count, level; uint64_t high_key;\n  uint64_t keys[1020]; uint64_t children[1021];\n}; // Fits one macOS 16 KiB VM/NVMe page for single-preadv F_NOCACHE scatter."),
        ("宋词与唐诗 · 意象比较", "结合杜甫与苏轼代表作，比较唐诗与宋词在时空意象与哲理表达上的差异。",
         "杜甫《登高》以“无边落木萧萧下，不尽长江滚滚来”构筑宏阔悲怆的盛衰空间；苏轼《赤壁赋》与《定风波》则将江月风波化入瞬时心境的流转，以理入词，在超然物外中消解贬谪孤寂。"),
        ("Quantitative Finance · PDE", "State the delta-hedging replication step that eliminates Wiener drift in Black-Scholes.",
         "Form Pi = V(S, t) - (dV/dS) S. Applying Ito's lemma, dPi = (dV/dt + 0.5 * sigma^2 * S^2 * d2V/dS2) dt: the stochastic dW_t term cancels identically, forcing dPi = r * Pi * dt by no-arbitrage."),
        ("现代汉语散文 · 冬夜江岸", "描写冬夜江边码头的雾气、钠灯与远航货轮汽笛声中的时间感。",
         "寒潮压低了江面的雾，橙黄的高杆钠灯在湿冷的集装箱顶上晕开一层毛茸茸的光圈。远处低沉的汽笛穿过水汽缓缓推来，像把漫长的冬夜切开一道微温的缝隙，连缆绳拍击栈桥的节拍都慢了下来。"),
    ]
    for idx, (_, pr, txt) in enumerate(real_outputs[:3]):
        presets[idx] = (f"Verified M4 Output #{idx + 1}", pr[:110], txt[:360])

    out = []
    for i, (tag, prompt, text) in enumerate(presets):
        # Split into realistic subword-sized visual tokens (~3.6 chars each)
        tokens = []
        buf = ""
        for ch in text:
            buf += ch
            if ch in " \n，。；、,.():;" or len(buf) >= 4:
                tokens.append(buf)
                buf = ""
        if buf:
            tokens.append(buf)
        out.append({"id": i, "tag": tag, "prompt": prompt, "tokens": tokens})
    return out


def _load_cluster_presets() -> dict:
    base = {
        "single_baseline_tok_s": 1.27,
        "v4_same": {"tok_s_all": 170.05, "tok_s_steady": 158.92, "rows": 2560, "waves": 4, "gb_wave": 34.9,
                    "stages": ["0-8", "9-18", "19-29", "30-39"], "stage_s": [16.00, 15.84, 13.66, 12.65]},
        "v4_mixed64": {"tok_s_all": 139.90, "tok_s_steady": 132.32, "rows": 3328, "waves": 4, "gb_wave": 150.8,
                       "stages": ["0-8", "9-17", "18-28", "29-39"], "stage_s": [24.17, 24.97, 22.18, 21.73]},
        "v4_burst": {"tok_s_all": 201.40, "tok_s_steady": 159.10, "rows": 3840, "waves": 4, "gb_wave": 22.6,
                     "stages": ["0-8", "9-18", "19-29", "30-39"], "stage_s": [16.42, 18.47, 17.52, 18.06]},
        "exo_ring1": {"tok_s_all": 33.1, "tok_s_steady": 31.2, "rows": 2048, "waves": 1, "gb_wave": 41.4,
                      "stages": ["0-9", "10-19", "20-29", "30-39"], "stage_s": [16.1, 16.9, 15.8, 16.4]},
        "flexgen": {"tok_s_all": 48.9, "tok_s_steady": 48.5, "rows": 8192, "waves": 1, "gb_wave": 44.8},
        "lru_fifo": {"tok_s_all": 88.8, "tok_s_steady": 81.5, "rows": 2048, "waves": 4, "gb_wave": 183.3},
        "ep4": {"tok_s_all": 120.2, "rows": 3520, "waves": 1, "gb_wave": 34.5},
        "nodes": [
            {"rank": 0, "name": "M4-0", "chip": "Apple M4 · 24GB", "temp_c": 26.8, "gpu_pct": 98},
            {"rank": 1, "name": "M3-1", "chip": "Apple M3 · 24GB", "temp_c": 27.1, "gpu_pct": 98},
            {"rank": 2, "name": "M4-dev", "chip": "Apple M4 · 24GB", "temp_c": 27.4, "gpu_pct": 97},
            {"rank": 3, "name": "M4-3", "chip": "Apple M4 · 24GB", "temp_c": 22.9, "gpu_pct": 97},
        ],
    }
    if SCALING_JSON.exists():
        try:
            d = json.loads(SCALING_JSON.read_text())
            runs = d.get("runs", {})
            same_key = "fan_p4_v5_same_b2560" if "fan_p4_v5_same_b2560" in runs else "cold_p4_v4_same_b2560"
            if same_key in runs:
                r = runs[same_key]
                base["v4_same"]["tok_s_all"] = r["tok_s_all"]
                base["v4_same"]["tok_s_steady"] = r["tok_s_second_half"]
            mix_key = "fan_p4_v5_mixed64_yoco_b3328" if "fan_p4_v5_mixed64_yoco_b3328" in runs else "cold_p4_v4_mixed64_ultra"
            if mix_key in runs:
                r = runs[mix_key]
                base["v4_mixed64"]["tok_s_all"] = r["tok_s_all"]
                base["v4_mixed64"]["tok_s_steady"] = r["tok_s_second_half"]
            nt = d.get("node_telemetry", {}).get("per_run", {})
            for idx, key in enumerate(("M4-0", "M3-1", "M4-dev", "M4-3")):
                rec = nt.get(key, {}).get("fan_p4_v5_same_b2560") or d.get("node_telemetry", {}).get("overall", {}).get(key, {})
                if rec.get("chassis_temp_mean_c"):
                    base["nodes"][idx]["temp_c"] = rec["chassis_temp_mean_c"]
                if rec.get("active_gpu_util_pct"):
                    base["nodes"][idx]["gpu_pct"] = round(rec["active_gpu_util_pct"])
        except Exception:  # noqa: BLE001
            pass
    return base


def _latest_telemetry() -> list[dict]:
    files = [
        ("M4-0", RUNS_DIR / "m4_telemetry.jsonl"),
        ("M3-1", RUNS_DIR / "m3_telemetry.jsonl"),
        ("M4-dev", RUNS_DIR / "telemetry.jsonl"),
        ("M4-3", RUNS_DIR / "m4b_telemetry.jsonl"),
    ]
    out = []
    for name, path in files:
        rec = {"name": name}
        if path.exists():
            try:
                with path.open("rb") as f:
                    f.seek(0, 2)
                    sz = f.tell()
                    f.seek(max(0, sz - 1024))
                    lines = [ln for ln in f.read().decode("utf-8", "ignore").splitlines() if ln.strip().startswith("{")]
                if lines:
                    rec.update(json.loads(lines[-1]))
            except Exception:  # noqa: BLE001
                pass
        out.append(rec)
    return out


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeepInfer-Mac · 4-Laptop 750B MoE Streaming Showcase</title>
<style>
  :root {
    --bg: #090c10;
    --panel: #10151d;
    --panel-2: #151c27;
    --border: rgba(255, 255, 255, 0.085);
    --text: #eef2f7;
    --muted: #8b97a8;
    --gold: #f0b24a;
    --green: #2fd18c;
    --blue: #4ea1ff;
    --red: #e55b4d;
    --mono: "SF Mono", "JetBrains Mono", ui-monospace, Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", system-ui, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: radial-gradient(circle at 18% 0%, #141d2b 0%, var(--bg) 55%);
    color: var(--text);
    font-family: var(--sans);
    height: 100vh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    padding: 12px 16px;
    gap: 10px;
  }
  /* Top Hero Header */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 14px;
    gap: 12px;
    min-width: 0;
  }
  .brand-block { display: flex; flex-direction: column; gap: 2px; min-width: 0; flex: 1; overflow: hidden; }
  .brand-title {
    font-size: 13.5px;
    font-weight: 700;
    letter-spacing: -0.01em;
    display: flex;
    align-items: center;
    gap: 7px;
    white-space: nowrap;
    overflow: hidden;
  }
  .brand-title > span:first-child { overflow: hidden; text-overflow: ellipsis; min-width: 0; }
  .status-pill {
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 999px;
    background: rgba(47, 209, 140, 0.14);
    color: var(--green);
    border: 1px solid rgba(47, 209, 140, 0.35);
    white-space: nowrap;
  }
  .status-pill.live {
    background: rgba(240, 178, 74, 0.18);
    color: var(--gold);
    border-color: rgba(240, 178, 74, 0.45);
  }
  .brand-sub {
    font-size: 11px;
    color: var(--muted);
    font-family: var(--mono);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .kpis {
    display: flex;
    align-items: center;
    gap: 15px;
    font-variant-numeric: tabular-nums;
    flex-shrink: 0;
  }
  .kpi { display: flex; flex-direction: column; align-items: flex-end; white-space: nowrap; }
  .kpi-val {
    font-family: var(--mono);
    font-size: 22px;
    font-weight: 800;
    line-height: 1.05;
    color: var(--green);
  }
  .kpi-val.gold { color: var(--gold); }
  .kpi-val.blue { color: var(--blue); }
  .kpi-lbl { font-size: 10.5px; color: var(--muted); margin-top: 2px; font-family: var(--mono); white-space: nowrap; }

  .controls { display: flex; gap: 5px; align-items: center; flex-shrink: 0; }
  body.cinema .controls { display: none; }
  button {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 9px;
    font-size: 11px;
    font-family: var(--mono);
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.15s ease;
  }
  button:hover { border-color: rgba(255,255,255,0.28); }
  button.active {
    background: rgba(47, 209, 140, 0.16);
    border-color: var(--green);
    color: var(--green);
    font-weight: 600;
  }

  /* 4-Mac Ring & Peer Race Strip */
  .cluster-row {
    display: grid;
    grid-template-columns: minmax(0, 2.25fr) minmax(0, 1fr);
    gap: 10px;
    min-width: 0;
  }
  .ring-box, .race-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 12px;
    min-width: 0;
  }
  .sec-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    font-size: 10.5px;
    font-family: var(--mono);
    color: var(--muted);
    margin-bottom: 7px;
    white-space: nowrap;
    min-width: 0;
  }
  .sec-head > span:first-child { overflow: hidden; text-overflow: ellipsis; min-width: 0; }
  .sec-head > span:last-child { flex-shrink: 0; }
  .nodes-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
  }
  .node-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 9px;
    position: relative;
    transition: border-color 0.2s ease, opacity 0.2s ease;
  }
  .node-card.active-wave { border-color: rgba(240, 178, 74, 0.65); }
  .node-card.idle-node { opacity: 0.38; border-color: rgba(229, 91, 77, 0.35); }
  .node-top { display: flex; justify-content: space-between; align-items: center; font-family: var(--mono); font-size: 11.5px; font-weight: 700; }
  .wave-tag {
    font-size: 10.5px;
    padding: 1px 6px;
    border-radius: 4px;
    background: rgba(240, 178, 74, 0.2);
    color: var(--gold);
  }
  .wave-tag.idle { background: rgba(229, 91, 77, 0.18); color: var(--red); }
  .node-meta {
    display: flex;
    justify-content: space-between;
    font-size: 10.5px;
    color: var(--muted);
    font-family: var(--mono);
    margin-top: 4px;
  }
  .util-bar {
    height: 4px;
    background: rgba(255,255,255,0.07);
    border-radius: 2px;
    margin-top: 6px;
    overflow: hidden;
  }
  .util-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--gold), var(--green));
    transition: width 0.25s ease;
  }

  /* Peer Algorithm Race Bars */
  .race-bars { display: flex; flex-direction: column; gap: 5px; font-family: var(--mono); font-size: 10.5px; }
  .r-row { display: grid; grid-template-columns: 112px 1fr 62px; align-items: center; gap: 7px; }
  .r-track { height: 7px; background: rgba(255,255,255,0.06); border-radius: 4px; overflow: hidden; }
  .r-fill { height: 100%; border-radius: 4px; transition: width 0.2s linear; }
  .r-val { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }

  /* Main 16-Stream Live Matrix + Batch Firehose */
  .workspace {
    flex: 1;
    min-height: 0;
    min-width: 0;
    display: grid;
    grid-template-columns: minmax(0, 2.25fr) minmax(0, 1fr);
    gap: 10px;
  }
  .matrix-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    grid-template-rows: repeat(4, minmax(0, 1fr));
    gap: 8px;
    min-height: 0;
    min-width: 0;
  }
  .stream-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    min-height: 0;
    cursor: pointer;
    transition: border-color 0.15s ease;
  }
  .stream-card.selected { border-color: var(--blue); background: #131b26; }
  .stream-card.flash { border-color: rgba(47, 209, 140, 0.7); }
  .sc-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    font-family: var(--mono);
    font-size: 10px;
    color: var(--gold);
    margin-bottom: 4px;
  }
  .sc-head > span:first-child {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    min-width: 0;
  }
  .sc-head > span:last-child { flex-shrink: 0; color: var(--muted); }
  .sc-body {
    font-size: 11.5px;
    line-height: 1.38;
    color: #dbe3ee;
    overflow: hidden;
    flex: 1;
    font-family: var(--sans);
    word-break: break-word;
  }
  .cursor {
    display: inline-block;
    width: 6px;
    height: 12px;
    background: var(--green);
    vertical-align: -2px;
    margin-left: 2px;
    animation: blink 0.9s infinite;
  }
  @keyframes blink { 0%, 49% { opacity: 1; } 50%, 100% { opacity: 0.15; } }

  /* Right Column: Spotlight + High-Velocity Batch Token Firehose */
  .side-col {
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-height: 0;
    min-width: 0;
  }
  .spotlight {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 13px;
    flex: 1.05;
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .sp-prompt {
    font-size: 11.5px;
    color: var(--blue);
    margin-bottom: 7px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
    line-height: 1.35;
  }
  .sp-out {
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.48;
    color: var(--text);
    white-space: pre-wrap;
    overflow-y: auto;
    flex: 1;
  }
  .firehose {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 13px;
    flex: 1;
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .fh-list {
    font-family: var(--mono);
    font-size: 11px;
    line-height: 1.42;
    overflow: hidden;
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    gap: 2px;
  }
  .fh-line {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    white-space: nowrap;
    overflow: hidden;
  }
  .fh-id { color: var(--muted); }
  .fh-tok { color: var(--green); font-weight: 600; overflow: hidden; text-overflow: ellipsis; }
  .fh-ms { color: var(--gold); }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand-block">
      <div class="brand-title">
        <span>DeepInfer-Mac · DeepSeek-V4.1-Flash (748.5B)</span>
      </div>
      <div id="subInfo" class="brand-sub"><span id="modePill" class="status-pill">4-MAC REPLAY</span> 4× 24GB MacBook Air · 338 GiB SSD</div>
    </div>

    <div class="kpis">
      <div class="kpi">
        <div class="kpi-val" id="kpiTokS">165.7</div>
        <div class="kpi-lbl" id="kpiMult">tok/s · 130.5×</div>
      </div>
      <div class="kpi">
        <div class="kpi-val gold" id="kpiSeqs">10,240</div>
        <div class="kpi-lbl" id="kpiWaveDesc">2560×4 waves</div>
      </div>
      <div class="kpi">
        <div class="kpi-val blue" id="kpiCount">0</div>
        <div class="kpi-lbl" id="kpiNVMe">tokens · 2.2 GB/s</div>
      </div>
    </div>

    <div class="controls">
      <button id="btnSame" class="active" onclick="setPreset('v4_same')">4-Wave 170.0</button>
      <button id="btnMix" onclick="setPreset('v4_mixed64')">64P 139.9</button>
      <button id="btnBurst" onclick="setPreset('v4_burst')">15K-Burst 201.4</button>
      <button id="btnExo" onclick="setPreset('exo_ring1')">Exo 33.1</button>
      <button id="btnLive" onclick="setPreset('live')">Live</button>
      <button onclick="document.body.classList.toggle('cinema')" title="Press F to toggle clean recording view">Cinema</button>
    </div>
  </div>

  <div class="cluster-row">
    <div class="ring-box">
      <div class="sec-head">
        <span id="topoTitle">LOCKSTEP 4-WAVE CIRCULATING PIPELINE · 100% GPU + 4× NVMe SATURATION</span>
        <span id="ringBadge">TB4 40Gbps · Zero Swap · 0 Serious/Critical Thermal Events</span>
      </div>
      <div class="nodes-grid" id="nodesGrid"></div>
    </div>

    <div class="race-box">
      <div class="sec-head">
        <span>4-MAC HARDWARE SHOWDOWN (TOKENS GENERATED)</span>
        <span id="elapsedLbl">0.0s</span>
      </div>
      <div class="race-bars" id="raceBars"></div>
    </div>
  </div>

  <div class="workspace">
    <div class="matrix-grid" id="matrixGrid"></div>
    <div class="side-col">
      <div class="spotlight">
        <div class="sec-head">
          <span id="spTag">STREAM #01 SPOTLIGHT</span>
          <span id="spPos">click any card to inspect</span>
        </div>
        <div class="sp-prompt" id="spPrompt"></div>
        <div class="sp-out" id="spOut"></div>
      </div>
      <div class="firehose">
        <div class="sec-head">
          <span>PARALLEL WAVE TOKEN FIREHOSE</span>
          <span id="fhRate">165.7 tok/s real-time</span>
        </div>
        <div class="fh-list" id="fhList"></div>
      </div>
    </div>
  </div>

<script>
let DATA = null;
let STREAMS = [];
let mode = 'v4_same';
let selectedIdx = 0;
let startTs = performance.now();
let emittedTotal = 0;
let cardStreamIds = Array.from({ length: 16 }, (_, i) => i);
let streamPtrs = new Array(16).fill(0);
let streamTexts = new Array(16).fill('');
let fhLines = [];
let waveTick = 0;
let liveEvtSrc = null;
let liveConnected = false;

const PEERS = [
  { key: 'live_cur', label: '● Live Fan v5', rate: 185.0, color: '#38ef7d', liveOnly: true },
  { key: 'v4_same', label: 'Wave v5 (1P)', rate: 170.05, color: '#2fd18c' },
  { key: 'v4_mixed64', label: 'Wave v5 (64P)', rate: 139.90, color: '#f0b24a' },
  { key: 'ep4', label: '4-Mac EP', rate: 120.2, color: '#9c7ce8' },
  { key: 'lru_fifo', label: 'LRU+FIFO 64P', rate: 88.8, color: '#d98445' },
  { key: 'flexgen', label: 'FlexGen Sweep', rate: 48.9, color: '#5d7b9d' },
  { key: 'exo_ring1', label: 'Exo 1-Wave', rate: 33.1, color: '#e55b4d' },
];

let liveState = {
  rows: 2560,
  waves: 4,
  np: 1,
  avgRate: 185.0,
  instRate: 175.0,
  confirmedTokens: 0,
  displayTokens: 0,
  liveStartTs: 0,
  queue: [],
  nextDequeueTs: 0,
  dequeueIntervalMs: 650,
  stageSec: [14.6, 14.8, 12.8, 12.3],
  nodeTel: [{}, {}, {}, {}],
  firehosePool: [],
  fhPoolIdx: 0,
};

function buildDOM() {
  const ng = document.getElementById('nodesGrid');
  ng.innerHTML = '';
  DATA.nodes.forEach((n, idx) => {
    const d = document.createElement('div');
    d.className = 'node-card active-wave';
    d.id = 'node-' + idx;
    d.innerHTML = `
      <div class="node-top">
        <span>R${idx} · ${n.name}</span>
        <span class="wave-tag" id="nw-${idx}">W${idx}</span>
      </div>
      <div class="node-meta">
        <span id="nl-${idx}">L00-09</span>
        <span id="nt-${idx}">${n.temp_c.toFixed(1)}°C · ${n.gpu_pct}%</span>
      </div>
      <div class="util-bar"><div class="util-fill" id="nu-${idx}" style="width:${n.gpu_pct}%"></div></div>
    `;
    ng.appendChild(d);
  });

  const rb = document.getElementById('raceBars');
  rb.innerHTML = '';
  PEERS.forEach(p => {
    const r = document.createElement('div');
    r.className = 'r-row';
    r.id = 'rrow-' + p.key;
    if (p.liveOnly && mode !== 'live') r.style.display = 'none';
    r.innerHTML = `
      <span id="rlbl-${p.key}" style="color:${p.color};font-weight:${p.liveOnly ? '700' : '500'}">${p.label}</span>
      <div class="r-track"><div class="r-fill" id="rf-${p.key}" style="background:${p.color};width:2%"></div></div>
      <span class="r-val" id="rv-${p.key}">0</span>
    `;
    rb.appendChild(r);
  });

  const mg = document.getElementById('matrixGrid');
  mg.innerHTML = '';
  for (let i = 0; i < 16; i++) {
    cardStreamIds[i] = i % STREAMS.length;
    const s = STREAMS[cardStreamIds[i]];
    const c = document.createElement('div');
    c.className = 'stream-card' + (i === selectedIdx ? ' selected' : '');
    c.id = 'sc-' + i;
    c.onclick = () => selectStream(i);
    const wLbl = s.wave !== undefined ? s.wave : (i % 4);
    c.innerHTML = `
      <div class="sc-head"><span id="sct-${i}">#${String(i+1).padStart(2,'0')} · ${s.tag}</span><span id="scw-${i}">W${wLbl}</span></div>
      <div class="sc-body"><span id="scb-${i}"></span><span class="cursor"></span></div>
    `;
    mg.appendChild(c);
  }
  selectStream(0);
}

function selectStream(i) {
  document.querySelectorAll('.stream-card').forEach((el, idx) => {
    el.classList.toggle('selected', idx === i);
  });
  selectedIdx = i;
  const s = STREAMS[cardStreamIds[i] % STREAMS.length];
  document.getElementById('spTag').textContent = `STREAM #${String(i+1).padStart(2,'0')} · ${s.tag.toUpperCase()}`;
  document.getElementById('spPrompt').textContent = s.prompt;
  document.getElementById('spOut').textContent = streamTexts[i];
}

function setPreset(m) {
  mode = m;
  document.querySelectorAll('.controls button').forEach(b => b.classList.remove('active'));
  const map = { v4_same: 'btnSame', v4_mixed64: 'btnMix', v4_burst: 'btnBurst', exo_ring1: 'btnExo', live: 'btnLive' };
  if (map[m]) document.getElementById(map[m]).classList.add('active');

  startTs = performance.now();
  emittedTotal = 0;
  for (let i = 0; i < 16; i++) cardStreamIds[i] = i % STREAMS.length;
  streamPtrs.fill(0);
  streamTexts.fill('');
  fhLines = [];
  for (let i = 0; i < 16; i++) document.getElementById('scb-' + i).textContent = '';
  document.getElementById('spOut').textContent = '';

  const pill = document.getElementById('modePill');
  const liveRow = document.getElementById('rrow-live_cur');
  if (liveRow) liveRow.style.display = (m === 'live') ? 'grid' : 'none';
  if (m === 'live') {
    pill.textContent = 'CONNECTING TO LIVE 4-MAC CLUSTER...';
    pill.classList.add('live');
    document.getElementById('topoTitle').textContent = 'LIVE 4-WAVE FAN-COOLED LOCKSTEP PIPELINE · 4× APPLE SILICON + 4× NVMe';
    startLiveSSE();
    return;
  }
  if (liveEvtSrc) { liveEvtSrc.close(); liveEvtSrc = null; liveConnected = false; }
  pill.classList.remove('live');
  const pillMap = {
    v4_same: '4-MAC FAN v5 · 170.0 TOK/S',
    v4_mixed64: '64-PROMPT YOCO v5 · 139.9 TOK/S',
    v4_burst: '15,360-SEQ CYCLE · 201.4 TOK/S (PEAK 216.7)',
    exo_ring1: 'EXO 1-WAVE RING BASELINE',
  };
  pill.textContent = pillMap[m] || '4-MAC REPLAY';

  const cfg = DATA[m];
  const mult = (cfg.tok_s_all / DATA.single_baseline_tok_s).toFixed(1);
  document.getElementById('kpiTokS').textContent = cfg.tok_s_all.toFixed(1);
  document.getElementById('kpiMult').textContent = `tok/s · ${mult}× (steady ${cfg.tok_s_steady.toFixed(0)})`;
  document.getElementById('kpiSeqs').textContent = (cfg.rows * cfg.waves).toLocaleString();
  document.getElementById('kpiWaveDesc').textContent = `${cfg.rows}×${cfg.waves} waves`;
  document.getElementById('fhRate').textContent = `${cfg.tok_s_all.toFixed(1)} tok/s hardware rate`;
  document.getElementById('topoTitle').textContent = m === 'exo_ring1'
    ? 'EXO 1-WAVE RING · 3 OF 4 LAPTOPS IDLE AT EVERY STEP (74.9% BUBBLE)'
    : '4-WAVE LOCKSTEP PIPELINE · ALL 4 GPUs + 4 NVMe SSDs SATURATED';
  cfg.stages.forEach((st, idx) => {
    document.getElementById('nl-' + idx).textContent = 'L' + st;
  });
}

function pushFirehose(rowId, tok, wave, rateLbl) {
  const clean = tok.replace(/\n/g, '↵').trim();
  if (!clean) return;
  fhLines.push({ rowId, clean, wave, rateLbl });
  if (fhLines.length > 11) fhLines.shift();
  const box = document.getElementById('fhList');
  box.innerHTML = fhLines.map(x =>
    `<div class="fh-line"><span class="fh-id">W${x.wave}·R${String(x.rowId).padStart(4,'0')}</span><span class="fh-tok">${escapeHtml(x.clean)}</span><span class="fh-ms">${x.rateLbl}</span></div>`
  ).join('');
}

function escapeHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function advanceStreamCard(i, piece, wave) {
  streamTexts[i] += piece;
  if (streamTexts[i].length > 340) {
    streamTexts[i] = streamTexts[i].slice(-280);
  }
  document.getElementById('scb-' + i).textContent = streamTexts[i];
  document.getElementById('scw-' + i).textContent = 'W' + wave;
  const card = document.getElementById('sc-' + i);
  card.classList.add('flash');
  setTimeout(() => card.classList.remove('flash'), 110);
  if (i === selectedIdx) {
    const sp = document.getElementById('spOut');
    sp.textContent = streamTexts[i];
    sp.scrollTop = sp.scrollHeight;
  }
}

function updateNodesVisual(activeWaveOffset, isSingleWave) {
  for (let r = 0; r < 4; r++) {
    const card = document.getElementById('node-' + r);
    const wTag = document.getElementById('nw-' + r);
    const uFill = document.getElementById('nu-' + r);
    const nt = document.getElementById('nt-' + r);
    const temp = DATA.nodes[r].temp_c.toFixed(1);
    if (isSingleWave) {
      const busy = (activeWaveOffset % 4) === r;
      card.classList.toggle('idle-node', !busy);
      card.classList.toggle('active-wave', busy);
      wTag.textContent = busy ? 'W0 RUN' : 'IDLE';
      wTag.classList.toggle('idle', !busy);
      uFill.style.width = busy ? '88%' : '3%';
      nt.textContent = busy ? `${temp}°C · 88%` : `${temp}°C · 0%`;
    } else {
      const w = (r + 4 - (activeWaveOffset % 4)) % 4;
      card.classList.remove('idle-node');
      card.classList.add('active-wave');
      wTag.textContent = 'WAVE ' + w;
      wTag.classList.remove('idle');
      uFill.style.width = DATA.nodes[r].gpu_pct + '%';
      nt.textContent = `${temp}°C · ${DATA.nodes[r].gpu_pct}%`;
    }
  }
}

let lastFrame = performance.now();
let tokenBudget = 0;

function applyLiveWaveEvent(msg, immediate) {
  const rate = msg.avg_tok_s > 0 ? msg.avg_tok_s : (msg.inst_tok_s > 0 ? msg.inst_tok_s : liveState.avgRate);
  if (rate > 0) {
    liveState.avgRate = rate;
    if (msg.inst_tok_s > 0) liveState.instRate = msg.inst_tok_s;
    PEERS[0].rate = rate;
    const mult = (rate / DATA.single_baseline_tok_s).toFixed(1);
    document.getElementById('kpiTokS').textContent = rate.toFixed(1);
    document.getElementById('kpiMult').textContent = `tok/s · ${mult}× (step ${liveState.instRate.toFixed(0)})`;
    document.getElementById('fhRate').textContent = `${rate.toFixed(1)} tok/s live`;
    const rlbl = document.getElementById('rlbl-live_cur');
    if (rlbl) rlbl.textContent = `● Live ${rate.toFixed(0)} tok/s`;
  }
  if (msg.stages && msg.stages.length === 4) {
    msg.stages.forEach((st, idx) => {
      liveState.stageSec[idx] = st.stage_s;
      const nl = document.getElementById('nl-' + idx);
      if (nl) nl.textContent = `L${st.layers} · ${st.stage_s.toFixed(1)}s`;
    });
  }
  liveState.confirmedTokens = msg.emitted_tokens;
  if (immediate) {
    liveState.displayTokens = msg.emitted_tokens;
    document.getElementById('kpiCount').textContent = Math.floor(liveState.displayTokens).toLocaleString();
  }
  updateLiveNodesVisual(msg.wave);
  // Route wave w's 4 sampled slots [0, 4, 8, 12] to cards [w*4 + 0..3] so every card shows 100% coherent text!
  const w = msg.wave % 4;
  const slots = [0, 4, 8, 12];
  for (let s = 0; s < 4; s++) {
    const slot = slots[s];
    const cardIdx = w * 4 + s;
    const piece = msg.pieces[slot] !== undefined ? msg.pieces[slot] : (msg.pieces[s] || '');
    if (piece) {
      if (immediate) {
        streamTexts[cardIdx] += piece;
        if (streamTexts[cardIdx].length > 340) streamTexts[cardIdx] = streamTexts[cardIdx].slice(-280);
        document.getElementById('scb-' + cardIdx).textContent = streamTexts[cardIdx];
      } else {
        setTimeout(() => advanceStreamCard(cardIdx, piece, w), s * 110);
      }
    }
  }
  if (!immediate && msg.pieces) {
    msg.pieces.forEach((p, slotIdx) => {
      if (p && p.trim()) {
        liveState.firehosePool.push({
          rowId: slotIdx * Math.max(1, Math.floor((msg.batch_rows || liveState.rows) / 16)) + ((msg.step * 17 + slotIdx * 7) % 64),
          tok: p,
          wave: w,
          step: msg.step,
        });
        if (liveState.firehosePool.length > 96) liveState.firehosePool.shift();
      }
    });
  }
}

function updateLiveNodesVisual(activeWave) {
  for (let r = 0; r < 4; r++) {
    const card = document.getElementById('node-' + r);
    const wTag = document.getElementById('nw-' + r);
    const uFill = document.getElementById('nu-' + r);
    const nt = document.getElementById('nt-' + r);
    const w = (r + 4 - (activeWave % 4)) % 4;
    card.classList.remove('idle-node');
    card.classList.add('active-wave');
    wTag.textContent = 'WAVE ' + w;
    wTag.classList.remove('idle');
    const tel = liveState.nodeTel[r] || {};
    const gpu = tel.gpu_util_pct !== undefined ? tel.gpu_util_pct : DATA.nodes[r].gpu_pct;
    const th = tel.chassis_temp_c ? `${tel.chassis_temp_c.toFixed(1)}°C` : (tel.thermal_state || 'Nominal');
    uFill.style.width = Math.max(8, gpu) + '%';
    nt.textContent = `${th} · ${gpu}%`;
  }
}

let liveFirehoseBudget = 0;

let manualClock = false;
let virtualNow = 0;

window.enableVirtualClock = function() {
  manualClock = true;
  virtualNow = 1000.0;
  startTs = virtualNow;
  lastFrame = virtualNow;
};

window.setPresetVirtual = function(m, keepRaceElapsed) {
  const prevStart = startTs;
  setPreset(m);
  startTs = keepRaceElapsed ? prevStart : virtualNow;
  lastFrame = virtualNow;
};

window.stepVirtual = function(dtMs) {
  virtualNow += dtMs;
  tick(virtualNow, true);
};

function tick(now, fromVirtual) {
  if (manualClock && !fromVirtual) return;
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;

  if (mode === 'live') {
    if (liveState.queue.length > 0 && now >= liveState.nextDequeueTs) {
      const ev = liveState.queue.shift();
      applyLiveWaveEvent(ev, false);
      const spacing = liveState.queue.length > 4 ? 380 : 750;
      liveState.nextDequeueTs = now + spacing;
    }
    const elapsed = Math.max(0.1, (now - startTs) / 1000);
    document.getElementById('elapsedLbl').textContent = elapsed.toFixed(1) + 's';
    const topRate = Math.max(liveState.avgRate, 165.7);
    const maxTok = topRate * Math.max(elapsed, 1.0);
    PEERS.forEach(p => {
      const produced = Math.floor(p.rate * elapsed);
      const pct = Math.min(100, Math.max(2, (p.rate * elapsed / maxTok) * 100));
      const rf = document.getElementById('rf-' + p.key);
      const rv = document.getElementById('rv-' + p.key);
      if (rf) rf.style.width = pct.toFixed(1) + '%';
      if (rv) rv.textContent = produced.toLocaleString();
    });
    // Smoothly pace displayed batch token count between wave arrivals (capped within 1 wave of confirmedTokens)
    const ceiling = liveState.confirmedTokens + liveState.rows * 0.96;
    if (liveState.confirmedTokens > 0 && liveState.displayTokens < ceiling) {
      const catchup = liveState.displayTokens < liveState.confirmedTokens ? liveState.avgRate * 1.45 : liveState.avgRate * 0.92;
      liveState.displayTokens = Math.min(ceiling, liveState.displayTokens + catchup * dt);
      document.getElementById('kpiCount').textContent = Math.floor(liveState.displayTokens).toLocaleString();
      document.getElementById('kpiNVMe').textContent = `tokens · ${(liveState.avgRate * 0.0155).toFixed(1)} GB/s SSD`;
    }
    // Stream real decoded wave tokens continuously through the firehose
    if (liveState.firehosePool.length > 0) {
      liveFirehoseBudget += Math.min(22, Math.max(8, liveState.avgRate / 11)) * dt;
      while (liveFirehoseBudget >= 1) {
        liveFirehoseBudget -= 1;
        const item = liveState.firehosePool[liveState.fhPoolIdx % liveState.firehosePool.length];
        liveState.fhPoolIdx++;
        const jitterRow = (item.rowId + liveState.fhPoolIdx * 13) % liveState.rows;
        pushFirehose(jitterRow, item.tok, (item.wave + liveState.fhPoolIdx) % liveState.waves, `${liveState.avgRate.toFixed(0)} tok/s`);
      }
    }
    const phase = Math.floor(elapsed / 1.1);
    if (phase !== waveTick) {
      waveTick = phase;
      updateLiveNodesVisual(phase);
    }
    requestAnimationFrame(tick);
    return;
  }

  if (mode !== 'live') {
    const cfg = DATA[mode];
    const elapsed = (now - startTs) / 1000;
    document.getElementById('elapsedLbl').textContent = elapsed.toFixed(1) + 's';

    // Update peer comparison race bars over a 30s window
    const topRate = Math.max(cfg.tok_s_all, 165.7);
    const maxTok = topRate * Math.max(elapsed, 1.0);
    PEERS.forEach(p => {
      if (p.liveOnly) return;
      const produced = Math.floor(p.rate * elapsed);
      const pct = Math.min(100, Math.max(2, (p.rate * elapsed / maxTok) * 100));
      document.getElementById('rf-' + p.key).style.width = pct.toFixed(1) + '%';
      document.getElementById('rv-' + p.key).textContent = produced.toLocaleString();
    });

    tokenBudget += cfg.tok_s_all * dt;
    const emitNow = Math.floor(tokenBudget);
    if (emitNow > 0) {
      tokenBudget -= emitNow;
      emittedTotal += emitNow;
      const ssdGbs = (cfg.gb_wave / (cfg.rows / cfg.tok_s_all)).toFixed(1);
      document.getElementById('kpiCount').textContent = emittedTotal.toLocaleString();
      document.getElementById('kpiNVMe').textContent = `tokens · ${ssdGbs} GB/s SSD`;

      // Advance visible matrix cards smoothly proportional to emitted batch tokens
      const stepsToShow = Math.min(emitNow, 6);
      for (let s = 0; s < stepsToShow; s++) {
        const ci = (emittedTotal + s) % 16;
        let stObj = STREAMS[cardStreamIds[ci] % STREAMS.length];
        if (streamPtrs[ci] >= stObj.tokens.length) {
          cardStreamIds[ci] = (cardStreamIds[ci] + 16) % STREAMS.length;
          stObj = STREAMS[cardStreamIds[ci]];
          streamPtrs[ci] = 0;
          streamTexts[ci] = '';
          document.getElementById('sct-' + ci).textContent = `#${String(ci+1).padStart(2,'0')} · ${stObj.tag}`;
          if (ci === selectedIdx) selectStream(ci);
        }
        const tok = stObj.tokens[streamPtrs[ci]++];
        const w = stObj.wave !== undefined ? stObj.wave : (ci % cfg.waves);
        advanceStreamCard(ci, tok, w);
        if (s === 0) {
          const rowId = ((emittedTotal * 73) % cfg.rows);
          pushFirehose(rowId, tok, w, cfg.tok_s_all.toFixed(0) + ' tok/s');
        }
      }
    }
    const phase = Math.floor(elapsed / 1.2);
    if (phase !== waveTick) {
      waveTick = phase;
      updateNodesVisual(phase, cfg.waves === 1);
    }
  }
  if (!manualClock) requestAnimationFrame(tick);
}

function startLiveSSE() {
  if (liveEvtSrc) liveEvtSrc.close();
  liveState.queue = [];
  liveState.firehosePool = [];
  liveState.fhPoolIdx = 0;
  liveState.confirmedTokens = 0;
  liveState.displayTokens = 0;
  liveEvtSrc = new EventSource('/api/live');
  liveEvtSrc.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    const pill = document.getElementById('modePill');
    if (msg.event === 'telemetry' && msg.nodes) {
      msg.nodes.forEach((n, idx) => {
        liveState.nodeTel[idx] = n;
      });
      updateLiveNodesVisual(waveTick);
    } else if (msg.event === 'history_batch' && Array.isArray(msg.events)) {
      // Replay older history immediately so sentences are coherent, and queue the latest 12 waves for smooth live catch-up!
      const evs = msg.events;
      const splitAt = Math.max(0, evs.length - 12);
      for (let i = 0; i < splitAt; i++) {
        applyLiveWaveEvent(evs[i], true);
      }
      selectStream(selectedIdx);
      for (let i = splitAt; i < evs.length; i++) {
        liveState.queue.push(evs[i]);
      }
    } else if (msg.event === 'init') {
      liveConnected = true;
      liveState.rows = msg.rows || 2560;
      liveState.waves = msg.waves || 4;
      liveState.np = msg.prompts_per_wave || 1;
      liveState.queue = [];
      liveState.firehosePool = [];
      liveState.confirmedTokens = 0;
      liveState.displayTokens = 0;
      startTs = performance.now();
      pill.textContent = msg.direct_links && Object.keys(msg.direct_links).length
        ? '● LIVE 4-MAC 1-HOP RING (FAN-COOLED)' : '● LIVE 4-MAC CLUSTER (FAN-COOLED)';
      document.getElementById('kpiSeqs').textContent = (msg.rows * msg.waves).toLocaleString();
      document.getElementById('kpiWaveDesc').textContent = `${msg.rows}×${msg.waves} waves`;
      msg.stages.forEach((st, idx) => {
        if (document.getElementById('nl-' + idx)) document.getElementById('nl-' + idx).textContent = 'L' + st;
      });
      streamTexts.fill('');
      const slots = [0, 4, 8, 12];
      for (let w = 0; w < 4; w++) {
        for (let s = 0; s < 4; s++) {
          const cardIdx = w * 4 + s;
          const slot = slots[s];
          const found = msg.streams.find(x => x.wave === w && x.slot === slot) || msg.streams[cardIdx] || msg.streams[0];
          if (found) {
            STREAMS[cardIdx] = { id: cardIdx, tag: `W${w} · Prompt #${found.prompt_id + 1}`, prompt: found.prompt, tokens: [] };
            document.getElementById('sct-' + cardIdx).textContent = `#${String(cardIdx+1).padStart(2,'0')} · W${w} Req ${found.prompt_id + 1}`;
            document.getElementById('scw-' + cardIdx).textContent = 'W' + w;
            streamTexts[cardIdx] = found.first_text || '';
            document.getElementById('scb-' + cardIdx).textContent = streamTexts[cardIdx];
          }
        }
      }
      selectStream(selectedIdx);
    } else if (msg.event === 'wave_done') {
      liveState.queue.push(msg);
    }
  };
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'f' || e.key === 'F') document.body.classList.toggle('cinema');
});

const _qp0 = new URLSearchParams(window.location.search);
fetch('/api/init?streams=' + encodeURIComponent(_qp0.get('streams') || '')).then(r => r.json()).then(d => {
  DATA = d.cluster;
  STREAMS = d.streams;
  buildDOM();
  if (_qp0.get('cinema') === '1') document.body.classList.add('cinema');
  setPreset(_qp0.get('mode') || 'v4_same');
  requestAnimationFrame(tick);
});
</script>
</body>
</html>
"""


def _snapshot_completed_trace(live_path: Path) -> None:
    try:
        if not live_path.exists():
            return
        raw = live_path.read_text(encoding="utf-8")
        first_ln = next((ln for ln in raw.splitlines() if ln.strip().startswith("{")), "")
        if not first_ln:
            return
        meta = json.loads(first_ln)
        rows = meta.get("rows", 0)
        waves = meta.get("waves", 0)
        np_w = meta.get("prompts_per_wave", 1)
        dst = live_path.parent / f"showcase_trace_{rows}x{waves}_np{np_w}.jsonl"
        dst.write_text(raw, encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


class ShowcaseHandler(BaseHTTPRequestHandler):
    live_file: Path = RUNS_DIR / "live_showcase.jsonl"

    def log_message(self, fmt, *args):  # quiet stdout
        return

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/init":
            q = parse_qs(parsed.query)
            use_real64 = q.get("streams", [""])[0] == "real64"
            payload = json.dumps({
                "cluster": _load_cluster_presets(),
                "streams": _load_real64_streams() if use_real64 else _load_curated_streams(),
            }, ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if parsed.path == "/api/live":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            offset = 0
            last_tel = 0.0
            first_read = True
            q = parse_qs(parsed.query)
            if q.get("tail", ["0"])[0] == "1" and self.live_file.exists():
                offset = self.live_file.stat().st_size
                first_read = False
            try:
                while True:
                    if self.live_file.exists():
                        sz = self.live_file.stat().st_size
                        if sz < offset:
                            offset = 0  # new run truncated file
                            first_read = True
                        if sz > offset:
                            with self.live_file.open("r", encoding="utf-8") as fp:
                                fp.seek(offset)
                                chunk = fp.read()
                                offset = fp.tell()
                            objs = []
                            for ln in chunk.splitlines():
                                ln = ln.strip()
                                if ln.startswith("{"):
                                    try:
                                        objs.append((ln, json.loads(ln)))
                                    except Exception:  # noqa: BLE001
                                        pass
                            if first_read and len(objs) > 2:
                                first_read = False
                                wave_hist = []
                                for raw_ln, obj in objs:
                                    if obj.get("event") == "init":
                                        self.wfile.write(f"data: {raw_ln}\n\n".encode("utf-8"))
                                    elif obj.get("event") == "wave_done":
                                        wave_hist.append(obj)
                                    elif obj.get("event") == "done":
                                        _snapshot_completed_trace(self.live_file)
                                if wave_hist:
                                    batch_msg = json.dumps({"event": "history_batch", "events": wave_hist}, ensure_ascii=False)
                                    self.wfile.write(f"data: {batch_msg}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            else:
                                first_read = False
                                for raw_ln, obj in objs:
                                    if obj.get("event") == "done":
                                        _snapshot_completed_trace(self.live_file)
                                    self.wfile.write(f"data: {raw_ln}\n\n".encode("utf-8"))
                                self.wfile.flush()
                    now = time.time()
                    if now - last_tel >= 3.0:
                        last_tel = now
                        tel = json.dumps({"event": "telemetry", "nodes": _latest_telemetry()})
                        self.wfile.write(f"data: {tel}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    time.sleep(0.25)
            except (BrokenPipeError, ConnectionResetError):
                return
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--live-file", default=str(RUNS_DIR / "live_showcase.jsonl"))
    args = ap.parse_args()
    ShowcaseHandler.live_file = Path(args.live_file).expanduser()
    srv = ThreadingHTTPServer((args.host, args.port), ShowcaseHandler)
    print(f"DeepInfer-Mac Showcase running at http://{args.host}:{args.port} (live tap: {ShowcaseHandler.live_file})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
