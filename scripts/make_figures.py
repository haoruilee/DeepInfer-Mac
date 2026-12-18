"""Regenerate the repository's current and historical README figures.

The current graphics read released physical-cluster and matched-work logs.
Historical single-stream diagrams remain available from docs/benchmark_history.md.
Run: python scripts/make_figures.py
"""
import json
from pathlib import Path

if __package__:
    from .readme_svg import card, esc, legend, svg
    from .readme_current_figures import current_figures
else:
    from readme_svg import card, esc, legend, svg
    from readme_current_figures import current_figures


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets"
DATA = ROOT / "paper" / "figures" / "data"
SWEEP = {r["cache"]: r for r in json.loads((DATA / "sweep2.json").read_text())["rows"]}

# ------------------------------------------------------------------------------ chat transcript

TRANSCRIPT = [
    ("you", "用一句话介绍一下杭州。"),
    ("ds", "杭州是中国浙江省的省会，以西湖美景、深厚的历史文化底蕴和蓬勃发展的数字经济而闻名。"),
    ("meta", "[decode 1.23 tok/s]"),
    ("you", "What is 17 * 23? Answer with the number only."),
    ("ds", "391"),
    ("you", "Write a haiku about the sea."),
    ("ds", "Waves crash on the shore,"),
    ("cont", "Salt and endless blue expanse,"),
    ("cont", "Moon pulls the tide home."),
    ("you", "/img carrots.jpeg What is in this image? One sentence."),
    ("ds", "A small pile of four fresh orange carrots with green stems rests on a white background."),
]


def terminal():
    """The README transcript (real output, greedy decoding) as a terminal window. Always dark."""
    W, lh, top = 1280, 36, 104
    H = top + lh * (len(TRANSCRIPT) + 1) + 30
    lines, y = [], top
    lines.append(f'<text class="mono" x="40" y="{y}" font-size="20" fill="#8b949e">$ <tspan fill="#e6edf3">python -m deepinfer_mac chat</tspan></text>')
    y += lh + 8
    for who, text in TRANSCRIPT:
        if who == "you":
            t = f'<tspan fill="#79c0ff" font-weight="700">you&gt; </tspan><tspan fill="#e6edf3">{esc(text)}</tspan>'
        elif who == "ds":
            t = f'<tspan fill="#ffa657" font-weight="700">ds&gt;  </tspan><tspan fill="#c9d1d9">{esc(text)}</tspan>'
        elif who == "cont":
            t = f'<tspan fill="#c9d1d9" xml:space="preserve">     {esc(text)}</tspan>'
        else:
            t = f'<tspan fill="#7d8590" xml:space="preserve">     {esc(text)}</tspan>'
        lines.append(f'<text class="mono" x="40" y="{y}" font-size="20" xml:space="preserve">{t}</text>')
        y += lh
    body = f"""<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="14" fill="#0d1117" stroke="#30363d"/>
<path d="M0.5 14.5a14 14 0 0 1 14-14h{W - 29}a14 14 0 0 1 14 14v31h-{W - 1}z" fill="#161b22"/>
<circle cx="30" cy="23" r="7" fill="#ff5f57"/><circle cx="54" cy="23" r="7" fill="#febc2e"/><circle cx="78" cy="23" r="7" fill="#28c840"/>
<text x="{W / 2}" y="29" font-size="18" fill="#8b949e" text-anchor="middle">MacBook Air M4 · 24 GB — DeepSeek-V4.1-Flash, greedy</text>
{chr(10).join(lines)}"""
    return svg(W, H, body, "Real chat output of DeepInfer-Mac on a MacBook Air M4 with 24 GB")


# ------------------------------------------------------------------------------ speed vs. cache

def speed():
    """Decode speed against expert cache size, with and without idle-window speculation."""
    rows = sorted(SWEEP.values(), key=lambda r: r["cache"])
    W, H = 1280, 580
    px, py, pw, ph = 120, 120, 860, 330
    xmin, xmax, ymin, ymax = 2.25, 6.75, 0.6, 1.5
    X = lambda c: px + (c - xmin) / (xmax - xmin) * pw  # noqa: E731
    Y = lambda v: py + ph - (v - ymin) / (ymax - ymin) * ph  # noqa: E731
    b = [card(W, H),
         '<text class="t1" x="48" y="58" font-size="28" font-weight="700">Historical decode sweep</text>',
         '<text class="t2" x="48" y="90" font-size="19">M4 Air, 24 GB · advancing token stream, 3 prompts × 3 rounds per point</text>']
    for v in (0.6, 0.8, 1.0, 1.2, 1.4):
        b.append(f'<line class="grid" x1="{px}" y1="{Y(v)}" x2="{px + pw}" y2="{Y(v)}" stroke-width="1"/>'
                 f'<text class="t3" x="{px - 14}" y="{Y(v) + 6}" font-size="17" text-anchor="end">{v:.1f}</text>')
    for c in (2.5, 3.5, 4.5, 5.5, 6.5):
        b.append(f'<text class="t3" x="{X(c)}" y="{py + ph + 30}" font-size="17" text-anchor="middle">{c:g} GiB</text>')
    b.append(f'<line class="axis" x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke-width="1.5"/>')
    b.append(f'<text class="t2" x="{px - 78}" y="{py + ph / 2}" font-size="17" transform="rotate(-90 {px - 78} {py + ph / 2})" text-anchor="middle">tokens/s</text>')
    b.append(f'<text class="t2" x="{px + pw / 2}" y="{py + ph + 62}" font-size="17" text-anchor="middle">requested expert cache</text>')
    for key, cls, dcls, lab in (("tok_ov", "l-ov", "d-ov", "without speculation"), ("tok_iw", "l-iw", "d-iw", "with speculation")):
        pts = " ".join(f"{X(r['cache']):.1f},{Y(r[key]):.1f}" for r in rows)
        b.append(f'<polyline class="{cls}" points="{pts}" fill="none" stroke-width="3"/>')
        ci = "tok_ci_ov" if key == "tok_ov" else "tok_ci_iw"
        for r in rows:
            b.append(f'<line class="{cls}" x1="{X(r["cache"])}" y1="{Y(r[key] - r[ci])}" x2="{X(r["cache"])}" y2="{Y(r[key] + r[ci])}" stroke-width="1.5"/>')
            b.append(f'<circle class="{dcls} ring" cx="{X(r["cache"])}" cy="{Y(r[key])}" r="7" stroke-width="2.5"/>')
        last = rows[-1]
        b.append(f'<text class="t1" x="{X(last["cache"]) + 18}" y="{Y(last[key]) + 2}" font-size="19" font-weight="700">{last[key]:.2f}</text>')
        b.append(f'<text class="t2" x="{X(last["cache"]) + 18}" y="{Y(last[key]) + 24}" font-size="16">{lab}</text>')
    for r in rows:  # paired speed-up above each pair of points
        b.append(f'<text class="accent3" x="{X(r["cache"])}" y="{Y(r["tok_iw"] + r["tok_ci_iw"]) - 14}" font-size="17" font-weight="700" text-anchor="middle">+{(r["ratio"] - 1) * 100:.0f}%</text>')
    b.append(legend(px, py + ph + 102, [("d-ov", "without speculation"), ("d-iw", "idle-window speculation")]))
    return svg(W, H, "\n".join(b), "Decode speed against expert cache size, with and without idle-window speculation")


# ------------------------------------------------------------------------------ timeline

def _union(iv):
    iv, out = sorted(iv), []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def timeline():
    """Four decode layers from real traces: GPU and SSD activity, without and with speculation."""
    d = json.loads((DATA / "trace_layers.json").read_text())
    W, H = 1280, 610
    px, pw = 150, 1080
    span = 100.0  # ms shown
    b = [card(W, H),
         '<text class="t1" x="48" y="58" font-size="28" font-weight="700">Filling the SSD\'s idle time</text>',
         '<text class="t2" x="48" y="90" font-size="19">Four decode layers from historical traces (5 GiB requested). Without speculation, the SSD waits while the GPU works.</text>']
    busy_pct = {"off": 62, "spec": 73}  # SSD busy share of the whole (median) traced step, paper/logs/trace_clean_*.json
    for pi, (key, title) in enumerate((("off", "Without speculation"), ("spec", "Idle-window speculation"))):
        ev = d[key]["events"]
        t0 = min(e["t0"] for e in ev if e["kind"] == "route") - 0.008
        ms = lambda t: (t - t0) * 1e3  # noqa: E731
        X = lambda t: px + min(max(t, 0), span) / span * pw  # noqa: E731
        y = 140 + pi * 190
        b.append(f'<text class="t1" x="48" y="{y + 4}" font-size="21" font-weight="600">{title}</text>')
        b.append(f'<text class="t2" x="{px + pw}" y="{y + 4}" font-size="18" text-anchor="end">SSD busy {busy_pct[key]}% of the step</text>')
        gy, sy = y + 22, y + 84
        b.append(f'<text class="t2" x="48" y="{gy + 29}" font-size="18">GPU</text><text class="t2" x="48" y="{sy + 29}" font-size="18">SSD</text>')
        b.append(f'<rect class="disk" x="{px}" y="{sy}" width="{pw}" height="44" rx="4" opacity="0.45"/>')
        route = {e["layer"]: e["t0"] for e in ev if e["kind"] == "route"}
        prev = None
        for L in d[key]["layers"]:
            es = [e for e in ev if e["layer"] == L]
            r = route[L]
            start = ms(prev) if prev is not None else 0.0
            b.append(f'<rect class="attn" x="{X(start)}" y="{gy}" width="{max(X(ms(r)) - X(start) - 2, 1)}" height="44" rx="4"/>')
            waits = [e for e in es if e["kind"] == "wait"]
            for g in [e for e in es if e["kind"] == "gpu"]:
                a, z = ms(g["t0"]), ms(g["t1"])
                for w in waits:
                    if w["t0"] >= g["t0"] - 1e-4 and w["t1"] <= g["t1"] + 1e-4 and w["t1"] > w["t0"]:
                        a = max(a, ms(w["t1"]))
                b.append(f'<rect class="ram" x="{X(a)}" y="{gy}" width="{max(X(z) - X(a), 3)}" height="44" rx="4"/>')
            prev = max(e.get("t1", e["t0"]) for e in es)
        reads = [e for e in ev if e["kind"] == "read"]
        for spec_flag, cls in ((False, "read"), (True, "spec")):
            iv = [(ms(e["t0"]), ms(e["t1"])) for e in reads if (e["t0"] < route[e["layer"]] - 1e-4) == spec_flag]
            for a, z in _union(iv):
                if a < span:
                    b.append(f'<rect class="{cls}" x="{X(a)}" y="{sy}" width="{max(X(min(z, span)) - X(a), 2)}" height="44" rx="4"/>')
    for t in range(0, 101, 20):
        b.append(f'<text class="t3" x="{px + t / span * pw}" y="538" font-size="16" text-anchor="middle">{t} ms</text>')
    b.append(legend(px, 582, [("attn", "attention + router"), ("ram", "expert compute"), ("read", "needed reads"), ("spec", "read-ahead")], gap=30))
    return svg(W, H, "\n".join(b), "Decode timeline with and without idle-window speculation")


# ------------------------------------------------------------------------------ progress

def _mark(machine, x, y, hollow=False):
    if machine == "M4":  # squares for M4, circles for M3: shape carries identity as well as color
        cls = "o-m4" if hollow else "d-m4 ring"
        return f'<rect class="{cls}" x="{x - 8}" y="{y - 8}" width="16" height="16" rx="3" stroke-width="{3 if hollow else 2.5}"/>'
    return f'<circle class="d-m3 ring" cx="{x}" cy="{y}" r="8.5" stroke-width="2.5"/>'


def progress():
    """Decode throughput across the optimizations (paper/logs/progress_summary.json)."""
    s = json.loads((ROOT / "paper" / "logs" / "progress_summary.json").read_text())
    W, H = 1280, 640
    py, ph, ymax = 150, 300, 1.75
    Y = lambda v: py + ph - v / ymax * ph  # noqa: E731
    b = [card(W, H),
         '<text class="t1" x="48" y="58" font-size="28" font-weight="700">Decode speed across the optimizations</text>',
         '<text class="t2" x="48" y="90" font-size="19">Left: numbers reported at each milestone (conditions differ). Right: matched blocks, same tokens and start state.</text>']

    def axes(px, pw, title):
        out = [f'<text class="t1" x="{px}" y="{py - 24}" font-size="19" font-weight="700">{title}</text>']
        for v in (0, 0.5, 1.0, 1.5):
            out.append(f'<line class="grid" x1="{px}" y1="{Y(v)}" x2="{px + pw}" y2="{Y(v)}" stroke-width="1"/>'
                       f'<text class="t3" x="{px - 12}" y="{Y(v) + 6}" font-size="16" text-anchor="end">{v:.1f}</text>')
        out.append(f'<line class="axis" x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke-width="1.5"/>')
        return out

    # (a) milestones
    px, pw = 110, 470
    b += axes(px, pw, "Reported at each milestone")
    b.append(f'<text class="t2" x="{px - 66}" y="{py + ph / 2}" font-size="17" transform="rotate(-90 {px - 66} {py + ph / 2})" text-anchor="middle">tokens/s</text>')
    tl = s["timeline"]
    X = lambda i: px + (i + 0.5) / len(tl) * pw  # noqa: E731
    b.append(f'<polyline class="link" points="{" ".join(f"{X(i):.1f},{Y(p["tok_s"]):.1f}" for i, p in enumerate(tl))}" fill="none" stroke-width="2"/>')
    for i, p in enumerate(tl):
        b.append(_mark(p["machine"], X(i), Y(p["tok_s"]), p["estimate"]))
        b.append(f'<text class="t1" x="{X(i)}" y="{Y(p["tok_s"]) - 18}" font-size="17" font-weight="700" text-anchor="middle">{p["tok_s"]:.2f}{" est." if p["estimate"] else ""}</text>')
        words = p["label"].split(" ", 1)
        b.append(f'<text class="t3" x="{X(i)}" y="{py + ph + 26}" font-size="16" text-anchor="middle">{p["date"][5:].replace("-", "/")} · {p["machine"]}</text>')
        for j, w in enumerate(words):
            b.append(f'<text class="t2" x="{X(i)}" y="{py + ph + 50 + 20 * j}" font-size="16" text-anchor="middle">{w}</text>')

    # (b) matched ladder
    px, pw = 720, 510
    b += axes(px, pw, "Matched blocks, one technique at a time")
    steps = [("serial", "Serial", "streaming"), ("overlap", "+ Overlap", "resident"),
             ("idle-window", "+ Next-layer", "speculation"), ("idle-window-cycle", "+ Cycle", "replacement")]
    X = lambda i: px + (i + 0.5) / len(steps) * pw  # noqa: E731
    for mach in ("M4", "M3"):
        v = s["ladder"][mach]
        pts = [(i, v[k]) for i, (k, _, _) in enumerate(steps) if k in v]
        b.append(f'<polyline class="l-{mach.lower()}" points="{" ".join(f"{X(i):.1f},{Y(t):.1f}" for i, t in pts)}" fill="none" stroke-width="3"/>')
        for i, t in pts:
            b.append(_mark(mach, X(i), Y(t)))
        i, t = pts[-1]
        gain = 100 * s["ladder_gain"][mach]
        dy = -20 if mach == "M3" else 34
        b.append(f'<text class="t1" x="{X(i)}" y="{Y(t) + dy}" font-size="17" font-weight="700" text-anchor="middle">{t:.2f} (+{gain:.0f}%)</text>')
        b.append(f'<text class="t2" x="{X(0) - 16}" y="{Y(v["serial"]) + 6}" font-size="16" text-anchor="end">{v["serial"]:.2f}</text>')
    for i, (_, l1, l2) in enumerate(steps):
        b.append(f'<text class="t2" x="{X(i)}" y="{py + ph + 30}" font-size="16" text-anchor="middle">{l1}</text>'
                 f'<text class="t2" x="{X(i)}" y="{py + ph + 50}" font-size="16" text-anchor="middle">{l2}</text>')
    ly = H - 44
    b.append(_mark("M4", 120, ly - 6) + f'<text class="t2" x="136" y="{ly}" font-size="17">M4 Air, shared desktop session</text>')
    b.append(_mark("M3", 440, ly - 6) + f'<text class="t2" x="456" y="{ly}" font-size="17">M3 Air, dedicated</text>')
    b.append(_mark("M4", 680, ly - 6, hollow=True) + f'<text class="t2" x="696" y="{ly}" font-size="17">extrapolated from the first layers</text>')
    return svg(W, H, "\n".join(b), "Decode speed across the optimizations: milestones and matched ladder")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figures = current_figures(ROOT / "paper" / "logs")
    figures.update(chat=terminal(), speed=speed(), timeline=timeline(), progress=progress())
    for name, content in figures.items():
        (OUT / f"{name}.svg").write_text(content, encoding="utf-8")
        print("wrote", OUT / f"{name}.svg")
