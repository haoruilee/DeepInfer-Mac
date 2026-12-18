"""Current README figures, drawn from released physical-machine experiment records."""
import gzip
import json
from pathlib import Path
import unicodedata

if __package__:
    from .readme_svg import arrow, card, circle, esc, legend, line, path, rect, svg, terminal_body, text
else:
    from readme_svg import arrow, card, circle, esc, legend, line, path, rect, svg, terminal_body, text


W = 1280
MARATHON = "fan_p4_v5_marathon100_mixed64_b2560"
MULTILINGUAL = "fan_p4_v5_mixed64_yoco_b3328"


def jsonl(pathname):
    return [json.loads(row) for row in pathname.read_text().splitlines() if row.strip()]


def keyed(rows, field):
    return {row[field]: row for row in rows}


def decode_rate(row):
    return row["rows"] * (row["tokens"] - 1) / (row["seconds"] - row["first_all_s"])


class Measurements:
    """Select the published controls once for all the panels."""
    def __init__(self, logs: Path):
        night = logs / "night18"
        cluster = json.loads((logs / "cluster_scaling.json").read_text())
        self.marathon = cluster["runs"][MARATHON]
        self.multilingual = cluster["runs"][MULTILINGUAL]
        self.chips = [node["model"].split("Air ")[1].split()[0]
                      for node in cluster["cluster_hardware"]]
        with gzip.open(logs / "cluster_step_traces.json.gz", "rt") as f:
            wave_records = json.load(f)["runs"][MARATHON]["rank_3"]["wave_records"]
        self.block_rates = []
        for start in range(0, self.marathon["steps"], 10):
            block = [r for r in wave_records if start <= r["tok"] < start + 10]
            self.block_rates.append(self.marathon["rows"] * len(block) /
                                    sum(r["stage_s"] + r["idle_s"] for r in block))
        with gzip.open(logs / "live_64prompt_v5_trace.jsonl.gz", "rt") as f:
            self.trace = [json.loads(row) for row in f if row.strip()]

        self.scaling = json.loads((logs / "cross_model_generality.json").read_text())["runs"]
        resident = keyed(jsonl(night / "qwen30-resident-32.jsonl"), "run")
        self.resident = (resident["qwen-wide-mlx-lm-32"], resident["qwen-product32r-fixed-32"])
        http = keyed(jsonl(night / "qwen30-llamacpp-b32.jsonl"), "sample")
        self.http_native = [http[k]["completed_s"] for k in
                            ("local-h2h-native-b32-q4_0-256-0",
                             "local-h2h-native-b32-q4_0-256-repeat")]
        self.http_ours = [http[k]["complete_s"] for k in
                          ("local-h2h-qwen-b32-http-1", "local-h2h-qwen-b32-http-2")]
        self.http_accuracy = (http["local-h2h-native-b32-q4_0-256-0"]["correct"],
                              http["local-h2h-qwen-b32-http-short"]["correct"])
        burst = keyed(jsonl(night / "qwen30-streamed-128.jsonl"), "sample")
        self.short = [burst[k] for k in ("short8", "short16", "short64", "qwen-group-main128")]
        long = keyed(jsonl(night / "qwen30-streamed-512.jsonl"), "sample")
        self.long = [long[k] for k in ("qwen-streamed-512-long-256",
                                     "qwen-streamed-512-long-512",
                                     "qwen-streamed-512-long-64-final")]
        docs = jsonl(night / "qwen30-borrowed-prefix.jsonl")
        self.documents = [next(r for r in docs if r.get("arm") == k) for k in
                          ("qwen-packed-fork-b25", "qwen-borrowed-b25",
                           "qwen-borrowed-final-da25")]
        self.document_native = next(r for r in docs if r["mode"] == "mlx-single" and r.get("kv_bits") == 8)
        frontier = jsonl(night / "deepseek-real-long-frontier.jsonl")
        self.prefix = [r for r in frontier if r["stage"] == "chunk"]
        self.append = [r for r in frontier if r["stage"] == "append"]
        self.frontier_peak = max(r.get("peak_mlx_bytes", 0) for r in frontier) / 2**30
        self.cohorts = jsonl(night / "deepseek-pipeline-cohorts.jsonl")


def heading(title, subtitle, height):
    return [card(W, height), text(48, 58, title, 34, weight=700), text(48, 91, subtitle, 21, "t2")]


def finish(body, height, title):
    return svg(W, height, "\n".join(body), title)


def bar_row(x, y, label, value, maximum, width, value_label, ours=False, label_width=155):
    """A horizontal comparison rooted at zero; the display value can include repeat ranges."""
    start = x + label_width
    return [
        text(x, y + 6, label, 21, "t1", 600 if ours else 400),
        rect(start, y - 13, width, 26, "disk", 4),
        rect(start, y - 13, width * value / maximum, 26, "ram" if ours else "attn", 4),
        text(start + width + 12, y + 7, value_label, 22, "accent" if ours else "t1", 700),
    ]


def hero(m):
    """The original one-square-per-GiB hero, with current local and cluster results."""
    h = 520
    total_gib, resident_gib = 338, 7.6  # Converted DeepSeek checkpoint; see README weight format.
    gx, gy, cols, cell, gap = 680, 100, 26, 17, 4
    r = m.marathon
    b = [
        card(W, h),
        '<text class="t3" x="64" y="104" font-size="19" font-weight="600" letter-spacing="1.5">DEEPSEEK · QWEN3 · MLX · APPLE SILICON</text>',
        '<text class="t1" x="64" y="172" font-size="60" font-weight="700" letter-spacing="-1">DeepInfer-Mac</text>',
        text(64, 232, "A 750B-class model", 33, weight=600),
        text(64, 274, "on a 24 GB MacBook Air.", 33, weight=600),
        text(64, 324, f"{total_gib} GiB of weights, {resident_gib} GiB resident.", 20, "t2"),
        text(64, 354, "Share expert reads and live prefixes across", 20, "t2"),
        text(64, 384, "requests, on one Mac or a four-Mac pipeline.", 20, "t2"),
        text(gx, 80, "Each square = 1 GiB of converted weights", 17, "t3"),
    ]
    for i in range(total_gib):
        row, col = divmod(i, cols)
        cls = "ram" if i < round(resident_gib) else "disk"
        b.append(rect(gx + col * (cell + gap), gy + row * (cell + gap), cell, cell, cls, 3))
    b.append(legend(gx, gy + ((total_gib + cols - 1) // cols) * (cell + gap) + 30,
                    [("ram", f"{resident_gib} GiB resident"), ("disk", "SSD weights")], gap=44))
    stats = [
        (f"{m.prefix[-1]['context'] / 1000:.0f}K", "real input tokens"),
        (f"{decode_rate(m.resident[1]):.1f}", "Qwen resident tok/s"),
        (f"{r['tok_s_all']:.1f}", "tok/s on 4 Macs"),
    ]
    for j, (value, label) in enumerate(stats):
        x = 64 + j * 200
        b.extend([text(x, 440, value, 44, "accent", 700),
                  text(x, 470, label, 17, "t2")])
    b.extend([text(gx, 451, f"{r['tokens']:,} tokens on four Macs", 23, weight=600),
              text(gx, 481, f"{r['prompts']} prompts · {r['rows'] * r['waves']:,} rows · {r['steps']} decode steps", 17, "t2")])
    return finish(b, h, "DeepInfer-Mac: 338 GiB of weights, 7.6 GiB resident, and a million-token four-Mac run")


def graph_axes(b, x, y, width, height, maximum, ticks):
    for value in ticks:
        yp = y + height - height * value / maximum
        b.append(line(x, yp, x + width, yp, "grid", 1))
        b.append(text(x - 12, yp + 6, str(value), 17, "t3", anchor="end"))
    b.append(line(x, y + height, x + width, y + height, "axis", 1.5))
    return lambda value: y + height - height * value / maximum


def cluster_results(m):
    """The original paired-curve layout, applied to physical cluster measurements."""
    h = 520
    b = [card(W, h),
         text(48, 58, "Sustained decode and multi-Mac scaling", 28, weight=700),
         text(48, 90, "DeepSeek-V4.1-Flash and Qwen 4-bit · physical MacBook Airs, 24 GB each", 19, "t2")]
    r = m.marathon
    x, y, pw, ph = 100, 172, 500, 235
    b.extend([text(x, 126, f"DeepSeek · {r['tokens']:,} generated tokens", 20, weight=700),
              text(x, 151, f"4 Macs, {r['rows'] * r['waves']:,} rows · tok/s per 10-step block", 17, "t2")])
    # Final-stage records report stage and idle time rounded to 0.1 s.
    Y = graph_axes(b, x, y, pw, ph, 160, [0, 40, 80, 120, 160])
    points = [(x + pw * (i + 1) / len(m.block_rates), Y(v)) for i, v in enumerate(m.block_rates)]
    b.append(path(points, "l-ov", 3))
    for xp, yp in points:
        b.append(circle(xp, yp, 6, "d-ov ring", 'stroke-width="2"'))
    for xp, yp, value in [(*points[0], m.block_rates[0]), (*points[-1], m.block_rates[-1])]:
        b.append(text(xp, yp - 14, f"{value:.1f}", 17, "t1", 700, "middle"))
    for step in (10, 30, 50, 70, 100):
        b.append(text(x + pw * step / 100, y + ph + 25, step, 17, "t3", anchor="middle"))
    b.extend([text(x + pw / 2, 454, "Decode step (rounded final-stage timings)", 17, "t2", anchor="middle"),
              text(x, 490, f"{r['tok_s_all']:.1f} tok/s overall · {r['tok_s_second_half']:.1f} in the last half", 19, "accent", 600)])

    x, pw = 730, 440
    b.extend([text(x, 126, "Qwen · SSD-backed weak scaling", 20, weight=700),
              text(x, 151, "256 rows per wave · late decode tok/s", 17, "t2")])
    Y = graph_axes(b, x, y, pw, ph, 350, [0, 100, 200, 300])
    series = [
        ("l-iw", "d-iw", ("q14b_1mac_fnocache_b256", "q14b_2mac_weak_b512",
                         "q14b_3mac_weak_b768", "q14b_4mac_w4_eq_b1024")),
        ("l-ov", "d-ov", ("q30b_1mac_fnocache_b256", "q30b_2mac_weak_b512",
                         "q30b_3mac_weak_b768", "q30b_4mac_w4_full_dp")),
    ]
    for lc, fill, keys in series:
        values = [m.scaling[key]["tok_s_second_half"] for key in keys]
        points = [(x + pw * i / 3, Y(v)) for i, v in enumerate(values)]
        b.append(path(points, lc, 3))
        for xp, yp in points:
            b.append(circle(xp, yp, 7, f"{fill} ring", 'stroke-width="2.5"'))
        xp, yp = points[-1]
        b.append(text(xp + 14, yp + 6, f"{values[-1]:.1f}", 19, "t1", 700))
    for i in range(4):
        b.append(text(x + pw * i / 3, y + ph + 25, i + 1, 17, "t3", anchor="middle"))
    b.extend([text(x + pw / 2, 454, "Mac count · total rows 256 → 1,024", 17, "t2", anchor="middle"),
              legend(x, 490, [("d-iw", "Qwen3-14B"), ("d-ov", "Qwen3-30B-A3B")])])
    return finish(b, h, "Four-Mac million-token endurance and Qwen weak-scaling curves")


def serving_results(m):
    h = 470
    b = heading("Same M4 Air · Qwen3-30B-A3B",
                "32 concurrent 128-token continuations · 4,096 generated tokens per run", h)
    b.extend([text(48, 148, "Resident decode (tok/s)", 27, weight=700),
              text(48, 179, "Higher is better · same 4-bit MLX checkpoint", 20, "t2"),
              text(685, 148, "HTTP streaming completion (s)", 27, weight=700),
              text(685, 179, "Lower is better · best of repeated runs", 20, "t2"),
              line(646, 124, 646, 420)])
    a, best = (decode_rate(r) for r in m.resident)
    b.extend(bar_row(48, 229, "MLX-LM", a, 150, 250, f"{a:.2f}", label_width=170))
    b.extend(bar_row(48, 278, "DeepInfer-Mac", best, 150, 250, f"{best:.2f}", True, 170))
    b.extend([text(48, 350, f"+{(best/a-1)*100:.1f}%", 43, "accent", 700),
              text(48, 385, f"Separate exact-answer check: {m.resident[1]['accuracy']}/16 each", 20, "t2"),
              text(48, 412, f"Peak Metal: {m.resident[0]['peak_mlx_bytes']/2**30:.2f} → {m.resident[1]['peak_mlx_bytes']/2**30:.2f} GiB", 20, "t2")])
    slow, fast = min(m.http_native), min(m.http_ours)
    b.extend(bar_row(685, 229, "llama.cpp", slow, 52, 215,
                     f"{slow:.2f}–{max(m.http_native):.2f}", label_width=170))
    b.extend(bar_row(685, 278, "DeepInfer-Mac", fast, 52, 215,
                     f"{fast:.2f}–{max(m.http_ours):.2f}", True, 170))
    b.extend([text(685, 350, f"{slow/fast:.2f}×", 43, "accent", 700),
              text(685, 385, "GGUF Q4_K_M vs MLX 4-bit · different formats", 20, "t2"),
              text(685, 412, f"Short-answer check: {m.http_accuracy[0]}/16 vs {m.http_accuracy[1]}/16", 20, "t2")])
    return finish(b, h, "Same-M4 resident Qwen comparison with MLX-LM and HTTP comparison with llama.cpp")


def streaming_results(m):
    h = 568
    b = heading("SSD-backed Qwen3-30B · 512 MiB expert slab",
                "Use wider waves to share model reads across queued requests", h)
    b.extend([text(48, 142, "128 short queries · completion time (s)", 25, weight=700),
              text(685, 142, "512 explanations × 32 tokens (s)", 25, weight=700),
              line(646, 119, 646, h-46)])
    for i, (label, r) in enumerate(zip(("8 · legacy", "16 · default", "64", "128 · grouped"), m.short)):
        b.extend(bar_row(48, 194 + i*48, label, r["seconds"], 180, 280, f"{r['seconds']:.2f}",
                         r is m.short[-1], label_width=165))
    first_a, first_b = m.short[1], m.short[-1]
    b.extend([text(48, 418, f"{first_a['seconds']/first_b['seconds']:.2f}×", 43, "accent", 700),
              text(191, 414, "faster entire burst vs width 16", 22, "t1", 600),
              text(48, 457, f"{sum(r['correct'] for r in first_b['results'])}/128 correct · all replies match", 20, "t2"),
              text(48, 487, f"Expert reads {first_a['bytes']/1e9:.1f} → {first_b['bytes']/1e9:.1f} GB", 20, "t2"),
              text(48, 517, f"First completed reply: {min(r['complete_s'] for r in first_a['results']):.2f} → {min(r['complete_s'] for r in first_b['results']):.2f} s", 20, "t2")])
    a, c, follow = m.long
    for i, r in enumerate((a, c)):
        b.extend(bar_row(685, 205 + i*59, f"Width {r['compact_rows']}", r["seconds"], 420, 260,
                         f"{r['seconds']:.2f}", r is c, 140))
    b.extend([text(685, 346, f"{a['seconds']/c['seconds']:.2f}×", 43, "accent", 700),
              text(836, 342, "faster whole burst", 22, "t1", 600),
              text(685, 383, f"All {c['requests']*c['output_per_row']:,} output tokens · 512 rows reach cap", 21, "t2"),
              text(685, 414, f"First reply: {min(r['complete_s'] for r in a['results']):.2f} → {min(r['complete_s'] for r in c['results']):.2f} s", 20, "t2"),
              line(685, 437, 1232, 437),
              text(685, 474, f"{follow['requests']*follow['output_per_row']:,} tokens", 28, "accent", 700),
              text(685, 503, f"64-token follow-up · {follow['seconds']:.2f} s · {follow['peak_mlx_bytes']/2**30:.2f} GiB peak Metal", 19, "t2")])
    return finish(b, h, "128 and 512 request SSD-backed Qwen comparisons at a fixed 512 MiB expert cache")


def contexts(m):
    h = 566
    b = heading("Long-context execution and shared document pages",
                "Two distinct real-model workloads on a 24 GB M4 Air", h)
    b.extend([text(48, 141, "DeepSeek · real bounded prefix", 26, weight=700),
              text(48, 190, f"{m.prefix[-1]['context']:,}", 49, "accent", 700),
              text(334, 185, "input tokens", 24, "t1", 600),
              text(48, 222, f"{m.frontier_peak:.2f} GiB peak Metal · {m.prefix[-1]['cumulative_s']/3600:.2f} h cold build", 21, "t2"),
              text(685, 141, "Qwen · warm document lookups", 26, weight=700),
              text(685, 177, "25,776 input tokens · four questions · seconds", 21, "t2"),
              line(645, 119, 645, h-39)])
    x, y, pw, ph = 105, 250, 483, 190
    Y = graph_axes(b, x, y, pw, ph, 24, [0, 8, 16, 24])
    length = m.prefix[-1]["context"]
    pts = [(x + pw * r["context"] / length, Y(r["peak_mlx_bytes"] / 2**30)) for r in m.prefix]
    b.append(path(pts, "l-ov", 3.6))
    final_append = [r for r in m.append if r["context"] == length]
    peak = max(r["peak_mlx_bytes"] for r in final_append) / 2**30
    b.append(circle(x + pw, Y(peak), 6, "spec"))
    for i in range(5):
        b.append(text(x + pw*i/4, y+ph+26, f"{round(length*i/4000)}k" if i else "0", 18, "t2", anchor="middle"))
    b.extend([text(48, 494, "Blue: Metal peak per prefix chunk (GiB)", 19, "t2"),
              text(48, 524, "Green: final 256-token append · 8 layers + logits exact", 19, "t2")])
    old, _, release = m.documents
    fastest, slowest = sorted(r["complete_s"] for r in m.documents[1:])
    native = m.document_native
    b.extend(bar_row(685, 230, "Copy pages", old["complete_s"], 13, 240, f"{old['complete_s']:.2f}", label_width=160))
    b.extend(bar_row(685, 282, "MLX-LM 8bit", native["complete_s"], 13, 240, f"{native['complete_s']:.2f}", label_width=160))
    b.extend(bar_row(685, 334, "Borrow pages", fastest, 13, 240, f"{fastest:.2f}–{slowest:.2f}", True, 160))
    b.extend([text(685, 405, f"{old['complete_s']/slowest:.2f}–{old['complete_s']/fastest:.2f}×", 38, "accent", 700),
              text(916, 401, "faster vs copying full pages", 20, "t1", 600),
              text(685, 445, f"Warm burst · {release['correct']}/4 correct · all 22 IDs match prior path", 20, "t2"),
              text(685, 474, f"Peak Metal {old['peak_mlx_bytes']/2**30:.2f} → {release['peak_mlx_bytes']/2**30:.2f} GiB", 20, "t2"),
              text(685, 503, f"Cached prefix build: ≈{round(release['prefix_build_s'])} s, timed separately", 20, "t2")])
    return finish(b, h, "Measured DeepSeek half-million-token prefix capacity and warm Qwen document latency")


def wrap_excerpt(value, units, max_lines):
    """Wrap recorded Unicode token pieces into short, legible lines."""
    value = " ".join(value.split())
    output, buf, used = [], "", 0
    for ch in value:
        width = 2 if unicodedata.east_asian_width(ch) in ("F", "W") else 1
        if used + width > units:
            # Prefer a word boundary for Latin text. CJK can break between characters.
            cut = buf.rfind(" ")
            if cut >= units // 2 and unicodedata.east_asian_width(ch) not in ("F", "W"):
                output.append(buf[:cut])
                buf = buf[cut + 1:]
                used = sum(2 if unicodedata.east_asian_width(c) in ("F", "W") else 1 for c in buf)
            else:
                output.append(buf.rstrip())
                buf, used = "", 0
        if ch != " " or buf:
            buf += ch
            used += width
    if buf:
        output.append(buf.rstrip())
    if len(output) > max_lines:
        output = output[:max_lines]
        output[-1] = output[-1].rstrip() + "…"
    return output


def recorded_showcase(m):
    """A terminal-style replay of the real four-Mac trace, beside the original chat."""
    r = m.multilingual
    lines, y = [], 91

    def terminal_text(x, value, color, bold=False):
        lines.append(f'<text class="mono" x="{x}" y="{y}" font-size="20" fill="{color}" '
                     f'font-weight="{700 if bold else 400}" xml:space="preserve">{esc(value)}</text>')

    terminal_text(40, f"trace  ·  {r['prompts']} prompts  ·  {r['rows'] * r['waves']:,} rows  ·  {r['steps']} decode steps", "#8b949e")
    y += 32
    terminal_text(40, f"{r['tokens']:,} generated tokens  ·  {r['tok_s_all']:.1f} tok/s aggregate decode", "#79c0ff", True)
    y += 44
    init = m.trace[0]
    for wave, slot in [(0, 0), (1, 0), (2, 4), (3, 4)]:
        s = next(v for v in init["streams"] if v["wave"] == wave and v["slot"] == slot)
        output = s["first_text"] + "".join(v["pieces"][slot] for v in m.trace
                                           if v.get("event") == "wave_done" and v["wave"] == wave)
        if output.strip() and output.rstrip()[-1] not in ".?!。？！…":
            output = output.rstrip() + "…"
        terminal_text(40, f"w{wave}:p{s['prompt_id'] + 1:02d}>", "#79c0ff", True)
        for row in wrap_excerpt(s["prompt"], 88, 2):
            terminal_text(150, row, "#e6edf3")
            y += 30
        terminal_text(40, "ds>", "#ffa657", True)
        for row in wrap_excerpt(output, 88, 2):
            terminal_text(150, row, "#c9d1d9")
            y += 30
        y += 12
    h = y + 13
    caption = f"{r['n_macs']} MacBook Airs · {m.chips.count('M4')}× M4 + {m.chips.count('M3')}× M3 · DeepSeek-V4.1-Flash"
    return svg(W, h, terminal_body(W, h, caption, lines),
               "Recorded prompts and token excerpts from the 64-prompt four-Mac DeepSeek run")


def component(x, y, w, h, title, details):
    b = [rect(x, y, w, h, "box", 10, 'stroke-width="1.5"'),
         text(x + w / 2, y + 34, title, 21, weight=600, anchor="middle")]
    for i, detail in enumerate(details):
        b.append(text(x + w / 2, y + 62 + i * 25, detail, 17, "t2", anchor="middle"))
    return b


def architecture(m):
    """Keep the original GPU/SSD schematic and extend it with the physical cohort pipeline."""
    h = 731
    b = [
        card(W, h),
        text(48, 60, "One layer of a decode step (×40 per token)", 28, weight=700),
        text(48, 92, "Dense weights stay in memory. Demand leases reserve expert slots before optional read-ahead.", 19, "t2"),
        rect(40, 120, 780, 340, "gpu", 14, 'stroke-width="1.5" stroke-dasharray="6 5"'),
        '<text class="accent" x="62" y="150" font-size="17" font-weight="700" letter-spacing="1">UNIFIED MEMORY · GPU</text>',
        rect(990, 120, 250, 340, "ssdbox", 14, 'stroke-width="1.5" stroke-dasharray="6 5"'),
        '<text class="accent2" x="1010" y="150" font-size="17" font-weight="700" letter-spacing="1">INTERNAL SSD</text>',
    ]
    for x, y, width, height, title, details in [
        (62, 172, 220, 120, "Attention", ["sparse attention,", "indexer, mHC"]),
        (312, 172, 200, 120, "Router", ["6 experts per token", "union across rows"]),
        (542, 172, 256, 120, "Expert cache", ["MLX slab slots", "demand leases"]),
        (542, 318, 256, 104, "gather_qmm", ["resident + misses", "quantized matmuls"]),
        (1008, 172, 214, 120, "Routed experts", ["40 × 384, 2–4-bit", "208 GiB"]),
        (1008, 318, 214, 104, "Engram tables", ["4-bit rows", "114 GiB"]),
    ]:
        b.extend(component(x, y, width, height, title, details))
    b.extend([
        arrow(282, 232, 310, 232), arrow(512, 232, 540, 232), arrow(670, 292, 670, 316),
        arrow(1006, 205, 800, 205, "read"), arrow(1006, 262, 800, 262, "spec"),
        text(903, 195, "demand misses", 17, "accent2", 600, "middle"),
        text(903, 292, "optional", 17, "accent3", 600, "middle"),
        text(903, 314, "read-ahead", 17, "accent3", 600, "middle"),
        text(903, 336, "after leases", 17, "accent3", 600, "middle"),
        line(1115, 422, 1115, 444, "wire-read", 2, 'stroke-dasharray="5 4"'),
        line(1115, 444, 172, 444, "wire-read", 2, 'stroke-dasharray="5 4"'),
        line(172, 444, 172, 306, "wire-read", 2, 'stroke-dasharray="5 4"'),
        '<path class="ah-read" d="M172 294 l-6 12 h12 z"/>',
        text(330, 434, "Engram rows (layers 1, 14)", 16, "t2", anchor="middle"),
        text(48, 510, "Four physical Macs · layer pipeline", 24, weight=700),
        text(48, 536, "Two-wave cohorts share expert reads with separate sequence state. Activations flow between stages.", 19, "t2"),
    ])
    for i, stage in enumerate(m.cohorts[1]["stages"]):
        x = 48 + i * 306
        layers = stage["layers"].replace("-", "–")
        b.extend([
            rect(x, 552, 260, 98, "box", 10, 'stroke-width="1.5"'),
            text(x + 130, 579, f"Mac {i + 1} · layers {layers}", 19, weight=600, anchor="middle"),
            rect(x + 20, 592, 100, 36, "gpu", 5),
            text(x + 70, 616, "Wave A", 18, "accent", 600, "middle"),
            rect(x + 140, 592, 100, 36, "gpu", 5),
            text(x + 190, 616, "Wave B", 18, "accent", 600, "middle"),
        ])
        if i < 3:
            b.append(arrow(x + 262, 601, x + 302, 601))
    base, opt = (r["stages"][-1]["tok_s_all"] for r in m.cohorts)
    b.extend([
        text(48, 680, "Each stage leases one expert union for the pair; wave-local KV stays on that stage.", 18, "t2"),
        text(48, 707, f"Matched four-Mac cohort: {base:.2f} → {opt:.2f} tok/s · all {m.cohorts[1]['total_ids']:,} output IDs agree",
             19, "accent", 600),
    ])
    return finish(b, h, "DeepSeek SSD streaming, demand leases and four-Mac layer pipeline with two-wave cohorts")


def current_figures(logs: Path):
    m = Measurements(logs)
    return {
        "hero": hero(m),
        "serving": serving_results(m),
        "cluster": cluster_results(m),
        "showcase": recorded_showcase(m),
        "architecture": architecture(m),
        "streaming": streaming_results(m),
        "context": contexts(m),
    }
