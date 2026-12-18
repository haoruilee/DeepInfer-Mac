"""Current README figures, drawn from released physical-machine experiment records."""
import gzip
import json
from pathlib import Path
import unicodedata

if __package__:
    from .readme_svg import arrow, card, circle, line, path, rect, svg, text
else:
    from readme_svg import arrow, card, circle, line, path, rect, svg, text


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
        self.prefill = jsonl(night / "deepseek-prefill-demand.jsonl")
        self.cohorts = jsonl(night / "deepseek-pipeline-cohorts.jsonl")
        self.refills = jsonl(night / "deepseek-four-live-refills.jsonl")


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


def device(x, y, w, h, chip, layers):
    """A schematic laptop with its measured layer assignment."""
    b = [rect(x + 13, y, w - 26, h - 18, "box", 12, 'stroke-width="1.7"'),
         rect(x + 25, y + 12, w - 50, h - 42, "gpu", 5, 'stroke-width="1"'),
         rect(x, y + h - 17, w, 10, "attn", 3),
         rect(x + w * 0.39, y + h - 17, w * 0.22, 4, "disk", 2),
         text(x + w / 2, y + 39, f"{chip} Air · 24 GB", 19, "t1", 700, "middle"),
         text(x + w / 2, y + 69, f"Layers {layers.replace('-', '–')}", 18, "accent", 500, "middle")]
    return b


def hero(m):
    """Lead with the actual four-Mac endurance run and independent local results."""
    h = 612
    r = m.marathon
    b = [card(W, h),
         text(56, 82, "DeepInfer-Mac", 56, weight=700),
         text(58, 126, "750B-class inference, on Apple Silicon", 30, "t1", 600),
         text(58, 158, "338 GiB checkpoint · SSD-backed MoE", 23, "t2"),
         text(56, 246, f"{r['tokens']:,}", 66, "accent", 700),
         text(59, 278, "DeepSeek output tokens in one four-Mac run", 22, "t1", 500),
         text(56, 350, f"{r['tok_s_all']:.1f}", 55, "accent", 700),
         text(218, 347, "tok/s · 100-step decode", 25, "t1", 600),
         text(58, 391, f"{r['prompts']} prompts · {r['rows'] * r['waves']:,} live rows · fan cooling", 21, "t2")]
    # Layers run clockwise on four real laptops. The return edge carries token feedback.
    positions = [(730, 96), (983, 96), (983, 253), (730, 253)]
    dw, dh = 218, 112
    cuts = r["stages"].split(",")
    b.extend([text(730, 63, "4 physical MacBook Airs · Thunderbolt", 23, "t1", 600),
              arrow(948, 143, 980, 143), arrow(1092, 208, 1092, 251),
              arrow(982, 300, 951, 300), arrow(839, 251, 839, 211)])
    for (x, y), chip, layers in zip(positions, m.chips, cuts):
        b.extend(device(x, y, dw, dh, chip, layers))
    b.append(text(730, 400, "Layer pipeline · hidden activations + token feedback", 18, "t2"))
    b.append(line(56, 430, W - 56, 430))
    stats = [
        (56, f"{m.prefix[-1]['context']:,}", "Real input tokens", f"DeepSeek bounded replay · {m.frontier_peak:.2f} GiB Metal"),
        (466, f"{decode_rate(m.resident[1]):.2f}", "Resident tok/s", "Qwen3-30B · 32 continuations"),
        (874, f"{m.short[-1]['seconds']:.2f} s", "128 SSD short queries", "Qwen3-30B · 512 MiB expert cache"),
    ]
    for x, value, label, detail in stats:
        b.extend([text(x, 500, value, 44, "accent", 700),
                  text(x, 534, label, 23, "t1", 600), text(x, 565, detail, 19, "t2")])
    return finish(b, h, "DeepInfer-Mac: a million output tokens on four physical Macs, resident Qwen and long-context DeepSeek")


def graph_axes(b, x, y, width, height, maximum, ticks):
    for value in ticks:
        yp = y + height - height * value / maximum
        b.append(line(x, yp, x + width, yp))
        b.append(text(x - 12, yp + 7, str(value), 18, "t2", anchor="end"))
    return lambda value: y + height - height * value / maximum


def cluster_results(m):
    h = 728
    b = heading("Four physical Macs: sustained generation and live serving",
                "DeepSeek-V4.1-Flash and Qwen 4-bit · measured layer pipelines", h)
    b.extend([text(48, 139, "DeepSeek · million-token endurance", 26, weight=700),
              text(48, 169, "Decode tok/s per 10-step block", 20, "t2"),
              text(685, 139, "Qwen · SSD-backed weak scaling", 26, weight=700),
              text(685, 169, "Late decode tok/s · 256 rows per wave", 20, "t2"),
              line(645, 123, 645, 446)])
    # The raw final-stage records report stage and idle time rounded to 0.1 s.
    x, y, pw, ph = 100, 190, 507, 183
    Y = graph_axes(b, x, y, pw, ph, 160, [0, 40, 80, 120, 160])
    points = [(x + pw * (i + 1) / len(m.block_rates), Y(v)) for i, v in enumerate(m.block_rates)]
    b.append(path(points, "l-ov", 4))
    for xp, yp in points:
        b.append(circle(xp, yp, 5, "ram"))
    for step in (10, 30, 50, 70, 100):
        b.append(text(x + pw * step / 100, y + ph + 25, step, 18, "t2", anchor="middle"))
    b.extend([text(x + pw / 2, 427, "Decode step (rounded final-stage timings)", 18, "t2", anchor="middle"),
              text(48, 460, f"{m.marathon['tok_s_all']:.1f} tok/s overall · {m.marathon['tok_s_second_half']:.1f} late", 22, "accent", 700)])
    x, pw = 735, 435
    Y = graph_axes(b, x, y, pw, ph, 350, [0, 100, 200, 300])
    series = [
        ("q14b", "l-iw", "spec", ("q14b_1mac_fnocache_b256", "q14b_2mac_weak_b512",
                                   "q14b_3mac_weak_b768", "q14b_4mac_w4_eq_b1024")),
        ("q30b", "l-ov", "ram", ("q30b_1mac_fnocache_b256", "q30b_2mac_weak_b512",
                                  "q30b_3mac_weak_b768", "q30b_4mac_w4_full_dp")),
    ]
    for _, lc, fill, keys in series:
        values = [m.scaling[key]["tok_s_second_half"] for key in keys]
        points = [(x + pw * i / 3, Y(v)) for i, v in enumerate(values)]
        b.append(path(points, lc, 4))
        for xp, yp in points:
            b.append(circle(xp, yp, 6, fill))
        xp, yp = points[-1]
        b.append(text(xp + 13, yp + 7, f"{values[-1]:.1f}", 22, "t1", 700))
    for i in range(4):
        b.append(text(x + pw*i/3, y+ph+25, f"{i+1}", 19, "t2", anchor="middle"))
    b.extend([rect(735, 412, 15, 15, "spec", 2), text(759, 425, "Qwen3-14B", 19, "t2"),
              rect(937, 412, 15, 15, "ram", 2), text(961, 425, "Qwen3-30B-A3B", 19, "t2"),
              text(685, 460, "Mac count · total rows 256 → 1,024", 20, "t2")])
    # Separate matched physical runs: a cohort changes read sharing at fixed total rows.
    b.append(line(48, 482, 1232, 482))
    b.append(text(48, 520, "Cohorts share expert reads across waves", 27, weight=700))
    b.append(text(48, 548, "Separate four-Mac Wi-Fi trials · eight 16-row waves · same token work", 20, "t2"))
    for x, title, rows, metric, total in [
        (48, "Fixed lengths · aggregate tok/s", m.cohorts, "tok_s_all", m.cohorts[0]["total_ids"]),
        (685, "Live refill · last-half tok/s", m.refills, "tok_s_second_half", m.refills[0]["ids_total"]),
    ]:
        a, c = (r["stages"][-1][metric] for r in rows)
        b.extend([text(x, 588, title, 21, "t1", 600),
                  text(x, 640, f"{a:.2f} → {c:.2f}", 40, "accent", 700),
                  text(x + 420, 638, f"+{(c/a-1)*100:.0f}%", 26, "accent3", 700)])
        detail = f"{total:,} matched IDs"
        if rows is m.refills:
            detail += f" · {rows[1]['stages'][-1]['swaps_executed']} live slot replacements"
        else:
            ratios = [sum(s["GB_per_stage"] for s in r["stages"]) for r in rows]
            detail += f" · {ratios[0]:.2f} → {ratios[1]:.2f} GB/wave-step"
        b.append(text(x, 680, detail, 19, "t2"))
    return finish(b, h, "Four-Mac endurance, Qwen weak scaling and exact matched cohort serving")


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
    h = 590
    r = m.multilingual
    b = heading("64 different prompts, generated together",
                f"Four-Mac trace · {r['rows']*r['waves']:,} in-flight rows · {r['steps']} decode steps · {r['tokens']:,} emitted tokens", h)
    b.append(text(48, 150, f"{r['tok_s_all']:.1f} tok/s", 34, "accent", 700))
    b.append(text(350, 147, "Observed aggregate decode · four representative recorded streams", 22, "t2"))
    init = m.trace[0]
    chosen = [(0, 0, "Mathematics · irrationality"), (1, 0, "中文 · 唐代长安城"),
              (2, 4, "日本語 · 参勤交代"), (3, 4, "Creative writing · lighthouse")]
    for j, (wave, slot, title) in enumerate(chosen):
        x = 48 + (j % 2)*610
        y = 182 + (j // 2)*181
        s = next(v for v in init["streams"] if v["wave"] == wave and v["slot"] == slot)
        output = s["first_text"] + "".join(v["pieces"][slot] for v in m.trace
                                          if v.get("event") == "wave_done" and v["wave"] == wave)
        b.append(rect(x, y, 574, 160, "box", 9, 'stroke-width="1.2"'))
        b.extend([text(x+20, y+31, title, 22, "t1", 700),
                  text(x+554, y+31, f"W{wave} · P{s['prompt_id']+1:02d}", 18, "accent", 600, "end"),
                  line(x+20, y+43, x+554, y+43)])
        if output.strip() and output.rstrip()[-1] not in ".?!。？！…":
            output = output.rstrip() + "…"
        for i, row in enumerate(wrap_excerpt(output, 49, 4)):
            b.append(text(x+20, y+70+i*25, row, 22, "t2"))
    b.append(text(48, h-32, "Text reconstructed from recorded token pieces · fan-cooled four-Air run with 64 distinct prompts", 19, "t2"))
    return finish(b, h, "Actual multilingual token excerpts from the 64-prompt four-Mac DeepSeek run")


def architecture(m):
    h = 546
    b = heading("Share computation and storage work across requests",
                "Resident Qwen, SSD streaming and distributed DeepSeek use the same execution principles", h)
    # One worker: independent requests enter a scheduler; only distinct prefixes transform.
    b.extend([text(48, 143, "DeepSeek prefix coalescing", 22, weight=700),
              text(377, 143, "Distinct live prefixes", 22, weight=700),
              text(748, 143, "Demand-first expert slab", 22, weight=700)])
    for i, label in enumerate(("A", "A", "B", "C", "C", "D")):
        x = 48 + i*43
        b.append(rect(x, 160, 35, 44, "gpu", 5))
        b.append(text(x+17.5, 188, label, 20, "t1", 600, "middle"))
    b.append(arrow(313, 182, 366, 182))
    for i, label in enumerate(("A", "B", "C", "D")):
        x = 377+i*64
        b.append(rect(x, 159, 51, 47, "gpu", 5))
        b.append(text(x+25.5, 188, label, 22, "t1", 600, "middle"))
    b.extend([arrow(648, 182, 735, 182), rect(748, 158, 214, 56, "gpu", 7),
              text(855, 182, "Selected expert union", 19, "t1", 600, "middle"),
              text(855, 202, "bounded MLX slots", 18, "t2", anchor="middle"),
              rect(1014, 158, 218, 56, "ssdbox", 7),
              text(1123, 182, "Resident or SSD", 21, "t1", 600, "middle"),
              text(1123, 202, "load missing weights", 17, "t2", anchor="middle"),
              arrow(1013, 186, 967, 186, "read"),
              text(48, 244, "Identical prefixes share rows; each sample draws independently.", 20, "t2"),
              text(748, 244, "Lease current demand before read-ahead.", 20, "t2"),
              line(48, 269, 1232, 269),
              text(48, 305, "Physical layer pipeline · one expert sweep per cohort", 25, weight=700)])
    stages = [s["layers"] for s in m.cohorts[1]["stages"]]
    for i, layers in enumerate(stages):
        x = 48+i*306
        b.extend([rect(x, 324, 260, 124, "box", 9, 'stroke-width="1.5"'),
                  text(x+20, 354, f"Mac {i+1} · layers {layers.replace('-', '–')}", 21, "t1", 700),
                  rect(x+20, 366, 100, 39, "gpu", 5),
                  text(x+70, 392, "Wave A", 19, "accent", 600, "middle"),
                  rect(x+140, 366, 100, 39, "gpu", 5),
                  text(x+190, 392, "Wave B", 19, "accent", 600, "middle"),
                  text(x+130, 433, "shared expert reads · stage KV", 17, "t2", anchor="middle")])
        if i < 3:
            b.append(arrow(x+262, 387, x+302, 387))
    base, opt = (r["stages"][-1]["tok_s_all"] for r in m.cohorts)
    b.extend([text(48, 488, "Cohorts keep separate sequence state while sharing the resident expert union.", 20, "t2"),
              text(48, 518, f"Measured four-Mac fixed-stage cohort: {base:.2f} → {opt:.2f} tok/s · all 2,048 output IDs agree", 21, "accent", 600)])
    return finish(b, h, "Unified-memory expert slabs, shared prefixes and four-stage cohort pipeline")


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
