"""Print every table of this bundle from the JSONL files: python make_tables.py [bundle folder]"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
CAPS = {"m4-layer2-262144.npz": "262K", "m4-layer2-393216.npz": "393K", "m4-layer2-524288.npz": "524K"}
NAME = {"tiled": "`tiled`", "block": "`block`", "chunked": "`chunked`, 4096 keys", "chunked@8192": "`chunked`, 8192 keys",
        "chunked@2048": "`chunked`, 2048 keys", "chunked@16384": "`chunked`, 16384 keys", "pairs": "tiles in pairs",
        "default": "engine default", "default+wide": "engine default + option", "block+wide": "`block` + option",
        "block_recompute": "`block_recompute`", "scan4": "scan4"}
OPTION = "DEEPINFER_BLOCK_WIDE_REDUCE=1"
RUNS = ("sweep-1", "sweep-2", "wide-solo", "wide-mix", "other-opt-ins")   # folders of harness runs
LABEL = {"tick": ", helper thread sleeping 20 µs", "nt": ", no high-peak mode in the mix", "scan4": ", scan4"}
# The maintainer's M4 record: paper/logs/optimization-roadmap-20261221/item01-dosa-captured-f850893.jsonl
M4 = {"262K": dict(tiled=121.0, block=126.5, chunked=139.8), "393K": dict(tiled=184.7, block=194.1, chunked=206.5),
      "524K": dict(tiled=248.7, block=259.7, chunked=272.7)}


def load(folder):
    rows, heads, parts = defaultdict(list), {}, defaultdict(list)
    for path in sorted((ROOT / folder).glob("*-r[0-9].jsonl")):
        arm, rep = path.stem.rsplit("-r", 1)
        for line in path.read_text().splitlines():
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            if arm == "parts":
                parts[r["capture"]].append(r)
            elif r.get("header"):
                heads[arm, rep] = r
            elif r["capture"] in CAPS:
                rows[arm, CAPS[r["capture"]], r["mode"]].append((rep, r))
    return rows, heads, parts


def ms(rows, arm, cap, mode):
    v = sorted(rows.get((arm, cap, mode), []))
    return " / ".join(f"{r['median_ms']:.0f}" for _, r in v) if v else ""


def trials(rows, arm, cap, mode):
    return [t["ms"] for _, r in sorted(rows.get((arm, cap, mode), [])) for t in r["trials"]]


def paths(rows, arm, cap, mode):
    out = []
    for _, r in sorted(rows.get((arm, cap, mode), [])):
        for p in r["paths"]:
            names = p.replace("'", "").strip("[]").split(", ")
            label = names[0] if len(names) == 1 else f"{names[0]} ×{len(names)}" if len(set(names)) == 1 else " + ".join(names)
            if label not in out:
                out.append(label)
    return "; ".join(out)


def paired(rows, arm, cap, a, b):
    """Trial by trial (the modes of one arm are interleaved): how often `a` is faster than `b`, and the mean ratio."""
    x, y = trials(rows, arm, cap, a), trials(rows, arm, cap, b)
    if not x or len(x) != len(y):
        return ""
    return f"{sum(p < q for p, q in zip(x, y))}/{len(x)}, {100 * (mean(p / q for p, q in zip(x, y)) - 1):+.0f}%"


def held(heads, arm):
    return heads[arm, "1"]["ballast_gib"]


def check(folder):
    rows, heads, parts = load(folder)
    n = sum(len(v) for v in rows.values())
    bad = [(k, rep) for k, v in rows.items() for rep, r in v if not (r["exact_dense"] and r["exact_capture"])]
    swap = sorted({h["swap_used_mb"] for h in heads.values()} | {r["swap_used_mb"] for v in rows.values() for _, r in v})
    return n, bad, swap, parts


def table(folder, modes, arms=None, with_path=("default",), caps=("262K", "393K", "524K")):
    rows, heads, _ = load(folder)
    arms = arms or sorted({a for a, _, _ in rows}, key=lambda a: (held(heads, a), a))
    for cap in caps:
        print(f"\n{cap} capture ({next(r['keys'] for (a, c, m), v in rows.items() if c == cap for _, r in v):,} keys):\n")
        head = "| memory held, GiB | " + " | ".join(NAME[m] for m in modes)
        for m in with_path:
            head += f" | path of {NAME[m]}"
        print(head + " | swap in use after, MB |")
        print("|---:|" + "---:|" * len(modes) + "---|" * len(with_path) + "---:|")
        for arm in arms:
            if not any((arm, cap, m) in rows for m in modes):
                continue
            reps = sorted({rp for m in modes for rp, _ in rows.get((arm, cap, m), [])})
            swap = " / ".join(f"{max(r['swap_used_mb'] for m in modes for rp, r in rows.get((arm, cap, m), []) if rp == rep):.0f}" for rep in reps)
            line = f"| {held(heads, arm):g}{LABEL.get(arm.split('-', 1)[1], '') if '-' in arm else ''} | "
            line += " | ".join(ms(rows, arm, cap, m) for m in modes)
            for m in with_path:
                line += f" | {paths(rows, arm, cap, m)}"
            print(line + f" | {swap} |")


def peaks(folder, modes, caps=("262K", "393K", "524K")):
    rows, _, _ = load(folder)
    print("\n| capture | " + " | ".join(NAME[m] for m in modes) + " |")
    print("|---|" + "---:|" * len(modes))
    for cap in caps:
        cells = []
        for m in modes:
            v = [r["peak_above_ballast_gib"] for (a, c, mm), rs in rows.items() if c == cap and mm == m for _, r in rs]
            cells.append(f"{max(v):.2f}" if v else "")
        print(f"| {cap} | " + " | ".join(cells) + " |")


def parts_table(folder):
    _, _, parts = load(folder)
    print("\n| capture | keys | tile scorer, ms | block scorer, ms | Top-512 of a finished score matrix, ms | block scorer − tile scorer, ms |")
    print("|---|---:|---:|---:|---:|---:|")
    for cap, rs in parts.items():
        f = lambda key: " / ".join(f"{r[key]:.0f}" for r in rs)
        print(f"| {CAPS[cap]} | {rs[0]['keys']:,} | {f('tile_scores_ms')} | {f('block_scores_ms')} | {f('topk_of_scores_ms')} | "
              f"{mean(r['block_scores_ms'] - r['tile_scores_ms'] for r in rs):.0f} |")


def pooled(folder, arm, cap, mode):
    rows, _, _ = load(folder)
    v = trials(rows, arm, cap, mode)
    return median(v) if v else None


NAME.update(queue="`DEEPINFER_INDEXER_QUEUE=1`", bands="`tiled` + `DEEPINFER_RADIX_BANDS=1`")


def med(rows, arm, cap, mode):
    v = trials(rows, arm, cap, mode)
    return median(v) if v else None


def chips():
    """The maintainer's M4 record beside this M1, memory free (the arm of `sweep-2/` that has all three paths)."""
    rows, _, _ = load("sweep-2")
    print("\n| capture | chip | `tiled` ms | `block` ms | `chunked` (4096 keys) ms | `block` / `tiled` | `chunked` / `block` |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for cap in ("262K", "393K", "524K"):
        m = M4[cap]
        print(f"| {cap} | M4, maintainer's record | {m['tiled']:.1f} | {m['block']:.1f} | {m['chunked']:.1f} | "
              f"{m['block'] / m['tiled']:.2f} | {m['chunked'] / m['block']:.2f} |")
        v = {x: [r["median_ms"] for _, r in sorted(rows["free", cap, x])] for x in ("tiled", "block", "chunked")}
        two = lambda f: " / ".join(f"{f(i):.2f}" for i in range(2))
        print(f"| {cap} | base M1, run 1 / run 2 | {ms(rows, 'free', cap, 'tiled')} | {ms(rows, 'free', cap, 'block')} | {ms(rows, 'free', cap, 'chunked')} | "
              f"{two(lambda i: v['block'][i] / v['tiled'][i])} | {two(lambda i: v['chunked'][i] / v['block'][i])} |")


def free_ratio():
    """`block` / `tiled` in every arm of this log that ran both with memory free."""
    out = []
    for folder in ("sweep-1", "sweep-2", "wide-mix", "other-opt-ins"):
        if not (ROOT / folder).exists():
            continue
        rows, heads, _ = load(folder)
        for arm in sorted({a for a, _, m in rows if m == "tiled" and heads[a, "1"]["ballast_gib"] == 0 and not heads[a, "1"].get("tick_us")}):
            for cap in ("262K", "393K", "524K"):
                for (_, t_), (_, b) in zip(sorted(rows[arm, cap, "tiled"]), sorted(rows[arm, cap, "block"])):
                    out.append(b["median_ms"] / t_["median_ms"])
    return min(out), max(out), len(out)


def _solo_rows():
    rows = defaultdict(list)
    for path in sorted((ROOT / "wide-solo").glob("*-r[0-9].jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("header"):
                key = (r["cache_limit_gib"], r["ballast_gib"], r["modes"][0])
            elif r["capture"] in CAPS:
                rows[key + (CAPS[r["capture"]],)].append(r)
    return rows


def _path(v):
    return "; ".join(dict.fromkeys(_label(p) for r in v for p in r["paths"]))


def _pooled(v):
    return median(t["ms"] for r in v for t in r["trials"])


def solo():
    """One path per process: engine default against engine default + the option."""
    rows = _solo_rows()
    for cache in sorted({k[0] for k in rows}):
        print(f"\nMLX buffer cache limit {cache:g} GiB ({'the harness' if cache == 0.5 else 'the engine'}'s setting):\n")
        print("| capture | memory held, GiB | path (same with the option) | engine default, ms | with the option, ms | change | peak above held, GiB: default → option |")
        print("|---|---:|---|---:|---:|---:|---|")
        for cap in ("262K", "393K", "524K"):
            for held_ in sorted({k[1] for k in rows if k[0] == cache}):
                d, o = rows.get((cache, held_, "default", cap), []), rows.get((cache, held_, "default+wide", cap), [])
                if not d or not o:
                    continue
                f = lambda v: " / ".join(f"{r['median_ms']:.0f}" for r in v)
                assert _path(d) == _path(o), (cache, held_, cap, _path(d), _path(o))
                print(f"| {cap} | {held_:g} | {_path(d)} | {f(d)} | {f(o)} | {100 * (_pooled(o) / _pooled(d) - 1):+.0f}% | "
                      f"{max(r['peak_above_ballast_gib'] for r in d):.2f} → {max(r['peak_above_ballast_gib'] for r in o):.2f} |")


def compact(cache=0.5):
    """Engine default → with the option, median of the 12 trials of both runs, one row per held level."""
    rows = _solo_rows()
    print("| memory held, GiB | 262K | 393K | 524K |")
    print("|---:|---|---|---|")
    for held_ in sorted({k[1] for k in rows if k[0] == cache}):
        cells = []
        for cap in ("262K", "393K", "524K"):
            d, o = rows[cache, held_, "default", cap], rows[cache, held_, "default+wide", cap]
            md, mo = _pooled(d), _pooled(o)
            cells.append(f"{md:.0f} → **{mo:.0f}** ({100 * (mo / md - 1):+.0f}%), `{_path(d)}`" if "block" in _path(d)
                         else f"{md:.0f} → {mo:.0f}, `{_path(d)}`")
        print(f"| {held_:g} | " + " | ".join(cells) + " |")


STAGE = {"block": "`block` scorer as in the repo", "no_rounding": "… its head reduction without the two BF16 roundings per head",
         "no_reduction": "… without the head reduction", "no_products": "… without the matrix products",
         "half": "… on IEEE half inputs instead of BF16", "int_rounding": "… the two roundings done on the float's bits",
         "block_wide": f"`block` scorer with `{OPTION}`", "tiles": "tile scorer (the one of `tiled`)"}
USERS = (("block", "block_wide", "256 queries, every key (pressure fallback, `DEEPINFER_DENSE_MODE=block`)"),
         ("candidates", "candidates_wide", "256 queries, 2048 gathered candidate blocks each, random ids (the call of layers 24–36)"),
         ("one_query", "one_query_wide", "1 query, every key (a decode step over a long context)"))


def stage_rows():
    """`stages/`: per row and capture, the trials of both runs, and whether the output had the bits of its reference."""
    ms, same = defaultdict(list), defaultdict(set)
    for path in sorted((ROOT / "stages").glob("*-r[0-9].jsonl")):
        recs = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
        cap = CAPS[recs[0]["capture"]]
        for r in recs[1:]:
            ms[r["row"], cap] += r["trials_ms"]
            if "bits_equal" in r:
                same[r["row"]].add(tuple(r["bits_equal"]))
    return ms, same


def stages():
    ms, same = stage_rows()
    m = lambda row, cap: median(ms[row, cap])
    caps = ("262K", "393K", "524K")
    print("\n| kernel | 262K, ms | 393K, ms | 524K, ms | of the `block` scorer's time | scores bit-identical to `block` |")
    print("|---|---:|---:|---:|---:|---|")
    for row, name in STAGE.items():
        share = mean(m(row, c) / m("block", c) for c in caps)
        bits = "" if row == "block" else "yes" if same[row] == {("block", True)} else "no (timing only)" if same[row] == {("block", False)} else "mixed"
        print(f"| {name} | " + " | ".join(f"{m(row, c):.1f}" for c in caps) + f" | {100 * share:.0f}% | {bits} |")
    print("\nThe tile scorer's trials alternate with its place in the mix (it allocates its scratch anew, the block kernel has none):\n")
    for c in caps:
        v, b = sorted(ms["tiles", c]), sorted(ms["block_wide", c])
        print(f"- {c}: {v[0]:.0f} to {v[-1]:.0f} ms over {len(v)} trials, the faster half at {median(v[:len(v) // 2]):.0f}; "
              f"`block` with the option {b[0]:.0f} to {b[-1]:.0f}")


def users(short=False):
    ms, same = stage_rows()
    caps = ("262K", "393K", "524K")
    if short:
        print("| caller of the kernel | as in the repo | with the option | change |")
        print("|---|---:|---:|---:|")
        for (a, b, _), name in zip(USERS, ("256 queries × every key (`block`)", "256 queries × 2048 candidate blocks, random ids (the call of layers 24–36)",
                                           "1 query × every key (a decode step)")):
            x, y = [median(ms[a, c]) for c in caps], [median(ms[b, c]) for c in caps]
            ch = sorted((100 * (q / p - 1) for p, q in zip(x, y)), key=abs)
            overlap = any(max(ms[b, c]) > min(ms[a, c]) for c in caps)
            print(f"| {name} | " + " / ".join(f"{v:.1f}" for v in x) + " | " + " / ".join(f"{v:.1f}" for v in y) + " | "
                  + (f"{ch[0]:.0f}%" if round(ch[0]) == round(ch[-1]) else f"{ch[0]:.0f} to {ch[-1]:.0f}%")
                  + (", trials overlap" if overlap and x[0] < 10 else "") + " |")
        return
    print("\n| caller of the kernel | capture | as in the repo, ms | with the option, ms | change | same bits |")
    print("|---|---|---:|---:|---:|---|")
    for a, b, name in USERS:
        for c in caps:
            x, y = median(ms[a, c]), median(ms[b, c])
            f = lambda v, m_: f"{m_:.1f}" if max(v) - min(v) < 0.05 * m_ else f"{m_:.1f} ({min(v):.1f}–{max(v):.1f})"
            print(f"| {name} | {c} | {f(ms[a, c], x)} | {f(ms[b, c], y)} | {100 * (y / x - 1):+.1f}% | {'yes' if same[b] == {(a, True)} else 'NO'} |")


def swap_growth(folder):
    """Captures during which swap in use grew by more than 16 MB: file, GiB held, capture, MB before and after, paths that ran."""
    out = []
    for path in sorted((ROOT / folder).glob("*-r[0-9].jsonl")):
        if path.name.startswith("parts"):
            continue
        recs = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
        before = recs[0]["swap_used_mb"]
        for cap in dict.fromkeys(r["capture"] for r in recs[1:]):
            rows = [r for r in recs[1:] if r["capture"] == cap]
            after = max(r["swap_used_mb"] for r in rows)
            if after - before > 16:
                ran = list(dict.fromkeys(_label(x) for r in rows for x in r["paths"]))
                out.append((f"{folder}/{path.name}", recs[0]["ballast_gib"], CAPS.get(cap, cap), before, after, ran))
            before = after
    return out


def dosa_pp():
    """`dosa-pp/`: DoSA++ without and with the option, the two interleaved; median of the 12 trials of both runs."""
    ms = defaultdict(list)
    for path in sorted((ROOT / "dosa-pp").glob("*-r[0-9].jsonl")):
        for r in map(json.loads, path.read_text().splitlines()):
            if not r.get("header"):
                assert r["trials"][0]["profile"]["escalated_groups"] == 0 and r["exact_dense"]
                ms[CAPS[r["capture"]], r["mode"]] += [t["ms"] for t in r["trials"]]
    return {c: (median(ms[c, "dosa_pp"]), median(ms[c, "dosa_pp+wide"])) for c in ("262K", "393K", "524K")}


def _label(p):
    names = p.replace("'", "").strip("[]").split(", ")
    return names[0] if len(names) == 1 else f"{names[0]} ×{len(names)}" if len(set(names)) == 1 else " + ".join(names)


def pairs_line(folder, arm, a, b):
    rows, _, _ = load(folder)
    return ", ".join(f"{cap}: {paired(rows, arm, cap, a, b)}" for cap in ("262K", "393K", "524K"))


if __name__ == "__main__":
    print("# Tables of this log, printed by `make_tables.py` from the JSONL files\n")
    print("Median ms over 6 trials per run, run 1 / run 2 (run 2 has the arms in mirrored order).\n")
    print("## Checks\n")
    for folder in RUNS:
        n, bad, swap, _ = check(folder)
        print(f"- `{folder}/`: {n} rows, Top-512 not equal to the capture or to the first path: {bad or 'none'}; swap in use {swap[0]:.0f} to {swap[-1]:.0f} MB")
    print("\nCaptures during which swap in use grew by more than 16 MB, with every path that ran in that capture:\n")
    grew = [g for folder in RUNS for g in swap_growth(folder)]
    for name, held_, cap, a, b, ran in grew:
        print(f"- `{name}`, {held_:g} GiB held, {cap}: {a:.0f} → {b:.0f} MB; {', '.join(ran)}")
    if not grew:
        print("- none")
    print("\n## M4 and base M1, memory free")
    chips()
    print("\n## The block scorer's stages (`stages/`), median of 12 trials")
    stages()
    print(f"\n## The three callers of the block kernel with `{OPTION}` (`stages/`), median of 12 trials")
    users()
    print(f"\n## Engine default with `{OPTION}`, one path per process (`wide-solo/`)")
    solo()
    print(f"\n## `{OPTION}`, paths interleaved in one process (`wide-mix/`)")
    table("wide-mix", ["tiled", "block", "block+wide", "chunked@8192", "default", "default+wide"])
    print("\nTrial by trial, with the option against without (faster in n of 12, mean change):\n")
    for arm in ("free", "held87", "held92", "held96", "held100"):
        print(f"- {arm}, `block`: {pairs_line('wide-mix', arm, 'block+wide', 'block')}")
        print(f"- {arm}, engine default: {pairs_line('wide-mix', arm, 'default+wide', 'default')}")
    print("\n## DoSA++ (`dosa-pp/`): it reaches the block kernel only through its exact fallback, which no group took here\n")
    print("| capture | `dosa_pp`, ms | with the option, ms |")
    print("|---|---:|---:|")
    for cap, (a, b) in dosa_pp().items():
        print(f"| {cap} | {a:.1f} | {b:.1f} |")
    print("\n## Exact paths against memory held (`sweep-2/`)")
    table("sweep-2", ["tiled", "pairs", "chunked@16384", "chunked@8192", "chunked", "chunked@2048", "block", "default"])
    print("\nMLX peak above the held memory, GiB (largest over runs):")
    peaks("sweep-2", ["tiled", "pairs", "chunked@16384", "chunked@8192", "chunked", "chunked@2048", "block"])
    print("\n## Scoring and selection timed apart (`sweep-2/parts-r*.jsonl`)")
    parts_table("sweep-2")
    print("\n## The first sweep (`sweep-1/`)")
    table("sweep-1", ["tiled", "chunked", "block", "block_recompute", "default"])
    print("\n## The other exact opt-ins (`other-opt-ins/`)")
    table("other-opt-ins", ["tiled", "bands", "queue", "block"], with_path=("queue",))
    print("\nMLX peak above the held memory, GiB (largest over runs):")
    peaks("other-opt-ins", ["tiled", "bands", "queue", "block"])
