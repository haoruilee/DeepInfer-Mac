"""Rebuild evidence and a readable summary from saved multi-Mac attempts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, mean


def command_cache_gib(cmd):
    """Read the budget that will actually reach this rank, including old manifests."""
    args = cmd.get("args", [])
    if "CACHE_GB" in cmd.get("env", {}):
        return float(cmd["env"]["CACHE_GB"])
    if "--cache-gb" in args:
        return float(args[args.index("--cache-gb")+1])
    return None


def records(path):
    with path.open(encoding="utf-8", errors="replace") as fp:
        return [json.loads(line) for line in fp if line.lstrip().startswith("{")]


def read_job(case, directory):
    """Check the output boundary: successful commands must have their real records."""
    status = json.loads((directory / "status.json").read_text())
    if status["status"] != "ok":
        raise ValueError(f"worker {status['status']}")
    data = {}
    for cmd in status["commands"]:
        rows = records(directory / f"{cmd['name']}.stdout.log")
        if not rows:
            raise ValueError(f"{cmd['name']}: no JSON evidence")
        kind = case["kind"]
        if kind == "ssd":
            runs = [r for r in rows if r.get("kind") == "run"]
            if rows[0].get("kind") != "environment" or not runs or any(
                    len(r["tokens"]) < 2 or r["decode_s"] <= 0 or len(r["token_s"]) != len(r["tokens"]) for r in runs):
                raise ValueError(f"{cmd['name']}: incomplete SSD continuation records")
            argv = cmd["argv"]
            cases = argv.count("--case") or 4
            arms = max(1, argv.count("--activation")) * max(1, argv.count("--draft-width"))
            arms *= max(1, argv.count("--transport-depth")) * max(1, argv.count("--coalesce"))
            repeat = int(argv[argv.index("--repeat")+1]) if "--repeat" in argv else 1
            if len(runs) != cases * arms * repeat:
                raise ValueError(f"expected {cases*arms*repeat} SSD rows, got {len(runs)}")
        elif kind == "paged":
            r = rows[-1]
            if len(r["ids"]) != r["requests"] or not all(r["ids"]) or r["generated_tokens"] != sum(map(len, r["ids"])):
                raise ValueError("incomplete paged continuation")
        elif kind == "io":
            if cmd["name"] == "capture" and not any(r.get("routes") for r in rows):
                raise ValueError("missing actual routing trace")
            if cmd["name"] == "read" and (len(rows) != 5 or any(r["steps"] <= 0 for r in rows)):
                raise ValueError("incomplete storage replay")
        elif kind == "mesh":
            if rows[-1].get("stage") != "done" or not rows[-1]["ids"]:
                raise ValueError("incomplete mesh continuation")
        elif kind == "link":
            if len(rows) != 4 or any(r["send_MB_s"] <= 0 for r in rows):
                raise ValueError("incomplete wire measurements")
        elif kind == "dosa":
            names = {r["capture"] for r in rows}
            count = cmd["argv"].count("--capture") or 5
            if (len(names) != count or len(rows) != 3*count or any(r["median_ms"] <= 0 for r in rows)
                    or any({r["mode"] for r in rows if r["capture"] == name} != {"tiled", "default", "early"}
                           for name in names)):
                raise ValueError("incomplete captured indexer comparison")
        elif kind == "native":
            r = rows[-1]
            if len(r["ids"]) != r["rows"] or any(len(ids) != r["tokens"] for ids in r["ids"]):
                raise ValueError("incomplete fixed native workload")
        elif kind == "http":
            r = rows[-1]
            if len(r["results"]) != r.get("requests", r.get("slots")):
                raise ValueError("incomplete HTTP burst")
            if len(r["generated_counts"]) != len(r["results"]) or not all(r["generated_counts"]):
                raise ValueError("missing actual HTTP token counts")
        elif kind.endswith("-pipe"):
            r = rows[-1]
            if "tok_s_all" in r or r.get("rank") == 0:
                expected = r["rows"] * r["steps"] * r.get("waves", 1)
                if "tokens" in r and r["tokens"] != expected:
                    raise ValueError(f"pipeline generated {r['tokens']} of {expected} requested steps")
            if "completed_wave_steps" in r and r["completed_wave_steps"] != r["steps"] * r["waves"]:
                raise ValueError("incomplete Qwen stage")
            if r.get("token_dump") and not (directory / Path(r["token_dump"]).name).is_file():
                raise ValueError("missing saved token IDs")
        data[cmd["name"]] = dict(rows=rows, resource=cmd)
    if len(data) != len(status["commands"]):
        raise ValueError("duplicate command names")
    return data


def attempts(root, case):
    for path in sorted((Path(root) / "cases" / case["id"]).glob("attempt-*/attempt.json")):
        yield json.loads(path.read_text(encoding="utf-8"))


def successes(root, case, history=None):
    """Select successful node results; a communicating job is one atomic attempt."""
    expected = {j["node"] for j in case["jobs"]}
    selected = {}
    if history is None:
        history = attempts(root, case)
    for attempt in history:
        completed = {n: entry for n, entry in attempt["nodes"].items()
                     if entry["status"] == "ok" and (Path(root) / entry["dir"] / "status.json").is_file()}
        if case["coupled"]:
            if set(completed) == expected:
                selected = completed
        else:
            selected.update(completed)
    return selected


def resource_metrics(resource):
    before, after = resource["before"], resource["after"]
    return dict(wall_s=resource["elapsed_s"], max_rss_bytes=resource.get("maximum_resident_set_size_bytes"),
                peak_footprint_bytes=resource.get("peak_memory_footprint_bytes"),
                swap_before=before["swap"], swap_after=after["swap"],
                swapouts=after["vm"].get("swapouts", 0)-before["vm"].get("swapouts", 0),
                host_nand_read_gb=(after["nand"]["read_bytes"]-before["nand"]["read_bytes"])/1e9)


def ssd_metrics(data):
    groups = defaultdict(list)
    ids = defaultdict(list)
    for cmd in data.values():
        for r in cmd["rows"]:
            if r.get("kind") != "run":
                continue
            key = (r["case"], r["activation"], r["draft_width"])
            groups[key].append(r)
            ids[r["case"]].append((r["input_ids"], r["tokens"]))
    out = []
    for (prompt, activation, draft), rs in groups.items():
        count = sum(len(r["tokens"])-1 for r in rs)
        out.append(dict(prompt=prompt, activation=activation, draft=draft,
                        repetitions=len(rs), tokens=count, cache_gib=next(
                            d["rows"][0]["cache_gib"] for d in data.values() if d["rows"][0].get("kind")=="environment"),
                        decode_tok_s=count/sum(r["decode_s"] for r in rs),
                        expert_gb_per_token=sum(r["decode"]["bytes"] for r in rs)/count/1e9,
                        wait_ms_per_token=1000*sum(r["decode"]["wait_s"] for r in rs)/count,
                        forecast_predicted=sum(r["forecast"]["predicted"] for r in rs),
                        forecast_matched=sum(r["forecast"]["matched"] for r in rs),
                        accepted=sum(r["lookup"]["neural_accepted"] for r in rs),
                        proposed=sum(r["lookup"]["neural_verified"] for r in rs),
                        peak_mlx_gib=max(r["peak_mlx_bytes"] for r in rs)/2**30,
                        exact_ids=all(pair==ids[prompt][0] for pair in ids[prompt])))
    return out


def node_metrics(case, data):
    kind = case["kind"]
    resources = {name: resource_metrics(d["resource"]) for name, d in data.items()}
    if kind == "ssd":
        return dict(rows=ssd_metrics(data), resources=resources)
    if kind == "paged":
        groups = defaultdict(list)
        for name, cmd in data.items():
            r = cmd["rows"][-1]
            groups[name.split("-", 1)[0]].append((name, r))
        out = []
        for size, rs in groups.items():
            ref = rs[0][1]
            for name, r in rs:
                out.append(dict(size=size, arm=name, mode=r["mode"], context=r["shared_prefix_tokens"],
                                generated_tokens=r["generated_tokens"], decode_tok_s=r["decode_tok_s"],
                                prefill_s=r["prefix_build_s"], complete_s=r["complete_s"],
                                ttft_s=r["first_s"], peak_mlx_gib=r["peak_mlx_bytes"]/2**30,
                                prefill_peak_gib=r["prefix_peak_mlx_bytes"]/2**30,
                                page_growth=r["page_growth"], shared_pages=r["shared_pages"],
                                borrowed_pages=r["borrowed_pages"],
                                exact_ids=r["input_ids"] == ref["input_ids"] and r["ids"] == ref["ids"],
                                swap_before=r["swap_before"], swap_after=r["swap_after"]))
        return dict(rows=out, resources=resources)
    if kind == "io":
        return dict(rows=data["read"]["rows"], resources=resources)
    if kind == "link":
        return dict(rows=data["run"]["rows"], resources=resources)
    if kind == "dosa":
        return dict(rows=data["run"]["rows"], resources=resources)
    last = next(iter(data.values()))["rows"][-1]
    plan = {"resources": resources}
    if kind.endswith("-pipe"):
        plan["rank"] = {k:v for k,v in last.items() if k not in ("wave_groups", "plans", "hw_profile", "moe_routing_profile")}
    elif kind == "mesh":
        plan.update(rank=last["rank"], context=last["context"], ids=last["ids"], ttft_s=last["times_s"][0],
                    decode_tok_s=(len(last["ids"])-1)/(last["times_s"][-1]-last["times_s"][0]) if len(last["ids"])>1 else None,
                    peak_mlx_gib=last["peak_mlx_bytes"]/2**30,
                    index_bytes=last["index_payload_bytes"], kv_bytes=last["kv_payload_bytes"])
    elif kind == "native":
        plan.update(rows=last["rows"], tokens=last["rows"]*last["tokens"],
                    decode_tok_s=last["rows"]*(last["tokens"]-1)/(last["seconds"]-last["first_all_s"]),
                    complete_s=last["seconds"], accuracy=last["accuracy"],
                    scored=len(last["answers"]), ttft_all_s=last["first_all_s"],
                    peak_mlx_gib=last["peak_mlx_bytes"]/2**30)
    elif kind == "http":
        total = sum(last["generated_counts"])
        plan.update(fixed_work_complete=all(n==last["output_per_row"] for n in last["generated_counts"]),
                    tokens=total, complete_s=last["completed_s"], decode_tok_s=last["decode_tok_s"],
                    ttft_all_s=last["first_all_s"], kv=last.get("kv"))
        if "peak_mlx_bytes" in last:
            plan["peak_mlx_gib"] = last["peak_mlx_bytes"]/2**30
    return plan


def pipeline_tokens(dirs):
    """Read the existing rank-0 / final-rank NPZ contract, aligned by logical prompt and sibling."""
    import numpy as np

    dumps = [p for directory in dirs for p in directory.glob("tokens_*.r*.npz")]
    first = tokens = meta = tail_meta = None
    for p in dumps:
        with np.load(p, allow_pickle=False) as data:
            m = json.loads(str(data["meta"]))
            if "first" in data:
                first, meta = data["first"], m
            if "tokens" in data:
                tokens, tail_meta = data["tokens"], m
    if first is None or tokens is None:
        raise ValueError("both initial and final token dumps required")
    waves, steps, rows = tokens.shape
    if first.shape != (waves, rows) or (waves,steps,rows) != (meta["waves"],meta["steps"],meta["rows"]):
        raise ValueError("token dump dimensions differ from workload")
    for key in ("wave_prompt_ids", "record_ids", "input_ids", "reserve_input_ids"):
        if meta.get(key) != tail_meta.get(key):
            raise ValueError(f"rank endpoints disagree on {key}")
    group = meta["group_rows"]
    seq = np.concatenate((first[:,None,:], tokens), axis=1)
    ids = meta.get("record_ids") or []
    result, occurrences = {}, defaultdict(int)
    for w in range(waves):
        for row in range(rows):
            p = meta["wave_prompt_ids"][w][row//group]
            rid = ids[p] if p < len(ids) and ids[p] is not None else p
            key = (rid, row % group)
            sibling = key[1] + occurrences[key]*group
            occurrences[key] += 1
            result[(rid, sibling)] = seq[w,:,row]
    return meta, result


def compare_pipeline(a, b):
    import numpy as np
    ma, sa = a
    mb, sb = b
    if (ma.get("input_ids") != mb.get("input_ids") or (ma.get("reserve_input_ids") or []) != (mb.get("reserve_input_ids") or [])
            or ma["temp"] != mb["temp"] or ma["seed"] != mb["seed"]):
        return dict(matched=False, reason="input IDs, sampling or seed differ")
    if set(sa) != set(sb) or any(len(sa[k]) != len(sb[k]) for k in sa):
        return dict(matched=False, reason="logical rows or decode lengths differ")
    hits = sum(int(np.count_nonzero(sa[k] == sb[k])) for k in sa)
    total = sum(len(v) for v in sa.values())
    exact = sum(int(np.array_equal(sa[k], sb[k])) for k in sa)
    return dict(matched=True, exact_ids=hits==total, matching_ids=hits, total_ids=total,
                identical_rows=exact, total_rows=len(sa), sampled=ma["temp"]>0)


def hardware(root, path):
    """Only publish chip and capacity, never SSH endpoints, paths or boot IDs."""
    if path:
        try:
            info = json.loads((root / path).read_text(encoding="utf-8"))
            size = info.get("memory_bytes")
            return dict(chip=info.get("chip"), memory_gib=size / 2**30 if size else None)
        except (OSError, ValueError, TypeError, AttributeError):
            pass  # Historical or partially transferred runs may lack inventory.
    return dict(chip=None, memory_gib=None)


def rebuild(root):
    root = Path(root)
    run = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    inventory = root / "inventory-latest.json"
    current = json.loads(inventory.read_text(encoding="utf-8")) if inventory.is_file() else {}
    machines = {}
    cases = []
    cache = {}
    for case in run["cases"]:
        last = list(attempts(root, case))
        good = successes(root, case, last)
        latest = {}
        paths = {}
        for at in last:
            latest.update(at["nodes"])
            for node, entry in at["nodes"].items():
                # A later failed retry must not relabel an earlier successful run.
                if node not in good or entry.get("dir") == good[node]["dir"]:
                    paths[node] = at.get("inventory", {}).get(node)
        result = {k: case[k] for k in ("id","phase","kind","group","arm","matched","strict")}
        result["nodes"] = {}
        dirs, raw = [], {}
        for job in case["jobs"]:
            n = job["node"]
            entry = good.get(n)
            if entry is None:
                status = latest.get(n, {}).get("status", "pending")
                if case["coupled"] and status == "ok":
                    status = "unpaired"
                result["nodes"][n] = dict(status=status,
                                          reason=latest.get(n, {}).get("reason"))
                continue
            try:
                directory = root / entry["dir"]
                data = read_job(case, directory)
                result["nodes"][n] = dict(status="ok", dir=entry["dir"], **node_metrics(case, data))
                dirs.append(directory)
                raw[n] = data
            except (OSError, ValueError, KeyError, TypeError) as exc:
                result["nodes"][n] = dict(status="invalid", reason=str(exc))
        if case["kind"] in ("qwen-pipe", "deepseek-pipe", "mesh", "link"):
            for rank, job in enumerate(case["jobs"]):
                n = job["node"]
                path = paths.get(n, current.get(n))
                if path not in machines:
                    machines[path] = hardware(root, path)
                row = result["nodes"][n]
                row.update(rank_index=rank, **machines[path])
                if case["kind"] == "link":
                    row["send_MB_s"] = next((r["send_MB_s"] for r in row.get("rows", [])
                                             if r.get("bytes_each_way") == 8 << 20), None)
                else:
                    row["cache_gib"] = command_cache_gib(job["commands"][0])
        if case["group"] == "qwen-strong":
            budgets = [row.get("cache_gib") for row in result["nodes"].values()]
            result["total_cache_gib"] = sum(budgets) if None not in budgets else None
        statuses = {n["status"] for n in result["nodes"].values()}
        result["status"] = next(iter(statuses)) if len(statuses) == 1 else "partial"
        if result["status"] == "ok" and case["kind"].endswith("-pipe"):
            try:
                m, seq = pipeline_tokens(dirs)
                if sum("tok_s_second_half" in n["rank"] and n["rank"]["tok_s_second_half"] > 0
                       for n in result["nodes"].values()) != 1:
                    raise ValueError("expected one positive final-rank throughput")
                cache[case["id"]] = m, seq
                result["tokens"] = len(seq)*(m["steps"])
                result["sampled"] = m["temp"]>0
            except (OSError, ValueError, KeyError) as exc:
                result.update(status="invalid", reason=str(exc))
        cache.setdefault(case["id"], raw)
        cases.append(result)

    # Keep both directions and direct-return measurements distinct. These are
    # pairwise probes, not throughput attributed to the generation run itself.
    links = defaultdict(dict)
    for case in cases:
        if case["kind"] == "link" and case["status"] == "ok":
            for n, row in case["nodes"].items():
                if row["send_MB_s"] is not None:
                    links[n][case["id"]] = row["send_MB_s"]
    for case in cases:
        if case["kind"] in ("qwen-pipe", "deepseek-pipe", "mesh"):
            for n, row in case["nodes"].items():
                row["link_MB_s"] = links[n]

    comparisons = []
    by_group = defaultdict(list)
    for c in cases:
        if c["group"] and c["status"] == "ok":
            by_group[c["group"]].append(c)
    for group, members in by_group.items():
        a = members[0]
        for b in members[1:]:
            item = dict(group=group, baseline=a["arm"], arm=b["arm"])
            if a["kind"].endswith("-pipe"):
                def throughput(r):
                    return next(n["rank"]["tok_s_second_half"] for n in r["nodes"].values()
                                if "tok_s_second_half" in n["rank"])
                item.update(baseline_tok_s=throughput(a), tok_s=throughput(b))
                if b["matched"]:
                    item.update(compare_pipeline(cache[a["id"]], cache[b["id"]]))
                    item["pass"] = item.get("exact_ids",False) if b["strict"] else item.get("matched",False)
            elif a["kind"] == "mesh":
                x, y = list(a["nodes"].values()), list(b["nodes"].values())
                sa = [n["ids"] for n in x]
                sb = [n["ids"] for n in y]
                item.update(exact_ids=all(ids==sa[0] for ids in sa+sb),
                            baseline_tok_s=x[0]["decode_tok_s"], tok_s=y[0]["decode_tok_s"])
                item["pass"] = item["exact_ids"]
            elif a["kind"] in ("native","http"):
                x, y = next(iter(a["nodes"].values())), next(iter(b["nodes"].values()))
                item.update(baseline_complete_s=x["complete_s"], complete_s=y["complete_s"],
                            baseline_tok_s=x["decode_tok_s"], tok_s=y["decode_tok_s"],
                            same_token_budget=x["tokens"]==y["tokens"]
                            and x.get("fixed_work_complete", True) and y.get("fixed_work_complete", True))
                xa = next(iter(cache[a["id"]].values()))["run"]["rows"][-1]
                xb = next(iter(cache[b["id"]].values()))["run"]["rows"][-1]
                item["matched_inputs"] = xa["input_ids"]==xb["input_ids"]
                item["pass"] = item["matched_inputs"] and item["same_token_budget"]
                if item["pass"]:
                    item["speedup"] = x["complete_s"]/y["complete_s"]
                if a["kind"] == "native":
                    item["id_agreement"] = sum(x==y for ra,rb in zip(xa["ids"],xb["ids"],strict=True)
                                               for x,y in zip(ra,rb,strict=True))/(xa["rows"]*xa["tokens"])
            if a["kind"] not in ("native", "http") and item.get("baseline_tok_s") and item.get("tok_s"):
                item["speedup"] = item["tok_s"]/item["baseline_tok_s"]
            comparisons.append(item)

    for case in cases:
        if case["kind"] != "paged":
            continue
        for node, measured in case["nodes"].items():
            if measured["status"] != "ok":
                continue
            by_size = defaultdict(list)
            for row in measured["rows"]:
                by_size[row["size"]].append(row)
            for size, rs in by_size.items():
                contiguous = [r for r in rs if r["mode"] == "contiguous"]
                paged = [r for r in rs if r["mode"] == "paged"]
                if contiguous and paged:
                    same = all(r["exact_ids"] for r in rs)
                    comparisons.append({
                        "group": case["id"], "node": node, "context": rs[0]["context"],
                        "baseline": "contiguous", "arm": "paged", "size": size, "exact_ids": same, "pass": same,
                        "growth_events": sum(g["before"] > 0 for r in paged for g in r["page_growth"]),
                        "baseline_complete_s": mean(r["complete_s"] for r in contiguous),
                        "complete_s": mean(r["complete_s"] for r in paged),
                        "speedup": mean(r["complete_s"] for r in contiguous)/mean(r["complete_s"] for r in paged),
                    })
    for case in cases:
        if case["kind"] != "dosa":
            continue
        for node, measured in case["nodes"].items():
            if measured["status"] != "ok":
                continue
            by_capture = defaultdict(dict)
            for r in measured["rows"]:
                by_capture[r["capture"]][r["mode"]] = r
            for capture, modes in by_capture.items():
                for arm in ("default", "early"):
                    a, b = modes["tiled"], modes[arm]
                    comparisons.append({"group": case["id"], "node": node, "capture": capture,
                        "baseline": "tiled", "arm": arm, "speedup": a["median_ms"]/b["median_ms"],
                        "exact_ids": b["exact_dense"], "exact_capture": b["exact_capture"],
                        "pass": a["exact_capture"] and b["exact_capture"] and b["exact_dense"]})

    # Same-node paired SSD controls, then cross-case similar-allocation controls.
    providers = defaultdict(dict)
    for case in cases:
        if case["kind"]=="ssd":
            for node, n in case["nodes"].items():
                if n["status"] != "ok":
                    continue
                for r in n["rows"]:
                    providers[node, r["prompt"], case["id"]][r["activation"],r["draft"]] = r
    for (node,prompt,case), rows in providers.items():
        if case=="ssd-larger-cache":
            continue
        a,b = (rows.get((0,0)),rows.get((8,0))) if case.startswith("ssd-ordinary") else (
            rows.get((8,0)),rows.get((8,8)))
        if a and b:
            item = dict(group=case, node=node, prompt=prompt, baseline_tok_s=a["decode_tok_s"],
                        tok_s=b["decode_tok_s"], speedup=b["decode_tok_s"]/a["decode_tok_s"],
                        expert_gb_before=a["expert_gb_per_token"], expert_gb_after=b["expert_gb_per_token"],
                        exact_ids=a["exact_ids"] and b["exact_ids"])
            item["pass"] = item["exact_ids"]
            if case=="ssd-neural":
                c = providers.get((node,prompt,"ssd-larger-cache"),{}).get((8,0))
                if c:
                    item.update(larger_direct_tok_s=c["decode_tok_s"], draft_peak_mlx_gib=b["peak_mlx_gib"],
                                larger_direct_peak_mlx_gib=c["peak_mlx_gib"])
                    # These arms ran separately; compare the actual paired inputs and outputs.
                    ar = [r for d in cache[case][node].values() for r in d["rows"]
                          if r.get("case")==prompt and r.get("draft_width")==8][0]
                    br = [r for d in cache["ssd-larger-cache"][node].values() for r in d["rows"]
                          if r.get("case")==prompt][0]
                    item["same_larger_cache_ids"] = ar["input_ids"]==br["input_ids"] and ar["tokens"]==br["tokens"]
            comparisons.append(item)
    return dict(revision=run["revision"], profile=run["profile"], cases=cases, comparisons=comparisons)


def write_report(root):
    root = Path(root)
    data = rebuild(root)
    (root/"summary.json").write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    lines = ["# Multi-Mac experiment results", "", f"Source: `{data['revision']}` · Profile: `{data['profile']}`",
             "", "| Case | Status | Completed nodes |", "|---|---|---|"]
    for case in data["cases"]:
        ok = sum(n["status"]=="ok" for n in case["nodes"].values())
        lines.append(f"| {case['id']} | {case['status']} | {ok}/{len(case['nodes'])} |")
    totals = [f"{case['arm']} {case['total_cache_gib']:g} GiB"
              for case in data["cases"] if case.get("total_cache_gib") is not None]
    if totals:
        lines += ["", "Strong scaling total cache · " + " · ".join(totals)]
    lines += ["", "## Pipeline and mesh ranks", "",
              "Cache is the requested budget. See Physical links for measured 8 MiB rates by node and route.",
              "", "| Case | Rank | Node | Chip | RAM (GiB) | Cache (GiB) |", "|---|---:|---|---|---:|---:|"]
    for case in data["cases"]:
        for node, row in case["nodes"].items():
            if "cache_gib" in row:
                ram = row["memory_gib"]
                budget = row["cache_gib"]
                lines.append(f"| {case['id']} | {row['rank_index']} | {node} | {row['chip'] or '—'} | "
                             f"{f'{ram:g}' if ram is not None else '—'} | "
                             f"{f'{budget:g}' if budget is not None else '—'} |")
    lines.extend(["", "## SSD generation", "", "| Node / prompt | Study | Before | After | Speedup | Same IDs |",
                  "|---|---|---:|---:|---:|---|"])
    for c in data["comparisons"]:
        if "prompt" in c:
            lines.append(f"| {c['node']} / {c['prompt']} | {c['group']} | {c['baseline_tok_s']:.2f} | "
                         f"{c['tok_s']:.2f} | {c['speedup']:.2f}× | {c['exact_ids']} |")
    direct = [c["speedup"] for c in data["comparisons"] if c["group"].startswith("ssd-ordinary")]
    if direct:
        lines += ["", f"Geometric mean over {len(direct)} available ordinary pairs: {geometric_mean(direct):.3f}×."]
    memory_pairs = [c for c in data["comparisons"] if "larger_direct_tok_s" in c]
    if memory_pairs:
        lines += ["", "| Node / prompt | Draft tok/s (peak GiB) | Larger direct tok/s (peak GiB) | Same IDs |",
                  "|---|---:|---:|---|"]
        for c in memory_pairs:
            lines.append(f"| {c['node']} / {c['prompt']} | {c['tok_s']:.2f} ({c['draft_peak_mlx_gib']:.2f}) | "
                         f"{c['larger_direct_tok_s']:.2f} ({c['larger_direct_peak_mlx_gib']:.2f}) | {c['same_larger_cache_ids']} |")
    lines += ["", "## Pipeline, KV and peer comparisons", "",
              "| Study | Control → arm | Speed ratio | Token evidence |", "|---|---|---:|---|"]
    for c in data["comparisons"]:
        if "prompt" not in c and "context" not in c and "capture" not in c:
            ratio=c.get("speedup")
            evidence = c.get("exact_ids",c.get("id_agreement",c.get("same_token_budget","—")))
            lines.append(f"| {c['group']} | {c['baseline']} → {c['arm']} | "
                         f"{f'{ratio:.2f}×' if ratio is not None else '—'} | {evidence} |")
    lines += ["", "## Paged attention", "", "| Node / context | Arm | Decode tok/s | Warm seconds | Peak MLX GiB | Expansions | Same IDs |",
              "|---|---|---:|---:|---:|---:|---|"]
    for c in data["cases"]:
        if c["kind"]=="paged":
            for node,n in c["nodes"].items():
                for row in n.get("rows",[]):
                    t = row["decode_tok_s"]
                    growth = sum(g["before"] > 0 for g in row["page_growth"])
                    lines.append(f"| {node} / {row['context']} | {row['arm']} | "
                                 f"{f'{t:.2f}' if t is not None else '—'} | {row['complete_s']:.2f} | "
                                 f"{row['peak_mlx_gib']:.2f} | {growth} | {row['exact_ids']} |")
    lines += ["", "## Physical links", "", "| Pair / rank | 4 KiB exchange (ms) | 8 MiB each-way MB/s |",
              "|---|---:|---:|"]
    for c in data["cases"]:
        if c["kind"] == "link":
            for node, n in c["nodes"].items():
                small = next((r for r in n.get("rows", []) if r.get("bytes_each_way") == 4096), None)
                if small and n["send_MB_s"] is not None:
                    lines.append(f"| {c['id']} / {node} | {small['ms_per_exchange']:.3f} | {n['send_MB_s']:.1f} |")
    lines += ["", "## Expert-read geometry", "", "| Node | Threads:split:coalesce | GB/s | Expert bytes |",
              "|---|---|---:|---:|"]
    for c in data["cases"]:
        if c["kind"] == "io":
            for node, n in c["nodes"].items():
                for row in n.get("rows", []):
                    lines.append(f"| {node} | {row['arm']} | {row['gb_s']:.2f} | {row['bytes']:,} |")
    lines += ["", "## Certified DoSA indexer (real captured inputs)", "",
              "| Node / capture | Arm | Time (ms) | Exact dense IDs | Exact captured IDs |",
              "|---|---|---:|---|---|"]
    for c in data["cases"]:
        if c["kind"] == "dosa":
            for node, n in c["nodes"].items():
                for r in n.get("rows", []):
                    lines.append(f"| {node} / {r['capture']} | {r['mode']} | {r['median_ms']:.3f} | "
                                 f"{r['exact_dense']} | {r['exact_capture']} |")
    lines += ["", "Detailed timings, swap, RSS, wire bytes, allocation growth, rank outputs and incomplete-job reasons are in `summary.json` and the attempt directories."]
    (root/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args=p.parse_args()
    write_report(args.run)
    print(args.run/"summary.md")


if __name__ == "__main__":
    main()
