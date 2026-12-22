"""The experiment matrix, independent of SSH, MLX and the run directory."""

from __future__ import annotations

import copy
import itertools
import math
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "experiments/four_mac.example.toml"
PHASES = ("links", "paged", "ssd", "qwen-pipe", "deepseek-pipe", "dosa", "peers", "generality", "endurance", "nextgen")
PROFILES = {
    "smoke": PHASES[:6],
    "core": PHASES[:6],
    "overnight": PHASES[:9],
    "nextgen": ("links", "nextgen"),
}
DEFAULT_WORK = {
    "ssd_tokens": 64, "draft_tokens": 80, "ssd_cache_gib": .5, "larger_cache_gib": 1.,
    "strong_rows": 256, "strong_prompts": 64, "strong_total_cache_gib": 1.2,
    "weak_rows_per_wave": 256, "weak_prompts_per_wave": 16, "weak_cache_gib": .6, "qwen_steps": 14,
    "deepseek_cache_gib": 3.9, "paged_cache_gib": 16., "paged_short_rows": 480,
    "paged_long_rows": 2000, "paged_frontier_rows": 4000, "paged_tokens": 128,
    "paged_frontier_tokens": 64, "marathon_rows": 2560, "marathon_waves": 4,
    "marathon_prompts_per_wave": 16, "marathon_steps": 100,
    "peer_widths": [1, 4, 8, 16, 32], "timeout_scale": 1.,
}
# W4 donor+worker runs require a persistent ExpertCacheServer lifecycle and ready
# barrier not modeled by worker.py's sequential command runner. Launch these
# topologies manually per experiments/four_mac/NEXT_GEN_RUNBOOK_zh.md using
# PIPE_REMOTE_DONOR=host:port.
REMOTE_DONOR_TOPOLOGIES = (
    {"id": "w4-fast-link", "donor": "m4a", "worker": "m3", "worker_cache_gib": 0.5,
     "donor_ram_gib": 5.5, "link_note": "m4a<->m3 (~3.7 GB/s)"},
    {"id": "w4-ring-link", "donor": "m3", "worker": "m4b", "worker_cache_gib": 0.5,
     "donor_ram_gib": 5.5, "link_note": "m3<->m4b (~1.8 GB/s)"},
)
SMOKE = {
    "ssd_tokens": 12, "draft_tokens": 16, "strong_rows": 16, "strong_prompts": 8,
    "weak_rows_per_wave": 8, "weak_prompts_per_wave": 2, "qwen_steps": 4,
    "paged_short_rows": 24, "paged_long_rows": 48, "paged_tokens": 16,
    "marathon_rows": 8, "marathon_prompts_per_wave": 2, "marathon_steps": 4,
}
MODEL_KEYS = ("qwen", "qwen_raw", "draft", "qwen14", "deepseek", "llama_server", "llama_gguf")


def stages(spec, layers, count):
    try:
        ranges = [(int(a), int(b)) for a, b in (part.split("-") for part in spec.split(","))]
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"invalid stage split {spec!r}, expected ranges such as 0-23,24-47") from exc
    if (len(ranges) != count or any(a > b for a, b in ranges)
            or ranges[0][0] != 0 or ranges[-1][1] != layers - 1
            or any(a[1] + 1 != b[0] for a, b in zip(ranges, ranges[1:]))):
        raise ValueError(f"stage split {spec!r} must tile {layers} layers across {count} ranks")
    return ranges


def even_stages(layers, count):
    """Inclusive, non-overlapping ranges in pipeline rank order."""
    if count > layers:
        raise ValueError(f"cannot place {layers} layers on {count} nonempty stages")
    return ",".join(f"{i*layers//count}-{(i+1)*layers//count-1}" for i in range(count))


def load_config(path):
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    defaults = raw["defaults"]
    nodes = []
    for entry in raw.get("nodes", []):
        nodes.append({
            "name": entry["name"], "ssh": entry["ssh"], "mesh": entry["mesh"],
            "python": entry.get("python", defaults["python"]),
            "run_root": entry.get("run_root", defaults["run_root"]),
            "pythonpath": entry.get("pythonpath", defaults.get("pythonpath", [])),
            "models": {**defaults.get("models", {}), **entry.get("models", {})},
        })
        for key in ("qwen_cache_gib", "deepseek_cache_gib"):
            if key in entry:
                value = entry[key]
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{entry['name']}.{key} must be a positive finite number")
                nodes[-1][key] = value
    names = [n["name"] for n in nodes]
    count = len(names)
    if count < 2 or len(set(names)) != count or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", n) for n in names):
        raise ValueError("configure at least two distinct node names (letters, digits, underscores, hyphens)")
    for key in ("ssh", "mesh"):
        values = [n[key] for n in nodes]
        if len(set(values)) != count or any(not v or v.startswith("-") or "," in v for v in values):
            raise ValueError(f"{key}: configure distinct addresses, with at most one LOCAL SSH target")
    c = dict(reference=names[-1], paged_short=names[0], paged_long=names[-1],
             two_nodes=[names[0], names[-1]], port_base=5800)
    c.update(raw.get("cluster", {}))
    for key in ("reference", "paged_short", "paged_long"):
        if c[key] not in names:
            raise ValueError(f"unknown node: cluster.{key}={c[key]}")
    pair = c["two_nodes"]
    if not isinstance(pair, list) or len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= set(names):
        raise ValueError("cluster.two_nodes must name two configured Macs")
    c.setdefault("qwen_two", even_stages(48, 2))
    c.setdefault("qwen_equal", c["qwen_two"] if count == 2 else even_stages(48, count))
    c.setdefault("qwen_balanced", c["qwen_equal"])
    c.setdefault("deepseek_stages", even_stages(40, count))
    c.setdefault("marathon_stages", c["deepseek_stages"])
    c.setdefault("qwen14_stages", even_stages(40, count))
    for key, total, number in (("qwen_two", 48, 2), ("qwen_equal", 48, count), ("qwen_balanced", 48, count),
                               ("deepseek_stages", 40, count), ("marathon_stages", 40, count), ("qwen14_stages", 40, count)):
        stages(c[key], total, number)
    direct = raw.get("direct_links", [])
    for link in direct:
        if link["from"] == link["to"] or not {link["from"], link["to"]} <= set(names):
            raise ValueError(f"unknown direct link: {link}")
    overrides = raw.get("workload", {})
    if set(overrides) - set(DEFAULT_WORK):
        raise ValueError(f"unknown workload fields: {sorted(set(overrides) - set(DEFAULT_WORK))}")
    work = DEFAULT_WORK | overrides
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
           for k, v in work.items() if k != "peer_widths"):
        raise ValueError("workload sizes, cache budgets and timeout scale must be positive")
    if any(type(work[key]) is not int for key in ("strong_rows", "strong_prompts")):
        raise ValueError("strong_rows and strong_prompts must be integers")
    widths = work["peer_widths"]
    if not widths or len(widths) != len(set(widths)) or not set(widths) <= {1, 4, 8, 16, 32}:
        raise ValueError("peer_widths must select distinct values from 1, 4, 8, 16, 32")
    return dict(nodes=nodes, cluster=c, direct_links=direct, workload=work)


def command(name, script, args=(), *, env=None, need=(), after=(), timeout=900):
    return dict(name=name, script=script, args=[str(x) for x in args], env=dict(env or {}),
                need=list(need), after=list(after), timeout_s=timeout)


def build_plan(config, profile):
    work = config["workload"] | (SMOKE if profile == "smoke" else {})
    c = config["cluster"]
    nodes = {n["name"]: n for n in config["nodes"]}
    hosts = list(nodes)
    count = len(hosts)
    # Preserve the published matrix (including its port sequence and KV replay control).
    legacy = count == 4 and not any("deepseek_cache_gib" in node or "qwen_cache_gib" in node
                                    for node in nodes.values())
    reference = c["reference"]
    smoke = profile == "smoke"
    cases = []
    qneed = [{"model": "qwen", "layers": [0, 47]}]
    dneed = [{"model": "deepseek", "layers": [0, 39]}]

    def add(phase, name, kind, jobs, *, coupled=False, group=None, arm=None, matched=False, strict=False):
        case = dict(id=name, phase=phase, kind=kind, jobs=jobs, coupled=coupled,
                    group=group, arm=arm, matched=matched, strict=strict)
        cases.append(case)

    def port():
        p = c["port_base"] + max(8, count) * len(cases)
        if not 1024 <= p <= 65535 - max(4, count):
            raise ValueError("cluster.port_base leaves insufficient ports for the matrix")
        return p

    def direct_env(order):
        links = []
        for link in config["direct_links"]:
            a, b = link["from"], link["to"]
            if a in order and b in order and order.index(a) > order.index(b):
                links.append(f"{order.index(a)}-{order.index(b)}:{link['target']}")
        return ",".join(links)

    def on_all(cmd):
        return [{"node": n, "commands": copy.deepcopy(cmd)} for n in hosts]

    def local_to(node, *cmd):
        return [{"node": node, "commands": list(cmd)}]

    def mesh_jobs(order, script, args_for, *, env=None, needs=None, timeout=900):
        ips = ",".join(nodes[n]["mesh"] for n in order)
        p = port()
        return [{"node": n, "commands": [command("run", script, args_for(r, ips, p),
                                               env=env(r, p) if callable(env) else env,
                                               need=needs(r) if callable(needs) else (needs or []),
                                               timeout=timeout)]} for r, n in enumerate(order)]

    # Use the real Mesh codec and physical link between every pair, plus the optional direct return link.
    for a, b in itertools.combinations(hosts, 2):
        order = [a, b]
        add("links", f"link-{a}-{b}", "link", mesh_jobs(
            order, "experiments/mesh_exchange.py", lambda r, ips, p: [p, "--rank", r, "--hosts", ips],
            env={"MESH_DIRECT": ""}, timeout=180), coupled=True)
    for link in config["direct_links"]:
        order = [link["to"], link["from"]]
        add("links", f"direct-{order[0]}-{order[1]}", "link", mesh_jobs(
            order, "experiments/mesh_exchange.py", lambda r, ips, p: [p, "--rank", r, "--hosts", ips],
            env={"MESH_DIRECT": direct_env(order)}, timeout=180), coupled=True)

    def ssd(name, args, *, need=qneed, timeout=1200):
        return command(name, "experiments/qwen_ssd_decode_ab.py", [
            "@qwen@", "--cache", work["ssd_cache_gib"], *args], need=need, timeout=timeout)

    abba = ["--tokens", work["ssd_tokens"], "--case", "explain", "--case", "story",
            "--activation", 0, "--activation", 8, "--activation", 8, "--activation", 0]
    add("ssd", "ssd-ordinary-abba", "ssd", on_all([ssd("forecast", abba)]))
    if not smoke:
        held = ["--tokens", work["ssd_tokens"], "--case", "code", "--case", "zh", "--case", "science",
                "--case", "history", "--activation", 0, "--activation", 8]
        add("ssd", "ssd-ordinary-heldout", "ssd", on_all([ssd("forecast", held)]))
    draft_cases = ["--case", "explain", "--case", "code"]
    if not smoke:
        draft_cases += ["--case", "zh", "--case", "story"]
    tokens = ["--tokens", work["draft_tokens"], *draft_cases]
    add("ssd", "ssd-neural", "ssd", on_all([ssd("neural", [*tokens, "--activation", 8, "--draft", "@draft@",
        "--draft-width", 0, "--draft-width", 8], need=qneed + [{"model": "draft"}, {"package": "mlx-lm"}])]))
    add("ssd", "ssd-larger-cache", "ssd", on_all([command("direct", "experiments/qwen_ssd_decode_ab.py",
        ["@qwen@", "--cache", work["larger_cache_gib"], *tokens, "--activation", 8], need=qneed, timeout=1200)]))
    trace_tokens = 18 if smoke else 48
    add("ssd", "ssd-read-geometry", "io", on_all([
        ssd("capture", ["--tokens", trace_tokens, "--case", "explain", "--activation", 0, "--trace", "--predict"]),
        command("read", "experiments/qwen_expert_io_replay.py", ["@qwen@", "@out@/capture.stdout.log",
                "--cache", work["ssd_cache_gib"], "--steps", 8 if smoke else 32],
                need=qneed, after=["capture"], timeout=900),
    ]))

    def qpipe(name, order, split, rows, waves, prompts, cache, *, group, arm, matched,
              schedule="wave", affinity=0, link=True, model="qwen", layers=48,
              phase="qwen-pipe", shadow_cohort=None, strict=False):
        cuts = stages(split, layers, len(order))
        budgets = [nodes[n].get("qwen_cache_gib", cache) for n in order]
        args = ["--prompts", prompts, "--steps", work["qwen_steps"], "--cache-gb", budgets[0]]
        if rows % prompts or work["qwen_steps"] < 4:
            raise ValueError("Qwen rows must divide by prompts; qwen_steps must be at least four")
        env = {"PIPE_TEMP": "0", "PIPE_TOKEN_DUMP": "@out@/tokens_qwen",
               "MESH_DIRECT": direct_env(order) if link else ""}
        if shadow_cohort is not None:
            env["PIPE_SHADOW_COHORT"] = str(int(shadow_cohort))
        if len(order) == 1:
            jobs = local_to(order[0], command("run", "scripts/qwen_slab_engine.py",
                ["single", f"@{model}@", "--rows", rows, *args], env=env,
                need=[{"model": model, "layers": [0, layers-1]}], timeout=1800))
        else:
            jobs = mesh_jobs(order, "scripts/qwen_slab_engine.py",
                lambda r, ips, p: ["pipe", f"@{model}@", r, ips, split, rows, waves, work["qwen_steps"],
                    "--port", p, "--prompts", prompts, "--cache-gb", budgets[r], "--schedule", schedule,
                    "--distinct-waves", 1, "--affinity", affinity],
                env=env, needs=lambda r: [{"model": model, "layers": list(cuts[r])}], timeout=1800)
        add(phase, name, "qwen-pipe", jobs, coupled=len(order)>1, group=group, arm=arm,
            matched=matched, strict=strict)

    def scaling(full_split):
        # Keep the first and last ranks on intermediate runs; the explicit
        # two-node pair and reference still define the small-scale controls.
        yield 1, [reference], "0-47"
        for n in range(2, count):
            if n == 2:
                yield n, c["two_nodes"], c["qwen_two"]
            elif not legacy:
                yield n, hosts[:n-1] + hosts[-1:], even_stages(48, n)
        yield count, hosts, c[full_split]

    # Waves need not equal ranks. Keep every logical row and distinct prompt,
    # e.g. 64 prompts on 3 ranks use 4 waves of 16, never 3 truncated waves.
    rows, prompts = work["strong_rows"], work["strong_prompts"]
    if rows % prompts:
        raise ValueError("strong_rows must be a multiple of strong_prompts")
    for n, order, split in scaling("qwen_balanced"):
        waves = next((w for w in range(n, prompts+1) if prompts % w == 0), prompts)
        qpipe(f"qwen-strong-{n}", order, split, rows//waves, waves, prompts//waves,
              work["strong_total_cache_gib"]/n, group="qwen-strong", arm=f"{n}-mac", matched=True)
    # Weak scaling grows the workload at fixed per-wave geometry.
    wr, wp, wc = work["weak_rows_per_wave"], work["weak_prompts_per_wave"], work["weak_cache_gib"]
    for n, order, split in scaling("qwen_equal"):
        qpipe(f"qwen-weak-{n}", order, split, wr, n, wp, wc, group="qwen-weak", arm=f"{n}-mac", matched=False)

    qpipe("qwen-schedule-wave", hosts, c["qwen_equal"], wr, count, wp, wc,
          group="qwen-schedule", arm="wave", matched=True, link=False)
    qpipe("qwen-schedule-flexgen", hosts, c["qwen_equal"], wr, count, wp, wc,
          group="qwen-schedule", arm="flexgen", matched=True, schedule="flexgen", link=False)
    if not smoke:
        qpipe("qwen-affinity-off", hosts, c["qwen_balanced"], wr, count, wp, wc,
              group="qwen-affinity", arm="off", matched=True, link=False)
        qpipe("qwen-affinity-on", hosts, c["qwen_balanced"], wr, count, wp, wc,
              group="qwen-affinity", arm="on", matched=True, affinity=1, link=False)
        if legacy or c["qwen_equal"] != c["qwen_balanced"]:
            qpipe("qwen-stages-equal", hosts, c["qwen_equal"], wr, count, wp, wc,
                  group="qwen-stages", arm="equal", matched=True)
            qpipe("qwen-stages-balanced", hosts, c["qwen_balanced"], wr, count, wp, wc,
                  group="qwen-stages", arm="balanced", matched=True)
        if direct_env(hosts):
            qpipe("qwen-return-ring", hosts, c["qwen_balanced"], wr, count, wp, wc,
                  group="qwen-return", arm="ring", matched=True, link=False)
            qpipe("qwen-return-direct", hosts, c["qwen_balanced"], wr, count, wp, wc,
                  group="qwen-return", arm="direct", matched=True, link=True)

    def dpipe(name, split, rows, waves, prompts, steps, *, group, arm, schedule="wave",
              packed=False, pack_backend=None, shadow_cohort=None, live=False,
              endurance=False, phase=None):
        phase = phase or ("endurance" if endurance else "deepseek-pipe")
        stages(split, 40, count)
        if rows % prompts or steps < 4 or (schedule == "cohort" and (waves < 4 or waves % 2)):
            raise ValueError(f"{name}: rows must divide by prompts, steps >= 4, and cohorts need an even wave count >= 4")
        def env(rank, p):
            budget = nodes[hosts[rank]].get("deepseek_cache_gib", work["deepseek_cache_gib"])
            vars_ = {"DEEPINFER_HF_MODEL_DIR": "@deepseek@", "CACHE_GB": str(budget),
                     "PIPE_PORT": str(p), "PROMPTS": str(prompts), "PIPE_SEED": "7",
                     "PIPE_TEMP": "1" if endurance else "0", "PIPE_DISTINCT_WAVES": "1",
                     "PIPE_AFFINITY": "1" if endurance else "0", "PIPE_SCHEDULE": schedule,
                     "PIPE_COHORT": "2", "PIPE_DYNAMIC": "0", "PIPE_PACK_ACTIVATIONS": str(int(packed)),
                     "PIPE_RAGGED": str(int(live)), "PIPE_SHARDED_PREFILL": str(int(live)),
                     "PIPE_CONTINUOUS_EOS": str(int(live)), "PIPE_FIXED_REFILLS": str(int(live)),
                     "PIPE_TOKEN_DUMP": "@out@/tokens_deepseek", "MESH_DIRECT": direct_env(hosts)}
            if pack_backend is not None:
                vars_["PIPE_PACK_BACKEND"] = pack_backend
            if shadow_cohort is not None:
                vars_["PIPE_SHADOW_COHORT"] = str(int(shadow_cohort))
            return vars_
        add(phase, name, "deepseek-pipe", mesh_jobs(hosts, "scripts/batch_pipe.py",
                lambda r, ips, p: [r, ips, split, rows, waves, steps],
                env=env, needs=dneed, timeout=16200 if endurance else 1800),
            coupled=True, group=group, arm=arm, matched=True, strict=not endurance)

    base_rows, base_waves, base_prompts, base_steps = (4, 4, 2, 6) if smoke else (16, 8, 4, 16)
    for schedule in ("wave", "cohort"):
        dpipe(f"deepseek-fixed-{schedule}", c["deepseek_stages"], base_rows, base_waves,
              base_prompts, base_steps, group="deepseek-cohort", arm=schedule, schedule=schedule)
    for packed in (False, True):
        dpipe(f"deepseek-activations-{int(packed)}", c["deepseek_stages"], base_rows, base_waves,
              base_prompts, base_steps, group="deepseek-wire", arm="packed" if packed else "bf16",
              schedule="cohort", packed=packed)
    for schedule in ("wave", "cohort"):
        dpipe(f"deepseek-refill-{schedule}", c["deepseek_stages"], base_rows, base_waves,
              base_prompts, 10, group="deepseek-live", arm=schedule, schedule=schedule, live=True)
    mesh_default = 3 if legacy else work["deepseek_cache_gib"]
    for label, flags in (("replicated", []), ("striped", ["--shard-kv"]),
                         ("packed", ["--shard-kv", "--packed-kv"])):
        add("deepseek-pipe", f"deepseek-mesh-{label}", "mesh", mesh_jobs(
            hosts, "experiments/deepseek_mesh_replay.py",
            lambda r, ips, p: ["--model", "@deepseek@", "--rank", r, "--hosts", ips, "--port", p,
                               "--context", 512 if smoke else 8192, "--tokens", 4 if smoke else 12,
                               "--cache-gb", nodes[hosts[r]].get("deepseek_cache_gib", mesh_default), *flags],
            env={"MESH_DIRECT": direct_env(hosts)}, needs=dneed, timeout=1800),
            coupled=True, group="deepseek-kv", arm=label, matched=True, strict=True)

    add("dosa", "dosa-real-index", "dosa", on_all([
        command("run", "experiments/dosa_captured_ab.py",
                ["--capture", "m4-layer2-393216-coherent16.npz", "--reps", 2] if smoke else [],
                timeout=900)]))

    # Fresh processes remove retained prompt pages from the competing arms.
    paged_jobs = []
    by_node = {}
    for label, node, doc_rows, chunk in (
        ("short", c["paged_short"], work["paged_short_rows"], 256),
        ("long", c["paged_long"], work["paged_long_rows"], 1024),
    ):
        cmds = [command(f"{label}-{i}-{mode}", "experiments/qwen_shared_document_ab.py",
                    [mode, "@qwen@", "--task", "continuation", "--document-rows", doc_rows,
                     "--decode-tokens", work["paged_tokens"], "--requests", 4,
                     "--prefill-chunk", chunk, "--cache-gb", work["paged_cache_gib"]],
                    need=qneed, timeout=1800)
                for i, mode in enumerate(("contiguous", "paged") if smoke else
                                         ("contiguous", "paged", "paged", "contiguous"), 1)]
        by_node.setdefault(node, []).extend(cmds)
    for node, cmds in by_node.items():
        paged_jobs.append({"node": node, "commands": cmds})
    add("paged", "paged-continuous", "paged", paged_jobs)

    # Same MLX weights for native comparisons. GGUF controls use the same prompt
    # corpus and fixed output limits, but are a separate quantization/HTTP comparison.
    for width in ([1] if smoke else work["peer_widths"]):
        for engine, model, need in (("mlx-lm", "qwen_raw", [{"model": "qwen_raw"}, {"package": "mlx-lm"}]),
                                    ("resident", "qwen", qneed)):
            add("peers", f"native-{width}-{engine}", "native", local_to(reference,
                command("run", "experiments/qwen_resident_batch_ab.py",
                    [engine, f"@{model}@", "--rows", width, "--tokens", 32 if smoke else 128],
                    need=need, timeout=1200)), group=f"native-{width}", arm=engine, matched=True)
        output_tokens = 32 if smoke else 128
        add("peers", f"http-{width}-llamacpp", "http", local_to(reference,
            command("run", "experiments/qwen_llamacpp_ab.py",
                ["@llama_server@", "@llama_gguf@", "@qwen@/tokenizer.json", "@out@/llama-server.log",
                 "--slots", width, "--tokens", output_tokens, "--context-per-slot", 256, "--fit-mib", 0,
                 "--kv", "q4_0" if width == 32 else "q8_0", "--ubatch", 256 if width == 32 else 128],
                need=qneed + [{"model": "llama_server"}, {"model": "llama_gguf"}], timeout=1200)),
            group=f"http-{width}", arm="llama.cpp", matched=True)
        add("peers", f"http-{width}-deepinfer", "http", local_to(reference,
            command("run", "experiments/qwen_resident_http_burst.py",
                ["@qwen@", "long", "--requests", width, "--resident-rows", max(4,width),
                 "--tokens", output_tokens], need=qneed, timeout=1200)),
            group=f"http-{width}", arm="deepinfer", matched=True)
    size = "four-mac" if count == 4 else f"{count}-mac"
    qpipe(f"qwen14-{size}", hosts, c["qwen14_stages"], wr, count, wp, .85,
          group="qwen14", arm=size, matched=False, model="qwen14", layers=40, phase="generality")
    for schedule in ("wave", "cohort"):
        dpipe(f"million-{schedule}", c["marathon_stages"], work["marathon_rows"], work["marathon_waves"],
              work["marathon_prompts_per_wave"], work["marathon_steps"], group="million", arm=schedule,
              schedule=schedule, endurance=True)

    # Next-generation W1/W3/W5 four-Mac campaign cases (appended last so existing
    # profile port allocations stay unchanged). W4 donor+worker runs use manual
    # topologies in REMOTE_DONOR_TOPOLOGIES until worker.py gains server lifecycle.
    ng_paged_by_node = {}
    for label, node, doc_rows, chunk, timeout_s in (
        ("short", c["paged_short"], work["paged_short_rows"], 256, 1800),
        ("long", c["paged_long"], work["paged_long_rows"], 1024, 2400),
    ):
        modes = ("contiguous", "paged", "paged_q8") if smoke else ("contiguous", "paged", "paged_q8", "paged_q8")
        cmds = [command(f"{label}-{i}-{mode}", "experiments/qwen_shared_document_ab.py",
                    [mode, "@qwen@", "--task", "continuation", "--document-rows", doc_rows,
                     "--decode-tokens", work["paged_tokens"], "--requests", 4,
                     "--prefill-chunk", chunk, "--cache-gb", work["paged_cache_gib"]],
                    need=qneed, timeout=timeout_s)
                for i, mode in enumerate(modes, 1)]
        ng_paged_by_node.setdefault(node, []).extend(cmds)
    add("nextgen", "nextgen-paged-q8-ab", "paged",
        [{"node": node, "commands": cmds} for node, cmds in ng_paged_by_node.items()])
    add("nextgen", "nextgen-paged-q8-frontier", "paged", local_to(c["paged_long"],
        command("frontier-1-paged_q8", "experiments/qwen_shared_document_ab.py",
                ["paged_q8", "@qwen@", "--task", "continuation",
                 "--document-rows", work["paged_frontier_rows"],
                 "--decode-tokens", work["paged_frontier_tokens"],
                 "--requests", 4, "--prefill-chunk", 1024,
                 "--cache-gb", work["paged_cache_gib"]],
                need=qneed, timeout=2400)))

    for arm, sched, sh in (("wave", "wave", False), ("shadow", "shadow", True), ("flexgen", "flexgen", False)):
        qpipe(f"nextgen-qwen-schedule-{arm}", hosts, c["qwen_balanced"], wr, 4, wp, wc,
              group="nextgen-qwen-shadow", arm=arm, matched=True, strict=False,
              schedule=sched, shadow_cohort=sh, phase="nextgen")
    for arm, sched, sh in (("wave", "wave", False), ("cohort", "cohort", False), ("shadow", "wave", True)):
        dpipe(f"nextgen-deepseek-fixed-{arm}", c["deepseek_stages"], base_rows, base_waves,
              base_prompts, base_steps, group="nextgen-deepseek-shadow-fixed", arm=arm,
              schedule=sched, shadow_cohort=sh, phase="nextgen")
        dpipe(f"nextgen-deepseek-live-{arm}", c["deepseek_stages"], base_rows, base_waves,
              base_prompts, 10, group="nextgen-deepseek-shadow-live", arm=arm,
              schedule=sched, shadow_cohort=sh, live=True, phase="nextgen")
    for arm, packed, backend in (("bf16", False, "auto"), ("cpu", True, "cpu"), ("metal", True, "metal")):
        dpipe(f"nextgen-deepseek-wire-{arm}", c["deepseek_stages"], base_rows, base_waves,
              base_prompts, base_steps, group="nextgen-deepseek-wire", arm=arm,
              schedule="cohort", packed=packed, pack_backend=backend, phase="nextgen")

    for case in cases:
        for job in case["jobs"]:
            for cmd in job["commands"]:
                cmd["timeout_s"] *= work["timeout_scale"]
    assert len({case["id"] for case in cases}) == len(cases)
    return sorted(cases, key=lambda case: PHASES.index(case["phase"]))
