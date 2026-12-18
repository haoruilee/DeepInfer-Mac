"""Node-local inventory and timed benchmark runner for four_mac.

The controller keeps stdin open while the job is owned by it. Closing the
channel stops only this worker's child process group.
"""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
import select
import shutil
import signal
import subprocess
import sys
import time


def read_text(argv):
    return subprocess.check_output(argv, text=True, timeout=10).strip()


def home_path(path):
    return Path(path).expanduser().resolve()


def runtime_env(runtime, node, extra=()):
    env = os.environ.copy()
    # These variables select experimental conditions. A run gets its settings
    # from its saved matrix, rather than inheriting a previous shell's ablation.
    for key in list(env):
        if key.startswith(("PIPE_", "QWEN_", "DEEPINFER_", "STORE_", "ROUTE_TRACE_")) or key in {
                "MESH_DIRECT", "PROMPTS", "PROMPT_SUITE", "PROMPT_FILE", "PROMPT_OFFSET", "PROMPT_TOKENS",
                "PROMPT_MAX_TOKENS", "RAGGED_MIN_LEN", "RAGGED_MAX_LEN",
                "CACHE_GB", "LOOKAHEAD", "LOOKAHEAD_K", "OVERLAP", "SPEC_K", "THERM_MODE",
                "SKIP_MISS", "PREFILL_TOPK"}:
            del env[key]
    paths = [str(runtime), str(runtime / "scripts"), *map(str, map(home_path, node["pythonpath"]))]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONUNBUFFERED"] = "1"
    env.update(extra)
    return env


def model_info(key, value):
    if not value:
        return {"path": None, "ready": False, "issues": ["path is not configured"]}
    path = home_path(value)
    result = dict(path=str(path), ready=False, issues=[])
    issues = result["issues"]
    if key in ("llama_server", "llama_gguf"):
        if not path.is_file() or not path.stat().st_size:
            issues.append("file absent or empty")
        elif key == "llama_server" and not os.access(path, os.X_OK):
            issues.append("llama-server is not executable")
        result["ready"] = not issues
        return result
    if not path.is_dir():
        issues.append("model directory absent")
        return result

    is_slab = key in ("qwen", "qwen14", "deepseek")
    cfg_name = "inference_config.json" if key == "deepseek" else "config.json"
    required = [cfg_name, "tokenizer.json"]
    if is_slab:
        required += ["layout.json", "dense/globals.safetensors"]
        if key == "deepseek":
            required += ["embed.bf16", "engram_token_map.npy"]
    for item in required:
        f = path / item
        if not f.is_file() or not f.stat().st_size:
            issues.append(f"missing {item}")
    if issues:
        return result
    cfg = json.loads((path / cfg_name).read_text())
    if not is_slab:
        index = path / "model.safetensors.index.json"
        shards = (set(json.loads(index.read_text())["weight_map"].values()) if index.is_file()
                  else {p.name for p in path.glob("*.safetensors")})
        if not shards:
            issues.append("no safetensors weights")
        for name in sorted(shards):
            f = path / name
            if not f.is_file() or not f.stat().st_size:
                issues.append(f"missing {name}")
        result.update(model_type=cfg.get("model_type"), vocab_size=cfg.get("vocab_size"),
                      quantization=cfg.get("quantization"), shards=len(shards), ready=not issues)
        return result

    doc = json.loads((path / "layout.json").read_text())
    n_layers = cfg["n_layers"] if key == "deepseek" else doc["n_layers"]
    n_experts = (cfg["n_routed_experts"] if key == "deepseek" else doc["n_experts"])
    result["architecture"] = dict(model_type=("deepseek" if key == "deepseek" else doc["model_type"]),
                                  n_layers=n_layers, n_experts=n_experts,
                                  dim=cfg.get("dim", doc.get("dim")),
                                  inter=cfg.get("moe_inter_dim", doc.get("inter")))
    result["records"] = doc["experts"]
    present = []
    missing = []
    for name, layout in doc["experts"].items():
        file = path / "experts" / f"{name}.bin"
        count = cfg.get("dspark_n_routed_experts", n_experts) if key == "deepseek" and name.startswith("M") else n_experts
        expected = layout["stride"] * count
        if not file.is_file() or file.stat().st_size != expected:
            missing.append(name)
        elif name.startswith("L"):
            dense = path / "dense" / f"{name}.safetensors"
            if dense.is_file() and dense.stat().st_size > 0:
                present.append(int(name[1:]))
            else:
                missing.append(name)
        elif key == "deepseek":
            dense = path / "dense" / f"{name}.safetensors"
            if not dense.is_file():
                missing.append(name)
    if key == "deepseek":
        for layer in cfg.get("engram_layer_ids", ()):
            if not (path / "engram" / f"L{layer:02d}.bin").is_file():
                issues.append(f"missing engram/L{layer:02d}.bin")
    if missing:
        # The Qwen stage constructor assumes declared records exist. The
        # checkpoint's own layout should describe the files actually installed.
        issues.append("missing or wrong-size declared layers: " + ", ".join(missing))
    result["layers"] = sorted(present)
    expected_geometry = {"qwen": (48, 128, 2048), "qwen14": (40, 1, 5120), "deepseek": (40, 384, 5120)}
    if (n_layers, n_experts, result["architecture"]["dim"]) != expected_geometry[key]:
        issues.append(f"unexpected architecture for {key}: {result['architecture']}")
    result["ready"] = not issues
    return result


def inventory(spec):
    runtime = home_path(spec["runtime"])
    node = spec["node"]
    # The interpreter may have node-specific MLX-LM dependencies in a
    # separate directory. The staged source always takes import precedence.
    sys.path[:0] = runtime_env(runtime, node)["PYTHONPATH"].split(os.pathsep)
    versions = {}
    for dep in ("mlx", "mlx-lm", "numpy", "safetensors", "tokenizers", "httpx",
                "fastapi", "uvicorn", "xgrammar", "deepseek-recipe"):
        try:
            versions[dep] = version(dep)
        except PackageNotFoundError:
            versions[dep] = None
    import mlx.core as mx
    mx.eval(mx.array([1, 2]) + 1)
    models = {}
    for key, value in node["models"].items():
        try:
            models[key] = model_info(key, value)
        except (OSError, ValueError, KeyError) as exc:
            models[key] = dict(path=value, ready=False, issues=[str(exc)])
    info = dict(node=node["name"], hostname=platform.node(), architecture=platform.machine(),
                boot_session=read_text(["sysctl", "-n", "kern.bootsessionuuid"]),
                chip=read_text(["sysctl", "-n", "machdep.cpu.brand_string"]),
                memory_bytes=int(read_text(["sysctl", "-n", "hw.memsize"])),
                macos=platform.mac_ver()[0], python=platform.python_version(), interpreter=sys.executable,
                revision=spec["revision"], mlx_device=mx.device_info(), packages=versions,
                free_bytes=shutil.disk_usage(runtime).free, power=read_text(["pmset", "-g", "batt"]),
                swap=read_text(["sysctl", "-n", "vm.swapusage"]),
                models=models)
    print(json.dumps(info, ensure_ascii=False), flush=True)


def snapshot(thermal):
    from hw_profiler import read_gpu_and_pmu, read_nand_counters, read_vm_stat
    return dict(timestamp=time.time(), swap=read_text(["sysctl", "-n", "vm.swapusage"]),
                vm=read_vm_stat(), nand=read_nand_counters(), hardware=read_gpu_and_pmu(thermal))


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def rss_bytes(path):
    content = path.read_text(encoding="utf-8", errors="replace")
    values = {}
    for label in ("maximum resident set size", "peak memory footprint"):
        m = re.search(r"^\s*(\d+)\s+" + label + r"\s*$", content, re.MULTILINE)
        if m:
            values[label.replace(" ", "_") + "_bytes"] = int(m.group(1))
    return values


def run(spec):
    runtime = home_path(spec["runtime"])
    dest = home_path(spec["dest"])
    dest.mkdir(parents=True, exist_ok=False)
    node = spec["node"]
    env = runtime_env(runtime, node)
    sys.path[:0] = env["PYTHONPATH"].split(os.pathsep)
    from hw_profiler import _make_thermal_reader
    thermal = _make_thermal_reader()
    substitutions = {"out": dest, "repo": runtime,
                     **{k: home_path(v) for k, v in node["models"].items() if v}}

    def resolve(value):
        if value.startswith("@"):
            name, suffix = value[1:].split("@", 1)
            return str(substitutions[name]) + suffix
        return value

    # Stop only the process group started for this command. A disconnected
    # controller closes stdin, which also releases its rank on this Mac.
    stopped = False
    child = None

    def stop(*_):
        nonlocal stopped
        stopped = True
        p = child
        if p is not None and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    channel = sys.stdin.fileno()

    def check_channel():
        # The controller writes no data; readability means the pipe closed.
        if not stopped and select.select([channel], [], [], 0)[0] and not os.read(channel, 1):
            stop()

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, stop)
    status = dict(node=node["name"], revision=spec["revision"], commands=[], status="running",
                  started=time.time())
    atomic_json(dest / "status.json", status)
    successful = set()
    for cmd in spec["commands"]:
        name = cmd["name"]
        check_channel()
        if stopped or not set(cmd["after"]) <= successful:
            status["commands"].append(dict(name=name, status="blocked", reason="interrupted or prerequisite failed"))
            atomic_json(dest / "status.json", status)
            continue
        argv = [sys.executable, "-u", str(runtime / cmd["script"]), *map(resolve, cmd["args"])]
        extra = {k: resolve(v) for k, v in cmd["env"].items()}
        stdout = dest / f"{name}.stdout.log"
        stderr = dest / f"{name}.stderr.log"
        telemetry = dest / f"{name}.telemetry.jsonl"
        print(f"{node['name']}: {spec['case']} / {name}", flush=True)
        with stdout.open("w") as out, stderr.open("w") as err, telemetry.open("w", buffering=1) as telem:
            before = snapshot(thermal)
            telem.write(json.dumps(before) + "\n")
            started = time.perf_counter()
            child = subprocess.Popen(["/usr/bin/caffeinate", "-is", "/usr/bin/time", "-l", *argv],
                                     cwd=runtime, env=runtime_env(runtime, node, extra),
                                     stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
            deadline = started + cmd["timeout_s"]
            timed_out = False
            next_sample = started + 60
            while child.poll() is None:
                check_channel()
                left = deadline - time.perf_counter()
                if left <= 0 or stopped:
                    timed_out = left <= 0
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                    break
                try:
                    child.wait(timeout=min(1, left))
                except subprocess.TimeoutExpired:
                    if time.perf_counter() >= next_sample:
                        telem.write(json.dumps(snapshot(thermal)) + "\n")
                        next_sample += 60
            elapsed = time.perf_counter() - started
            after = snapshot(thermal)
            telem.write(json.dumps(after) + "\n")
        code = child.returncode
        child = None
        ok = code == 0 and not timed_out and not stopped
        if ok:
            successful.add(name)
        status["commands"].append(dict(name=name, status="ok" if ok else "failed",
                                       returncode=code, timed_out=timed_out, elapsed_s=elapsed,
                                       argv=argv, env=extra, before=before, after=after,
                                       **rss_bytes(stderr)))
        atomic_json(dest / "status.json", status)
    ok = len(successful) == len(spec["commands"])
    status.update(status="ok" if ok else "failed", finished=time.time())
    atomic_json(dest / "status.json", status)
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inventory", "run"))
    parser.add_argument("payload", help="controller job specification")
    args = parser.parse_args()
    spec = json.loads(args.payload)
    if args.mode == "inventory":
        inventory(spec)
        return 0
    return run(spec)


if __name__ == "__main__":
    raise SystemExit(main())
