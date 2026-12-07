"""End-to-end and matched-work measurements for the laptop case study.

Records outputs, source identity, actual slab capacity, sampled process memory,
MLX's allocation high-water mark, and host-wide swap counters. Host swap activity
cannot be attributed to this process. Run only one model process at a time.
"""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import threading
import time
from importlib.metadata import version

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from deepinfer_mac import LLM, SamplingParams  # noqa: E402
from deepinfer_mac.model.engram import SSDEngramTable  # noqa: E402
from deepinfer_mac.store import ExpertStore  # noqa: E402
from spec_ablation import run_matched, setconf  # noqa: E402


class RUsage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in
        ("user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups",
         "pageins", "wired_size", "resident_size", "phys_footprint",
         "proc_start_abstime", "proc_exit_abstime")]


def process_memory():
    info = RUsage()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    if lib.proc_pid_rusage(os.getpid(), 0, ctypes.byref(info)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    return {"rss_bytes": info.resident_size, "footprint_bytes": info.phys_footprint}


def host_state():
    vm = subprocess.check_output(["vm_stat"], text=True)
    page_size = int(re.search(r"page size of (\d+)", vm)[1])
    counters = {k.strip(): int(v) for k, v in re.findall(r"^([^\n:]+):\s+(\d+)\.", vm, re.M)}
    swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    used = re.search(r"used = ([\d.]+)([MG])", swap)
    return {"page_size": page_size, "vm_counters": counters, "swap_raw": swap,
            "swap_used_bytes": float(used[1]) * (2**20 if used[2] == "M" else 2**30),
            "thermal": subprocess.check_output(["pmset", "-g", "therm"], text=True).strip()}


class MemoryMonitor:
    def __init__(self):
        self.samples = []
        self.phase = "load"
        self.start = time.perf_counter()
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def sample(self):
        row = {"elapsed_s": time.perf_counter() - self.start,
               "phase": self.phase, **process_memory()}
        self.samples.append(row)

    def _run(self):
        try:
            while not self.stop.is_set():
                self.sample()
                self.stop.wait(0.5)
        except Exception as e:
            self.error = repr(e)

    def close(self):
        self.stop.set()
        self.thread.join()
        self.sample()
        if self.error:
            raise RuntimeError(self.error)


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def source_hash():
    h = hashlib.sha256()
    paths = sorted((ROOT / "deepinfer_mac").rglob("*.py")) + [
        ROOT / "scripts/spec_ablation.py", Path(__file__).resolve()]
    for path in paths:
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def cases(llm):
    result = [
        ("explanation", "Explain why the sky is blue in two short paragraphs, using at most 80 words.", None),
        ("code", "Write a Python function gcd(a, b) using Euclid's algorithm. Return only the function, without explanation.", None),
        ("chinese", "用不超过100字解释：为什么电脑的内存比硬盘小很多，却仍然能够处理大文件？", None),
    ]
    filler = llm.tokenizer.encode("The archive contains routine weather observations for the coast. ",
                                  add_special_tokens=False).ids
    for length in (1024, 4096):
        payload = llm.tokenizer.decode((filler * (length // len(filler) + 1))[:length])
        mid = len(payload) // 2
        prompt = ("Read the archive and answer with the three-digit access code only.\n" +
                  payload[:mid] + "\nThe access code is 074.\n" + payload[mid:] +
                  "\nWhat is the access code? Answer with the code only.")
        result.append((f"retrieval_{length}", prompt, "074"))
    return result


def generation(llm, args, data, monitor):
    data["runs"] = []
    for name, prompt, expected in cases(llm):
        if args.cases and name not in args.cases.split(","):
            continue
        llm.reset()
        llm.weights.experts.clear_cache()
        mx.clear_cache()
        mx.reset_peak_memory()
        ids, _ = llm.chat_prompt([{"role": "user", "content": prompt}], thinking=False)
        monitor.phase = name
        start_sample = len(monitor.samples)
        before = host_state()
        timestamps, output = [], []
        start = time.perf_counter()
        params = SamplingParams(temperature=0, max_tokens=args.tokens if expected is None else 16)
        for tok in llm.stream(ids, params):
            timestamps.append(time.perf_counter() - start)
            output.append(tok.token_id)
        duration = time.perf_counter() - start
        monitor.sample()
        text = llm.tokenizer.decode(output, skip_special_tokens=True)
        samples = monitor.samples[start_sample:]
        intervals = np.diff(timestamps)
        row = {"case": name, "prompt": prompt, "prompt_ids": ids, "output_ids": output,
               "output_text": text, "prompt_tokens": len(ids), "output_tokens": len(output),
               "finished_eos": bool(output and output[-1] == 1), "expected_answer": expected,
               "answer_matches": text.strip() == expected if expected is not None else None,
               "elapsed_s": duration, "ttft_s": timestamps[0] if timestamps else None,
               "decode_tok_s": (len(output)-1) / sum(intervals) if len(output) > 1 else None,
               "intertoken_s": intervals.tolist(), "timestamps_s": timestamps,
               "sampled_peak_rss_bytes": max(s["rss_bytes"] for s in samples),
               "sampled_peak_footprint_bytes": max(s["footprint_bytes"] for s in samples),
               "mlx_peak_bytes": mx.get_peak_memory(), "engine_stats": llm.last_stats,
               "host_before": before, "host_after": host_state()}
        data["runs"].append(row)
        save(args.out, data)
        print(json.dumps({k: row[k] for k in ("case", "prompt_tokens", "output_tokens", "finished_eos",
              "ttft_s", "decode_tok_s", "sampled_peak_footprint_bytes", "mlx_peak_bytes", "answer_matches")}), flush=True)
        print(text, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-gb", type=float, default=4.5)
    ap.add_argument("--suite", choices=["generation", "matched"], default="generation")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--cases", default="")
    ap.add_argument("--replay", choices=["full", "compact"], default="full")
    ap.add_argument("--schedule", default="overlap", help="generation schedule (spec_ablation.ALL)")
    ap.add_argument("--configs", default="serial,overlap,idle-window", help="matched schedules (spec_ablation.ALL)")
    ap.add_argument("--environment", default="shared desktop; no other applications closed; no host cache purge")
    args = ap.parse_args()
    if args.tokens < 1 or args.rounds < 1 or args.warmup < 0:
        ap.error("tokens and rounds must be positive, warmup nonnegative")
    data = {"protocol": "laptop-case-study-v1", "suite": args.suite,
            "source_sha256": source_hash(), "argv": sys.argv,
            "platform": platform.platform(), "mlx": version("mlx"),
            "hardware": {key: subprocess.check_output(["sysctl", "-n", key], text=True).strip()
                         for key in ("hw.memsize", "machdep.cpu.brand_string")},
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "host_before": host_state(), "replay": args.replay,
            "environment": args.environment, "cache_policy_default": ExpertStore.POLICY,
            "memory_sampling_interval_s": 0.5}
    monitor = MemoryMonitor()
    monitor.thread.start()
    llm = None
    try:
        t = time.perf_counter()
        llm = LLM(expert_cache_gb=args.cache_gb, bounded_replay=args.replay == "compact", speculative=False)
        if not isinstance(llm.weights.engram, SSDEngramTable):
            raise RuntimeError("Paper measurements require local Engram tables")
        setconf(args.schedule)
        store = llm.weights.experts
        data.update(load_s=time.perf_counter()-t, cache_bytes_requested=store.budget,
                    cache_bytes_reserved=store.used, cache_array_bytes=store.array_bytes,
                    model_dir=str(llm.root), engram="local SSD", schedule=args.schedule,
                    model_config=json.loads((llm.root / "inference_config.json").read_text()),
                    checkpoint_metadata_sha256={p: hashlib.sha256((llm.root/p).read_bytes()).hexdigest()
                        for p in ("inference_config.json", "layout.json", "progress.log")})
        print(f"Loaded in {data['load_s']:.2f}s; reserved {store.used/2**30:.3f} GiB; {args.replay} prefill", flush=True)
        save(args.out, data)
        if args.suite == "generation":
            generation(llm, args, data, monitor)
        else:
            monitor.phase = "matched"
            mx.reset_peak_memory()
            data["matched"] = run_matched(llm, args.configs.split(","),
                rounds=args.rounds, per=args.tokens, warmup=args.warmup,
                out_path=str(Path(args.out).with_suffix(".matched.json")))
            data["mlx_peak_bytes"] = mx.get_peak_memory()
        data["completed"] = True
    except BaseException as e:
        data["error"] = repr(e)
        raise
    finally:
        if llm is not None:
            llm.close()
        monitor.close()
        data["host_after"] = host_state()
        data["memory_samples"] = monitor.samples
        data["sampled_peak_rss_bytes"] = max(s["rss_bytes"] for s in monitor.samples)
        data["sampled_peak_footprint_bytes"] = max(s["footprint_bytes"] for s in monitor.samples)
        data["process_rss_high_water_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        save(args.out, data)


if __name__ == "__main__":
    main()
