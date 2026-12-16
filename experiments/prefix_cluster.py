"""Time a fixed batch across independent replicas. Run from the repo root.
Pass a fresh output directory, then the hosts in rank order (LOCAL or SSH targets).
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("hosts", nargs="+")
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--prompt", type=Path, default=Path("paper/logs/batch_cli_1024x32_m4.prompt.jsonl"))
    parser.add_argument("--coalesce", action="store_true")
    args = parser.parse_args()
    args.dest.mkdir(parents=True)
    prompt = args.prompt.read_bytes()
    (args.dest / "prompt.jsonl").write_bytes(prompt)
    remote = "runs/" + args.dest.name
    if not args.dest.name.replace("_", "").isalnum():
        parser.error("use an alphanumeric directory name with optional underscores")

    def command(host, cmd):
        if host == "LOCAL":
            return ["bash", "-c", cmd]
        return [os.environ.get("PREFIX_SSH", "ssh"), host, cmd]

    def prepare(host):
        if host != "LOCAL":
            archive = subprocess.check_output(["tar", "--exclude=__pycache__", "-cf", "-", "deepinfer_mac"])
            subprocess.run(command(host, f"mkdir -p runs && mkdir {remote} && cd {remote} && tar xf -"),
                           input=archive, check=True)

    def run(pair):
        rank, host = pair
        seed = args.seed + rank
        flags = ["--samples", str(args.samples), "--rows", str(args.samples), "--max-tokens", str(args.tokens),
                 "--temperature", str(args.temperature), "--seed", str(seed), "--cache-gb", "4"]
        if args.coalesce:
            flags.append("--coalesce")
        if host == "LOCAL":
            out = shlex.quote(str(args.dest / f"r{rank}.jsonl"))
            setup = f"cat > {out}.input"
            py = ".venv/bin/python"
        else:
            setup = f"cd {remote} && cat > out.jsonl.input"
            out = "out.jsonl"
            py = "$HOME/DeepInfer-Mac/.venv/bin/python"
        cmd = f"{setup} && caffeinate -is {py} -u -m deepinfer_mac batch {out}.input -o {out} {shlex.join(flags)}"
        with (args.dest / f"r{rank}.log").open("w") as log:
            raw = subprocess.check_output(command(host, cmd), input=prompt, stderr=log)
        elapsed = time.perf_counter() - start
        stats = json.loads(raw.splitlines()[-1])
        assert stats["sequences"] == args.samples and stats["seed"] == seed and not stats["skipped"]
        stats.update(elapsed_s=elapsed, rank=rank)
        (args.dest / f"r{rank}.json").write_text(json.dumps(stats, indent=2))
        return stats

    with concurrent.futures.ThreadPoolExecutor(len(args.hosts)) as pool:
        list(pool.map(prepare, args.hosts))
        start = time.perf_counter()
        records = list(pool.map(run, enumerate(args.hosts)))
        seconds = max(r["elapsed_s"] for r in records)
        tokens = sum(r["gen_tokens"] for r in records)
        result = dict(seconds=seconds, tokens=tokens, tok_s=tokens / seconds, coalesce=args.coalesce)
        (args.dest / "result.json").write_text(json.dumps(result, indent=2))
        print(result, flush=True)
        for i, host in enumerate(args.hosts):
            if host != "LOCAL":
                data = subprocess.check_output(command(host, f"cat {remote}/out.jsonl"))
                (args.dest / f"r{i}.jsonl").write_bytes(data)
            else:
                (args.dest / f"r{i}.jsonl.input").unlink()


if __name__ == "__main__":
    main()
