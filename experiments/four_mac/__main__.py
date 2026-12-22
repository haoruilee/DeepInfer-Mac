"""Launch a commit-pinned, resumable benchmark on real Macs.

Running with --plan performs no remote work. An existing --out directory
retains the configuration, source archive and matrix of the original run.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from fnmatch import fnmatch
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import time
from uuid import uuid4

from .plan import ROOT, EXAMPLE, PHASES, PROFILES, build_plan, load_config
from .report import command_cache_gib, pipeline_tokens, read_job, successes, write_report

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
       "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3"]


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def relative_home(value):
    return value[2:] if value.startswith("~/") else value


def select(cases, phases, patterns, nodes):
    out = []
    for case in cases:
        if phases and case["phase"] not in phases:
            continue
        if patterns and not any(fnmatch(case["id"], p) for p in patterns):
            continue
        jobs = [j for j in case["jobs"] if not nodes or j["node"] in nodes]
        # A rank-filtered pipeline cannot stand in for the physical mesh.
        if not jobs or (case["coupled"] and len(jobs) != len(case["jobs"])):
            continue
        out.append(case | {"jobs": jobs})
    return out


def needs(job, info):
    if info.get("status") != "ready":
        return [info.get("reason", "inventory unavailable")]
    reasons = []
    for cmd in job["commands"]:
        budget = command_cache_gib(cmd)
        if (budget is not None and info.get("memory_bytes") and budget >= info["memory_bytes"]/2**30
                and cmd.get("script") in ("scripts/batch_pipe.py", "scripts/qwen_slab_engine.py",
                                          "experiments/deepseek_mesh_replay.py")):
            reasons.append(f"{cmd['name']}: {budget:g} GiB cache leaves no RAM for the model or OS")
        for req in cmd["need"]:
            if "package" in req:
                if not info["packages"].get(req["package"]):
                    reasons.append(f"install {req['package']} in this Mac's environment")
                continue
            key = req["model"]
            model = info["models"].get(key, {})
            if not model.get("ready"):
                reasons.append(f"{key} ({model.get('path')}): {', '.join(model.get('issues', ['unconfigured']))}")
            elif "layers" in req:
                start, end = req["layers"]
                missing = sorted(set(range(start,end+1)) - set(model["layers"]))
                if missing:
                    reasons.append(f"{key} lacks layers {missing} for {cmd['name']}")
    return list(dict.fromkeys(reasons))


def model_conflicts(jobs, inventory):
    """A physical mesh must share the architecture and overlapping record layouts."""
    by_model = {}
    for job in jobs:
        for cmd in job["commands"]:
            for req in cmd["need"]:
                if "layers" not in req:
                    continue
                key = req["model"]
                m = inventory[job["node"]]["models"][key]
                arch, records = by_model.setdefault(key, (m["architecture"], {}))
                if arch != m["architecture"]:
                    return f"{key}: incompatible model architectures"
                for layer, layout in m["records"].items():
                    if records.setdefault(layer, layout) != layout:
                        return f"{key}: differing layout for {layer}"
    return None


class Runner:
    def __init__(self, root, manifest):
        self.root = root
        self.manifest = manifest
        self.nodes = {n["name"]: n for n in manifest["config"]["nodes"]}
        self.inventory = {}
        self.inventory_paths = {}

    def command(self, name, argv):
        node = self.nodes[name]
        return argv if node["ssh"] == "LOCAL" else [*SSH, node["ssh"], shlex.join(argv)]

    def run_at(self, name, argv, **kw):
        return subprocess.run(self.command(name, argv), cwd=Path.home(), **kw)

    def remote_root(self, name):
        return str(Path(relative_home(self.nodes[name]["run_root"])) / self.manifest["run_id"])

    def runtime(self, name):
        return str(Path(self.remote_root(name)) / "runtime")

    def worker(self, name, mode, payload):
        return [relative_home(self.nodes[name]["python"]), "-u", f"{self.runtime(name)}/experiments/four_mac/worker.py",
                mode, json.dumps(payload, ensure_ascii=False)]

    def prepare_node(self, name):
        stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
        here = self.root / "inventory" / name / stamp
        here.mkdir(parents=True)
        runtime = self.runtime(name)
        try:
            self.run_at(name, ["mkdir", "-p", runtime], check=True, capture_output=True, timeout=30)
            with (self.root/"source.tar.gz").open("rb") as archive:
                self.run_at(name, ["tar", "-xzf", "-", "-C", runtime], stdin=archive,
                            check=True, capture_output=True, timeout=180)
            proc = self.run_at(name, self.worker(name, "inventory",
                        dict(runtime=runtime, node=self.nodes[name], revision=self.manifest["revision"])),
                        capture_output=True, text=True, timeout=120)
            (here/"stdout.log").write_text(proc.stdout)
            (here/"stderr.log").write_text(proc.stderr)
            if proc.returncode != 0:
                raise RuntimeError(f"inventory exited {proc.returncode}: {proc.stderr.strip()[-900:]}")
            info = json.loads(proc.stdout.strip().splitlines()[-1])
            if info["architecture"] != "arm64" or not info["macos"]:
                raise RuntimeError("an Apple Silicon macOS worker is required")
            if info["revision"] != self.manifest["revision"]:
                raise RuntimeError("source revision inconsistent")
            info["status"] = "ready"
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, KeyError) as exc:
            stderr = getattr(exc,"stderr",None)
            if isinstance(stderr,bytes):
                stderr=stderr.decode(errors="replace")
            info = dict(status="blocked", reason=str(exc)+(f": {stderr.strip()}" if stderr else ""))
        atomic_json(here/"inventory.json",info)
        return name, info, str((here/"inventory.json").relative_to(self.root))

    def prepare(self, names):
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            for name, info, path in pool.map(self.prepare_node,names):
                self.inventory[name] = info
                self.inventory_paths[name] = path
                if info["status"] == "ready":
                    print(f"{name}: {info['chip']}, {info['memory_bytes']/2**30:g} GiB, {info['hostname']}",flush=True)
                else:
                    print(f"{name}: blocked — {info['reason']}",flush=True)
        boots = {}
        # Prefer the configured local rank when two transport addresses point
        # at the same OS instance. Keep other physical Macs usable.
        for n in sorted(names, key=lambda x: self.nodes[x]["ssh"] != "LOCAL"):
            info = self.inventory[n]
            if info["status"] != "ready":
                continue
            other = boots.setdefault(info["boot_session"], n)
            if other != n:
                info.update(status="blocked", reason=f"same boot session as {other}")
                atomic_json(self.root/self.inventory_paths[n], info)
                print(f"{n}: blocked — {info['reason']}", flush=True)
        atomic_json(self.root/"inventory-latest.json",self.inventory_paths)

    def readiness(self, case, jobs):
        reasons = {j["node"]: needs(j, self.inventory[j["node"]]) for j in jobs}
        if case["coupled"]:
            if any(reasons.values()):
                for n in reasons:
                    if not reasons[n]:
                        reasons[n] = ["a required rank is unavailable"]
            else:
                conflict = model_conflicts(jobs, self.inventory)
                if conflict:
                    reasons = {n: [conflict] for n in reasons}
        return reasons

    def collect(self, name, remote, local):
        local.mkdir(parents=True,exist_ok=True)
        if self.nodes[name]["ssh"]=="LOCAL":
            shutil.copytree(Path.home()/remote,local,dirs_exist_ok=True)
        else:
            tar=local/"transfer.tar"
            try:
                with tar.open("wb") as out:
                    self.run_at(name,["tar","-cf","-","-C",remote,"."],stdout=out,
                                stderr=subprocess.PIPE,check=True,timeout=180)
                subprocess.run(["tar","-xf",str(tar),"-C",str(local)],check=True,timeout=180)
            finally:
                if tar.exists():
                    tar.unlink()

    def execute(self, case):
        cid=case["id"]
        # Completed independent nodes are retained; a pipeline restarts all ranks together.
        done=successes(self.root,case)
        jobs=[j for j in case["jobs"] if j["node"] not in done]
        if not jobs:
            print(f"skip {cid}: complete",flush=True)
            return True
        directory=self.root/"cases"/cid
        directory.mkdir(parents=True,exist_ok=True)
        index=max((int(p.name.split("-")[1]) for p in directory.glob("attempt-*") if p.is_dir()),default=0)+1
        attempt=directory/f"attempt-{index:03d}"
        attempt.mkdir()
        meta=dict(case=cid, revision=self.manifest["revision"], started=time.time(),
                  inventory={j["node"]:self.inventory_paths[j["node"]] for j in jobs}, nodes={})
        ready=[]
        missing = self.readiness(case, jobs)
        for job in jobs:
            n=job["node"]
            reasons=missing[n]
            if reasons:
                meta["nodes"][n]=dict(status="blocked",reason="; ".join(reasons))
            else:
                ready.append(job)
        atomic_json(attempt/"attempt.json",meta)
        procs={}
        streams={}
        remote_dirs={}
        def stop_owned():
            for proc in procs.values():
                if not proc.stdin.closed:
                    proc.stdin.close()
            for proc in procs.values():
                try:
                    proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait()

        try:
            for job in ready:
                n=job["node"]
                local=attempt/f"h{list(self.nodes).index(n)}-{n}"
                local.mkdir()
                remote=f"{self.remote_root(n)}/cases/{cid}/{attempt.name}"
                remote_dirs[n]=(remote,local)
                meta["nodes"][n]=dict(status="running",dir=str(local.relative_to(self.root)))
                payload=dict(runtime=self.runtime(n),dest=remote,node=self.nodes[n],case=cid,
                             commands=job["commands"],revision=self.manifest["revision"])
                stream=(local/"controller.log").open("w")
                streams[n]=stream
                procs[n]=subprocess.Popen(self.command(n,self.worker(n,"run",payload)),cwd=Path.home(),
                                          stdin=subprocess.PIPE,stdout=stream,stderr=subprocess.STDOUT)
            atomic_json(attempt/"attempt.json",meta)
            with ThreadPoolExecutor(max_workers=max(1,len(procs))) as pool:
                futures={pool.submit(p.wait):n for n,p in procs.items()}
                remaining=set(futures)
                try:
                    while remaining:
                        completed,remaining=wait(remaining,timeout=60,return_when=FIRST_COMPLETED)
                        if not completed:
                            with (self.root/"health.jsonl").open("a") as f:
                                f.write(json.dumps(dict(timestamp=time.time(),case=cid,active=[futures[x] for x in remaining]))+"\n")
                            print(f"{cid}: still running on {', '.join(futures[x] for x in remaining)}",flush=True)
                        for f in completed:
                            n=futures[f]
                            code=f.result()
                            procs[n].stdin.close()
                            meta["nodes"][n]["exit_code"]=code
                            if code and case["coupled"]:
                                for other in remaining:
                                    p=procs[futures[other]]
                                    if not p.stdin.closed:
                                        p.stdin.close()
                except KeyboardInterrupt:
                    stop_owned()
                    raise
                # Completed scripts have closed their streams; preserve even failed attempts.
        except (KeyboardInterrupt, OSError):
            stop_owned()
            raise
        finally:
            for stream in streams.values():
                stream.close()
            for n,(remote,local) in remote_dirs.items():
                entry=meta["nodes"][n]
                try:
                    self.collect(n,remote,local)
                    read_job(case,local)
                    entry["status"]="ok" if procs[n].returncode==0 else "failed"
                    if procs[n].returncode:
                        entry["reason"] = f"worker exited {procs[n].returncode}"
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    entry.update(status="failed",reason=str(exc))
                atomic_json(attempt/"attempt.json",meta)
            if (case["kind"].endswith("-pipe") and meta["nodes"]
                    and all(entry["status"] == "ok" for entry in meta["nodes"].values())):
                try:
                    pipeline_tokens([local for _, local in remote_dirs.values()])
                except (OSError, ValueError, KeyError) as exc:
                    for entry in meta["nodes"].values():
                        entry.update(status="failed", reason=f"token dumps: {exc}")
            meta["ended"]=time.time()
            atomic_json(attempt/"attempt.json",meta)
        for n, entry in meta["nodes"].items():
            print(f"{cid} / {n}: {entry['status']}" +
                  (f" — {entry['reason']}" if "reason" in entry else ""),flush=True)
        return all(entry["status"]=="ok" for entry in meta["nodes"].values())


def make_run(out,config,profile,cases):
    out.mkdir(parents=True,exist_ok=True)
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    run_id=time.strftime("%Y%m%d-%H%M%S")+"-"+uuid4().hex[:8]
    with (out/"source.tar.gz").open("wb") as f:
        subprocess.run(["git","archive","--format=tar.gz",revision,"--",
                        "deepinfer_mac","scripts","experiments","pyproject.toml",
                        "paper/logs/night18/captures"],cwd=ROOT,stdout=f,check=True)
    manifest=dict(run_id=run_id,revision=revision,profile=profile,config=config,cases=cases,created=time.time())
    atomic_json(out/"manifest.json",manifest)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,help=f"topology TOML (default: {EXAMPLE.relative_to(ROOT)})")
    p.add_argument("--profile",choices=PROFILES)
    p.add_argument("--phase",action="append",choices=PHASES)
    p.add_argument("--case",action="append",help="case ID or glob; can repeat")
    p.add_argument("--node",action="append",help="restrict independent jobs to a named Mac")
    p.add_argument("--out",type=Path,help="run directory; reuses completed results when resumed")
    p.add_argument("--plan",action="store_true",help="print the exact workload plan without SSH")
    p.add_argument("--prepare-only",action="store_true",help="stage the source and inspect the environment without running benchmarks")
    args=p.parse_args()
    path=args.out.resolve() if args.out else None
    manifest=json.loads((path/"manifest.json").read_text()) if path and (path/"manifest.json").is_file() else None
    if manifest:
        config=manifest["config"]
        if args.config and load_config(args.config)!=config:
            p.error("configuration changed; use a fresh run directory")
        if args.profile and args.profile!=manifest["profile"]:
            p.error("profile changed; use a fresh run directory")
        profile=manifest["profile"]
        cases=manifest["cases"]
    else:
        local=ROOT/"experiments/four_mac.local.toml"
        config=load_config(args.config or (local if local.is_file() else EXAMPLE))
        profile=args.profile or "core"
        cases=build_plan(config,profile)
    names={n["name"] for n in config["nodes"]}
    if args.node and not set(args.node)<=names:
        p.error("unknown node: "+", ".join(set(args.node)-names))
    phases=args.phase or (None if args.case else PROFILES[profile])
    selected=select(cases,phases,args.case,args.node)
    if not selected:
        p.error("no cases matched the selection")
    if args.plan:
        print(json.dumps(dict(profile=profile,nodes=config["nodes"],cases=selected),indent=2,ensure_ascii=False))
        return 0
    if path is None:
        path=ROOT/"experiments/results/four_mac"/time.strftime("%Y%m%d-%H%M%S")
    if not manifest:
        if path.exists() and any(path.iterdir()):
            p.error("run directory is not empty and has no manifest")
        manifest=make_run(path,config,profile,cases)
    runner=Runner(path,manifest)
    needed=sorted({j["node"] for c in selected for j in c["jobs"]})
    print(f"Run: {path}\nSource: {manifest['revision']}",flush=True)
    runner.prepare(needed)
    if args.prepare_only:
        blocked = []
        for case in selected:
            for n, reasons in runner.readiness(case, case["jobs"]).items():
                if reasons:
                    blocked.append((case["id"], n, "; ".join(reasons)))
        for item in blocked:
            print("%s / %s: %s" % item)
        write_report(path)
        print(f"{len(selected)} selected cases; {len(blocked)} jobs blocked.")
        return int(bool(blocked))
    ok=True
    try:
        for case in selected:
            ok=runner.execute(case) and ok
    finally:
        data=write_report(path)
        print(f"Summary: {path/'summary.md'}",flush=True)
    # Exact-match requirements apply to their declared matched controls.
    active={c["group"] for c in selected if c["group"]}
    active.update(c["id"] for c in selected)
    passed = all(c.get("pass", True) for c in data["comparisons"]
                 if c["group"] in active and (not args.node or not c.get("node") or c["node"] in args.node))
    results = {c["id"]: c for c in data["cases"]}
    for case in selected:
        result = results[case["id"]]
        passed &= all(result["nodes"][j["node"]]["status"] == "ok" for j in case["jobs"])
        if case["coupled"]:
            passed &= result["status"] == "ok"
    return 0 if ok and passed else 1


if __name__=="__main__":
    raise SystemExit(main())
