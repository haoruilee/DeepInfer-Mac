"""Sequenced zero-contention execution pipeline for the remaining Cross-Model Generality
(Scheme 1 + Scheme 2) + Deep Hardware Profiling campaign.

Automatically:
  1. Waits for `Qwen3-30B-A3B-4bit` download (`DOWNLOAD_COMPLETE`) and `q14b_idle_nodes` completion.
  2. Runs 4-Mac `Qwen3-14B-4bit` distributed benchmarks (`--phase q14b_4mac --force`).
  3. Reclaims temporary `~/models/qwen3-14b-slab` on Rank 0 (`.1`, returning to 27 GiB free) and Rank 1 (`.2`).
  4. Converts `Qwen3-30B-A3B-4bit` -> `/Users/harvey/models/qwen3-30b-a3b-slab` and runs the 100%
     exact greedy token & logit parity audit (`4 prompts x 16 tokens = 64 tokens`).
  5. Syncs stage-scoped `Qwen3-30B-A3B-4bit` shards (`--phase sync_q30b`), runs deep operator / energy /
     unified-memory / router-skew profiling on clean headless M4 `.4`, merges `paper/logs/cross_model_deep_profiling.json`,
     and runs the full 1-to-4 Mac `Qwen3-30B-A3B-4bit` suite (`--phase q30b_all --force`).
  6. Reclaims temporary `~/models/qwen3-30b-a3b-slab` on Rank 0 (`.1`) and Rank 1 (`.2`).
  7. Runs Scheme 2 large-scale 338 GiB structural ablations (`non_yoco_moe` & `large_dense_ffn`, `--phase scheme2 --force`).
  8. Compiles `paper/logs/cross_model_generality.json` (`--phase finalize`) and renders `paper/results_generality.tex`
     + `paper/figures/generality.pdf` (`paper/figures/make_generality.py`).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")
Q30_RAW = Path("/Users/harvey/models/qwen_raw/Qwen3-30B-A3B-4bit")
Q30_SLAB = Path("/Users/harvey/models/qwen3-30b-a3b-slab")
STATE_PATH = Path("/tmp/cross_model_campaign_state.json")


def run_checked(cmd: list[str], desc: str) -> None:
    print(f"\n================ {desc} ================", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"=== FINISHED {desc} in {(time.perf_counter() - t0) / 60.0:.2f} min ===", flush=True)


def wait_for_prereqs() -> None:
    print("[autopilot] Waiting for Qwen3-30B-A3B-4bit DOWNLOAD_COMPLETE and q14b_idle_nodes completion ...", flush=True)
    while True:
        dl_ok = (Q30_RAW / "DOWNLOAD_COMPLETE").exists()
        idle_ok = False
        if STATE_PATH.exists() and Path("/tmp/deep_profile_qwen3_14b.json").exists():
            try:
                st = json.loads(STATE_PATH.read_text())
                r3 = st.get("runs", {}).get("q14b_3mac_weak_b768", {})
                idle_ok = bool(r3.get("cluster_telemetry"))
            except Exception:  # noqa: BLE001
                idle_ok = False
        if dl_ok and idle_ok:
            print("[autopilot] Both prerequisites satisfied! Proceeding with zero background contention.", flush=True)
            return
        time.sleep(10.0)


def cleanup_remote_qwen(folder_name: str) -> None:
    for ssh_t in ("test-ds-2@192.168.2.1", "deepinfer@192.168.2.2"):
        print(f"[cleanup] Removing temporary ~/models/{folder_name} on {ssh_t} ...", flush=True)
        subprocess.run(["ssh", "-o", "BatchMode=yes", ssh_t, f"rm -rf ~/models/{folder_name} && df -h / | tail -1"], check=True)


def main() -> None:
    wait_for_prereqs()

    # 1. Qwen3-14B-4bit 4-Mac benchmarks (all 4 Macs now 100% idle, 0 WAN downloads)
    run_checked([PY, "scripts/run_cross_model_campaign.py", "--phase", "q14b_4mac", "--force"], "Qwen3-14B-4bit 4-Mac Suite")
    cleanup_remote_qwen("qwen3-14b-slab")

    # 2. Convert Qwen3-30B-A3B-4bit & verify 100% exact greedy token/logit parity
    if not (Q30_SLAB / "layout.json").exists():
        run_checked([PY, "scripts/convert_qwen_slabs.py", str(Q30_RAW), str(Q30_SLAB)], "Convert Qwen3-30B-A3B-4bit Slabs")

    p30_json = Path("/tmp/parity_qwen3_30b_a3b.json")
    if not p30_json.exists():
        run_checked(
            [
                PY,
                "scripts/qwen_slab_engine.py",
                "parity",
                str(Q30_RAW),
                str(Q30_SLAB),
                "--cache-gb",
                "0.60",
                "--num-prompts",
                "4",
                "--max-new",
                "16",
                "--out",
                str(p30_json),
            ],
            "Qwen3-30B-A3B-4bit Exact Parity Audit (0.60 GiB Slab)",
        )
    p30_doc = json.loads(p30_json.read_text())
    if not p30_doc.get("all_greedy_exact_match"):
        raise RuntimeError(f"Qwen3-30B-A3B parity mismatch: {p30_doc['matched_greedy_tokens']}/{p30_doc['total_generated_tokens']}")

    # 3. Sync stage-scoped Qwen3-30B-A3B shards & run Deep Micro-Architectural Profiler on clean M4 (.4)
    run_checked([PY, "scripts/run_cross_model_campaign.py", "--phase", "sync_q30b"], "Sync Qwen3-30B-A3B Shards")
    run_checked(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "deepinfer@192.168.2.4",
            "cd ~/DeepInfer-Mac && .venv/bin/python scripts/profile_cross_model_deep.py ~/models/qwen3-30b-a3b-slab --cache-gb 1.20 --pin-kv-gib 11.5 --out /tmp/deep_profile_qwen3_30b_a3b.json",
        ],
        "Qwen3-30B-A3B-4bit Deep Micro-Architectural & PMU Energy Profiler (.4)",
    )
    subprocess.run(
        ["scp", "-q", "deepinfer@192.168.2.4:/tmp/deep_profile_qwen3_30b_a3b.json", "/tmp/deep_profile_qwen3_30b_a3b.json"],
        check=True,
    )

    merged_dp = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "node": "deepinfer@192.168.2.4 (clean headless 24 GB M4 MacBook Air, AC power)",
        "methodology_note": "Cold APFS vnode UBC isolation enforced via clonefile(2) inode rotation before opening descriptors; physical NAND transfers cross-checked against IOBlockStorageDriver 64-bit hardware counters.",
        "Qwen3-14B-4bit": json.loads(Path("/tmp/deep_profile_qwen3_14b.json").read_text()),
        "Qwen3-30B-A3B-4bit": json.loads(Path("/tmp/deep_profile_qwen3_30b_a3b.json").read_text()),
    }
    (ROOT / "paper" / "logs" / "cross_model_deep_profiling.json").write_text(json.dumps(merged_dp, indent=2))

    # 4. Run full 1-to-4 Mac Qwen3-30B-A3B-4bit benchmark suite, then clean up .1 and .2
    run_checked([PY, "scripts/run_cross_model_campaign.py", "--phase", "q30b_all", "--force"], "Qwen3-30B-A3B-4bit 1-4 Mac Suite")
    cleanup_remote_qwen("qwen3-30b-a3b-slab")

    # 5. Run Scheme 2 700B/405B-scale structural ablations on 338 GiB dsv41-mac
    run_checked([PY, "scripts/run_cross_model_campaign.py", "--phase", "scheme2", "--force"], "Scheme 2 338 GiB Structural Ablations")

    # 6. Finalize logs & render 6-panel figure + LaTeX macros
    run_checked([PY, "scripts/run_cross_model_campaign.py", "--phase", "finalize"], "Finalize cross_model_generality.json")
    run_checked([PY, "paper/figures/make_generality.py"], "Render generality.pdf + results_generality.tex")
    print("\n*** AUTOPILOT CAMPAIGN 100% COMPLETE! ***", flush=True)


if __name__ == "__main__":
    main()
