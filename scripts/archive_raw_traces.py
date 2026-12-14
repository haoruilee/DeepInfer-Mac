"""Archive complete step-by-step wave execution traces and 5-second 4-node telemetry time series
from ~/runs/ into paper/logs/cluster_step_traces.json.gz for full empirical auditability.

Every record comes directly from raw hardware execution logs (`*_r{0..3}.log` and `*_telemetry.jsonl`).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "runs"
OUT_GZ = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "paper" / "logs" / "cluster_step_traces.json.gz"
SCALING_JSON = ROOT / "paper" / "logs" / "cluster_scaling.json"

PAT_WAVE = re.compile(
    r"rank (\d+) wave (\d+) tok\s+(\d+): layers (\d+-\d+)\s+stage\s+([\d.]+)s\s+idle\s+([\d.]+)s\s+"
    r"experts\s+([\d.]+) GB\s+SSD wait\s+([\d.]+)s\s+peak\s+([\d.]+) GB(?:\s+compressor\s+([\d.]+) GB)?"
)
PAT_EP = re.compile(
    r"rank (\d+) step\s+(\d+):\s+([\d.]+)s\s+\(([\d.]+) tok/s this rank\)\s+experts\s+([\d.]+) GB\s+"
    r"SSD wait\s+([\d.]+)s\s+peak\s+([\d.]+) GB"
)
PAT_BOOT = re.compile(r"rank (\d+): LLM loaded in ([\d.]+)s")
PAT_PREFILL = re.compile(r"rank (\d+): (\d+) prompts of (.+?) tokens prefilled in ([\d.]+)s(.*)")


def parse_rank_log(path: Path) -> dict:
    waves = []
    ep_steps = []
    boot_s = None
    prefill = None
    summary = None
    for ln in path.read_text(errors="replace").splitlines():
        m_w = PAT_WAVE.search(ln)
        if m_w:
            rec = {
                "wave": int(m_w.group(2)),
                "tok": int(m_w.group(3)),
                "layers": m_w.group(4),
                "stage_s": float(m_w.group(5)),
                "idle_s": float(m_w.group(6)),
                "experts_gb": float(m_w.group(7)),
                "ssd_wait_s": float(m_w.group(8)),
                "peak_gb": float(m_w.group(9)),
            }
            if m_w.group(10) is not None:
                rec["compressor_gb"] = float(m_w.group(10))
            waves.append(rec)
            continue
        m_e = PAT_EP.search(ln)
        if m_e:
            ep_steps.append({
                "step": int(m_e.group(2)),
                "step_s": float(m_e.group(3)),
                "tok_s_rank": float(m_e.group(4)),
                "experts_gb": float(m_e.group(5)),
                "ssd_wait_s": float(m_e.group(6)),
                "peak_gb": float(m_e.group(7)),
            })
            continue
        m_b = PAT_BOOT.search(ln)
        if m_b:
            boot_s = float(m_b.group(2))
            continue
        m_p = PAT_PREFILL.search(ln)
        if m_p:
            pt_raw = m_p.group(3).strip()
            prefill = {
                "n_prompts": int(m_p.group(2)),
                "prompt_tokens": int(pt_raw) if pt_raw.isdigit() else pt_raw,
                "prefill_s": float(m_p.group(4)),
                "mode": m_p.group(5).strip(),
            }
            continue
        if ln.startswith("{"):
            try:
                summary = json.loads(ln)
            except Exception:  # noqa: BLE001
                pass
    return {
        "boot_s": boot_s,
        "prefill": prefill,
        "wave_records": waves,
        "ep_records": ep_steps,
        "summary": summary,
    }


def main():
    scaling = json.loads(SCALING_JSON.read_text())
    tags = list(scaling["runs"].keys())

    runs_traces = {}
    total_wave_records = 0
    total_rank_files = 0
    for tag in tags:
        ranks_data = {}
        for r in range(4):
            p = RUNS_DIR / f"{tag}_r{r}.log"
            if p.exists():
                parsed = parse_rank_log(p)
                ranks_data[f"rank_{r}"] = parsed
                total_wave_records += len(parsed["wave_records"]) + len(parsed["ep_records"])
                total_rank_files += 1
        if ranks_data:
            runs_traces[tag] = ranks_data

    # Extract run-windowed 5-second 4-node telemetry time series for every indexed 4-Mac run
    idx_windows = []
    idx_file = RUNS_DIR / "cold_index.txt"
    if idx_file.exists():
        for ln in idx_file.read_text().splitlines():
            parts = ln.split()
            if len(parts) == 3 and parts[0] in runs_traces:
                idx_windows.append((parts[0], int(parts[1]), int(parts[2])))

    tel_files = {
        "M4-0": RUNS_DIR / "m4_telemetry.jsonl",
        "M3-1": RUNS_DIR / "m3_telemetry.jsonl",
        "M4-dev": RUNS_DIR / "dev_telemetry.jsonl",
        "M4-3": RUNS_DIR / "m4b_telemetry.jsonl",
    }
    telemetry_windows: dict[str, dict[str, list[dict]]] = {tag: {} for tag, _, _ in idx_windows}
    total_tel_window_samples = 0
    for host, path in tel_files.items():
        if not path.exists():
            continue
        all_rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip().startswith("{")]
        for tag, t0, t1 in idx_windows:
            sub = [row for row in all_rows if t0 <= int(row.get("ts", 0)) <= t1]
            if sub:
                telemetry_windows[tag][host] = sub
                total_tel_window_samples += len(sub)

    payload = {
        "created_date": "2026-12-13",
        "description": (
            f"Raw per-wave / per-step execution logs across all {len(runs_traces)} 2-to-4 Mac cluster experiments "
            "and 5-second 4-node hardware telemetry time series (thermal_state, GPU%, load, memory, chassis temp, AC/battery)."
        ),
        "num_runs": len(runs_traces),
        "num_rank_logs": total_rank_files,
        "total_step_wave_records": total_wave_records,
        "total_windowed_telemetry_samples": total_tel_window_samples,
        "run_windows_unix": [{"tag": t, "start_ts": a, "end_ts": b, "duration_s": b - a} for t, a, b in idx_windows],
        "runs": runs_traces,
        "telemetry_series_by_run": telemetry_windows,
    }
    with gzip.open(OUT_GZ, "wt", encoding="utf-8", compresslevel=9) as gz:
        json.dump(payload, gz, separators=(",", ":"))
    sz_kb = OUT_GZ.stat().st_size / 1024.0
    print(
        f"wrote {OUT_GZ} ({sz_kb:.1f} KiB): {len(runs_traces)} runs, {total_rank_files} rank logs, "
        f"{total_wave_records} wave/step records, {total_tel_window_samples} windowed 5s telemetry samples"
    )


if __name__ == "__main__":
    main()
