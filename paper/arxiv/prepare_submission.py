"""Package the manuscript and the exact local implementation for arXiv.

Run from the repository with:
  .venv/bin/python paper/arxiv/prepare_submission.py --build-dir /path/to/tex-build
The build directory must contain a successfully compiled main.pdf and main.bbl.
This script prepares local files only; it does not submit or publish anything.
"""

import argparse
import hashlib
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
OUT = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def make_zip(path, files):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, content in sorted(files.items()):
            assert all(re.fullmatch(r"[A-Za-z0-9_+.,=-]+", part) for part in Path(name).parts)
            assert not name.startswith("/") and ".." not in Path(name).parts
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 7, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, content)


def manuscript_files(build):
    result = {}

    def add(name):
        if name in result:
            return
        path = PAPER / name
        result[name] = path.read_bytes()
        if path.suffix == ".tex":
            text = path.read_text()
            for included in re.findall(r"\\(?:input|include)\{([^}]+)\}", text):
                add(included if Path(included).suffix else included + ".tex")
            for figure in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text):
                add(figure)

    add("main.tex")
    for name in ["references.bib", "iclr2027_conference.sty", "iclr2027_conference.bst",
                 "natbib.sty", "fancyhdr.sty"]:
        add(name)
    result["main.bbl"] = (build / "main.bbl").read_bytes()
    return result


CLUSTER_MODULES = {
    "deepinfer_mac/batch.py",
    "deepinfer_mac/pipeline.py",
    "deepinfer_mac/scaling.py",
    "deepinfer_mac/model/flash_indexer_mlx.py",
}


def fingerprint(files, extra, swap=None, exclude=()):
    """Path-and-content SHA-256 used by the measurement scripts, without importing MLX."""
    h = hashlib.sha256()
    names = [k for k in sorted(files) if k.startswith("deepinfer_mac/") and k.endswith(".py") and k not in exclude]
    for name in names + extra:
        data = files[name]
        if swap and name == swap[0]:
            data = data.replace(*swap[1])
        h.update(name.encode())
        h.update(data)
    return h.hexdigest()


def check_fingerprints(files):
    logs = {k[len("paper/logs/"):]: json.loads(files[k]) for k in files
            if k.startswith("paper/logs/") and k.endswith(".json") and not k.endswith(".matched.json")}
    v2_files = dict(files)
    for k in files:
        if k.startswith("provenance/v2/"):
            v2_files[k[len("provenance/v2/"):]] = files[k]
    bench = fingerprint(v2_files, ["scripts/spec_ablation.py", "scripts/paper_benchmark.py"], exclude=CLUSTER_MODULES)
    ablation = fingerprint(v2_files, ["scripts/spec_ablation.py"], exclude=CLUSTER_MODULES)
    lru_default = fingerprint(v2_files, ["scripts/spec_ablation.py"], ("deepinfer_mac/store.py", (
        b'"DEEPINFER_CACHE_POLICY", "cycle")', b'"DEEPINFER_CACHE_POLICY", "lru")')), exclude=CLUSTER_MODULES)
    v1 = dict(v2_files)
    for k in files:
        if k.startswith("provenance/v1/"):
            v1[k[len("provenance/v1/"):]] = files[k]
    v1 = fingerprint(v1, ["scripts/spec_ablation.py", "scripts/paper_benchmark.py"], exclude=CLUSTER_MODULES)
    expected = {"laptop_generation.json": v1, "laptop_matched.json": v1,
                "m3_matched.json": bench, "m3_generation.json": bench,
                "policy_ab_m3_4p5.json": lru_default, "policy_ab_m3_3p0.json": lru_default}
    expected.update({k: ablation for k in logs if k.startswith("policy_sweep_m3_")})
    for name, value in expected.items():
        assert logs[name]["source_sha256"] == value, name
    for name in ["laptop_generation.json", "laptop_matched.json", "m3_matched.json", "m3_generation.json"]:
        assert logs[name]["completed"], name
    assert len(logs["cluster_scaling.json"]["runs"]) >= 89
    return fingerprint(files, ["scripts/batch_pipe.py", "scripts/batch_ep.py"])


def artifact_files():
    result = {}
    for directory in ["deepinfer_mac", "tests", "scripts", "examples"]:
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".json", ".sh"} and "__pycache__" not in path.parts:
                result[str(path.relative_to(ROOT))] = path.read_bytes()
    for name in ["LICENSE", "pyproject.toml", "paper/figures/make_case_study.py", "paper/figures/make_plots.py",
                 "paper/figures/make_replacement.py", "paper/figures/make_progress.py", "paper/figures/make_scaling.py",
                 "paper/figures/make_indexer.py", "paper/figures/make_ablation.py", "paper/figures/make_generality.py",
                 "paper/figures/data/progress.json", "paper/figures/data/sweep2.json"]:
        result[name] = (ROOT / name).read_bytes()
    for path in sorted((PAPER / "logs").glob("*")):
        if path.suffix in {".json", ".log", ".gz", ".npz"} and path.name != "paper_validation.json":
            result[str(path.relative_to(ROOT))] = path.read_bytes()
    # The M4 runs predate the replacement rule; keep the three v1 files that differ, so that
    # verify_artifact.py can recompute the v1 fingerprint recorded in those logs.
    for path in sorted((OUT / "provenance").rglob("*.py")):
        result[str(path.relative_to(OUT))] = path.read_bytes()
    measured_hash = check_fingerprints(result)

    versions = {}
    for name in ["mlx", "numpy", "safetensors", "tokenizers", "requests", "xgrammar",
                 "deepseek-recipe", "fastapi", "uvicorn", "torch", "pytest", "sympy", "pillow", "httpx"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    result["ARTIFACT_README.txt"] = (OUT / "ARTIFACT_README.txt").read_bytes()
    result["verify_artifact.py"] = (OUT / "verify_artifact.py").read_bytes()
    result["SNAPSHOT.json"] = json_bytes({
        "created_date": "2026-12-14",
        "repository": "https://github.com/haoruilee/DeepInfer-Mac",
        "base_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "contains_uncommitted_changes": bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--", *sorted({n.split("/")[0] for n in result if "/" in n} - {"provenance", "paper"}),
             "paper/logs", "paper/figures", "paper/arxiv/provenance", "LICENSE", "pyproject.toml"], cwd=ROOT, text=True).strip()),
        "identity_note": "If contains_uncommitted_changes is false, base_git_commit holds these files; the per-file manifest and measured source hash identify the snapshot either way.",
        "measured_runtime_source_sha256": measured_hash,
        "python": sys.version,
        "installed_package_versions_at_packaging": versions,
        "code_license": "Apache-2.0; existing file notices retained",
        "checkpoint_and_external_reference_inputs_included": False,
    })
    manifest = "".join(f"{sha(content)}  {name}\n" for name, content in sorted(result.items()))
    result["MANIFEST.sha256"] = manifest.encode()
    assert not any(Path(name).suffix == ".tex" for name in result)
    return result, measured_hash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", type=Path, required=True)
    a = ap.parse_args()
    build = a.build_dir.resolve()
    pdf_info = subprocess.check_output(["pdfinfo", str(build / "main.pdf")], text=True)
    pages = int(re.search(r"^Pages:\s+(\d+)", pdf_info, re.M)[1])
    assert pages == 43, f"Expected 43 pages, got {pages}; review pagination and update submission comments before packaging."
    sources = manuscript_files(build)
    for name, data in sources.items():
        assert (build / name).read_bytes() == data, f"Compiled source is stale: {name}"
    build_validation = json.loads((OUT / "BUILD_VALIDATION.json").read_text())
    assert build_validation["local_pdf_sha256"] == sha((build / "main.pdf").read_bytes()), "Review this PDF before packaging."
    artifact, measured_hash = artifact_files()
    sources.update({"anc/" + name: data for name, data in artifact.items()})

    abstract = (PAPER / "sections/abstract.tex").read_text()
    abstract = abstract.replace(r"\begin{abstract}", "").replace(r"\end{abstract}", "")
    macros = {}
    for name in ["results.tex", "results_replacement.tex", "results_scaling.tex", "results_indexer.tex", "results_ablation.tex", "results_generality.tex"]:
        macros.update(re.findall(r"\\newcommand\{\\(\w+)\}\{([^{}\n]+)\}", (PAPER / name).read_text()))
    for name in re.findall(r"\\([A-Z]\w+)\{\}", abstract) + re.findall(r"\\([A-Z]\w+)\\%", abstract):
        abstract = abstract.replace("\\" + name + "{}", macros[name]).replace("\\" + name + "\\%", macros[name] + "\\%")
    abstract = " ".join(abstract.replace(r"\,", " ").replace(r"\%", "%").replace("---", " -- ").replace("--", "-").split())
    assert abstract.isascii() and "\\" not in abstract and len(abstract) <= 1920
    title = "DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop"
    assert sum(data.count(b"\\begin{figure}") for name, data in sources.items() if name.endswith(".tex")) == 9
    metadata = {
        "title": title,
        "authors": "Haorui Li (Southeast University), Taosong Fang (Dots Studio, Xiaohongshu Inc.)",
        "equal_contribution": ["Haorui Li", "Taosong Fang"],
        "correspondence_email_from_manuscript": "haoruileee@gmail.com, fangtaosong@xiaohongshu.com",
        "abstract": abstract,
        "abstract_characters": len(abstract),
        "comments": f"{pages} pages, 9 figures. v9: adds 36-run 1-to-4 Mac cross-architecture generality & kernel/PMU/router profiling across non-DeepSeek Standard GQA 128-Expert MoE (Qwen3-30B-A3B-4bit: 64/64 parity, 188.5 steady / 207.1 tok/s all-step, 2.02x over W=1 Ring, 8.0-8.8x over 7 M4 Mac minis, 3.72x over mmap under >24 GB KV pressure, 4.36->0.19-0.27 J/tok), 100% Dense Standard GQA (Qwen3-14B-4bit: 64/64 parity at 0 ULP, 314.0 steady / 314.5 tok/s all-step, 3.66x over W=1 Ring, 13.63->0.22 J/tok), and 338 GiB Non-YOCO 700B-MoE / 405B-Dense modes (up to 3.55x over W=1 Ring), alongside 748.5B DeepSeek-V4.1-Flash scaling (180.6 tok/s, 142.2x) and 2M-token FlashIndexer-MLX/DoSA-Metal (7.89x, 206.6% MFU). Project: https://github.com/haoruilee/DeepInfer-Mac",
        "primary_category_recommended": "cs.PF",
        "cross_lists_recommended": [],
        "cross_lists_optional": ["cs.LG"],
        "journal_ref": "", "doi": "", "report_no": "", "msc_class": "", "acm_class": "",
        "license_selected": None,
        "license_recommended": "arXiv.org perpetual, non-exclusive license 1.0",
        "license_note": "Recommendation only; the author selects and grants the license during submission. Code retains its existing Apache-2.0 license.",
        "top_level_file": "main.tex", "compiler_recommended": "xelatex", "texlive_recommended": 2025,
        "submission_status": "Prepared locally; not uploaded or submitted.",
        "author_confirmation_pending": ["Current author name, affiliation and author list", "License selection", "arXiv account eligibility and endorsement"],
    }
    # Preserve an explicit human selection if the preparation script is rerun.
    old_metadata = OUT / "metadata.json"
    if old_metadata.exists():
        old = json.loads(old_metadata.read_text())
        metadata["license_selected"] = old.get("license_selected")
        for key in ["submission_status", "draft_id", "category_updated_date"]:
            if key in old:
                metadata[key] = old[key]
    (OUT / "metadata.json").write_bytes(json_bytes(metadata))
    fields = f"""arXiv submission fields -- copy each value into the matching field
Prepared locally on 2026-12-07 as a replacement (v2) of the 2026-10-26 version.
Upload and final submission status have not been verified.

TITLE
{title}

AUTHORS
{metadata['authors']}

ABSTRACT ({len(abstract)} characters; arXiv limit: 1920)
{abstract}

COMMENTS
{metadata['comments']}

CATEGORIES
Replacement: keep the categories of the existing article (recommended at v1: cs.PF, optional cs.LG).

LICENSE
{metadata['license_selected'] or 'Not selected. Recommended: arXiv.org perpetual, non-exclusive license 1.0.'}

PROCESSING
Top-level file: main.tex
Compiler: XeLaTeX (xelatex)
TeX Live: 2025

LEAVE EMPTY
Journal reference, DOI, report number, MSC classification, ACM classification.
There is no journal acceptance claim or assigned arXiv identifier.

AUTHOR DETAILS FROM MANUSCRIPT (review before submitting)
Haorui Li* (co-first, 1st); Southeast University; haoruileee@gmail.com
Taosong Fang* (co-first, 2nd); Dots Studio, Xiaohongshu Inc.; fangtaosong@xiaohongshu.com
Equal contribution: marked with * on manuscript title page (do not place * in arXiv's Authors box).
ORCID: not supplied; do not invent one.
"""
    assert fields.isascii()
    (OUT / "submission_fields.txt").write_text(fields)

    make_zip(OUT / "deepinfer-mac-arxiv-upload.zip", sources)
    upload_hash = sha((OUT / "deepinfer-mac-arxiv-upload.zip").read_bytes())
    if build_validation.get("standalone_upload_sha256") != upload_hash:
        build_validation["standalone_upload_build"] = "Pending verification of this newly generated archive."
        for key in ["standalone_upload_sha256", "ancillary_integrity", "figure_and_table_regeneration"]:
            build_validation.pop(key, None)
        (OUT / "BUILD_VALIDATION.json").write_bytes(json_bytes(build_validation))
    shutil.copyfile(OUT / "deepinfer-mac-arxiv-upload.zip", PAPER / "deepinfer-mac-source.zip")
    shutil.copyfile(build / "main.pdf", PAPER / "main.pdf")
    validation = {
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "pdf_pages": pages,
        "pdf_sha256": sha((PAPER / "main.pdf").read_bytes()),
        "upload_sha256": upload_hash,
        "upload_bytes": (OUT / "deepinfer-mac-arxiv-upload.zip").stat().st_size,
        "source_files": len(sources) - len(artifact),
        "ancillary_files": len(artifact),
        "abstract_characters": len(abstract),
        "metadata_ascii_only": True,
        "measured_runtime_source_sha256": measured_hash,
        "runtime_matches_both_completed_measurement_logs": True,
        "code_snapshot_included": True,
        "arxiv_server_compilation": "Not performed; requires upload in the author's account.",
        "local_build_and_visual_review": "See BUILD_VALIDATION.json.",
    }
    (OUT / "VALIDATION.json").write_bytes(json_bytes(validation))
    package_names = ["deepinfer-mac-arxiv-upload.zip", "submission_fields.txt", "metadata.json",
                     "README.md", "VALIDATION.json", "BUILD_VALIDATION.json", "build-tectonic.log"]
    kit = {name: (OUT / name).read_bytes() for name in package_names}
    kit["paper.pdf"] = (PAPER / "main.pdf").read_bytes()
    checksums = "".join(f"{sha(content)}  {name}\n" for name, content in sorted(kit.items()))
    (OUT / "CHECKSUMS.sha256").write_text(checksums)
    kit["CHECKSUMS.sha256"] = checksums.encode()
    make_zip(PAPER / "deepinfer-mac-arxiv-kit.zip", kit)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
