"""Build a commit-pinned arXiv source upload and complete local submission kit.

Compile the manuscript with Tectonic --keep-intermediates --keep-logs first.
Use --build-dir to identify the directory containing those exact sources,
main.pdf and main.bbl. The archive is independently compiled before delivery.
"""

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
OUT = Path(__file__).resolve().parent
REPOSITORY = "https://github.com/haoruilee/DeepInfer-Mac"
HISTORICAL = "51536c9"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def snapshot(commit, paths):
    """Read only the committed research inputs, including nested logs."""
    archive = git("archive", "--format=tar", commit, "--", *paths)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar if m.isfile()}


def make_zip(path, files, date):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, content in sorted(files.items()):
            if not all(re.fullmatch(r"[A-Za-z0-9_+.,=-]+", part) for part in Path(name).parts):
                raise ValueError(f"arXiv archive filename: {name}")
            info = zipfile.ZipInfo(name, date_time=(date.year, date.month, date.day, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def manuscript_files(tree, build):
    files = {}

    def add(name):
        if name in files:
            return
        data = tree["paper/" + name]
        files[name] = data
        if (build / name).read_bytes() != data:
            raise ValueError(f"Build source differs from committed manuscript: {name}")
        if name.endswith(".tex"):
            content = data.decode()
            for included in re.findall(r"\\(?:input|include)\{([^}]+)\}", content):
                add(included if Path(included).suffix else included + ".tex")
            for figure in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", content):
                add(figure)

    add("main.tex")
    for name in ("references.bib", "iclr2027_conference.sty", "iclr2027_conference.bst",
                 "natbib.sty", "fancyhdr.sty"):
        add(name)
    files["main.bbl"] = (build / "main.bbl").read_bytes()
    return files


def ancillary_files(tree, commit, date):
    roots = ("deepinfer_mac/", "tests/", "scripts/", "examples/", "experiments/",
             "docs/assets/", "paper/logs/", "paper/figures/")
    standalone = {"LICENSE", "pyproject.toml", "README.md", "README_zh.md", "CHANGELOG.md",
                  "CONTRIBUTING.md", "docs/architecture.md", "docs/benchmark_history.md", "paper/README.md"}
    files = {name: data for name, data in tree.items()
             if (name.startswith(roots) or name in standalone) and not name.endswith(".tex")}
    # The manuscript archive already contains every figure used by TeX.
    # Preserve the vector output and generator for each ancillary plot;
    # its same-stem raster preview is available in the repository.
    for name in list(files):
        if (name.startswith("paper/figures/") and name.endswith(".png")
                and name.removesuffix(".png") + ".pdf" in files):
            del files[name]
    for name, data in tree.items():
        if name.startswith("paper/arxiv/provenance/"):
            files[name.removeprefix("paper/arxiv/")] = data
    for name in ("ARTIFACT_README.txt", "verify_artifact.py"):
        files[name] = tree["paper/arxiv/" + name]
    # Keep the exact historical runtime used by the v1/v2 fingerprint reconstruction.
    old = git("rev-parse", HISTORICAL).decode().strip()
    runtime = snapshot(old, ["deepinfer_mac", "scripts/spec_ablation.py", "scripts/paper_benchmark.py",
                             "scripts/batch_pipe.py", "scripts/batch_ep.py"])
    files.update({f"provenance/{HISTORICAL}/{name}": data for name, data in runtime.items()
                  if name.endswith(".py")})
    inventory = json.loads(files["paper/logs/night18/overnight-run-inventory.json"])
    files["SNAPSHOT.json"] = json_bytes({
        "created_date": date.isoformat(),
        "repository": REPOSITORY,
        "base_git_commit": commit,
        "contains_uncommitted_changes": False,
        "source_url": f"{REPOSITORY}/tree/{commit}",
        "historical_runtime_git_commit": old,
        "historical_runtime_directory": f"provenance/{HISTORICAL}",
        "identity_note": "Publication code and data come from the named commit. Measurement revisions and conditions are recorded with their own results.",
        "code_license": "Apache-2.0; existing file notices retained",
        "external_checkpoint_inputs": "Obtain the model checkpoints, tokenizers and official reference from their original repositories.",
        "figure_previews": "The manuscript includes every required figure; ancillary plots retain PDF outputs and generators, with duplicate PNG previews in the repository.",
        "overnight_record_count": inventory["record_count"],
        "overnight_record_files": inventory["files_with_records"],
    })
    files["MANIFEST.sha256"] = "".join(
        f"{sha(data)}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    return files


def page_count(pdf):
    info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
    return int(re.search(r"^Pages:\s+(\d+)", info, re.M)[1])


def pdf_text(pdf):
    return subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"])


def pdf_log_status(path):
    log = path.read_text(errors="replace")
    warnings = [line.strip() for line in log.splitlines()
                if re.search(r"undefined references|undefined citations|(?:Citation|Reference).*undefined|"
                             r"Missing character:|Overfull \\[hv]box", line, re.I)]
    if warnings:
        raise ValueError(f"Review TeX log {path}:\n" + "\n".join(warnings[:15]))
    return {"undefined_references": False, "missing_characters": False, "overfull_boxes": False}


def submission_metadata(files, pages, date, commit):
    main = files["main.tex"].decode()
    title = re.search(r"pdftitle=\{([^}]+)\}", main)[1]
    figure_count = sum(len(re.findall(rb"\\begin\{figure\*?\}", data))
                       for name, data in files.items() if name.endswith(".tex"))
    abstract = files["sections/abstract.tex"].decode()
    abstract = abstract.replace(r"\begin{abstract}", "").replace(r"\end{abstract}", "")
    macros = {}
    for name, data in files.items():
        if name.startswith("results") and name.endswith(".tex"):
            macros.update(re.findall(r"\\newcommand\{\\(\w+)\}\{([^{}\n]+)\}", data.decode()))
    for name in set(re.findall(r"\\([A-Z]\w+)(?:\{\}|\\%)", abstract)):
        abstract = abstract.replace("\\" + name + "{}", macros[name]).replace(
            "\\" + name + r"\%", macros[name] + r"\%")
    abstract = " ".join(abstract.replace(r"\,", " ").replace(r"\%", "%")
                        .replace("---", " -- ").replace("--", "-").split())
    if not abstract.isascii() or "\\" in abstract or len(abstract) > 1920:
        raise ValueError("Expand the abstract into ASCII arXiv metadata (at most 1920 characters).")
    all_authors = re.findall(r"\\textbf\{([^{}]+)\}(?:\\textsuperscript\{\*\})?\\\\", main)
    equal_authors = re.findall(r"\\textbf\{([^{}]+)\}\\textsuperscript\{\*\}", main)
    if all_authors != ["Haorui Li", "Taosong Fang", "Ruiyan Ma"] or equal_authors != ["Haorui Li", "Taosong Fang"]:
        raise ValueError("Synchronize author metadata with the manuscript title page.")
    comments = (f"{pages} pages, {figure_count} figures. Equal contribution: Haorui Li and Taosong Fang. "
                "Updated real 524K-token model replay, ordinary SSD decode, matched Qwen3 serving and four-Mac experiments. "
                f"Code and data: {REPOSITORY}")
    previous = json.loads((OUT / "metadata.json").read_text())
    return {
        "snapshot_date": date.isoformat(),
        "source_git_commit": commit,
        "title": title,
        "authors": "Haorui Li (Southeast University), Taosong Fang (Dots Studio, Xiaohongshu Inc.), Ruiyan Ma (NVIDIA)",
        "equal_contribution": equal_authors,
        "correspondence_email_from_manuscript": "haoruileee@gmail.com, fangtaosong@xiaohongshu.com, ruiyanm@nvidia.com",
        "abstract": abstract,
        "abstract_characters": len(abstract),
        "comments": comments,
        "pages": pages,
        "figures": figure_count,
        "primary_category_recommended": "cs.PF",
        "cross_lists_recommended": [],
        "cross_lists_optional": ["cs.LG"],
        "journal_ref": "", "doi": "", "report_no": "", "msc_class": "", "acm_class": "",
        "license_selected": previous.get("license_selected"),
        "license_recommended": "arXiv.org perpetual, non-exclusive license 1.0",
        "license_note": "The author selects the submission license. Code retains Apache-2.0.",
        "top_level_file": "main.tex",
        "compiler_recommended": "xelatex",
        "texlive_recommended": 2025,
        "submission_status": "Local submission kit prepared; author upload and preview review pending.",
    }


def submission_fields(metadata):
    selected = metadata["license_selected"] or "Author selection pending. Recommended: " + metadata["license_recommended"]
    return f"""arXiv submission fields — {metadata['snapshot_date']}
Copy the following values into the corresponding fields.

TITLE
{metadata['title']}

AUTHORS
{metadata['authors']}

ABSTRACT ({metadata['abstract_characters']} characters; arXiv limit 1920)
{metadata['abstract']}

COMMENTS
{metadata['comments']}

CATEGORIES
Primary recommendation: cs.PF. Optional cross-list: cs.LG.
For replacement of an existing article, retain its categories.

LICENSE
{selected}

PROCESSING
Top-level file: main.tex
Compiler: XeLaTeX (xelatex)
TeX Live: 2025

AUTHOR DETAILS
Haorui Li (co-first, 1st); Southeast University; haoruileee@gmail.com
Taosong Fang (co-first, 2nd); Dots Studio, Xiaohongshu Inc.; fangtaosong@xiaohongshu.com
Ruiyan Ma (3rd); NVIDIA; ruiyanm@nvidia.com
Equal contribution is indicated by * on the manuscript title page.

Leave journal reference, DOI, report number, MSC and ACM classification blank unless applicable.
The local kit is ready for author upload and arXiv preview review.
""".replace("—", "-")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    args = parser.parse_args()
    build = args.build_dir.resolve()
    commit = git("rev-parse", "HEAD").decode().strip()
    date = datetime.now().astimezone().date()
    paths = ["paper", "deepinfer_mac", "scripts", "tests", "examples", "experiments",
             "docs/architecture.md", "docs/benchmark_history.md", "docs/assets", "LICENSE", "pyproject.toml", "README.md",
             "README_zh.md", "CHANGELOG.md", "CONTRIBUTING.md"]
    tree = snapshot(commit, paths)
    sources = manuscript_files(tree, build)
    pdf = build / "main.pdf"
    if tree["paper/main.pdf"] != pdf.read_bytes():
        raise ValueError("Commit the compiled paper/main.pdf before packaging.")
    local_log = pdf_log_status(build / "main.log")
    pages = page_count(pdf)
    metadata = submission_metadata(sources, pages, date, commit)
    ancillary = ancillary_files(tree, commit, date)
    files = {**sources, **{"anc/" + name: data for name, data in ancillary.items()}}
    upload_name = "deepinfer-mac-arxiv-upload.zip"
    compiler = subprocess.check_output(["tectonic", "--version"], text=True).strip()
    command = ["tectonic", "-X", "compile", "-C", "--keep-intermediates", "--keep-logs", "main.tex"]
    with tempfile.TemporaryDirectory(prefix="deepinfer-arxiv-") as temp:
        temp = Path(temp)
        upload = temp / upload_name
        make_zip(upload, files, date)
        extract = temp / "standalone"
        with zipfile.ZipFile(upload) as archive:
            archive.extractall(extract)
        verification = subprocess.check_output(
            [sys.executable, "verify_artifact.py"], cwd=extract / "anc", text=True)
        print(verification, end="", flush=True)
        result = subprocess.run(command, cwd=extract, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, check=True)
        independent_log = pdf_log_status(extract / "main.log")
        if page_count(extract / "main.pdf") != pages or pdf_text(extract / "main.pdf") != pdf_text(pdf):
            raise ValueError("Review the standalone PDF: extracted source produces different text or pagination.")
        upload_data = upload.read_bytes()
        (OUT / upload_name).write_bytes(upload_data)
        shutil.copyfile(OUT / upload_name, PAPER / "deepinfer-mac-source.zip")

    build_validation = {
        "checked_date": date.isoformat(),
        "source_git_commit": commit,
        "compiler": compiler + " (local XeTeX)",
        "command": " ".join(command),
        "pages": pages,
        **local_log,
        "standalone_upload_build": {"exit_code": 0, "pages": pages, "identical_pdf_text": True,
                                    **independent_log},
        "ancillary_verification": verification.strip().splitlines(),
        "arxiv_preview": "Author review pending after upload.",
    }
    validation = {
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "source_git_commit": commit,
        "pdf_pages": pages,
        "figures": metadata["figures"],
        "pdf_sha256": sha(pdf.read_bytes()),
        "upload_sha256": sha(upload_data),
        "upload_bytes": len(upload_data),
        "upload_uncompressed_bytes": sum(len(data) for data in files.values()),
        "source_files": len(sources),
        "ancillary_files": len(ancillary),
        "abstract_characters": metadata["abstract_characters"],
        "standalone_compile": "passed",
        "ancillary_integrity_and_evidence": "passed",
    }
    (OUT / "metadata.json").write_bytes(json_bytes(metadata))
    (OUT / "submission_fields.txt").write_text(submission_fields(metadata))
    (OUT / "BUILD_VALIDATION.json").write_bytes(json_bytes(build_validation))
    (OUT / "VALIDATION.json").write_bytes(json_bytes(validation))
    # Standalone build transcript comes from the archive above.
    (OUT / "build-tectonic.log").write_text(result.stdout)
    package_names = [upload_name, "submission_fields.txt", "metadata.json", "README.md",
                     "VALIDATION.json", "BUILD_VALIDATION.json", "build-tectonic.log"]
    kit = {name: (OUT / name).read_bytes() for name in package_names}
    kit["paper.pdf"] = pdf.read_bytes()
    checksums = "".join(f"{sha(content)}  {name}\n" for name, content in sorted(kit.items()))
    (OUT / "CHECKSUMS.sha256").write_text(checksums)
    kit["CHECKSUMS.sha256"] = checksums.encode()
    make_zip(PAPER / "deepinfer-mac-arxiv-kit.zip", kit, date)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
