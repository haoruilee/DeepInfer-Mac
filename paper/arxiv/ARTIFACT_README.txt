DeepInfer-Mac: implementation and measurement snapshot

This directory accompanies the preprint as ancillary material. It contains
the local implementation used for the new measurements, regression tests,
measurement scripts, and saved logs. It includes changes beyond the base
Git commit recorded in SNAPSHOT.json; that commit alone is not its identity.
The source fingerprint and MANIFEST.sha256 identify the archived version.

The implementation retains the repository's Apache-2.0 license in LICENSE.
Existing notices in individual source files remain in effect. Model weights,
the external DeepSeek reference, tokenizer, API reference vectors, and large
captured indexer inputs are not included. Obtain external inputs from their
original sources under their respective terms. This archive does not grant
new rights to those external materials.

Integrity check (Python standard library only, from this directory):

  python verify_artifact.py

Runtime and tests (Apple Silicon macOS, Python 3.12 used in the measurements):

  python -m venv .venv
  source .venv/bin/activate
  python -m pip install -e '.[test]'
  export DSV41_REF=/path/to/official/inference
  export DSV41_TOKENIZER=/path/to/checkpoint/tokenizer.json
  python -m pytest -q tests/

SNAPSHOT.json records installed package versions at packaging time. The saved
regression result for this snapshot is 80 passed, with one pre-existing
warning (paper/logs/runtime_regression_v2.log; the v1 result was 78).
Expert replacement defaults to the expected-next-use rule; set
DEEPINFER_CACHE_POLICY=lru for the earlier behavior. Reference tests
are skipped when the official reference is absent; a run with skips does not
reproduce that result.

Checkpoint conversion, if a converted checkpoint is not already available:

  python -m deepinfer_mac convert --out /path/to/checkpoint

The measured converted weight files occupy 337.6 GiB. Budget additional disk
space for the environment and conversion. Two 24 GB unified-memory machines
were used: an Apple M4 shared with other applications, and a dedicated M3
MacBook Air. These runs do not establish swap-free operation.

Fresh measurements (run the suites sequentially, one model process at a time):

  export DEEPINFER_HF_MODEL_DIR=/path/to/checkpoint
  python scripts/paper_benchmark.py --out paper/logs/repeated_generation.json --cache-gb 4.5 --suite generation --tokens 128 --replay full
  python scripts/paper_benchmark.py --out paper/logs/repeated_matched.json --cache-gb 4.5 --suite matched --tokens 12 --rounds 3 --warmup 8 --replay full

Replacement study (Section 6 and the measurement appendix):

  python scripts/expert_trace.py trace.json 4.5 160
  python scripts/expert_policies.py trace.json expert_policies.json
  python scripts/spec_ablation.py policy_ab.json 4.5 3 16 idle-window,idle-window-cycle
  python scripts/paper_benchmark.py --out m3_matched.json --cache-gb 4.5 --suite matched --tokens 12 --rounds 3 --warmup 8 --replay full --configs serial,overlap,idle-window,idle-window-cycle
  python scripts/paper_benchmark.py --out m3_generation.json --cache-gb 4.5 --suite generation --tokens 128 --replay full --schedule idle-window-cycle

These commands write new results under different names, preserving the
archived evidence. The paper's exact original command lines are also stored
in laptop_generation.json and laptop_matched.json. Absolute paths in those
logs are provenance from the measured machine, not portable path settings.

The optional command below refreshes paper/logs/parameter_audit.json in place;
run it in a separate working copy if retaining the original artifact manifest:

  python scripts/parameter_audit.py --checkpoint /path/to/checkpoint

Regenerate the current paper's result macros and new figures from saved logs:

  python -m pip install matplotlib
  python paper/figures/make_case_study.py
  python paper/figures/make_replacement.py
  python paper/figures/make_progress.py
  python paper/figures/make_scaling.py
  python paper/figures/make_indexer.py
  python paper/figures/make_ablation.py
  python paper/figures/make_generality.py

This writes paper/results.tex, paper/results_replacement.tex, paper/results_progress.tex and figure files locally; no TeX file is shipped
inside this ancillary directory. The manuscript sources are in the submission
root. The historical indexer figure and numerical results are documented in
paper/logs/bench_kernels.log and paper/logs/dosa_study_v2.log. The large raw
indexer captures are not archived here; capture_indexer.py can produce new
inputs, which are not guaranteed to reproduce the exact historical samples.

Evidence map:

  laptop_generation.json         Five complete requests, text outputs and memory samples.
  laptop_matched.json            Three prompts, three rounds, three schedules and telemetry.
  laptop_matched.matched.json    Matched schedule records without wrapper telemetry.
  parameter_audit.json           Weight-shape accounting and stored file sizes.
  paper_summary.json            Derived schedule aggregates used in the manuscript.
  cache_budget_audit.json        Cache capacity and lifetime analysis.
  runtime_regression_fixed.log   Saved runtime regression result.
  final_eval.log                Historical API comparison; checkpoint revision differs.
  expert_trace_m3.json.gz        Recorded expert demand stream and routing (M3, four prompts).
  expert_policies.json           Offline replay of replacement policies on that trace.
  policy_ab_m3_{4p5,3p0}.json    Matched LRU vs. expected-next-use blocks (Table 4).
  policy_sweep_m3_*.json         The same comparison at further capacities (Figure 4b).
  m3_matched.json                Four-schedule matched comparison on the M3.
  m3_generation.json             The five requests on the M3; identical output tokens.
  runtime_regression_v2.log      80-test regression run of this snapshot on the M3.

Source fingerprints. The M4 logs were recorded with the v1 runtime, which
differs from this snapshot only in deepinfer_mac/store.py (and the two
measurement scripts); provenance/v1/ holds those three v1 files so that
verify_artifact.py can recompute the v1 fingerprint. The M3 generation,
matched and sweep logs carry the fingerprint of this snapshot. The two
policy_ab logs were recorded while LRU was still the default, and set the
rule explicitly in each block.

Other logs and scripts are historical context. Advancing-token comparisons,
old cache labels and cross-revision API results are not current causal speedup
or same-revision quality evidence. See the manuscript's measurement appendix.

Development repository: https://github.com/haoruilee/DeepInfer-Mac
Checkpoint: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
