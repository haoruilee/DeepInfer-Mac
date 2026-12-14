# Technical paper

The main result is SSD-backed execution of DeepSeek-V4.1-Flash on a 24 GB MacBook Air. The narrative moves from model size and working set to the storage path, memory lifetime, and the latency the user observes. Detailed formats, proofs and measurement protocols live in the appendix.

The title uses **750B-class**. The source-shape audit counts 748.495 billion text weights; the former 754.6B figure includes 6.144 billion Engram quantization-scale entries. `scripts/parameter_audit.py` records this distinction in `logs/parameter_audit.json`.

To refresh both the parameter count and stored weight sizes, run `python scripts/parameter_audit.py --checkpoint /path/to/converted/checkpoint` from the repository root. The storage audit reads file sizes, without scanning hundreds of GiB of weight data.

Build the existing project with `tectonic -X compile main.tex` from this directory. The conference style is used only for typography; the PDF carries no acceptance or review claim.

## arXiv submission

The prepared upload and field-by-field instructions are in [arxiv/README.md](arxiv/README.md). For conference target selection (USENIX ATC '27, ICML '27, SOSP '27, ASPLOS '28), historical systems paper storytelling analysis, zero-weakness proof verification, and our four-persona red-team review matrix, see [../docs/CONFERENCE_STRATEGY_AND_REVIEW_AUDIT.md](../docs/CONFERENCE_STRATEGY_AND_REVIEW_AUDIT.md). The upload archive includes the exact local code, tests and saved measurements as ancillary material, independently of the public repository's current revision. `deepinfer-mac-arxiv-kit.zip` is the complete handoff package; upload only the `deepinfer-mac-arxiv-upload.zip` inside it. The paper is prepared for XeLaTeX with TeX Live 2025. The author still needs to review the arXiv-generated PDF, choose a license and complete any required account endorsement.

## Fresh measurements

Run the generation and matched suites sequentially with one model process. Their full commands are in the paper's measurement appendix. They use local weights and full prefill. They record source fingerprints, actual cache capacity, output tokens, process footprint, MLX allocation peaks and host-wide swap counters.

- `logs/laptop_generation.json`: end-to-end English, code, Chinese, and retrieval requests.
- `logs/laptop_matched.json` and `.matched.json`: controlled schedule comparisons and memory telemetry.
- `figures/make_case_study.py`: generates `results.tex` and the new figures directly from those logs.

Replacement study and second machine (M3 MacBook Air, 24 GB, dedicated):

- `logs/expert_trace_m3.json.gz` and `logs/expert_policies.json`: recorded routing and its replay against cache policies.
- `logs/policy_ab_m3_{4p5,3p0}.json`, `logs/policy_sweep_m3_*.json`: matched LRU vs. cycle-replacement blocks.
- `logs/m3_matched.json` (`.matched.json`), `logs/m3_generation.json`: the paper protocol repeated on the M3.
- `figures/make_replacement.py`: generates `results_replacement.tex`, `figures/replacement.pdf` and `logs/replacement_summary.json`.
- `figures/make_progress.py`: generates `results_progress.tex`, `figures/progress.pdf` and `logs/progress_summary.json` (milestone numbers with their sources in `figures/data/progress.json`; the matched ladder from `laptop_matched.json` and `m3_matched.json`). `scripts/make_figures.py` draws the README version from the summary.

From the repository root, generate the paper results with `uv run --no-project --with matplotlib python paper/figures/make_case_study.py` and `paper/figures/make_replacement.py`. Historical plots remain in the repository for provenance and are not silently regenerated as current evidence. The old cache labels and advancing-token comparisons are discussed in the appendix.

## Editorial approach

The rewrite draws on three complementary writing references:

- [George Gopen and Judith Swan, The Science of Scientific Writing](https://www.americanscientist.org/blog/the-long-view/the-science-of-scientific-writing): introduce context before new information and place the sentence's main point where the reader expects it.
- [Marc Raibert, Good Writing](https://www.cs.cmu.edu/~pausch/Randy/Randy/raibert.htm): reveal the result early, give each paragraph one purpose, and revise the transitions between paragraphs.
- [George Orwell, Politics and the English Language](https://www.orwellfoundation.com/the-orwell-foundation/orwell/essays-and-other-works/politics-and-the-english-language/): replace stock phrasing and unnecessary abstraction with specific words and actions.

The systems argument was also compared with the structure of [LLM in a Flash](https://arxiv.org/abs/2312.11514): connect a hardware constraint to a design decision and then to a measured consequence. These are editorial references, not technical novelty claims or a basis for inventing a research chronology. The manuscript retains its AI-use disclosure.
