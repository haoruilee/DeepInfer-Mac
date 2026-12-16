# Technical paper

The main result is SSD-backed execution of DeepSeek-V4.1-Flash on a 24 GB MacBook Air. The narrative moves from model size and working set to the storage path, memory lifetime, and the latency the user observes. Detailed formats, proofs and measurement protocols live in the appendix.

The title uses **750B-class**. The source-shape audit counts 748.495 billion text weights; the former 754.6B figure includes 6.144 billion Engram quantization-scale entries. `scripts/parameter_audit.py` records this distinction in `logs/parameter_audit.json`.

To refresh both the parameter count and stored weight sizes, run `python scripts/parameter_audit.py --checkpoint /path/to/converted/checkpoint` from the repository root. The storage audit reads file sizes, without scanning hundreds of GiB of weight data.

Build the existing project with `tectonic -X compile main.tex` from this directory. The conference style is used only for typography; the PDF carries no acceptance or review claim.

## Prefix-sharing experiments

Read [main.pdf](main.pdf) for the current manuscript. The arXiv kit below is an earlier snapshot.

From the repository root run `experiments/prefix_cluster.py` with the project Python, a fresh output directory, then four SSH destinations in rank order (use `LOCAL` for this machine). Peers use their own `~/DeepInfer-Mac/.venv` and checkpoint; the runner stages the Python package under `~/runs/<directory name>`. Use the default arguments for flat_awake, add `--coalesce` for factored1024, then add `--samples 65536 --tokens 8` for wide_awake. With these directories under `paper/logs/prefix/`, run `python paper/figures/make_prefix.py` before compiling. Released replica outputs are gzip-compressed and host names are replaced by chip families. The tree1 pilot expanded hidden states before the head and used standard categorical draws.

## Earlier arXiv submission snapshot

The prepared upload and field-by-field instructions are in [arxiv/README.md](arxiv/README.md). The upload archive includes the exact local code, tests and saved measurements as ancillary material, independently of the public repository's current revision. `deepinfer-mac-arxiv-kit.zip` is the complete handoff package; upload only the `deepinfer-mac-arxiv-upload.zip` inside it. The paper is prepared for XeLaTeX with TeX Live 2025. The author still needs to review the arXiv-generated PDF, choose a license and complete any required account endorsement.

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

## Independent HTTP lookups

Use a fresh server for each condition. For serial and I/O-window runs, start
`python -m deepinfer_mac serve --cache-gb 4 --rows 1` and change 1 to 4 respectively.
For the fixed 5 ms control, run from the repository root:

```bash
python -c 'from deepinfer_mac.serving import Scheduler; Scheduler._gather_budget = lambda self, length: .005; from deepinfer_mac.__main__ import main; main()' serve --cache-gb 4 --rows 4
```

Run `python experiments/serve_load.py a0.json --clients 4` on the client, using
`--port` for forwarded ports. Files a0–a3 and b0–b3 are the first and second
conditions (serial first on ranks 0 and 2, fixed first on 1 and 3); opt0–opt3
are the I/O window. Rank 1 is M3, rank 2 is local. Rebuild the table with
`python paper/figures/make_online.py` using the files in `paper/logs/online/`.

For `gateway16.json`, keep the four I/O-window servers running and start
`python -m deepinfer_mac gateway --port 18870 18860 18861 18862 18863`
with the four local or forwarded server ports. Run
`python experiments/serve_load.py gateway16.json --port 18870 --clients 16`.
To compare more clients at fixed work, pass the same `--requests 96 --start-id 100` for each concurrency level.

### Single-Mac competitor protocol

Use one 24 GB laptop, one server at a time. Test the same V4.1 Flash revision
when available. Report the engine commit, model revision, weight format, cache
budget and server flags: changing precision or checkpoint makes this a system
comparison, not an isolated scheduler comparison. Record startup separately.
Use a disjoint warm-up, restart between configurations and reverse engine order
on the second pass. For each server run the same task, request IDs and client count:

```bash
# DeepInfer-Mac, --rows 4 --cache-gb 4
python experiments/serve_load.py ours.json --port 8000 --task reconcile --clients 4 --requests 16 --start-id 300
# ds4-server with SSD streaming; pass the model alias exposed by that server
python experiments/serve_load.py ds4.json --port 8000 --backend ds4 --model deepseek-v4-flash --task reconcile --clients 4 --requests 16 --start-id 300
```

Repeat at one client and on plain `lookup`. The reconciliation task requires applying
two signed adjustments and ignoring changes to other orders. Both backends stream
greedy direct answers capped at eight tokens. Rank by exact answers per wall hour
at matched accuracy and report median first visible text and P95 completion alongside.
Missing ds4 storage telemetry is null. Published gateway results use four machines
and must not be ranked against a single laptop.

### Fixed-work concurrency sweep

[Raw runs](logs/online/load/) use four warm replicas with four rows each.
Each concurrency level processes IDs 100–195 in ascending concurrency order,
then IDs 200–295 in reverse concurrency order. Each run uses eight output tokens
at most. All levels scored 192/192. Rates divide 192 correct answers by the sum
of both wall times; P95s are per run.

| Clients | Correct/hour | P95 seconds (first / second) |
| ---: | ---: | ---: |
| 16 | 1,360 | 37.2 / 57.5 |
| 20 | 1,236 | 62.0 / 60.7 |
| 24 | 1,305 | 66.8 / 66.5 |
| 32 | 1,526 | 75.6 / 92.3 |

For this lookup workload, choose 16 for response time and 32 for throughput.
Reconciliation is harder: the gateway scored 47/96 at 16 clients and 54/96 at
24 on IDs 400–495. Of 91 misses, 87 ended with an equals sign. The original
runs lack finish reasons; do not infer arithmetic accuracy from these partial
responses. To isolate formatting from truncation, cross `--task reconcile` and
`--task reconcile_digits` with `--max-tokens 8` and `--max-tokens 24`, keeping
`--clients 16 --start-id 400 --requests 96`. All conditions retain exact scoring.

### Same-machine Qwen3 comparison

[DeepInfer versus MLX-LM on an M4 Air](logs/qwen_h2h/README.md) reports
startup, repeated-request latency, MLX allocation and scored reconciliation
separately. The evidence includes per-request input and generated token IDs.
