# Technical paper

Read the [current manuscript](main.pdf). It explains three decisions that make very large models usable on Apple Silicon: share expert reads and identical live prefixes, reserve the next required expert group before reading ahead, and choose between exact dense and certified sparse index scoring. Qwen experiments use the same expert store in resident and SSD-backed serving modes; physical Mac experiments separate network, cache and stage-scheduling effects.

## Evidence and reproduction

| Result | Released inputs and measurements |
|---|---|
| December 18–19 four-Mac Thunderbolt campaign (60-case matrix, 1–32 peer sweep, 26.9K Paged KV, 4.63× Qwen scaling, 15.11 tok/s live-refill cohorts, 3.55× 8K KV Mesh, 2.05M-token endurance, M3 3.0/4.5 GiB policy A/B) | [Four-Mac campaign bundle](logs/fourmac-20261219-ce9396d/), [campaign figure generator](figures/make_fourmac_campaign.py) |
| Same-M4 competitor comparisons (Qwen3-30B-A3B) | [Four-Mac 1–32 sweep](logs/fourmac-20261219-ce9396d/), [Night 18 controls](logs/night18/), [prior trials](logs/qwen_h2h/), [figure generator](figures/make_regimes.py) |
| Queued SSD waves at 512 MiB, widths 16–512 | [Short bursts, sustained continuations and exact-answer checks](logs/night18/#512-streamed-qwen-requests) |
| Mixed admissions, rolling slots, packed Q8 KV and compiled/verified decode | [Five serving optimizations, paired real-model replays](logs/dec18-five-optimizations/) |
| Ordinary single-stream SSD generation | [Residual gate transport, reuse and neural verification](logs/dec18-ssd-decode/) |
| Demand-first prefill, live refill and physical link experiments | [DeepSeek overnight measurements](logs/night18/), [mixed-length cohort launch](logs/night18/ragged-cohort.md) |
| Real 524,288-token DeepSeek prefix and exact append | [Full-model replay protocol](logs/night18/#real-half-million-token-deepseek-prefix), [actual captured arrays](logs/night18/captures/) |
| Exact sparse index component benchmarks, up to two million tokens | [Adaptive screening study](logs/dosa_gate/), [real-capture screening replays](logs/night18/captures/) |
| Four-Mac batch and prefix sharing | `logs/cluster_scaling.json`, [prefix logs](logs/prefix/), [figure generator](figures/make_prefix.py) |

The [complete overnight run archive](logs/night18/overnight-run-records.jsonl.gz) contains structured
records with original run filenames, including superseded candidates and incomplete experiments.
The [run inventory](logs/night18/overnight-run-inventory.json) and [hourly inspections](logs/night18/overnight-health.jsonl)
document the eight-hour run. Reconstruct six actual captures with
`python experiments/unpack_frontier_captures.py /tmp/deepinfer-captured` from the repository root.
The two-million-token result is an index replay, while the half-million-token run executes the real model with bounded old-token replay.

The title uses **750B-class**. The source-shape audit counts 748.495 billion text weights; the former 754.6B figure includes 6.144 billion Engram quantization-scale entries. `scripts/parameter_audit.py` records this distinction in `logs/parameter_audit.json`.

To refresh both the parameter count and stored weight sizes, run `python scripts/parameter_audit.py --checkpoint /path/to/converted/checkpoint` from the repository root. The storage audit reads file sizes, without scanning hundreds of GiB of weight data.

Build the PDF with `tectonic -X compile --keep-intermediates --keep-logs main.tex` from this directory. The conference style is used only for typography; the PDF carries no acceptance or review claim.

## Prefix-sharing experiments

From the repository root run `experiments/prefix_cluster.py` with the project Python, a fresh output directory, then four SSH destinations in rank order (use `LOCAL` for this machine). Peers use their own `~/DeepInfer-Mac/.venv` and checkpoint; the runner stages the Python package under `~/runs/<directory name>`. Use the default arguments for flat_awake, add `--coalesce` for factored1024, then add `--samples 65536 --tokens 8` for wide_awake. With these directories under `paper/logs/prefix/`, run `python paper/figures/make_prefix.py` before compiling. Released replica outputs are gzip-compressed and host names are replaced by chip families. The tree1 pilot expanded hidden states before the head and used standard categorical draws.

## Current arXiv package

The [submission instructions](arxiv/README.md) and [metadata](arxiv/submission_fields.txt) accompany the current paper.
The upload archive includes a commit-pinned code snapshot, tests, experiment scripts, released raw records and actual captures as ancillary material. Each comparison's measurement revision remains in its own record; the archive represents the current publication snapshot alongside earlier measured revisions.
`deepinfer-mac-arxiv-kit.zip` is the complete handoff package; upload only the `deepinfer-mac-arxiv-upload.zip` inside it. The author should inspect the XeLaTeX/TeX Live 2025 preview and select the applicable license. The build and artifact verification receipts are in [arxiv/](arxiv/).

## Earlier matched measurements and figure regeneration

Run the generation and matched suites sequentially with one model process. Their full commands are in the paper's measurement appendix. They use local weights and full prefill. They record source fingerprints, actual cache capacity, output tokens, process footprint, MLX allocation peaks and host-wide swap counters.

- `logs/laptop_generation.json`: end-to-end English, code, Chinese, and retrieval requests.
- `logs/laptop_matched.json` and `.matched.json`: controlled schedule comparisons and memory telemetry.
- `figures/make_case_study.py`: generates `results.tex` and the new figures directly from those logs.

Replacement study and second machine (M3 MacBook Air, 24 GB, dedicated):

- `logs/expert_trace_m3.json.gz` and `logs/expert_policies.json`: recorded routing and its replay against cache policies.
- `logs/policy_ab_m3_{4p5,3p0}.json`, `logs/policy_sweep_m3_*.json`: matched LRU vs. cycle-replacement blocks.
- `logs/m3_matched.json` (`.matched.json`), `logs/m3_generation.json`: the paper protocol repeated on the M3.
- `figures/make_replacement.py`: generates `results_replacement.tex`, `figures/replacement.pdf` and `logs/replacement_summary.json`.
- `figures/make_progress.py`: generates `results_progress.tex`, `figures/progress.pdf` and `logs/progress_summary.json` (milestone numbers with their sources in `figures/data/progress.json`; the matched ladder from `laptop_matched.json` and `m3_matched.json`). `scripts/make_figures.py` draws the [historical single-device graphics](../docs/benchmark_history.md) from these records and the current README graphics from the released cluster, serving and long-context measurements.

From the repository root, generate the paper results with `uv run --no-project --with matplotlib python paper/figures/make_case_study.py` and `paper/figures/make_replacement.py`. Historical plots retain the conditions of their original measurements. The old cache labels and advancing-token comparisons are discussed in the appendix.

## Editorial approach

The rewrite draws on three complementary writing references:

- [George Gopen and Judith Swan, The Science of Scientific Writing](https://www.americanscientist.org/blog/the-long-view/the-science-of-scientific-writing): introduce context before new information and place the sentence's main point where the reader expects it.
- [Marc Raibert, Good Writing](https://www.cs.cmu.edu/~pausch/Randy/Randy/raibert.htm): reveal the result early, give each paragraph one purpose, and revise the transitions between paragraphs.
- [George Orwell, Politics and the English Language](https://www.orwellfoundation.com/the-orwell-foundation/orwell/essays-and-other-works/politics-and-the-english-language/): replace stock phrasing and unnecessary abstraction with specific words and actions.

The systems argument was also compared with the structure of [LLM in a Flash](https://arxiv.org/abs/2312.11514): connect a hardware constraint to a design decision and then to a measured consequence. The December 18 revision also follows the [humanize-ml-paper](https://github.com/LehengTHU/humanize-ml-paper) writing guide: a coherent argument, claim-matched evidence and concise affirmative prose. The technical contributions follow the measured mechanisms. The manuscript retains its AI-use disclosure.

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
when available. The December 17–18 head-to-head experiments use Qwen; the DeepSeek protocol below requires compatible ds4 weights and awaits that comparison. Report the engine commit, model revision, weight format, cache
budget and server flags: changing precision or checkpoint makes this a comparison of complete systems including weight format. Record startup separately.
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
Missing ds4 storage telemetry is null. Published gateway capacity uses four machines; same-machine comparisons use the one-laptop protocol.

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
24 on IDs 400–495. Of 91 misses, 87 ended with an equals sign. The original runs record partial responses; arithmetic accuracy with adequate output budget is measured separately. To isolate formatting from truncation, cross `--task reconcile` and
`--task reconcile_digits` with `--max-tokens 8` and `--max-tokens 24`, keeping
`--clients 16 --start-id 400 --requests 96`. All conditions retain exact scoring.

### Same-machine Qwen3 comparison

[Current native MLX-LM comparisons](logs/night18/#a-32-row-resident-wave-with-smaller-down-projection-tiles)
use the same M4 and 4-bit checkpoint. [The tuned llama.cpp SSE comparison](logs/night18/#same-m4-qwen3-30b-check-against-llamacpp)
uses the same model but GGUF Q4_K_M rather than MLX affine 4-bit weights; report token counts and separate short-answer scores.
The [December 18 Metal follow-up](logs/dec18-metal-followup/) accounts for the active weight bandwidth,
measures packed single-row QKV and the wider SIMD router on real layers, and checks full-depth streamed
token and logit parity.
The [five-optimization follow-up](logs/dec18-five-optimizations/) separates four-layer GPU
component timings from full 48-layer task measurements. Its SSD prompt-lookup experiment compares
numeric copying, an exact JSON record and an open-ended explanation with a 512 MiB expert slab;
run `PYTHONPATH=. python experiments/qwen_streamed_lookup_ab.py "$SLAB" --width 48 --case copy --case structured --case explain`.
The [single-stream SSD study](logs/dec18-ssd-decode/) records real open-ended
continuations, adjacent and long-horizon expert forecasts, cache and I/O replays,
and a cost-adaptive neural verifier with exact single-position arithmetic.
The [warm-document comparisons](logs/night18/#cached-documents-over-the-http-service) report cached queries separately from cold seed builds.
The [earlier single-Mac trials](logs/qwen_h2h/README.md) retain startup, repeated-request latency, MLX allocation, scored reconciliation and per-request tokens.
