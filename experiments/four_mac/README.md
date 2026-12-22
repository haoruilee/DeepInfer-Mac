# Multi-Mac performance campaign

For the prioritized experimental schedule, hourly monitoring, and agent
handoff, see the [Chinese operations runbook](RUNBOOK_zh.md). For the
next-generation W1–W5 acceptance matrix, `nextgen` profile, and updated
telemetry reporting, see the [W1–W5 runbook](NEXT_GEN_RUNBOOK_zh.md).

A single controller runs the current inference engine on two or more physical Macs,
using the installed model files, and collects matched performance results.
The same configuration works for the short commissioning run, the core
optimization campaign and the million-token endurance run.

## Bring up the lab

On the controller, from the repository root:

```sh
cp experiments/four_mac.example.toml experiments/four_mac.local.toml
```

Edit the local TOML with each Mac's SSH endpoint, private data-plane IP,
Python interpreter and model paths. Keep the intended pipeline rank order
in the `[[nodes]]` entries. Use `ssh = "LOCAL"` for the controller when
it is also a worker. Model and run paths beginning with `~/` resolve in the
worker's home directory. A node can override any default model path in its
`[nodes.models]` table.

Each Mac needs an Apple Silicon Python 3.11+ environment with the project
dependencies. For a fresh environment the existing project setup is:

```sh
uv venv --python 3.12
uv pip install -e '.[draft]'
```

Use the same checkpoint conversions and MLX version across the Macs. The
SSD and resident experiments require all Qwen3-30B-A3B layers locally; the
Qwen pipeline also accepts stage-specific slabs whose layout describes
their installed records. Full DeepSeek-V4.1-Flash slabs are used by the
pipeline and sharded-KV tests. For the peer phase, set `qwen_raw`,
`llama_server` and `llama_gguf` on the reference Mac. The GGUF is a
separate quantization control (for example, official Q4_K_M).
Use trusted private-network addresses for the Mesh transport. Each case
reserves its own TCP port range starting at `cluster.port_base`. Configure
optional `[[direct_links]]` entries for physical direct-return connections
and their additional paired tests.

The controller stages a Git-commit-pinned runtime and the published
compressed index captures under each worker's `run_root/RUN_ID/runtime`.
Existing checkout directories and model files stay in place. SSH
authentication uses the configured Mac accounts or SSH aliases.

## Different node counts and memory sizes

Keep the example's `[defaults]` and model paths. For a two-Mac lab, replace
its node and cluster sections with the following and edit both addresses.

```toml
[[nodes]]
name = "studio"
ssh = "LOCAL"
mesh = "10.0.0.1"
deepseek_cache_gib = 24
qwen_cache_gib = 4

[[nodes]]
name = "mini"
ssh = "mini"
mesh = "10.0.0.2"

[cluster]
reference = "studio"
```

Omitted splits tile the 48 Qwen or 40 DeepSeek/Qwen14 layers evenly.
Explicit splits must cover every layer exactly once, in order, with a
nonempty range per rank. The first and last nodes default to the two-Mac
pair and the short and long paged tests. The last node defaults to the
single-Mac reference. Remove stale node names, splits and direct links
when changing the topology.

Strong scaling holds total rows and prompts fixed. Three ranks with
64 prompts use four waves of 16 prompts. Weak scaling runs one wave per
rank. The original four-Mac setup without overrides keeps the published
1/2/4 matrix and 3 GiB KV replay control. Other setups test 1 through N.

- `deepseek_cache_gib` overrides the pipeline and KV replay budget for one
  rank. Other ranks use `workload.deepseek_cache_gib`.
- `qwen_cache_gib` overrides that Mac's Qwen pipeline budget. Fallbacks are
  `strong_total_cache_gib / ranks` for strong scaling, `weak_cache_gib` for
  the other Qwen3-30B runs and 0.85 GiB for Qwen14.
  Overrides can change total cache across scales. Compare `total_cache_gib`
  before attributing a speed change to the number of machines.

`--prepare-only` writes chip, RAM and planned rank budgets to both summaries.
Run the links phase to populate per-direction 8 MiB send rates. Missing
measurements stay empty. The runner uses the saved inventory for each
completed attempt when rebuilding results.

## Run

The following commands use the project's virtual environment. The
`--config` argument is optional when the local TOML has the name above.

```sh
PY=.venv/bin/python
RUN=experiments/results/four_mac/core-$(date +%Y%m%d-%H%M)

# Inspect the exact commands, workload sizes and stage assignments locally.
"$PY" -m experiments.four_mac --profile core --plan > /tmp/four-mac-plan.json

# Stage the commit and inventory all selected Macs and model requirements.
"$PY" -m experiments.four_mac --profile core --out "$RUN" --prepare-only

# Execute the campaign, or repeat this command to resume it.
"$PY" -m experiments.four_mac --profile core --out "$RUN"
```

Start with **core** once the hardware is ready. Budget roughly 2–3 hours
for the core sequence on the previous lab geometry. Link speeds, resident
memory pressure and GPU/SSD throughput determine the actual duration.
The **overnight** profile includes peers, dense-model generality and the
two 1,024,000-token endurance arms. Reserve an overnight window of about
8 hours or longer at the historical throughput. The **smoke** profile
reduces the generated-token and context sizes for lab commissioning.

The same run directory supports narrow replays:

```sh
# Finish the long-context retest first.
"$PY" -m experiments.four_mac --out "$RUN" --phase paged

# Rerun incomplete ordinary decode jobs on a particular Mac.
"$PY" -m experiments.four_mac --out "$RUN" --phase ssd --node m4-local

# Select the wave/cohort pairs, or add the optional peer phase to this run.
"$PY" -m experiments.four_mac --out "$RUN" --case 'deepseek-fixed-*'
"$PY" -m experiments.four_mac --out "$RUN" --phase peers

# Use a separate run directory for a new code revision or workload.
"$PY" -m experiments.four_mac --profile overnight \
  --out experiments/results/four_mac/overnight-$(date +%Y%m%d-%H%M)
```

Completed independent jobs resume by node. A communicating group resumes
as one full set of ranks, preserving round timing and token alignment.
Previously completed cases retain their original data. To collect a
fresh repetition, choose a new run directory. Changing the topology,
workload, or engine revision also calls for a new run directory; each
existing manifest preserves its source archive and matrix.

## Experiment matrix

| Phase | Matched experiments |
|---|---|
| `links` | All physical pairs, 4 KiB–8 MiB traffic and optional direct-return link. |
| `paged` | Qwen3-30B-A3B, approximately 6K and 25K shared-document contexts, 4 distinct essay continuations up to 128 tokens each. Fresh-process contiguous → paged → paged → contiguous order, full IDs, actual arena expansion, TTFT, decode throughput, peak Metal memory, RSS, swap and prefix-build time. |
| `ssd` | Six ordinary prompts; activation forecast 0/8, interleaved repeats on two prompts, four held-out prompts. Greedy neural draft 0/8 and the larger direct-cache control. Actual route capture and expert-read thread/split/coalescing replay. Separate result for every Mac. |
| `qwen-pipe` | Strong scaling (fixed total rows and prompts), weak scaling (fixed per-wave geometry), wave/weight-major scheduling, affinity off/on, equal/balanced stages and direct-return A/B when configured. |
| `deepseek-pipe` | Wave/cohort, BF16/packed activation transport, identical fixed live refills, and real 8K generation with replicated, striped BF16 and striped packed compressed KV. |
| `dosa` | Certified DoSA-Metal and tiled dense indexer on released real captures from 32K to 524K model contexts, including the coherent 16-query subset; default versus early admission, exact Top-K, timing, admission/recovery profiles. |
| `peers` | On the reference Mac, same-checkpoint native MLX-LM and DeepInfer at 1/4/8/16/32 rows, plus matched real loopback HTTP versus llama.cpp. Fixed continuation limits, actual input/output IDs, latency, throughput, memory and separate native short-answer checks. |
| `generality` | Dense Qwen3-14B replay across the configured stages. |
| `endurance` | Wave/cohort, 2,560 rows × 4 waves × 100 decode steps per arm (1,024,000 generated IDs after the initial token). Same cache and stage geometry, sampled continuations. |

The fixed-width pipeline control uses greedy decoding so identical
logical prompts can be aligned across different wave shapes. Sibling
rows start from shared prompts; the endurance study uses sampled
continuations. The report distinguishes matched work, exact IDs and
aggregate tokens/s. GGUF comparisons carry their quantization and KV
settings. DoSA capture results describe the indexer kernel, while the
8K DeepSeek mesh trials include actual model prefill and generation.
Paged attention stays opt-in; the matched real outputs and observed
arena expansion guide the next default-setting decision.

## Results and monitoring

```text
RUN/
  manifest.json                  exact plan, configuration and Git revision
  source.tar.gz                  source and capture snapshot
  inventory/HOST/TIME/            hardware, boot session, packages, model layouts
  health.jsonl                   active-case progress (once per minute)
  cases/CASE/attempt-NNN/
    attempt.json                 status and inventory references for each rank
    hN-HOST/
      *.stdout.log               original structured benchmark output
      *.stderr.log               diagnostics and process resource statistics
      *.telemetry.jsonl          NAND, VM, swap, GPU and thermal snapshots
      tokens_*.r*.npz             actual initial/final pipeline IDs
      status.json                effective commands, timing, environment and RSS
  summary.json
  summary.md
```

The worker keeps its Mac awake during each benchmark and records telemetry
every minute. The live `health.jsonl` and console report which ranks are
active. The controller transfers raw rank outputs when an attempt finishes
and generates the report even for a partially completed campaign.
Unfinished experiments remain available for the next invocation.

```sh
"$PY" -m experiments.four_mac.report "$RUN"
```

The Markdown summary shows useful speed ratios, token checks, links,
expert-read geometry and paged memory/expansion measures. JSON and raw
logs retain complete per-arm counters. In SSD decode, the rate excludes
the first token and uses measured generation intervals; in the pipeline
it uses late steady-state completion events. Paged warm timings begin
after explicit prefix construction. The physical NAND counter is a
host-wide measurement; expert payload bytes come from the engine's own
store. Use RSS and swap alongside Metal allocation peaks when comparing
capacity. The HTTP report computes a completion-time ratio only for
matched inputs and complete fixed-token workloads.
