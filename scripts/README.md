# Scripts

Run these from the repository root with the project environment. The
[December 17–18 dossier](../paper/logs/night18/) gives the latest real-model
commands, saved inputs, matched outputs and timing boundaries. The table below
also includes the historical single-model tools.

For a complete multi-Mac experiment use
[`python -m experiments.four_mac`](../experiments/four_mac/README.md).
It selects matched cases, stages the committed runtime, resumes completed
jobs and collects the raw rank records into one result directory.

| Script | What it does |
| :--- | :--- |
| `real_check.py [N] [--noquant]` | First N converted layers of the real checkpoint vs. the official PyTorch reference, layer by layer, prefill + decode. `--noquant` disables activation rounding on both sides (logic-only check). |
| `score_api.py DIR [--max-cases K]` | Teacher-forced NLL and top-1 agreement against continuations sampled from the official API (the V4.1 vectors published in [antirez/ds4](https://github.com/antirez/ds4)), plus long-context retrieval. |
| `decode_speed.py [CACHE_GB] [--real-engram]` | End-to-end decode speed on the real model. Knobs via env: `OVERLAP`, `LOOKAHEAD`, `LOOKAHEAD_K`, `SKIP_MISS`, `PREFILL_TOPK`. |
| `profile_parts.py` | Per-component decode profile (attention projections/core, indexer, router, experts, SSD wait). |
| `expert_trace.py OUT.json [CACHE_GB] [TOKENS]` | Records demand streams, prompt-tail routing and router lookahead predictions for four requests. |
| `expert_policies.py TRACE.json[.gz] [OUT.json]` | Replays a trace against LRU, per-layer LRU, 2Q, decayed LFU, the cycle rule and Belady's optimum; reuse, warm-up and lookahead studies. |
| `trace_policies.py [record]` | Superseded by the two above (compared LRU only with frequency policies). |
| `bench_store.py` | Raw SSD expert-streaming throughput. |
| `cache_budget_study.py --layout LAYOUT --out JSON` | Audit the global slab budget without model allocation. |
| `convert_qwen_slabs.py RAW SLAB` | Convert a local MLX 4-bit Qwen checkpoint into aligned expert slabs. |
| `qwen_slab_engine.py --help` | Qwen greedy replay, resident/streamed execution and layer pipeline. Benchmark `single` and `pipe` accept `PIPE_TEMP=0` and `PIPE_TOKEN_DUMP=PREFIX` for matched greedy IDs; sampling remains the default. For HTTP serving use `python -m deepinfer_mac serve --backend qwen`. |
| `batch_pipe.py RANK HOSTS STAGES ROWS WAVES STEPS` | One DeepSeek layer stage per Mac. Supports fixed or automatic layer cuts, cohort schedules and sharded ragged prefill. `PIPE_PORT` selects the mesh base port and `PIPE_TOKEN_DUMP` saves rank-local IDs. See [distributed execution](../docs/architecture.md#distributed-execution). |
| `batch_ep.py RANK HOSTS [nll\|speed] [B] [STEPS]` | Experimental expert-parallel comparison, one process per rank. |
| `real_speed.py` | Per-layer decode timing on the converted layers. |
| `make_figures.py` | Redraws the current and historical README SVGs directly from published experiment records; Python standard library only. |
| `capture_indexer.py OUT.npz [N]` | Saves the indexer's real inputs (queries, head weights, keys, candidate masks) of an N-token prompt. |
| `dosa_study.py CAPTURE.npz [SEED]` | Historical heuristic screening-cost study (issue #8). The current certified replay harnesses are in the frontier bundle. |
| `bench_flash_indexer*.py` | Isolated component scoring, tiling and long-context indexer ablations. |
| `bench_e2e_long_prefill.py` | Earlier real-model long-prefill benchmark. For the half-million-token append protocol use `experiments/deepseek_long_frontier.py`. |

Reconstruct the released actual indexer inputs with
`python experiments/unpack_frontier_captures.py /tmp/deepinfer-captured`.
The corresponding [captured-input replays](../paper/logs/night18/captures/) require
MLX and the released captures alone.
