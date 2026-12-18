DeepInfer-Mac — reproducibility artifact

The artifact contains the commit-pinned publication runtime, tests, experiment
launchers, figure generators, released measurements and six reconstructable
actual-model captures. SNAPSHOT.json identifies the source repository commit.
Individual measurements retain their own revision and conditions. The
implementation retains Apache-2.0; existing file notices remain in effect.
The submission includes every manuscript figure; ancillary plots retain
their PDF output and generator, and duplicate PNG previews are available
in the repository.

Integrity and evidence audit (Python standard library, from this directory):

  python verify_artifact.py

The audit checks the file manifest, historical source fingerprints, original
matched blocks, the overnight inventory, exact 524,288-token append selections,
same-machine Qwen comparisons, physical-Mac live replacement outputs, and
ordinary SSD forecast and similar-allocation neural verification comparisons.

Obtain the model checkpoints, tokenizer and official reference implementation
from their respective repositories and under their original terms. Use
Apple Silicon macOS and the project Python environment for model replays:

  python -m venv .venv
  source .venv/bin/activate
  python -m pip install -e '.[test]'
  export DSV41_REF=/path/to/official/inference
  export DSV41_TOKENIZER=/path/to/checkpoint/tokenizer.json
  python -m pytest -q tests/

Checkpoint conversion:

  python -m deepinfer_mac convert --out /path/to/converted/deepseek
  python scripts/convert_qwen_slabs.py /path/to/MLX-4bit-Qwen /path/to/Qwen-slab

The DeepSeek checkpoint occupies 337.6 GiB on disk. Budget space for
the environment and conversion separately.

Evidence map

  paper/logs/night18/README.md
    Dec 17–18 real-model comparisons and complete replay commands:
    resident Qwen against MLX-LM, same-M4 GGUF comparison against llama.cpp,
    SSD waves and sustained decode, 25K/41K cached queries, demand-first
    prefill, physical layer pipelines and index transport.

  paper/logs/night18/overnight-run-records.jsonl.gz
    Every released structured observation from the eight-hour lab, keyed
    by original run file and line. The accompanying inventory includes
    incomplete and unstructured line counts. Endpoint labels are pseudonyms.
    overnight-health.jsonl provides the initialization and eight inspections.

  paper/logs/dec18-ssd-decode/README.md
    Six ordinary-generation pairs (including two ABBA controls), full
    48-layer route traces, 1–24-layer forecast captures and cache replays,
    neural draft confidences, expert-cache capacity comparisons and real
    chat endpoint checks. Recompute the paired rates and token-ID agreement
    with verify_artifact.py; the README lists the model replay commands.

  paper/logs/night18/deepseek-real-long-frontier.jsonl
    Actual full-model bounded prefix through 524,288 tokens, followed by
    matched 256-token append replays. Timing, allocation and all layer-ID
    comparisons are retained.

  paper/logs/night18/captures/
    Actual indexer inputs at several real context lengths and stage
    activations, reference Top-K, lossless prefix deltas, and research
    harnesses. Reconstruct original files with:

      python experiments/unpack_frontier_captures.py /tmp/deepinfer-captured

    Captured-input scorer replays require MLX. The complete model replay
    also requires the checkpoint and frozen technical corpus; see the
    capture README and night18 frontier protocol.

  paper/logs/prefix/, paper/logs/online/
    Independent replica samples, distinct live prefixes, HTTP lookup
    workload and reconciliation diagnostics.

  paper/logs/cluster_scaling.json, cluster_step_traces.json.gz,
    cross_model_generality.json, energy_efficiency_cluster.json
    Earlier one-to-four-machine scaling, scheduling and energy measurements.
    Qwen strong and weak scaling use different total row counts; interpret
    them using the paper's matched workload definitions.

  paper/logs/dosa_gate/, flash_indexer*_m4.json
    Exact indexer component studies with captured query patterns and
    synthesized key histories. The 2M-token index replay uses a distinct
    protocol from the real half-million-token model prefill.

  paper/logs/{laptop,m3}_generation.json, {laptop,m3}_matched.json,
    policy_ab_m3_*.json, policy_sweep_m3_*.json, expert_trace_m3.json.gz
    Original laptop generation, replacement and matched-work studies.
    The historical 51536c9 runtime and v1/v2 overlays are in provenance/.
    They allow the original source fingerprints to be recovered independently
    of the current publication runtime.

Model benchmarks and figure generation

See paper/README.md and the named evidence READMEs for commands. For example,
run the DeepSeek generation and matched protocols one model process at a time:

  export DEEPINFER_HF_MODEL_DIR=/path/to/converted/deepseek
  python scripts/paper_benchmark.py --out /tmp/repeated_generation.json --cache-gb 4.5 --suite generation --tokens 128 --replay full
  python scripts/paper_benchmark.py --out /tmp/repeated_matched.json --cache-gb 4.5 --suite matched --tokens 12 --rounds 3 --warmup 8 --replay full

These commands write new outputs separately from the evidence. The figure
generators in paper/figures/ read saved measurements and produce the paper
result macros and figures. TeX files appear at the submission root.
The manuscript includes the AI use and reproducibility statements.

Repository: https://github.com/haoruilee/DeepInfer-Mac
DeepSeek release: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
