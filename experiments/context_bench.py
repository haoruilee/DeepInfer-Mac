"""One process per condition. Run with python -m experiments.context_bench on each replica."""
import argparse
import json
import platform
import subprocess
from time import perf_counter


def requests():
    """Synthetic warehouse lookup: distinct questions with mechanically scored answers."""
    catalog = [f"SKU {1000 + i}: bin {(37 * i + 17) % 97 + 100}" for i in range(96)]
    policy = "Answer with the three-digit bin number only. Use this warehouse directory:\n"
    for mode in ("shared", "independent"):
        for j, i in enumerate((2, 85, 16, 54, 39, 91, 11, 60)):
            offset = 0 if mode == "shared" else 11 * j
            directory = "\n".join(catalog[offset:] + catalog[:offset])
            yield mode, j, [{"role": "system", "content": policy + directory},
                            {"role": "user", "content": f"Where is SKU {1000 + i}?"}], str((37 * i + 17) % 97 + 100)


def power():
    return subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]


def run(llm):
    from deepinfer_mac import SamplingParams

    for mode, j, messages, answer in requests():
        if j == 0:
            llm.reset()
        source = power()
        if "AC Power" not in source:
            raise RuntimeError(f"{platform.node()}: AC power required for the comparison")
        start = perf_counter()
        ids, _ = llm.chat_prompt(messages, thinking=False)
        stream = llm.stream(ids, SamplingParams(temperature=0, max_tokens=8))
        first = next(stream)
        ttft = perf_counter() - start
        tokens = [first.token_id] + [o.token_id for o in stream]
        text = llm.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        yield dict(host=platform.node(), shared_prefix=llm.shared_prefix, mode=mode, request=j,
                   ttft_s=ttft, elapsed_s=perf_counter() - start, expected=answer, output=text,
                   correct=text == answer, **llm.last_stats)


def summarize(rows):
    from statistics import median

    for mode in ("shared", "independent"):
        group = [r for r in rows if r["mode"] == mode]
        assert [r["request"] for r in group] == list(range(8))
        total = sum(r["elapsed_s"] for r in group)
        hits = sum(r["correct"] for r in group)
        print(json.dumps(dict(host=group[0]["host"], shared_prefix=group[0]["shared_prefix"], mode=mode,
                              cold_ttft_s=group[0]["ttft_s"], second_ttft_s=group[1]["ttft_s"],
                              later_median_ttft_s=median(r["ttft_s"] for r in group[2:]),
                              prefill_gb=sum(r["prefill_expert_bytes"] for r in group) / 1e9,
                              elapsed_s=total, correct=hits, correct_per_hour=3600 * hits / total)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline", "anchor"])
    args = parser.parse_args()
    from deepinfer_mac import LLM

    if "AC Power" not in power():
        raise SystemExit("Connect AC power before benchmarking")
    llm = LLM(expert_cache_gb=4, shared_prefix=args.mode == "anchor")
    try:
        for record in run(llm):
            print(json.dumps(record), flush=True)
    finally:
        llm.close()
