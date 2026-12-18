"""Evaluate draft confidence on recorded, teacher-forced target continuations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    mx.set_cache_limit(128 << 20)
    model, _ = load_model(args.draft.expanduser())
    for line in args.trace.open():
        record = json.loads(line)
        if record["kind"] != "run":
            continue
        cache = make_prompt_cache(model)
        x = mx.array([record["input_ids"]])
        scores = []
        start = perf_counter()
        for token in record["tokens"]:
            logits = np.array(model(x, cache=cache)[0, -1].astype(mx.float32))
            top = np.argpartition(-logits, 7)[:8]
            top = top[np.argsort(-logits[top])]
            normalizer = np.logaddexp.reduce(logits)
            scores.append([bool(token in top[:n]) for n in (1, 2, 4, 8)] +
                          [float(np.exp(logits[top[0]]-normalizer)), float(np.exp(logits[token]-normalizer))])
            x = mx.array([[token]])
        values = np.asarray(scores)
        print(json.dumps(dict(case=record["case"], tokens=len(scores),
                              draft_seconds=perf_counter()-start,
                              hit_top1_top2_top4_top8=values[:, :4].mean(axis=0).tolist(),
                              scores=scores)), flush=True)


if __name__ == "__main__":
    main()
