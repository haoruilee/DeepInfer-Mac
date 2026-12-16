"""Compare warm CPU and device routing on the same tiny, fully cached Qwen MoE."""
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_cross_model_generality import _make_synthetic_qwen_checkpoint  # noqa: E402
from convert_qwen_slabs import convert_checkpoint  # noqa: E402
from qwen_slab_engine import QwenSlabModel, slab_greedy_steps  # noqa: E402


def run(model, resident):
    prompt = [3, 14, 15, 92, 65] * 6
    start = perf_counter()
    steps = slab_greedy_steps(model, prompt, 32, resident=resident)
    tokens = [next(steps)[0]]
    first = perf_counter()
    tokens.extend(t for t, _ in steps)
    end = perf_counter()
    return tokens, (first - start, end - first, end - start)


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        convert_checkpoint(_make_synthetic_qwen_checkpoint(root, is_moe=True), root / "model")
        model = QwenSlabModel(root / "model", cache_gb=112 * 16384 / 2**30)
        try:
            run(model, True)
            baseline, _ = run(model, False)
            initial = model.store.stats["bytes"]
            results = {False: [], True: []}
            for resident in [False, True, True, False] * 4:
                tokens, durations = run(model, resident)
                assert tokens == baseline
                results[resident].append(durations)
            assert model.store.stats["bytes"] == initial
            for resident, rows in results.items():
                first, decode, total = [1000 * median(x) for x in zip(*rows)]
                print(json.dumps(dict(resident=resident, first_ms=first, decode_ms=decode,
                                      total_ms=total, samples_s=rows)))
        finally:
            model.close()


if __name__ == "__main__":
    main()
