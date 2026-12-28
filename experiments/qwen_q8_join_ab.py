"""Compare two production Q8 prefill calls or separate assembly and mask costs.

Run with PYTHONPATH=. from the repo root. For a first-use measurement run
--factorial in a fresh process. See paper/logs/qwen_q8_join.md for the protocol.
"""

import argparse
import json
import os
from statistics import median
from time import perf_counter_ns, sleep

import mlx.core as mx

from deepinfer_mac import qwen_quantized_kv as kv
from deepinfer_mac.paged_attention import PAGE, PagedQ8PrefixKV


def tensor(tokens, heads):
    return mx.random.normal((1, tokens, heads, 128)).astype(mx.bfloat16).transpose(0, 2, 1, 3)


# Direct assembly and native masking are separate factors. Each arm occupies
# each position once per cycle. Every directed transition also occurs once.
ARMS = {"A": (False, False), "B": (False, True), "C": (True, False), "D": (True, True)}
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")


def different(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.dtype != mx.bfloat16:
        raise ValueError("expected matching BF16 tensors")
    return int(mx.sum(a.view(mx.uint16) != b.view(mx.uint16)).item())


def assemble(slabs, k, v, direct):
    if direct:
        return kv._join_q8_prefill(slabs, k, v)
    pairs = [kv.dequantize_q8_pair_bf16(pk, pv, k.shape[-1]) for pk, pv in slabs]
    return tuple(mx.concatenate([*(pair[i] for pair in pairs), tail], axis=2)
                 for i, tail in enumerate((k, v)))


def sdpa(q, k, v, slabs, direct, causal):
    keys, values = assemble(slabs, k, v, direct)
    width, total = q.shape[2], keys.shape[2]
    if causal:
        mask = "causal"
    else:
        qi = mx.arange(width)[:, None] + (total - width)
        mask = qi >= mx.arange(total)[None, :]
    return mx.fast.scaled_dot_product_attention(q, keys, values, scale=q.shape[-1] ** -0.5, mask=mask)


def join_cost(slabs, k, v, reps, pause):
    """Isolate the slab-count specialization before either SDPA path runs."""
    expected = assemble(slabs, k, v, False)
    mx.eval(expected)
    misses = kv._q8_join_kernel.cache_info().misses
    sleep(pause)
    t0 = perf_counter_ns()
    kv._q8_join_kernel(len(slabs))
    built = perf_counter_ns()
    # MLX may compile lazily. Include the first synchronized K+V launch.
    got = kv._join_q8_prefill(slabs, k, v)
    mx.eval(got)
    ready = perf_counter_ns()
    miss = kv._q8_join_kernel.cache_info().misses > misses
    warm = []
    for i in range(reps + 1):
        if i:
            sleep(pause)
            start = perf_counter_ns()
            got = kv._join_q8_prefill(slabs, k, v)
            mx.eval(got)
            warm.append(perf_counter_ns() - start)
        if any(different(a, b) for a, b in zip(got, expected, strict=True)):
            raise RuntimeError("K/V assembly changed BF16 bits")
        del got
    return dict(factory_miss=miss, factory_ns=built - t0, first_eval_ns=ready - built,
                first_ns=ready - t0, hot_ns=warm, median_hot_ns=median(warm))


def begin_peak_sample():
    # An evaluated result can be ready while the previous command buffer
    # still owns temporaries. Drain it before sampling live bytes, outside
    # the timer, or those releases can make the next peak delta negative.
    mx.synchronize()
    active = mx.get_active_memory()
    mx.reset_peak_memory()
    return active


def factorial(q, k, v, slabs, reps, seed, pause):
    if q.shape[2] < 2 or reps < 4 or reps % 4 or not kv._can_join_q8(q, k, v, slabs):
        raise ValueError("need a multi-token query, balanced cycles and eligible Q8 slabs")
    probe = join_cost(slabs, k, v, reps, pause)
    original = os.environ.get("DEEPINFER_Q8_JOIN")
    try:
        os.environ["DEEPINFER_Q8_JOIN"] = "0"
        ref = kv.direct_read_q8_prefill(q, k, v, slabs)
        mx.eval(ref)
        sleep(pause)
        os.environ["DEEPINFER_Q8_JOIN"] = "1"
        native = kv.direct_read_q8_prefill(q, k, v, slabs)
        mx.eval(native)
        if different(ref, native):
            raise RuntimeError("production paths diverged")
        del native
    finally:
        if original is None:
            os.environ.pop("DEEPINFER_Q8_JOIN", None)
        else:
            os.environ["DEEPINFER_Q8_JOIN"] = original
    for arm in "ABCDDCBA":
        sleep(pause)
        out = sdpa(q, k, v, slabs, *ARMS[arm])
        if different(out, ref):
            raise RuntimeError(f"arm {arm} differs from production")
        del out

    trials = []
    for rep in range(reps):
        order = ORDERS[(rep + seed) % 4]
        for arm in order:
            sleep(pause)
            active = begin_peak_sample()
            start = perf_counter_ns()
            out = sdpa(q, k, v, slabs, *ARMS[arm])
            mx.eval(out)
            ns = perf_counter_ns() - start
            peak = mx.get_peak_memory() - active
            err = different(out, ref)
            del out
            trials.append(dict(rep=rep, order=order, arm=arm, ns=ns,
                               peak_delta_bytes=peak, bit_mismatches=err))
    summary = {}
    for arm in ARMS:
        rows = [t for t in trials if t["arm"] == arm]
        summary[arm] = dict(median_ms=median(t["ns"] for t in rows) / 1e6,
                            max_peak_delta_bytes=max(t["peak_delta_bytes"] for t in rows))
    return dict(join_cost=probe, summary=summary, trials=trials, pause_s=pause)


def measure(length, chunk, reps, seed, *, four_way=False, slab_tokens=4096):
    mx.random.seed(seed)
    with PagedQ8PrefixKV(128) as cache:
        for start in range(0, length, 4096):
            size = min(4096, length - start)
            cache.append_bf16_layer(0, tensor(size, 4), tensor(size, 4), eval_new=True)
            cache.commit(start + size)
        slabs = cache.q8_slab_chunks(0, max_tokens=slab_tokens)
        q, k, v = tensor(chunk, 32), tensor(chunk, 4), tensor(chunk, 4)
        mx.eval(q, k, v, slabs)

        if four_way:
            pause = min(0.30, max(0.02, 0.26 * (length / 54909) * (chunk / 256)))
            result = factorial(q, k, v, slabs, reps, seed, pause)
            print(json.dumps(dict(history=length, chunk=chunk, slabs=len(slabs), slab_tokens=slab_tokens,
                                  seed=seed, mlx=mx.__version__, **result)), flush=True)
            if any(t["bit_mismatches"] for t in result["trials"]):
                raise RuntimeError("BF16 output mismatch")
            return

        def call(enabled):
            os.environ["DEEPINFER_Q8_JOIN"] = str(enabled)
            active = begin_peak_sample()
            start = perf_counter_ns()
            out = kv.direct_read_q8_prefill(q, k, v, slabs)
            mx.eval(out)
            ms = (perf_counter_ns() - start) / 1e6
            return out, ms, mx.get_peak_memory() - active

        reference = call(0)[0].view(mx.uint16)
        mx.eval(reference)
        call(1)
        trials = []
        for rep in range(reps):
            for enabled in ((0, 1) if rep % 2 == 0 else (1, 0)):
                out, ms, peak = call(enabled)
                mismatches = mx.sum(out.view(mx.uint16) != reference).item()
                trials.append(dict(rep=rep, join=enabled, ms=ms, peak_delta_bytes=peak,
                                   bit_mismatches=mismatches))
                del out
        summary = {}
        for enabled, name in enumerate(("baseline", "join")):
            arm = [t for t in trials if t["join"] == enabled]
            summary[name] = dict(median_ms=median(t["ms"] for t in arm),
                                 max_peak_delta_bytes=max(t["peak_delta_bytes"] for t in arm))
        print(json.dumps(dict(history=length, chunk=chunk, slabs=len(slabs), seed=seed,
                              mlx=mx.__version__, summary=summary, trials=trials)), flush=True)
        if any(t["bit_mismatches"] for t in trials):
            raise RuntimeError("BF16 output mismatch; see the emitted trials")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[6140, 26909, 54909])
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--reps", type=int)
    parser.add_argument("--seed", type=int, default=606)
    parser.add_argument("--factorial", action="store_true", help="four arms and first-use K/V timing")
    parser.add_argument("--slab-tokens", type=int, default=4096, help="tokens per slab, a multiple of 64")
    args = parser.parse_args()
    if args.reps is None:
        args.reps = 12 if args.factorial else 10
    if args.slab_tokens <= 0 or args.slab_tokens % PAGE:
        parser.error("--slab-tokens must be a positive multiple of the page size")
    limit = min(65536, 16 * args.slab_tokens)
    if args.reps < 1 or args.chunk < 1 or not all(0 < n <= limit for n in args.lengths):
        parser.error("use positive reps, chunk and history, with at most 16 slabs and 65536 tokens")
    if args.factorial and (args.reps % 4 or args.chunk < 2):
        parser.error("--factorial needs a multiple of four reps and a chunk of at least two")
    mx.set_cache_limit(256 << 20)
    for length in args.lengths:
        measure(length, args.chunk, args.reps, args.seed,
                four_way=args.factorial, slab_tokens=args.slab_tokens)
