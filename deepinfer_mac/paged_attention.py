"""Page-table GQA (BF16 and packed affine Q8) for Qwen decode on Apple Silicon."""
from dataclasses import dataclass, field
from functools import lru_cache
import os
from time import perf_counter

import mlx.core as mx
import numpy as np

PAGE = 64


_PREFIX_ADDRESS = """
inline size_t prefix_offset(int page, uint token, uint kv, uint channel,
                            uint length, uint page_size, uint dim) {
    uint index = uint(-page - 2) * page_size + token;
    return (size_t(kv) * length + index) * dim + channel;
}
"""

_Q8_HELPERS = """
inline float pq8_scale(uint p) { return float(as_type<bfloat>(ushort(p & 65535u))); }
inline float pq8_bias(uint p) { return float(as_type<bfloat>(ushort(p >> 16))); }
inline float pq8_value(const device uint* packed, size_t base, uint d) {
    size_t grp = base + (d / 32) * 9;
    uint code = (packed[grp + (d % 32) / 4] >> ((d & 3u) * 8)) & 255u;
    uint params = packed[grp + 8];
    return float(code) * pq8_scale(params) + pq8_bias(params);
}
inline size_t prefix_q8_offset(int page, uint token, uint kv, uint length, uint page_size, uint words_per_head) {
    uint index = uint(-page - 2) * page_size + token;
    return (size_t(kv) * length + index) * words_per_head;
}
"""


def dequantize_q8(packed: mx.array, dim: int) -> mx.array:
    """Restore BF16 [B, Hkv, T, D] from packed affine Q8 [B, Hkv, T, D // 32 * 9]."""
    codes, scale, bias = unpack_q8(packed)
    return mx.dequantize(codes, scale, bias, group_size=Q8_GROUP, bits=8).astype(mx.bfloat16)


class QuantizedPrefixKV:
    """Immutable shared prefix stored in packed affine Q8 (43.75% smaller than BF16).

    Exposes `.q8_layer(i)` zero-copy for `PagedWave(kv_bits=8)` decode and `.layer(i)`
    on-demand single-layer BF16 dequantization so suffix forks remain compatible.
    """

    def __init__(self, length: int, qk: dict[int, mx.array], qv: dict[int, mx.array], dim: int, base=None):
        self.length = length
        self.qk = qk
        self.qv = qv
        self.dim = dim
        self.base = base

    @classmethod
    def from_seq_kv(cls, seq_kv, layers, dim: int, *, reclaim: bool = False):
        if isinstance(seq_kv, cls):
            return seq_kv
        qk, qv = {}, {}
        for i in list(layers):
            pk, pv = seq_kv.layer(i)
            ki, vi = quantize_pair(pk, pv)
            mx.eval(ki, vi)
            qk[i], qv[i] = ki, vi
            if reclaim and seq_kv.base is None:
                seq_kv.k.pop(i, None)
                seq_kv.v.pop(i, None)
        return cls(seq_kv.length, qk, qv, dim)

    def q8_layer(self, i: int):
        if self.base is None:
            return self.qk[i], self.qv[i]
        hk, hv = self.base.q8_layer(i)
        return mx.concatenate([hk, self.qk[i]], axis=2), mx.concatenate([hv, self.qv[i]], axis=2)

    def layer(self, i: int):
        qk, qv = self.q8_layer(i)
        return dequantize_q8(qk, self.dim), dequantize_q8(qv, self.dim)

    def prefix(self, length: int):
        if length == self.length:
            return self
        if self.base is not None and length <= self.base.length:
            return self.base.prefix(length)
        kept = length - (self.base.length if self.base is not None else 0)
        return QuantizedPrefixKV(
            length,
            {i: x[:, :, :kept] for i, x in self.qk.items()},
            {i: x[:, :, :kept] for i, x in self.qv.items()},
            self.dim,
            base=self.base,
        )

    def segments(self):
        if self.base is None:
            yield 0, self.length, self.qk, self.qv
        else:
            yield from self.base.segments()
            yield self.base.length, self.length, self.qk, self.qv

    def span(self, start: int, stop: int):
        parts = [
            (k, v, max(lo, start) - lo, min(hi, stop) - lo)
            for lo, hi, k, v in self.segments()
            if lo < stop and start < hi
        ]
        caches = []
        for j in range(2):
            slices = []
            for k, v, lo, hi in parts:
                cache = k if j == 0 else v
                slices.append({i: mx.contiguous(x[:, :, lo:hi]) for i, x in cache.items()})
            caches.append(
                slices[0]
                if len(slices) == 1
                else {i: mx.concatenate([s[i] for s in slices], axis=2) for i in slices[0]}
            )
        return QuantizedPrefixKV(stop - start, caches[0], caches[1], self.dim)


# ---------------------------------------------------------------------------
# Roadmap #02: Incremental 64-token Q8 page bundle with COW tail & ledger
# ---------------------------------------------------------------------------

@dataclass
class Q8PageLedger:
    """Accounting ledger tracking live pages, allocation trace, and write amplification."""

    live_pages: int = 0
    live_bytes: int = 0
    peak_pages: int = 0
    peak_bytes: int = 0
    alloc_pages: int = 0
    free_pages: int = 0
    alloc_bytes: int = 0
    written_bytes: int = 0
    cow_bytes: int = 0
    seal_copy_bytes: int = 0
    record_trace: bool = False
    trace_limit: int = 2048
    trace: list[tuple[str, int, int, int]] = field(default_factory=list)
    _next_id: int = 1

    def new_id(self) -> int:
        pid = self._next_id
        self._next_id += 1
        return pid

    def _log(self, event: str, layer: int, page_id: int, nbytes: int) -> None:
        if self.record_trace and len(self.trace) < self.trace_limit:
            self.trace.append((event, layer, page_id, nbytes))

    def on_alloc(self, layer: int, page_id: int, nbytes: int) -> None:
        self.live_pages += 1
        self.live_bytes += nbytes
        self.alloc_pages += 1
        self.alloc_bytes += nbytes
        if self.live_pages > self.peak_pages:
            self.peak_pages = self.live_pages
        if self.live_bytes > self.peak_bytes:
            self.peak_bytes = self.live_bytes
        self._log("alloc", layer, page_id, nbytes)

    def on_grow(self, layer: int, page_id: int, delta_bytes: int) -> None:
        self.live_bytes += delta_bytes
        self.alloc_bytes += delta_bytes
        if self.live_bytes > self.peak_bytes:
            self.peak_bytes = self.live_bytes
        self._log("grow", layer, page_id, delta_bytes)

    def on_write(self, layer: int, page_id: int, nbytes: int) -> None:
        self.written_bytes += nbytes
        self._log("write", layer, page_id, nbytes)

    def on_cow(self, layer: int, page_id: int, nbytes: int) -> None:
        self.cow_bytes += nbytes
        self._log("cow", layer, page_id, nbytes)

    def on_seal_copy(self, layer: int, page_id: int, nbytes: int) -> None:
        self.seal_copy_bytes += nbytes
        self._log("seal", layer, page_id, nbytes)

    def on_free(self, layer: int, page_id: int, nbytes: int) -> None:
        self.live_pages -= 1
        self.live_bytes -= nbytes
        self.free_pages += 1
        self._log("free", layer, page_id, nbytes)

    def snapshot(self) -> dict[str, int]:
        return {
            "live_pages": self.live_pages,
            "live_bytes": self.live_bytes,
            "peak_pages": self.peak_pages,
            "peak_bytes": self.peak_bytes,
            "alloc_pages": self.alloc_pages,
            "free_pages": self.free_pages,
            "alloc_bytes": self.alloc_bytes,
            "written_bytes": self.written_bytes,
            "cow_bytes": self.cow_bytes,
            "seal_copy_bytes": self.seal_copy_bytes,
        }


class _Q8Page:
    """Single 64-token packed affine Q8 KV page with refcounted COW support."""

    __slots__ = (
        "page_id",
        "layer",
        "filled",
        "sealed",
        "refcount",
        "_k",
        "_v",
        "_segs_k",
        "_segs_v",
        "nbytes",
    )

    def __init__(self, page_id: int, layer: int, k: mx.array, v: mx.array, *, sealed: bool):
        self.page_id = page_id
        self.layer = layer
        self.filled = int(k.shape[2])
        self.sealed = sealed
        self.refcount = 1
        if sealed:
            self._k = k
            self._v = v
            self._segs_k = None
            self._segs_v = None
        else:
            self._k = None
            self._v = None
            self._segs_k = [k]
            self._segs_v = [v]
        self.nbytes = int(k.nbytes + v.nbytes)

    def append_private(self, k: mx.array, v: mx.array, ledger: Q8PageLedger) -> None:
        """Append directly into an exclusive unsealed tail page without full-pool copies."""
        if self.sealed or self.refcount != 1:
            raise RuntimeError("Cannot mutate a sealed or shared Q8 page")
        added = int(k.shape[2])
        if self.filled + added > PAGE:
            raise ValueError(f"Q8 page overflow: {self.filled} + {added} > {PAGE}")
        delta = int(k.nbytes + v.nbytes)
        self._segs_k.append(k)
        self._segs_v.append(v)
        self._k = None
        self._v = None
        self.filled += added
        self.nbytes += delta
        ledger.on_grow(self.layer, self.page_id, delta)
        if self.filled == PAGE:
            self.seal(ledger)

    def seal(self, ledger: Q8PageLedger) -> None:
        """Compact a full 64-token tail page once into an immutable contiguous tensor pair."""
        if self.sealed:
            return
        if len(self._segs_k) == 1:
            self._k = self._segs_k[0]
            self._v = self._segs_v[0]
        else:
            self._k = mx.concatenate(self._segs_k, axis=2)
            self._v = mx.concatenate(self._segs_v, axis=2)
            ledger.on_seal_copy(self.layer, self.page_id, int(self._k.nbytes + self._v.nbytes))
        self._segs_k = None
        self._segs_v = None
        self.sealed = True

    def tensors(self, stop: int | None = None) -> tuple[mx.array, mx.array]:
        """Return contiguous `[1, Hkv, T, W]` views up to `stop` (default: `filled`)."""
        if self._k is None:
            if len(self._segs_k) == 1:
                self._k = self._segs_k[0]
                self._v = self._segs_v[0]
            else:
                self._k = mx.concatenate(self._segs_k, axis=2)
                self._v = mx.concatenate(self._segs_v, axis=2)
        if stop is not None and stop < self.filled:
            return self._k[:, :, :stop], self._v[:, :, :stop]
        return self._k, self._v

    def release_storage(self) -> None:
        self._k = None
        self._v = None
        self._segs_k = None
        self._segs_v = None


class PagedQ8PrefixKV:
    """Incremental 64-token packed affine Q8 prefix KV cache with COW tail & zero-leak accounting.

    Compatible with `QuantizedPrefixKV` (`length`, `dim`, `base`, `q8_layer(i)`, `layer(i)`,
    `prefix(n)`, `segments()`, `span(lo, hi)`) plus incremental `append_layer`, `commit`,
    `fork`, `release`, and `q8_slab_chunks` for direct-read Metal prefill (#06).
    """

    def __init__(
        self,
        dim: int,
        *,
        length: int = 0,
        pages_k_v: dict[int, list[_Q8Page]] | None = None,
        ledger: Q8PageLedger | None = None,
        slab_tokens: int = 4096,
    ):
        self.dim = dim
        self.length = length
        self.base = None
        self.ledger = ledger if ledger is not None else Q8PageLedger()
        self.slab_tokens = max(PAGE, (slab_tokens // PAGE) * PAGE)
        self._pages: dict[int, list[_Q8Page]] = pages_k_v if pages_k_v is not None else {}
        self._slab_cache: dict[int, tuple[int, list[tuple[mx.array, mx.array]]]] = {}
        self._full_cache: dict[int, tuple[int, mx.array, mx.array]] = {}
        self._released = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.release()

    def _invalidate(self, layer: int) -> None:
        self._slab_cache.pop(layer, None)
        self._full_cache.pop(layer, None)

    def page_count(self, layer: int | None = None) -> int:
        if layer is not None:
            return len(self._pages.get(layer, ()))
        return sum(len(plist) for plist in self._pages.values())

    def append_q8_layer(self, layer: int, nk: mx.array, nv: mx.array, *, eval_new: bool = False) -> None:
        """Append pre-quantized `[1, Hkv, T, W]` uint32 K/V to `layer`.

        Does NOT update `self.length`; call `commit(new_length)` after all layers succeed.
        Shared tail pages are copied on write (COW); sealed full pages are never mutated.
        """
        if self._released:
            raise RuntimeError("Cannot append to a released PagedQ8PrefixKV")
        total = int(nk.shape[2])
        if total == 0:
            return
        if eval_new:
            mx.eval(nk, nv)
        plist = self._pages.setdefault(layer, [])
        visible = self.length
        full_before = visible // PAGE
        tail_vis = visible % PAGE
        needed_pages = (visible + PAGE - 1) // PAGE if visible > 0 else 0
        while len(plist) > needed_pages:
            old = plist.pop()
            old.refcount -= 1
            if old.refcount == 0:
                nbytes = old.nbytes
                old.release_storage()
                self.ledger.on_free(layer, old.page_id, nbytes)

        offset = 0
        if tail_vis > 0:
            tail = plist[full_before]
            take = min(PAGE - tail_vis, total)
            if take == total:
                sk, sv = nk, nv
            else:
                sk = mx.contiguous(nk[:, :, offset:offset + take])
                sv = mx.contiguous(nv[:, :, offset:offset + take])
            if tail.refcount == 1 and not tail.sealed and tail.filled == tail_vis:
                tail.append_private(sk, sv, self.ledger)
                self.ledger.on_write(layer, tail.page_id, int(sk.nbytes + sv.nbytes))
            else:
                ck, cv = tail.tensors(stop=tail_vis)
                cow_k = mx.contiguous(ck)
                cow_v = mx.contiguous(cv)
                cow_bytes = int(cow_k.nbytes + cow_v.nbytes)
                tail.refcount -= 1
                if tail.refcount == 0:
                    old_bytes = tail.nbytes
                    tail.release_storage()
                    self.ledger.on_free(layer, tail.page_id, old_bytes)
                pid = self.ledger.new_id()
                new_tail = _Q8Page(pid, layer, cow_k, cow_v, sealed=False)
                self.ledger.on_alloc(layer, pid, new_tail.nbytes)
                self.ledger.on_cow(layer, pid, cow_bytes)
                new_tail.append_private(sk, sv, self.ledger)
                self.ledger.on_write(layer, pid, int(sk.nbytes + sv.nbytes))
                plist[full_before] = new_tail
            offset += take

        while offset < total:
            take = min(PAGE, total - offset)
            if offset == 0 and take == total:
                sk, sv = nk, nv
            else:
                sk = mx.contiguous(nk[:, :, offset:offset + take])
                sv = mx.contiguous(nv[:, :, offset:offset + take])
            pid = self.ledger.new_id()
            page = _Q8Page(pid, layer, sk, sv, sealed=(take == PAGE))
            self.ledger.on_alloc(layer, pid, page.nbytes)
            self.ledger.on_write(layer, pid, page.nbytes)
            plist.append(page)
            offset += take

        self._invalidate(layer)

    def append_bf16_layer(self, layer: int, key: mx.array, value: mx.array, *, eval_new: bool = False):
        """Quantize a BF16 `[1, Hkv, T, D]` chunk once and append into 64-token Q8 pages."""
        nk, nv = quantize_pair(key, value)
        self.append_q8_layer(layer, nk, nv, eval_new=eval_new)
        return nk, nv

    def commit(self, new_length: int) -> None:
        """Atomically publish the new visible token length after all layers finish appending."""
        if self._released:
            raise RuntimeError("Cannot commit a released PagedQ8PrefixKV")
        if new_length < self.length:
            raise ValueError(f"commit cannot shrink visible length ({new_length} < {self.length})")
        self.length = new_length

    def fork(self) -> "PagedQ8PrefixKV":
        """Create an independent view sharing all existing pages (COW on tail append)."""
        if self._released:
            raise RuntimeError("Cannot fork a released PagedQ8PrefixKV")
        copied: dict[int, list[_Q8Page]] = {}
        needed = (self.length + PAGE - 1) // PAGE if self.length > 0 else 0
        for layer, plist in self._pages.items():
            sub = plist[:needed]
            for page in sub:
                page.refcount += 1
            copied[layer] = list(sub)
        return PagedQ8PrefixKV(
            self.dim,
            length=self.length,
            pages_k_v=copied,
            ledger=self.ledger,
            slab_tokens=self.slab_tokens,
        )

    def prefix(self, length: int) -> "PagedQ8PrefixKV":
        """Return a refcounted view truncated to `length` tokens without mutating pages."""
        if length == self.length:
            return self.fork()
        if length < 0 or length > self.length:
            raise ValueError(f"Invalid prefix length {length} for cache length {self.length}")
        copied: dict[int, list[_Q8Page]] = {}
        needed = (length + PAGE - 1) // PAGE if length > 0 else 0
        for layer, plist in self._pages.items():
            sub = plist[:needed]
            for page in sub:
                page.refcount += 1
            copied[layer] = list(sub)
        return PagedQ8PrefixKV(
            self.dim,
            length=length,
            pages_k_v=copied,
            ledger=self.ledger,
            slab_tokens=self.slab_tokens,
        )

    def release(self) -> None:
        """Idempotently release all page references; frees storage when refcount hits zero."""
        if self._released:
            return
        self._released = True
        for layer, plist in self._pages.items():
            for page in plist:
                page.refcount -= 1
                if page.refcount == 0:
                    nbytes = page.nbytes
                    page.release_storage()
                    self.ledger.on_free(layer, page.page_id, nbytes)
        self._pages.clear()
        self._slab_cache.clear()
        self._full_cache.clear()
        self.length = 0

    def cancel(self) -> None:
        """Alias for `release()` used on cancelled prefill/decode requests."""
        self.release()

    def _collect_slices(self, layer: int, start: int = 0, stop: int | None = None) -> tuple[list[mx.array], list[mx.array]]:
        end = self.length if stop is None else min(stop, self.length)
        if start >= end:
            return [], []
        plist = self._pages[layer]
        ks, vs = [], []
        p_lo = start // PAGE
        p_hi = (end + PAGE - 1) // PAGE
        for p in range(p_lo, p_hi):
            page = plist[p]
            base_pos = p * PAGE
            lo = max(0, start - base_pos)
            hi = min(page.filled, end - base_pos)
            pk, pv = page.tensors(stop=hi)
            if lo > 0:
                pk = pk[:, :, lo:]
                pv = pv[:, :, lo:]
            ks.append(pk)
            vs.append(pv)
        return ks, vs

    def q8_slab_chunks(self, layer: int, *, max_tokens: int | None = None) -> list[tuple[mx.array, mx.array]]:
        """Group consecutive 64-token pages into cached immutable slabs for direct-read prefill (#06)."""
        if self.length == 0 or layer not in self._pages:
            return []
        cached = self._slab_cache.get(layer)
        if cached is not None and cached[0] == self.length and max_tokens is None:
            return cached[1]
        slab_cap = self.slab_tokens if max_tokens is None else max(PAGE, (max_tokens // PAGE) * PAGE)
        pages_per_slab = slab_cap // PAGE
        plist = self._pages[layer]
        needed = (self.length + PAGE - 1) // PAGE
        slabs: list[tuple[mx.array, mx.array]] = []
        for s_lo in range(0, needed, pages_per_slab):
            s_hi = min(needed, s_lo + pages_per_slab)
            ks, vs = [], []
            for p in range(s_lo, s_hi):
                base_pos = p * PAGE
                vis = min(PAGE, self.length - base_pos)
                pk, pv = plist[p].tensors(stop=vis)
                ks.append(pk)
                vs.append(pv)
            sk = ks[0] if len(ks) == 1 else mx.concatenate(ks, axis=2)
            sv = vs[0] if len(vs) == 1 else mx.concatenate(vs, axis=2)
            slabs.append((sk, sv))
        if max_tokens is None:
            self._slab_cache[layer] = (self.length, slabs)
        return slabs

    def q8_layer(self, i: int) -> tuple[mx.array, mx.array]:
        cached = self._full_cache.get(i)
        if cached is not None and cached[0] == self.length:
            return cached[1], cached[2]
        ks, vs = self._collect_slices(i, 0, self.length)
        if not ks:
            raise KeyError(f"Layer {i} has no visible tokens")
        qk = ks[0] if len(ks) == 1 else mx.concatenate(ks, axis=2)
        qv = vs[0] if len(vs) == 1 else mx.concatenate(vs, axis=2)
        self._full_cache[i] = (self.length, qk, qv)
        return qk, qv

    def layer(self, i: int) -> tuple[mx.array, mx.array]:
        qk, qv = self.q8_layer(i)
        return dequantize_q8(qk, self.dim), dequantize_q8(qv, self.dim)

    def segments(self):
        qk = {i: self.q8_layer(i)[0] for i in self._pages}
        qv = {i: self.q8_layer(i)[1] for i in self._pages}
        yield 0, self.length, qk, qv

    def span(self, start: int, stop: int) -> QuantizedPrefixKV:
        qk, qv = {}, {}
        for i in self._pages:
            ks, vs = self._collect_slices(i, start, stop)
            qk[i] = mx.contiguous(ks[0] if len(ks) == 1 else mx.concatenate(ks, axis=2))
            qv[i] = mx.contiguous(vs[0] if len(vs) == 1 else mx.concatenate(vs, axis=2))
        return QuantizedPrefixKV(stop - start, qk, qv, self.dim)

    @property
    def nbytes(self) -> int:
        total = 0
        for plist in self._pages.values():
            for page in plist:
                total += page.nbytes
        return total

    def stats(self) -> dict[str, int]:
        snap = self.ledger.snapshot()
        snap["view_length"] = self.length
        snap["view_pages"] = self.page_count()
        return snap


@lru_cache(maxsize=2)
def _attention(borrowed=False):
    return mx.fast.metal_kernel(
        name=f"qwen_paged_gqa_{int(borrowed)}",
        input_names=["query", "keys", "values", "pages", "positions"]
                    + (["prefix_keys", "prefix_values"] if borrowed else []),
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _PREFIX_ADDRESS,
        source="""
            uint row = threadgroup_position_in_grid.z;
            uint h = threadgroup_position_in_grid.y;
            uint part = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint kv = h / (HEADS / KV_HEADS);
            constexpr uint N = DIM / 32;
            uint q0 = (row * HEADS + h) * DIM + lane * N;
            float q[N], acc[N] = {};
            for (uint j = 0; j < N; ++j) q[j] = float(query[q0+j]);
            float peak = -INFINITY, mass = 0;
            for (uint p = part; p <= uint(positions[row]) / PAGE_SIZE; p += PARTS) {
                int page = pages[row * pages_shape[1] + p];
                uint count = min(uint(PAGE_SIZE), uint(positions[row])+1 - p*PAGE_SIZE);
                for (uint t = sg; t < count; t += 8) {
                    size_t offset = (((size_t(page)*PAGE_SIZE+t)*KV_HEADS+kv)*DIM) + lane*N;
                    const device bfloat* read_k = keys;
                    const device bfloat* read_v = values;
                    #if BORROWED
                    if (page < 0) {
                        offset = prefix_offset(page, t, kv, lane*N, prefix_keys_shape[2], PAGE_SIZE, DIM);
                        read_k = prefix_keys;
                        read_v = prefix_values;
                    }
                    #endif
                    float dotp = 0;
                    for (uint j = 0; j < N; ++j) dotp += q[j] * float(read_k[offset+j]);
                    float score = simd_sum(dotp) * rsqrt(float(DIM));
                    float top = max(peak, score);
                    float old = exp(peak-top), weight = exp(score-top);
                    for (uint j = 0; j < N; ++j)
                        acc[j] = acc[j]*old + weight*float(read_v[offset+j]);
                    mass = mass*old + weight;
                    peak = top;
                }
            }
            threadgroup float sums[8][DIM];
            threadgroup float peaks[8], masses[8];
            if (!lane) { peaks[sg] = peak; masses[sg] = mass; }
            for (uint j = 0; j < N; ++j) sums[sg][lane*N+j] = acc[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                float top = peaks[0];
                for (uint i = 1; i < 8; ++i) top = max(top, peaks[i]);
                float total = 0, denom = 0;
                for (uint i = 0; i < 8; ++i) {
                    float factor = masses[i] > 0 ? exp(peaks[i]-top) : 0;
                    total += sums[i][tid]*factor;
                    denom += masses[i]*factor;
                }
                uint dst = (row * HEADS + h) * PARTS + part;
                result[dst*DIM+tid] = OUT(denom > 0 ? total / denom : 0);
                if (!tid) lse[dst] = denom > 0 ? top + log(denom) : -INFINITY;
            }
        """)


@lru_cache(maxsize=4)
def _grouped_attention_direct_8to1(borrowed=False, direct=False):
    """PR #19: 8:1 BF16 grouped GQA with staged 32x128 tiles or direct page reads (skip 16 KiB TG + 2 barriers)."""
    return mx.fast.metal_kernel(
        name=f"qwen_paged_gqa_8to1_{int(borrowed)}_{int(direct)}",
        input_names=["query", "keys", "values", "pages", "positions"]
                    + (["prefix_keys", "prefix_values"] if borrowed else []),
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n#define DIRECT {int(direct)}\n" + _PREFIX_ADDRESS,
        source="""
            uint row = threadgroup_position_in_grid.z, kv = threadgroup_position_in_grid.y;
            uint part = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint h = kv * GROUP + sg;
            constexpr uint N = DIM / 32;
            #if !DIRECT
            threadgroup bfloat k_tile[TILE * DIM], v_tile[TILE * DIM];
            #endif
            float q[N], acc[N] = {};
            for (uint j = 0; j < N; ++j) q[j] = float(query[(row * HEADS + h) * DIM + lane * N + j]);
            float peak = -INFINITY, mass = 0;
            for (uint p = part; p <= uint(positions[row]) / PAGE_SIZE; p += PARTS) {
                int page = pages[row * pages_shape[1] + p];
                uint count = min(uint(PAGE_SIZE), uint(positions[row]) + 1 - p * PAGE_SIZE);
                for (uint base = 0; base < count; base += TILE) {
                    uint n = min(uint(TILE), count - base);
                    #if DIRECT
                    // Prefix rows are [kv, token, dim], arena rows are [token, kv, dim].
                    const device bfloat *k_tile, *v_tile;
                    uint stride;
                    #if BORROWED
                    if (page < 0) {
                        size_t off = prefix_offset(page, base, kv, 0, prefix_keys_shape[2], PAGE_SIZE, DIM);
                        k_tile = prefix_keys + off;
                        v_tile = prefix_values + off;
                        stride = DIM;
                    } else
                    #endif
                    {
                        size_t off = ((size_t(page) * PAGE_SIZE + base) * KV_HEADS + kv) * DIM;
                        k_tile = keys + off;
                        v_tile = values + off;
                        stride = KV_HEADS * DIM;
                    }
                    #else
                    constexpr uint stride = DIM;
                    for (uint i = tid; i < n * DIM; i += GROUP * 32) {
                        size_t offset = ((size_t(page) * PAGE_SIZE + base + i / DIM) * KV_HEADS + kv) * DIM + i % DIM;
                        const device bfloat* read_k = keys;
                        const device bfloat* read_v = values;
                        #if BORROWED
                        if (page < 0) {
                            offset = prefix_offset(page, base + i / DIM, kv, i % DIM, prefix_keys_shape[2], PAGE_SIZE, DIM);
                            read_k = prefix_keys;
                            read_v = prefix_values;
                        }
                        #endif
                        k_tile[i] = read_k[offset];
                        v_tile[i] = read_v[offset];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #endif
                    for (uint i = 0; i < n; ++i) {
                        uint off = i * stride + lane * N;
                        float dotp = 0;
                        for (uint j = 0; j < N; ++j) dotp += q[j] * float(k_tile[off + j]);
                        float score = simd_sum(dotp) * rsqrt(float(DIM));
                        float top = max(peak, score);
                        float old = exp(peak - top), weight = exp(score - top);
                        for (uint j = 0; j < N; ++j)
                            acc[j] = acc[j] * old + weight * float(v_tile[off + j]);
                        mass = mass * old + weight;
                        peak = top;
                    }
                    #if !DIRECT
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #endif
                }
            }
            uint dst = (row * HEADS + h) * PARTS + part;
            if (mass > 0) {
                for (uint j = 0; j < N; ++j) result[dst * DIM + lane * N + j] = OUT(acc[j] / mass);
                if (!lane) lse[dst] = peak + log(mass);
            } else {
                for (uint j = 0; j < N; ++j) result[dst * DIM + lane * N + j] = OUT(0);
                if (!lane) lse[dst] = -INFINITY;
            }
        """,
    )


@lru_cache(maxsize=2)
def _grouped_attention(borrowed=False):
    """Register-grouped multi-head BF16 GQA: load each KV vector once per simdgroup and
    update all QGROUP query heads in registers without inner threadgroup barriers."""
    return mx.fast.metal_kernel(
        name=f"qwen_paged_gqa_reggroup_{int(borrowed)}",
        input_names=["query", "keys", "values", "pages", "positions"]
                    + (["prefix_keys", "prefix_values"] if borrowed else []),
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _PREFIX_ADDRESS,
        source="""
            uint row = threadgroup_position_in_grid.z;
            uint base_h = threadgroup_position_in_grid.y * QGROUP;
            uint part = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint kv = base_h / (HEADS / KV_HEADS);
            constexpr uint N = DIM / 32;
            float qr[QGROUP][N], acc[QGROUP][N] = {};
            float peak[QGROUP], mass[QGROUP] = {};
            for (uint g = 0; g < QGROUP; ++g) {
                peak[g] = -INFINITY;
                uint q0 = (row * HEADS + base_h + g) * DIM + lane * N;
                for (uint j = 0; j < N; ++j) qr[g][j] = float(query[q0 + j]);
            }
            for (uint p = part; p <= uint(positions[row]) / PAGE_SIZE; p += PARTS) {
                int page = pages[row * pages_shape[1] + p];
                uint count = min(uint(PAGE_SIZE), uint(positions[row]) + 1 - p * PAGE_SIZE);
                for (uint t = sg; t < count; t += SIMDS) {
                    size_t offset = (((size_t(page) * PAGE_SIZE + t) * KV_HEADS + kv) * DIM) + lane * N;
                    const device bfloat* read_k = keys;
                    const device bfloat* read_v = values;
                    #if BORROWED
                    if (page < 0) {
                        offset = prefix_offset(page, t, kv, lane * N, prefix_keys_shape[2], PAGE_SIZE, DIM);
                        read_k = prefix_keys;
                        read_v = prefix_values;
                    }
                    #endif
                    float key[N], val[N];
                    for (uint j = 0; j < N; ++j) {
                        key[j] = float(read_k[offset + j]);
                        val[j] = float(read_v[offset + j]);
                    }
                    for (uint g = 0; g < QGROUP; ++g) {
                        float dotp = 0;
                        for (uint j = 0; j < N; ++j) dotp += qr[g][j] * key[j];
                        float score = simd_sum(dotp) * rsqrt(float(DIM));
                        if (score > peak[g]) {
                            float decay = fast::exp(peak[g] - score);
                            for (uint j = 0; j < N; ++j) acc[g][j] = acc[g][j] * decay + val[j];
                            mass[g] = mass[g] * decay + 1.0f;
                            peak[g] = score;
                        } else {
                            float weight = fast::exp(score - peak[g]);
                            for (uint j = 0; j < N; ++j) acc[g][j] += weight * val[j];
                            mass[g] += weight;
                        }
                    }
                }
            }
            threadgroup float sums[QGROUP][SIMDS][DIM];
            threadgroup float peaks[QGROUP][SIMDS], masses[QGROUP][SIMDS];
            for (uint g = 0; g < QGROUP; ++g) {
                if (!lane) { peaks[g][sg] = peak[g]; masses[g][sg] = mass[g]; }
                for (uint j = 0; j < N; ++j) sums[g][sg][lane * N + j] = acc[g][j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                for (uint g = 0; g < QGROUP; ++g) {
                    float top = peaks[g][0];
                    for (uint i = 1; i < SIMDS; ++i) top = max(top, peaks[g][i]);
                    float total = 0.0f, denom = 0.0f;
                    for (uint i = 0; i < SIMDS; ++i) {
                        float factor = masses[g][i] > 0 ? fast::exp(peaks[g][i] - top) : 0.0f;
                        total += sums[g][i][tid] * factor;
                        denom += masses[g][i] * factor;
                    }
                    size_t dst = (size_t(row) * HEADS + base_h + g) * PARTS + part;
                    result[dst * DIM + tid] = OUT(denom > 0 ? total / denom : 0.0f);
                    if (!tid) lse[dst] = denom > 0 ? top + log(denom) : -INFINITY;
                }
            }
        """)


@lru_cache(maxsize=2)
def _paged_q8_attention(borrowed=False):
    """Register-grouped multi-head Paged-Q8 GQA over page tables and negative borrowed Q8 prefix pages."""
    return mx.fast.metal_kernel(
        name=f"qwen_paged_q8_gqa_{int(borrowed)}",
        input_names=["query", "keys", "values", "pages", "positions"]
                    + (["prefix_keys", "prefix_values"] if borrowed else []),
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _Q8_HELPERS,
        source="""
            uint row = threadgroup_position_in_grid.z;
            uint base_h = threadgroup_position_in_grid.y * QGROUP;
            uint part = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint kv = base_h / (HEADS / KV_HEADS);
            constexpr uint N = DIM / 32;
            constexpr uint WORDS_PER_HEAD = (DIM / 32) * 9;
            float qr[QGROUP][N], acc[QGROUP][N] = {};
            float peak[QGROUP], mass[QGROUP] = {};
            for (uint g = 0; g < QGROUP; ++g) {
                peak[g] = -INFINITY;
                uint q0 = (row * HEADS + base_h + g) * DIM + lane * N;
                for (uint j = 0; j < N; ++j) qr[g][j] = float(query[q0 + j]);
            }
            uint row_base = row * pages_shape[1];
            uint max_p = uint(positions[row]) / PAGE_SIZE;
            uint total_tok = uint(positions[row]) + 1;
            uint grp_off = (lane >> 3) * 9;
            uint sub = lane & 7;
            for (uint p = part; p <= max_p; p += PARTS) {
                int page = pages[row_base + p];
                uint count = min(uint(PAGE_SIZE), total_tok - p * PAGE_SIZE);
                for (uint t = sg; t < count; t += SIMDS) {
                    size_t word = ((size_t(page) * PAGE_SIZE + t) * KV_HEADS + kv) * WORDS_PER_HEAD;
                    const device uint* rk = keys;
                    const device uint* rv = values;
                    #if BORROWED
                    if (page < 0) {
                        word = prefix_q8_offset(page, t, kv, prefix_keys_shape[2], PAGE_SIZE, WORDS_PER_HEAD);
                        rk = prefix_keys;
                        rv = prefix_values;
                    }
                    #endif
                    if (DIM == 128) {
                        size_t grp = word + grp_off;
                        uchar4 ck = as_type<uchar4>(rk[grp + sub]);
                        uint mk = rk[grp + 8];
                        float sk = pq8_scale(mk), bk = pq8_bias(mk);
                        float4 kv4 = fma(float4(ck), sk, bk);
                        float scores[QGROUP];
                        for (uint g = 0; g < QGROUP; ++g) {
                            float dotp = dot(float4(qr[g][0], qr[g][1], qr[g][2], qr[g][3]), kv4);
                            scores[g] = simd_sum(dotp) * rsqrt(float(DIM));
                        }
                        uchar4 cv = as_type<uchar4>(rv[grp + sub]);
                        uint mv = rv[grp + 8];
                        float sv = pq8_scale(mv), bv = pq8_bias(mv);
                        float4 vv4 = fma(float4(cv), sv, bv);
                        for (uint g = 0; g < QGROUP; ++g) {
                            float score = scores[g];
                            if (score > peak[g]) {
                                float decay = fast::exp(peak[g] - score);
                                for (uint j = 0; j < N; ++j) acc[g][j] = fma(acc[g][j], decay, vv4[j]);
                                mass[g] = fma(mass[g], decay, 1.0f);
                                peak[g] = score;
                            } else {
                                float weight = fast::exp(score - peak[g]);
                                for (uint j = 0; j < N; ++j) acc[g][j] = fma(weight, vv4[j], acc[g][j]);
                                mass[g] += weight;
                            }
                        }
                    } else {
                        float key[N], val[N];
                        for (uint j = 0; j < N; ++j) {
                            uint d = lane * N + j;
                            key[j] = pq8_value(rk, word, d);
                            val[j] = pq8_value(rv, word, d);
                        }
                        for (uint g = 0; g < QGROUP; ++g) {
                            float dotp = 0;
                            for (uint j = 0; j < N; ++j) dotp += qr[g][j] * key[j];
                            float score = simd_sum(dotp) * rsqrt(float(DIM));
                            if (score > peak[g]) {
                                float decay = fast::exp(peak[g] - score);
                                for (uint j = 0; j < N; ++j) acc[g][j] = acc[g][j] * decay + val[j];
                                mass[g] = mass[g] * decay + 1.0f;
                                peak[g] = score;
                            } else {
                                float weight = fast::exp(score - peak[g]);
                                for (uint j = 0; j < N; ++j) acc[g][j] += weight * val[j];
                                mass[g] += weight;
                            }
                        }
                    }
                }
            }
            threadgroup float sums[QGROUP][SIMDS][DIM];
            threadgroup float peaks[QGROUP][SIMDS], masses[QGROUP][SIMDS];
            for (uint g = 0; g < QGROUP; ++g) {
                if (!lane) { peaks[g][sg] = peak[g]; masses[g][sg] = mass[g]; }
                for (uint j = 0; j < N; ++j) sums[g][sg][lane * N + j] = acc[g][j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                for (uint g = 0; g < QGROUP; ++g) {
                    float top = peaks[g][0];
                    for (uint i = 1; i < SIMDS; ++i) top = max(top, peaks[g][i]);
                    float total = 0.0f, denom = 0.0f;
                    for (uint i = 0; i < SIMDS; ++i) {
                        float factor = masses[g][i] > 0 ? fast::exp(peaks[g][i] - top) : 0.0f;
                        total += sums[g][i][tid] * factor;
                        denom += masses[g][i] * factor;
                    }
                    size_t dst = (size_t(row) * HEADS + base_h + g) * PARTS + part;
                    result[dst * DIM + tid] = OUT(denom > 0 ? total / denom : 0.0f);
                    if (!tid) lse[dst] = denom > 0 ? top + log(denom) : -INFINITY;
                }
            }
        """)


@lru_cache(maxsize=2)
def _paired_q8_attention(borrowed=False):
    """Load two strided Q8 tokens per SIMD group for 128-channel paged decode."""
    return mx.fast.metal_kernel(
        name=f"qwen_paged_q8_paired_{int(borrowed)}",
        input_names=["query", "keys", "values", "pages", "positions"]
                    + (["prefix_keys", "prefix_values"] if borrowed else []),
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _Q8_HELPERS + """
// The 128-channel path keeps four channels per lane. Two independent sets
// of packed reads feed the same ordered online softmax.
inline uint4 pq8_words(const device uint* k, const device uint* v, size_t grp, uint sub) {
    return uint4(k[grp + sub], k[grp + 8], v[grp + sub], v[grp + 8]);
}

template <uint G>
inline void pq8_step(uint4 words, thread const float (*q)[4], thread float (*acc)[4],
                     thread float* peak, thread float* mass) {
    float4 k = fma(float4(as_type<uchar4>(words.x)), pq8_scale(words.y), pq8_bias(words.y));
    float scores[G];
    for (uint g = 0; g < G; ++g) {
        float dotp = dot(float4(q[g][0], q[g][1], q[g][2], q[g][3]), k);
        scores[g] = simd_sum(dotp) * rsqrt(128.0f);
    }
    float4 v = fma(float4(as_type<uchar4>(words.z)), pq8_scale(words.w), pq8_bias(words.w));
    for (uint g = 0; g < G; ++g) {
        float score = scores[g];
        bool rises = score > peak[g];
        // Only the smaller contribution is rescaled. Both cases use
        // exp(min(score, peak) - max(score, peak)) and the same FMA order.
        float factor = fast::exp(-abs(score - peak[g]));
        peak[g] = max(peak[g], score);
        for (uint j = 0; j < 4; ++j) {
            float sum = acc[g][j];
            acc[g][j] = rises ? fma(sum, factor, v[j]) : fma(v[j], factor, sum);
        }
        mass[g] = rises ? fma(mass[g], factor, 1.0f) : mass[g] + factor;
    }
}
""",
        source="""
            static_assert(DIM == 128 && QGROUP <= SIMDS, "four channels per lane, one SIMD group per head");
            uint row = threadgroup_position_in_grid.z;
            uint base_h = threadgroup_position_in_grid.y * QGROUP;
            uint part = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint kv = base_h / (HEADS / KV_HEADS);
            constexpr uint N = DIM / 32;
            constexpr uint WORDS_PER_HEAD = (DIM / 32) * 9;
            float qr[QGROUP][N], acc[QGROUP][N] = {};
            float peak[QGROUP], mass[QGROUP] = {};
            for (uint g = 0; g < QGROUP; ++g) {
                peak[g] = -INFINITY;
                uint q0 = (row * HEADS + base_h + g) * DIM + lane * N;
                for (uint j = 0; j < N; ++j) qr[g][j] = float(query[q0 + j]);
            }
            uint row_base = row * pages_shape[1];
            uint max_p = uint(positions[row]) / PAGE_SIZE;
            uint total_tok = uint(positions[row]) + 1;
            uint grp_off = (lane >> 3) * 9;
            uint sub = lane & 7;
            for (uint p = part; p <= max_p; p += PARTS) {
                int page = pages[row_base + p];
                uint count = min(uint(PAGE_SIZE), total_tok - p * PAGE_SIZE);
                const device uint* rk = keys;
                const device uint* rv = values;
                size_t stride = KV_HEADS * WORDS_PER_HEAD;
                size_t offset = size_t(page) * PAGE_SIZE * stride + kv * WORDS_PER_HEAD;
                #if BORROWED
                if (page < 0) {
                    // Borrowed prefixes are head-major. The arena is token-major.
                    offset = prefix_q8_offset(page, 0, kv, prefix_keys_shape[2], PAGE_SIZE, WORDS_PER_HEAD);
                    rk = prefix_keys;
                    rv = prefix_values;
                    stride = WORDS_PER_HEAD;
                }
                #endif
                // Keep this lane's token order. The two loads are independent.
                size_t grp = offset + grp_off + sg * stride;
                size_t jump = SIMDS * stride;
                uint t = sg;
                for (; t + SIMDS < count; t += 2 * SIMDS) {
                    uint4 a = pq8_words(rk, rv, grp, sub);
                    uint4 b = pq8_words(rk, rv, grp + jump, sub);
                    grp += 2 * jump;
                    pq8_step<QGROUP>(a, qr, acc, peak, mass);
                    pq8_step<QGROUP>(b, qr, acc, peak, mass);
                }
                // A final short page may have an unpaired token for this SIMD group.
                if (t < count) {
                    pq8_step<QGROUP>(pq8_words(rk, rv, grp, sub), qr, acc, peak, mass);
                }
            }
            threadgroup float4 sums[QGROUP][SIMDS][32];
            threadgroup float peaks[QGROUP][SIMDS], masses[QGROUP][SIMDS];
            for (uint g = 0; g < QGROUP; ++g) {
                if (!lane) { peaks[g][sg] = peak[g]; masses[g][sg] = mass[g]; }
                sums[g][sg][lane] = float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Reduce one head per SIMD group, in the original partition order.
            if (sg < QGROUP) {
                uint g = sg;
                float top = peaks[g][0];
                for (uint i = 1; i < SIMDS; ++i) top = max(top, peaks[g][i]);
                float4 total = 0.0f;
                float denom = 0.0f;
                for (uint i = 0; i < SIMDS; ++i) {
                    float factor = masses[g][i] > 0 ? fast::exp(peaks[g][i] - top) : 0.0f;
                    total += sums[g][i][lane] * factor;
                    denom += masses[g][i] * factor;
                }
                size_t dst = (size_t(row) * HEADS + base_h + g) * PARTS + part;
                for (uint j = 0; j < N; ++j)
                    result[dst * DIM + lane * N + j] = OUT(denom > 0 ? total[j] / denom : 0.0f);
                if (!lane) lse[dst] = denom > 0 ? top + log(denom) : -INFINITY;
            }
        """)


@lru_cache(maxsize=1)
def _merge_parts():
    """One SIMD group per 32 output channels; no expanded weighted tensor."""
    return mx.fast.metal_kernel(
        name="qwen_merge_parts",
        input_names=["partial", "lse"],
        output_names=["result"],
        source="""
            uint row = threadgroup_position_in_grid.y;
            uint d = thread_position_in_threadgroup.x;
            uint lane = d & 31;
            float z = lane < PARTS ? lse[row*PARTS+lane] : -INFINITY;
            float weight = exp(z - simd_max(z));
            weight /= simd_sum(weight);
            float acc = 0;
            for (uint i = 0; i < PARTS; ++i)
                acc += simd_shuffle(weight, ushort(i)) * partial[(row*PARTS+i)*DIM+d];
            result[row*DIM+d] = OUT(acc);
        """)


from .qwen_quantized_kv import (  # noqa: E402
    GROUP as Q8_GROUP,
    WORDS as Q8_WORDS,
    quantize_pair,
    quantize_pair_for_slots,
    unpack as unpack_q8,
)


_QGROUP_SIMDS_TABLE: dict[str, tuple[int, int]] = {
    # Verified M3/M4 safe configs (QGROUP=8 spills registers on M3/M4 -> ~3.6-4.2x slower).
    "m4": (4, 8),
    "m3": (4, 4),
}


def _choose_qgroup_simds(
    heads: int,
    n_kv: int,
    dim: int,
    *,
    qgroup_override: int | None = None,
    simds_override: int | None = None,
    chip: str | None = None,
) -> tuple[int, int]:
    """Choose (QGROUP, SIMDS) within Apple Metal's 32 KiB threadgroup budget so every thread
    participates in the final DIM-wide reduction (`SIMDS * 32 >= DIM`).

    Cap QGROUP at 4: QGROUP=8 spills per-thread accumulators (`qr[8][4] + acc[8][4]`) to
    local memory on M3/M4 (~3.6-4.2x slower than QGROUP=4)."""
    if qgroup_override is not None and qgroup_override not in (1, 2, 4):
        raise ValueError(f"QGROUP must be 1, 2, or 4 (got {qgroup_override}); QGROUP=8 regresses on M3/M4")
    if simds_override is not None and simds_override not in (4, 8):
        raise ValueError(f"SIMDS must be 4 or 8 (got {simds_override})")
    repeats = heads // n_kv
    min_simds = max(4, dim // 32)  # >= 4 simdgroups (128 threads >= DIM)
    chip_key = (chip or "").lower()
    if simds_override is not None:
        simds = max(min_simds, simds_override)
    elif chip_key in _QGROUP_SIMDS_TABLE:
        simds = max(min_simds, _QGROUP_SIMDS_TABLE[chip_key][1])
    else:
        simds = min_simds
    if qgroup_override is not None:
        if repeats % qgroup_override == 0 and (qgroup_override * simds * dim * 4 + 2 * qgroup_override * simds * 4) <= 24576:
            return qgroup_override, simds
    for g in (4, 2, 1):
        if repeats % g == 0 and (g * simds * dim * 4 + 2 * g * simds * 4) <= 24576:
            return g, simds
    return 1, simds


# ---------------------------------------------------------------------------
# Roadmap #11: Adaptive split-KV (1..32, optional two-level LSE up to 64)
#              & compact ragged valid (row, part) task table
# ---------------------------------------------------------------------------

def adaptive_row_parts(
    valid_pages: int,
    n_rows: int,
    heads: int,
    *,
    chip: str | None = None,
    allow_64: bool = False,
) -> int:
    """Pick per-row split-KV count in `{1, 2, 4, 8, 16, 32}` (or `64` if `allow_64=True`).

    Scales split count by valid pages, query batch width, head parallelism, and chip.
    Never returns more parts than `valid_pages` so no empty slice is created.
    """
    vp = max(1, int(valid_pages))
    cap = 64 if (allow_64 and n_rows <= 2 and vp >= 256) else 32
    # Target enough threadgroups to saturate GPU cores without over-splitting wide batches.
    chip_key = (chip or "m4").lower()
    target_groups = 128 if chip_key == "m3" else 160
    base_groups = max(1, n_rows * max(1, heads // 4))
    if vp <= 4:
        desired = 1
    elif vp <= 8:
        desired = 2
    elif vp <= 32:
        desired = 4
    elif vp <= 128:
        desired = 8
    elif vp <= 256:
        desired = 16
    elif vp <= 512:
        desired = 32
    else:
        desired = cap
    # Scale down when batch already has plenty of (row, head) parallelism.
    if base_groups >= target_groups:
        desired = min(desired, 4)
    elif base_groups * 2 >= target_groups:
        desired = min(desired, 8)
    # Clamp to power of two <= min(cap, vp).
    limit = min(cap, vp)
    parts = 1
    while parts * 2 <= min(desired, limit):
        parts *= 2
    return parts


@dataclass
class RaggedSplitPlan:
    """Shared per-step split-KV task table reused across all transformer layers."""

    row_parts: tuple[int, ...]
    is_ragged: bool
    uniform_parts: int
    task_rows: mx.array | None
    task_parts: mx.array | None
    row_offsets: mx.array | None
    num_tasks: int
    max_parts: int


def build_ragged_split_plan(
    positions: np.ndarray,
    *,
    heads: int,
    chip: str | None = None,
    allow_64: bool = False,
) -> RaggedSplitPlan:
    """Build either a rectangular uniform split plan or a compact `(row, part)` task table.

    Equal/near-equal batches stay on the fast rectangular grid with zero task-table
    indirection; skewed mixed-length batches (e.g. 64 / 4K / 27K / 55K) pack only valid
    `(row, part)` tasks so short rows never schedule or reduce empty slices.
    """
    pos_np = np.asarray(positions, dtype=np.int32)
    n_rows = len(pos_np)
    row_parts = tuple(
        adaptive_row_parts(int(p) // PAGE + 1, n_rows, heads, chip=chip, allow_64=allow_64)
        for p in pos_np
    )
    max_p = max(row_parts)
    min_p = min(row_parts)
    total_tasks = sum(row_parts)
    rect_tasks = n_rows * max_p
    use_ragged = (n_rows > 1) and (max_p > min_p) and (total_tasks <= 0.75 * rect_tasks or max_p >= 2 * min_p)
    if not use_ragged:
        return RaggedSplitPlan(
            row_parts=row_parts,
            is_ragged=False,
            uniform_parts=max_p,
            task_rows=None,
            task_parts=None,
            row_offsets=None,
            num_tasks=rect_tasks,
            max_parts=max_p,
        )
    t_rows, t_parts, offsets = [], [], [0]
    for r, cnt in enumerate(row_parts):
        for part in range(cnt):
            t_rows.append(r)
            t_parts.append(part)
        offsets.append(len(t_rows))
    return RaggedSplitPlan(
        row_parts=row_parts,
        is_ragged=True,
        uniform_parts=0,
        task_rows=mx.array(t_rows, mx.int32),
        task_parts=mx.array(t_parts, mx.int32),
        row_offsets=mx.array(offsets, mx.int32),
        num_tasks=len(t_rows),
        max_parts=max_p,
    )


@lru_cache(maxsize=1)
def _merge_parts_two_level():
    """Two-level SIMD LSE reduction supporting up to `PARTS = 64` without breaking 32-lane shuffle."""
    return mx.fast.metal_kernel(
        name="qwen_merge_parts_2lvl",
        input_names=["partial", "lse"],
        output_names=["result"],
        source="""
            uint row = threadgroup_position_in_grid.y;
            uint d = thread_position_in_threadgroup.x;
            uint lane = d & 31;
            // Level 1: split 0..31 and 32..63 into two 32-lane summaries.
            float z0 = lane < PARTS ? lse[row * PARTS + lane] : -INFINITY;
            uint i1 = lane + 32;
            float z1 = i1 < PARTS ? lse[row * PARTS + i1] : -INFINITY;
            float top0 = simd_max(z0);
            float top1 = simd_max(z1);
            float top = max(top0, top1);
            float w0 = (top > -INFINITY && lane < PARTS) ? exp(z0 - top) : 0.0f;
            float w1 = (top > -INFINITY && i1 < PARTS) ? exp(z1 - top) : 0.0f;
            float denom = simd_sum(w0) + simd_sum(w1);
            float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
            w0 *= inv_d;
            w1 *= inv_d;
            float acc = 0.0f;
            uint n0 = min(uint(PARTS), 32u);
            for (uint i = 0; i < n0; ++i)
                acc += simd_shuffle(w0, ushort(i)) * float(partial[(row * PARTS + i) * DIM + d]);
            for (uint i = 32; i < PARTS; ++i)
                acc += simd_shuffle(w1, ushort(i - 32)) * float(partial[(row * PARTS + i) * DIM + d]);
            result[row * DIM + d] = OUT(acc);
        """,
    )


@lru_cache(maxsize=2)
def _ragged_q8_attention(borrowed: bool = False):
    """Ragged split-KV Q8 kernel dispatched over compact `(row, part)` task table."""
    input_names = ["query", "keys", "values", "pages", "positions", "task_rows", "task_parts", "row_offsets"]
    if borrowed:
        input_names.extend(["prefix_keys", "prefix_values"])
    return mx.fast.metal_kernel(
        name=f"qwen_ragged_q8_gqa_{int(borrowed)}",
        input_names=input_names,
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _Q8_HELPERS,
        source="""
            uint task = threadgroup_position_in_grid.z;
            uint base_h = threadgroup_position_in_grid.y * QGROUP;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint row = uint(task_rows[task]);
            uint part = uint(task_parts[task]);
            uint count_parts = uint(row_offsets[row + 1] - row_offsets[row]);
            uint kv = base_h / (HEADS / KV_HEADS);
            constexpr uint N = DIM / 32;
            constexpr uint WORDS_PER_HEAD = (DIM / 32) * 9;
            float qr[QGROUP][N], acc[QGROUP][N] = {};
            float peak[QGROUP], mass[QGROUP] = {};
            for (uint g = 0; g < QGROUP; ++g) {
                peak[g] = -INFINITY;
                uint q0 = (row * HEADS + base_h + g) * DIM + lane * N;
                for (uint j = 0; j < N; ++j) qr[g][j] = float(query[q0 + j]);
            }
            uint row_base = row * pages_shape[1];
            uint max_p = uint(positions[row]) / PAGE_SIZE;
            uint total_tok = uint(positions[row]) + 1;
            uint grp_off = (lane >> 3) * 9;
            uint sub = lane & 7;
            for (uint p = part; p <= max_p; p += count_parts) {
                int page = pages[row_base + p];
                uint count = min(uint(PAGE_SIZE), total_tok - p * PAGE_SIZE);
                for (uint t = sg; t < count; t += SIMDS) {
                    size_t word = ((size_t(page) * PAGE_SIZE + t) * KV_HEADS + kv) * WORDS_PER_HEAD;
                    const device uint* rk = keys;
                    const device uint* rv = values;
                    #if BORROWED
                    if (page < 0) {
                        word = prefix_q8_offset(page, t, kv, prefix_keys_shape[2], PAGE_SIZE, WORDS_PER_HEAD);
                        rk = prefix_keys;
                        rv = prefix_values;
                    }
                    #endif
                    if (DIM == 128) {
                        size_t grp = word + grp_off;
                        uchar4 ck = as_type<uchar4>(rk[grp + sub]);
                        uint mk = rk[grp + 8];
                        float4 kv4 = fma(float4(ck), pq8_scale(mk), pq8_bias(mk));
                        uchar4 cv = as_type<uchar4>(rv[grp + sub]);
                        uint mv = rv[grp + 8];
                        float4 vv4 = fma(float4(cv), pq8_scale(mv), pq8_bias(mv));
                        for (uint g = 0; g < QGROUP; ++g) {
                            float dotp = dot(float4(qr[g][0], qr[g][1], qr[g][2], qr[g][3]), kv4);
                            float score = simd_sum(dotp) * rsqrt(float(DIM));
                            if (score > peak[g]) {
                                float decay = fast::exp(peak[g] - score);
                                for (uint j = 0; j < N; ++j) acc[g][j] = fma(acc[g][j], decay, vv4[j]);
                                mass[g] = fma(mass[g], decay, 1.0f);
                                peak[g] = score;
                            } else {
                                float weight = fast::exp(score - peak[g]);
                                for (uint j = 0; j < N; ++j) acc[g][j] = fma(weight, vv4[j], acc[g][j]);
                                mass[g] += weight;
                            }
                        }
                    } else {
                        float key[N], val[N];
                        for (uint j = 0; j < N; ++j) {
                            uint d = lane * N + j;
                            key[j] = pq8_value(rk, word, d);
                            val[j] = pq8_value(rv, word, d);
                        }
                        for (uint g = 0; g < QGROUP; ++g) {
                            float dotp = 0;
                            for (uint j = 0; j < N; ++j) dotp += qr[g][j] * key[j];
                            float score = simd_sum(dotp) * rsqrt(float(DIM));
                            if (score > peak[g]) {
                                float decay = fast::exp(peak[g] - score);
                                for (uint j = 0; j < N; ++j) acc[g][j] = acc[g][j] * decay + val[j];
                                mass[g] = mass[g] * decay + 1.0f;
                                peak[g] = score;
                            } else {
                                float weight = fast::exp(score - peak[g]);
                                for (uint j = 0; j < N; ++j) acc[g][j] += weight * val[j];
                                mass[g] += weight;
                            }
                        }
                    }
                }
            }
            threadgroup float sums[QGROUP][SIMDS][DIM];
            threadgroup float peaks[QGROUP][SIMDS], masses[QGROUP][SIMDS];
            for (uint g = 0; g < QGROUP; ++g) {
                if (!lane) { peaks[g][sg] = peak[g]; masses[g][sg] = mass[g]; }
                for (uint j = 0; j < N; ++j) sums[g][sg][lane * N + j] = acc[g][j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                for (uint g = 0; g < QGROUP; ++g) {
                    float top = peaks[g][0];
                    for (uint i = 1; i < SIMDS; ++i) top = max(top, peaks[g][i]);
                    float total = 0.0f, denom = 0.0f;
                    for (uint i = 0; i < SIMDS; ++i) {
                        float factor = masses[g][i] > 0 ? fast::exp(peaks[g][i] - top) : 0.0f;
                        total += sums[g][i][tid] * factor;
                        denom += masses[g][i] * factor;
                    }
                    size_t dst = size_t(task) * HEADS + base_h + g;
                    result[dst * DIM + tid] = denom > 0 ? (total / denom) : 0.0f;
                    if (!tid) lse[dst] = denom > 0 ? (top + log(denom)) : -INFINITY;
                }
            }
        """,
    )


@lru_cache(maxsize=2)
def _ragged_bf16_attention(borrowed: bool = False):
    """Ragged split-KV BF16 kernel dispatched over compact `(row, part)` task table."""
    input_names = ["query", "keys", "values", "pages", "positions", "task_rows", "task_parts", "row_offsets"]
    if borrowed:
        input_names.extend(["prefix_keys", "prefix_values"])
    return mx.fast.metal_kernel(
        name=f"qwen_ragged_bf16_gqa_{int(borrowed)}",
        input_names=input_names,
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _PREFIX_ADDRESS,
        source="""
            uint task = threadgroup_position_in_grid.z;
            uint base_h = threadgroup_position_in_grid.y * QGROUP;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint row = uint(task_rows[task]);
            uint part = uint(task_parts[task]);
            uint count_parts = uint(row_offsets[row + 1] - row_offsets[row]);
            uint kv = base_h / (HEADS / KV_HEADS);
            constexpr uint N = DIM / 32;
            float qr[QGROUP][N], acc[QGROUP][N] = {};
            float peak[QGROUP], mass[QGROUP] = {};
            for (uint g = 0; g < QGROUP; ++g) {
                peak[g] = -INFINITY;
                uint q0 = (row * HEADS + base_h + g) * DIM + lane * N;
                for (uint j = 0; j < N; ++j) qr[g][j] = float(query[q0 + j]);
            }
            uint row_base = row * pages_shape[1];
            uint max_p = uint(positions[row]) / PAGE_SIZE;
            uint total_tok = uint(positions[row]) + 1;
            for (uint p = part; p <= max_p; p += count_parts) {
                int page = pages[row_base + p];
                uint count = min(uint(PAGE_SIZE), total_tok - p * PAGE_SIZE);
                for (uint t = sg; t < count; t += SIMDS) {
                    size_t offset = (((size_t(page) * PAGE_SIZE + t) * KV_HEADS + kv) * DIM) + lane * N;
                    const device bfloat* rk = keys;
                    const device bfloat* rv = values;
                    #if BORROWED
                    if (page < 0) {
                        offset = prefix_offset(page, t, kv, lane * N, prefix_keys_shape[2], PAGE_SIZE, DIM);
                        rk = prefix_keys;
                        rv = prefix_values;
                    }
                    #endif
                    float key[N], val[N];
                    for (uint j = 0; j < N; ++j) {
                        key[j] = float(rk[offset + j]);
                        val[j] = float(rv[offset + j]);
                    }
                    for (uint g = 0; g < QGROUP; ++g) {
                        float dotp = 0;
                        for (uint j = 0; j < N; ++j) dotp += qr[g][j] * key[j];
                        float score = simd_sum(dotp) * rsqrt(float(DIM));
                        if (score > peak[g]) {
                            float decay = fast::exp(peak[g] - score);
                            for (uint j = 0; j < N; ++j) acc[g][j] = acc[g][j] * decay + val[j];
                            mass[g] = mass[g] * decay + 1.0f;
                            peak[g] = score;
                        } else {
                            float weight = fast::exp(score - peak[g]);
                            for (uint j = 0; j < N; ++j) acc[g][j] += weight * val[j];
                            mass[g] += weight;
                        }
                    }
                }
            }
            threadgroup float sums[QGROUP][SIMDS][DIM];
            threadgroup float peaks[QGROUP][SIMDS], masses[QGROUP][SIMDS];
            for (uint g = 0; g < QGROUP; ++g) {
                if (!lane) { peaks[g][sg] = peak[g]; masses[g][sg] = mass[g]; }
                for (uint j = 0; j < N; ++j) sums[g][sg][lane * N + j] = acc[g][j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                for (uint g = 0; g < QGROUP; ++g) {
                    float top = peaks[g][0];
                    for (uint i = 1; i < SIMDS; ++i) top = max(top, peaks[g][i]);
                    float total = 0.0f, denom = 0.0f;
                    for (uint i = 0; i < SIMDS; ++i) {
                        float factor = masses[g][i] > 0 ? fast::exp(peaks[g][i] - top) : 0.0f;
                        total += sums[g][i][tid] * factor;
                        denom += masses[g][i] * factor;
                    }
                    size_t dst = size_t(task) * HEADS + base_h + g;
                    result[dst * DIM + tid] = denom > 0 ? (total / denom) : 0.0f;
                    if (!tid) lse[dst] = denom > 0 ? (top + log(denom)) : -INFINITY;
                }
            }
        """,
    )


@lru_cache(maxsize=1)
def _merge_ragged_parts():
    """Reduce ONLY valid `(row, part)` slices listed by `row_offsets` (two-level up to 64)."""
    return mx.fast.metal_kernel(
        name="qwen_merge_ragged_parts",
        input_names=["partial", "lse", "row_offsets"],
        output_names=["result"],
        source="""
            uint rh = threadgroup_position_in_grid.y;
            uint row = rh / HEADS;
            uint h = rh % HEADS;
            uint d = thread_position_in_threadgroup.x;
            uint lane = d & 31;
            uint lo = uint(row_offsets[row]);
            uint hi = uint(row_offsets[row + 1]);
            uint cnt = hi - lo;
            if (cnt == 1) {
                result[rh * DIM + d] = OUT(partial[(lo * HEADS + h) * DIM + d]);
                return;
            }
            float z0 = lane < cnt ? lse[(lo + lane) * HEADS + h] : -INFINITY;
            uint i1 = lane + 32;
            float z1 = i1 < cnt ? lse[(lo + i1) * HEADS + h] : -INFINITY;
            float top = max(simd_max(z0), simd_max(z1));
            float w0 = (top > -INFINITY && lane < cnt) ? exp(z0 - top) : 0.0f;
            float w1 = (top > -INFINITY && i1 < cnt) ? exp(z1 - top) : 0.0f;
            float denom = simd_sum(w0) + simd_sum(w1);
            float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
            w0 *= inv_d;
            w1 *= inv_d;
            float acc = 0.0f;
            uint n0 = min(cnt, 32u);
            for (uint i = 0; i < n0; ++i)
                acc += simd_shuffle(w0, ushort(i)) * partial[((lo + i) * HEADS + h) * DIM + d];
            for (uint i = 32; i < cnt; ++i)
                acc += simd_shuffle(w1, ushort(i - 32)) * partial[((lo + i) * HEADS + h) * DIM + d];
            result[rh * DIM + d] = OUT(acc);
        """,
    )


@lru_cache(maxsize=1)
def _merge_parts_lse():
    """Merge split-KV partial outputs returning both normalized float32 output and float32 LSE."""
    return mx.fast.metal_kernel(
        name="qwen_merge_parts_lse",
        input_names=["partial", "lse"],
        output_names=["result", "merged_lse"],
        source="""
            uint row = threadgroup_position_in_grid.y;
            uint d = thread_position_in_threadgroup.x;
            uint lane = d & 31;
            float z = lane < PARTS ? lse[row * PARTS + lane] : -INFINITY;
            float top = simd_max(z);
            float w = (top > -INFINITY && lane < PARTS) ? exp(z - top) : 0.0f;
            float denom = simd_sum(w);
            float norm_w = denom > 0.0f ? (w / denom) : 0.0f;
            float acc = 0.0f;
            for (uint i = 0; i < PARTS; ++i)
                acc += simd_shuffle(norm_w, ushort(i)) * float(partial[(row * PARTS + i) * DIM + d]);
            result[row * DIM + d] = acc;
            if (d == 0) merged_lse[row] = denom > 0.0f ? (top + log(denom)) : -INFINITY;
        """)


@lru_cache(maxsize=1)
def _merge_parts_and_tail_lse():
    """Fused split-KV prefix reducer + exact float32 `logaddexp` tail merge in ONE dispatch.

    Handles `PARTS == 1..32` and empty segments (`-INFINITY` tail or prefix LSE) with zero
    per-row Python loop or intermediate elementwise kernels.
    """
    return mx.fast.metal_kernel(
        name="qwen_merge_parts_and_tail_lse",
        input_names=["partial", "lse", "tail_out", "tail_lse"],
        output_names=["result"],
        source="""
            uint row = threadgroup_position_in_grid.y;
            uint d = thread_position_in_threadgroup.x;
            uint lane = d & 31;
            float z = lane < PARTS ? lse[row * PARTS + lane] : -INFINITY;
            float top = simd_max(z);
            float w = (top > -INFINITY && lane < PARTS) ? exp(z - top) : 0.0f;
            float denom = simd_sum(w);
            float norm_w = denom > 0.0f ? (w / denom) : 0.0f;
            float op = 0.0f;
            for (uint i = 0; i < PARTS; ++i)
                op += simd_shuffle(norm_w, ushort(i)) * float(partial[(row * PARTS + i) * DIM + d]);
            float lp = denom > 0.0f ? (top + log(denom)) : -INFINITY;
            float lt = tail_lse[row];
            float ot = float(tail_out[row * DIM + d]);
            bool vp = isfinite(lp);
            bool vt = isfinite(lt);
            float out_val = 0.0f;
            if (vp && vt) {
                float m = max(lp, lt);
                float L = m + log(exp(lp - m) + exp(lt - m));
                out_val = exp(lp - L) * op + exp(lt - L) * ot;
            } else if (vp) {
                out_val = op;
            } else if (vt) {
                out_val = ot;
            }
            result[row * DIM + d] = OUT(out_val);
        """,
    )


# ---------------------------------------------------------------------------
# Roadmap #08: Shared-prefix Cascade Attention (Q2/Q4 threadgroups + LSE merge)
# ---------------------------------------------------------------------------

def _choose_cascade_config(group_rows: int, repeats: int, dim: int) -> tuple[int, int, int]:
    """Select `(ROW_TILE, QGROUP, SIMDS)` keeping `ROW_TILE * QGROUP <= 8` (no register spill)."""
    simds = max(4, dim // 32)
    row_tile = 4 if group_rows >= 4 else 2 if group_rows >= 2 else 1
    if row_tile == 1:
        return 1, 1, simds
    max_g = max(1, 8 // row_tile)
    for g in (max_g, 2, 1):
        if g <= max_g and repeats % g == 0:
            tg_bytes = row_tile * g * simds * dim * 4 + 2 * row_tile * g * simds * 4
            if tg_bytes <= 24576:
                return row_tile, g, simds
    return row_tile, 1, simds


@lru_cache(maxsize=2)
def _cascade_shared_q8_kernel(borrowed: bool = False):
    """Q2/Q4 threadgroup shared-prefix Q8 kernel.

    Each SIMD group loads and dequantizes a shared K/V token ONCE and scores all
    `ROW_TILE * QGROUP` independent (query_row, query_head) pairs in registers.
    Different query rows never share scores or softmax denominators.
    """
    input_names = ["query", "keys", "values", "shared_pages", "row_ids"]
    if borrowed:
        input_names.extend(["prefix_keys", "prefix_values"])
    return mx.fast.metal_kernel(
        name=f"qwen_cascade_shared_q8_{int(borrowed)}",
        input_names=input_names,
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _Q8_HELPERS,
        source="""
            uint part = threadgroup_position_in_grid.x;
            uint h_sub = threadgroup_position_in_grid.y;
            uint row_blk = threadgroup_position_in_grid.z;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;

            uint n_rows = uint(row_ids_shape[0]);
            uint base_r = row_blk * ROW_TILE;
            uint repeats = HEADS / KV_HEADS;
            uint h_subs = repeats / QGROUP;
            uint kv = h_sub / h_subs;
            uint base_h = kv * repeats + (h_sub % h_subs) * QGROUP;
            constexpr uint N = DIM / 32;
            constexpr uint WORDS_PER_HEAD = (DIM / 32) * 9;
            uint n_pages = uint(shared_pages_shape[0]);
            float scale = rsqrt(float(DIM));

            float qr[ROW_TILE][QGROUP][N];
            float acc[ROW_TILE][QGROUP][N];
            float peak[ROW_TILE][QGROUP];
            float mass[ROW_TILE][QGROUP];

            for (uint r = 0; r < ROW_TILE; ++r) {
                bool valid_r = (base_r + r) < n_rows;
                uint row = valid_r ? uint(row_ids[base_r + r]) : 0u;
                for (uint g = 0; g < QGROUP; ++g) {
                    peak[r][g] = -INFINITY;
                    mass[r][g] = 0.0f;
                    uint q0 = (row * HEADS + base_h + g) * DIM + lane * N;
                    for (uint j = 0; j < N; ++j) {
                        qr[r][g][j] = valid_r ? float(query[q0 + j]) : 0.0f;
                        acc[r][g][j] = 0.0f;
                    }
                }
            }

            uint grp_off = (lane >> 3) * 9;
            uint sub = lane & 7;
            for (uint p = part; p < n_pages; p += PARTS) {
                int page = shared_pages[p];
                for (uint t = sg; t < uint(PAGE_SIZE); t += SIMDS) {
                    size_t word = ((size_t(page) * PAGE_SIZE + t) * KV_HEADS + kv) * WORDS_PER_HEAD;
                    const device uint* rk = keys;
                    const device uint* rv = values;
                    #if BORROWED
                    if (page < 0) {
                        word = prefix_q8_offset(page, t, kv, prefix_keys_shape[2], PAGE_SIZE, WORDS_PER_HEAD);
                        rk = prefix_keys;
                        rv = prefix_values;
                    }
                    #endif
                    if (DIM == 128) {
                        size_t grp = word + grp_off;
                        uchar4 ck = as_type<uchar4>(rk[grp + sub]);
                        uint mk = rk[grp + 8];
                        float4 kv4 = fma(float4(ck), pq8_scale(mk), pq8_bias(mk));
                        uchar4 cv = as_type<uchar4>(rv[grp + sub]);
                        uint mv = rv[grp + 8];
                        float4 vv4 = fma(float4(cv), pq8_scale(mv), pq8_bias(mv));
                        for (uint r = 0; r < ROW_TILE; ++r) {
                            if (base_r + r >= n_rows) continue;
                            for (uint g = 0; g < QGROUP; ++g) {
                                float dotp = dot(float4(qr[r][g][0], qr[r][g][1], qr[r][g][2], qr[r][g][3]), kv4);
                                float score = simd_sum(dotp) * scale;
                                if (score > peak[r][g]) {
                                    float decay = fast::exp(peak[r][g] - score);
                                    for (uint j = 0; j < N; ++j) acc[r][g][j] = fma(acc[r][g][j], decay, vv4[j]);
                                    mass[r][g] = fma(mass[r][g], decay, 1.0f);
                                    peak[r][g] = score;
                                } else {
                                    float weight = fast::exp(score - peak[r][g]);
                                    for (uint j = 0; j < N; ++j) acc[r][g][j] = fma(weight, vv4[j], acc[r][g][j]);
                                    mass[r][g] += weight;
                                }
                            }
                        }
                    } else {
                        float key[N], val[N];
                        for (uint j = 0; j < N; ++j) {
                            uint d = lane * N + j;
                            key[j] = pq8_value(rk, word, d);
                            val[j] = pq8_value(rv, word, d);
                        }
                        for (uint r = 0; r < ROW_TILE; ++r) {
                            if (base_r + r >= n_rows) continue;
                            for (uint g = 0; g < QGROUP; ++g) {
                                float dotp = 0.0f;
                                for (uint j = 0; j < N; ++j) dotp += qr[r][g][j] * key[j];
                                float score = simd_sum(dotp) * scale;
                                if (score > peak[r][g]) {
                                    float decay = fast::exp(peak[r][g] - score);
                                    for (uint j = 0; j < N; ++j) acc[r][g][j] = fma(acc[r][g][j], decay, val[j]);
                                    mass[r][g] = fma(mass[r][g], decay, 1.0f);
                                    peak[r][g] = score;
                                } else {
                                    float weight = fast::exp(score - peak[r][g]);
                                    for (uint j = 0; j < N; ++j) acc[r][g][j] = fma(weight, val[j], acc[r][g][j]);
                                    mass[r][g] += weight;
                                }
                            }
                        }
                    }
                }
            }

            threadgroup float sums[ROW_TILE * QGROUP][SIMDS][DIM];
            threadgroup float peaks[ROW_TILE * QGROUP][SIMDS];
            threadgroup float masses[ROW_TILE * QGROUP][SIMDS];
            for (uint r = 0; r < ROW_TILE; ++r) {
                for (uint g = 0; g < QGROUP; ++g) {
                    uint idx = r * QGROUP + g;
                    if (!lane) { peaks[idx][sg] = peak[r][g]; masses[idx][sg] = mass[r][g]; }
                    for (uint j = 0; j < N; ++j) sums[idx][sg][lane * N + j] = acc[r][g][j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                for (uint r = 0; r < ROW_TILE; ++r) {
                    if (base_r + r >= n_rows) continue;
                    for (uint g = 0; g < QGROUP; ++g) {
                        uint idx = r * QGROUP + g;
                        float top = peaks[idx][0];
                        for (uint i = 1; i < SIMDS; ++i) top = max(top, peaks[idx][i]);
                        float total = 0.0f, denom = 0.0f;
                        for (uint i = 0; i < SIMDS; ++i) {
                            float factor = masses[idx][i] > 0.0f ? fast::exp(peaks[idx][i] - top) : 0.0f;
                            total += sums[idx][i][tid] * factor;
                            denom += masses[idx][i] * factor;
                        }
                        size_t dst = ((size_t(base_r + r) * HEADS + base_h + g) * PARTS) + part;
                        result[dst * DIM + tid] = denom > 0.0f ? (total / denom) : 0.0f;
                        if (!tid) lse[dst] = denom > 0.0f ? (top + log(denom)) : -INFINITY;
                    }
                }
            }
        """)


@lru_cache(maxsize=2)
def _cascade_shared_bf16_kernel(borrowed: bool = False):
    """Q2/Q4 threadgroup shared-prefix BF16 kernel with independent per-row softmax."""
    input_names = ["query", "keys", "values", "shared_pages", "row_ids"]
    if borrowed:
        input_names.extend(["prefix_keys", "prefix_values"])
    return mx.fast.metal_kernel(
        name=f"qwen_cascade_shared_bf16_{int(borrowed)}",
        input_names=input_names,
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _PREFIX_ADDRESS,
        source="""
            uint part = threadgroup_position_in_grid.x;
            uint h_sub = threadgroup_position_in_grid.y;
            uint row_blk = threadgroup_position_in_grid.z;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;

            uint n_rows = uint(row_ids_shape[0]);
            uint base_r = row_blk * ROW_TILE;
            uint repeats = HEADS / KV_HEADS;
            uint h_subs = repeats / QGROUP;
            uint kv = h_sub / h_subs;
            uint base_h = kv * repeats + (h_sub % h_subs) * QGROUP;
            constexpr uint N = DIM / 32;
            uint n_pages = uint(shared_pages_shape[0]);
            float scale = rsqrt(float(DIM));

            float qr[ROW_TILE][QGROUP][N];
            float acc[ROW_TILE][QGROUP][N];
            float peak[ROW_TILE][QGROUP];
            float mass[ROW_TILE][QGROUP];

            for (uint r = 0; r < ROW_TILE; ++r) {
                bool valid_r = (base_r + r) < n_rows;
                uint row = valid_r ? uint(row_ids[base_r + r]) : 0u;
                for (uint g = 0; g < QGROUP; ++g) {
                    peak[r][g] = -INFINITY;
                    mass[r][g] = 0.0f;
                    uint q0 = (row * HEADS + base_h + g) * DIM + lane * N;
                    for (uint j = 0; j < N; ++j) {
                        qr[r][g][j] = valid_r ? float(query[q0 + j]) : 0.0f;
                        acc[r][g][j] = 0.0f;
                    }
                }
            }

            for (uint p = part; p < n_pages; p += PARTS) {
                int page = shared_pages[p];
                for (uint t = sg; t < uint(PAGE_SIZE); t += SIMDS) {
                    size_t offset = (((size_t(page) * PAGE_SIZE + t) * KV_HEADS + kv) * DIM) + lane * N;
                    const device bfloat* rk = keys;
                    const device bfloat* rv = values;
                    #if BORROWED
                    if (page < 0) {
                        offset = prefix_offset(page, t, kv, lane * N, prefix_keys_shape[2], PAGE_SIZE, DIM);
                        rk = prefix_keys;
                        rv = prefix_values;
                    }
                    #endif
                    float key[N], val[N];
                    for (uint j = 0; j < N; ++j) {
                        key[j] = float(rk[offset + j]);
                        val[j] = float(rv[offset + j]);
                    }
                    for (uint r = 0; r < ROW_TILE; ++r) {
                        if (base_r + r >= n_rows) continue;
                        for (uint g = 0; g < QGROUP; ++g) {
                            float dotp = 0.0f;
                            for (uint j = 0; j < N; ++j) dotp += qr[r][g][j] * key[j];
                            float score = simd_sum(dotp) * scale;
                            if (score > peak[r][g]) {
                                float decay = fast::exp(peak[r][g] - score);
                                for (uint j = 0; j < N; ++j) acc[r][g][j] = fma(acc[r][g][j], decay, val[j]);
                                mass[r][g] = fma(mass[r][g], decay, 1.0f);
                                peak[r][g] = score;
                            } else {
                                float weight = fast::exp(score - peak[r][g]);
                                for (uint j = 0; j < N; ++j) acc[r][g][j] = fma(weight, val[j], acc[r][g][j]);
                                mass[r][g] += weight;
                            }
                        }
                    }
                }
            }

            threadgroup float sums[ROW_TILE * QGROUP][SIMDS][DIM];
            threadgroup float peaks[ROW_TILE * QGROUP][SIMDS];
            threadgroup float masses[ROW_TILE * QGROUP][SIMDS];
            for (uint r = 0; r < ROW_TILE; ++r) {
                for (uint g = 0; g < QGROUP; ++g) {
                    uint idx = r * QGROUP + g;
                    if (!lane) { peaks[idx][sg] = peak[r][g]; masses[idx][sg] = mass[r][g]; }
                    for (uint j = 0; j < N; ++j) sums[idx][sg][lane * N + j] = acc[r][g][j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                for (uint r = 0; r < ROW_TILE; ++r) {
                    if (base_r + r >= n_rows) continue;
                    for (uint g = 0; g < QGROUP; ++g) {
                        uint idx = r * QGROUP + g;
                        float top = peaks[idx][0];
                        for (uint i = 1; i < SIMDS; ++i) top = max(top, peaks[idx][i]);
                        float total = 0.0f, denom = 0.0f;
                        for (uint i = 0; i < SIMDS; ++i) {
                            float factor = masses[idx][i] > 0.0f ? fast::exp(peaks[idx][i] - top) : 0.0f;
                            total += sums[idx][i][tid] * factor;
                            denom += masses[idx][i] * factor;
                        }
                        size_t dst = ((size_t(base_r + r) * HEADS + base_h + g) * PARTS) + part;
                        result[dst * DIM + tid] = denom > 0.0f ? (total / denom) : 0.0f;
                        if (!tid) lse[dst] = denom > 0.0f ? (top + log(denom)) : -INFINITY;
                    }
                }
            }
        """)


@lru_cache(maxsize=2)
def _paged_tail_q8_kernel(borrowed: bool = False):
    """Single-row private-tail Q8 attention starting at `start_page` (returns float32 O and LSE)."""
    input_names = ["query", "keys", "values", "pages", "positions", "row_ids", "start_pages"]
    if borrowed:
        input_names.extend(["prefix_keys", "prefix_values"])
    return mx.fast.metal_kernel(
        name=f"qwen_cascade_tail_q8_{int(borrowed)}",
        input_names=input_names,
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _Q8_HELPERS,
        source="""
            uint r_local = threadgroup_position_in_grid.z;
            uint row = uint(row_ids[r_local]);
            uint base_h = threadgroup_position_in_grid.y * QGROUP;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint kv = base_h / (HEADS / KV_HEADS);
            constexpr uint N = DIM / 32;
            constexpr uint WORDS_PER_HEAD = (DIM / 32) * 9;
            float scale = rsqrt(float(DIM));

            uint p_start = uint(start_pages[r_local]);
            uint total_tok = uint(positions[row]) + 1;
            uint max_p = uint(positions[row]) / PAGE_SIZE;

            float qr[QGROUP][N], acc[QGROUP][N] = {};
            float peak[QGROUP], mass[QGROUP] = {};
            for (uint g = 0; g < QGROUP; ++g) {
                peak[g] = -INFINITY;
                uint q0 = (row * HEADS + base_h + g) * DIM + lane * N;
                for (uint j = 0; j < N; ++j) qr[g][j] = float(query[q0 + j]);
            }

            uint row_base = row * pages_shape[1];
            uint grp_off = (lane >> 3) * 9;
            uint sub = lane & 7;
            for (uint p = p_start; p <= max_p; ++p) {
                int page = pages[row_base + p];
                uint count = min(uint(PAGE_SIZE), total_tok - p * PAGE_SIZE);
                for (uint t = sg; t < count; t += SIMDS) {
                    size_t word = ((size_t(page) * PAGE_SIZE + t) * KV_HEADS + kv) * WORDS_PER_HEAD;
                    const device uint* rk = keys;
                    const device uint* rv = values;
                    #if BORROWED
                    if (page < 0) {
                        word = prefix_q8_offset(page, t, kv, prefix_keys_shape[2], PAGE_SIZE, WORDS_PER_HEAD);
                        rk = prefix_keys;
                        rv = prefix_values;
                    }
                    #endif
                    if (DIM == 128) {
                        size_t grp = word + grp_off;
                        uchar4 ck = as_type<uchar4>(rk[grp + sub]);
                        uint mk = rk[grp + 8];
                        float4 kv4 = fma(float4(ck), pq8_scale(mk), pq8_bias(mk));
                        uchar4 cv = as_type<uchar4>(rv[grp + sub]);
                        uint mv = rv[grp + 8];
                        float4 vv4 = fma(float4(cv), pq8_scale(mv), pq8_bias(mv));
                        for (uint g = 0; g < QGROUP; ++g) {
                            float dotp = dot(float4(qr[g][0], qr[g][1], qr[g][2], qr[g][3]), kv4);
                            float score = simd_sum(dotp) * scale;
                            if (score > peak[g]) {
                                float decay = fast::exp(peak[g] - score);
                                for (uint j = 0; j < N; ++j) acc[g][j] = fma(acc[g][j], decay, vv4[j]);
                                mass[g] = fma(mass[g], decay, 1.0f);
                                peak[g] = score;
                            } else {
                                float weight = fast::exp(score - peak[g]);
                                for (uint j = 0; j < N; ++j) acc[g][j] = fma(weight, vv4[j], acc[g][j]);
                                mass[g] += weight;
                            }
                        }
                    } else {
                        float key[N], val[N];
                        for (uint j = 0; j < N; ++j) {
                            uint d = lane * N + j;
                            key[j] = pq8_value(rk, word, d);
                            val[j] = pq8_value(rv, word, d);
                        }
                        for (uint g = 0; g < QGROUP; ++g) {
                            float dotp = 0.0f;
                            for (uint j = 0; j < N; ++j) dotp += qr[g][j] * key[j];
                            float score = simd_sum(dotp) * scale;
                            if (score > peak[g]) {
                                float decay = fast::exp(peak[g] - score);
                                for (uint j = 0; j < N; ++j) acc[g][j] = fma(acc[g][j], decay, val[j]);
                                mass[g] = fma(mass[g], decay, 1.0f);
                                peak[g] = score;
                            } else {
                                float weight = fast::exp(score - peak[g]);
                                for (uint j = 0; j < N; ++j) acc[g][j] = fma(weight, val[j], acc[g][j]);
                                mass[g] += weight;
                            }
                        }
                    }
                }
            }

            threadgroup float sums[QGROUP][SIMDS][DIM];
            threadgroup float peaks[QGROUP][SIMDS], masses[QGROUP][SIMDS];
            for (uint g = 0; g < QGROUP; ++g) {
                if (!lane) { peaks[g][sg] = peak[g]; masses[g][sg] = mass[g]; }
                for (uint j = 0; j < N; ++j) sums[g][sg][lane * N + j] = acc[g][j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                for (uint g = 0; g < QGROUP; ++g) {
                    float top = peaks[g][0];
                    for (uint i = 1; i < SIMDS; ++i) top = max(top, peaks[g][i]);
                    float total = 0.0f, denom = 0.0f;
                    for (uint i = 0; i < SIMDS; ++i) {
                        float factor = masses[g][i] > 0.0f ? fast::exp(peaks[g][i] - top) : 0.0f;
                        total += sums[g][i][tid] * factor;
                        denom += masses[g][i] * factor;
                    }
                    size_t dst = size_t(r_local) * HEADS + base_h + g;
                    result[dst * DIM + tid] = denom > 0.0f ? (total / denom) : 0.0f;
                    if (!tid) lse[dst] = denom > 0.0f ? (top + log(denom)) : -INFINITY;
                }
            }
        """)


@lru_cache(maxsize=2)
def _paged_tail_bf16_kernel(borrowed: bool = False):
    """Single-row private-tail BF16 attention starting at `start_page` (returns float32 O and LSE)."""
    input_names = ["query", "keys", "values", "pages", "positions", "row_ids", "start_pages"]
    if borrowed:
        input_names.extend(["prefix_keys", "prefix_values"])
    return mx.fast.metal_kernel(
        name=f"qwen_cascade_tail_bf16_{int(borrowed)}",
        input_names=input_names,
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _PREFIX_ADDRESS,
        source="""
            uint r_local = threadgroup_position_in_grid.z;
            uint row = uint(row_ids[r_local]);
            uint base_h = threadgroup_position_in_grid.y * QGROUP;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint kv = base_h / (HEADS / KV_HEADS);
            constexpr uint N = DIM / 32;
            float scale = rsqrt(float(DIM));

            uint p_start = uint(start_pages[r_local]);
            uint total_tok = uint(positions[row]) + 1;
            uint max_p = uint(positions[row]) / PAGE_SIZE;

            float qr[QGROUP][N], acc[QGROUP][N] = {};
            float peak[QGROUP], mass[QGROUP] = {};
            for (uint g = 0; g < QGROUP; ++g) {
                peak[g] = -INFINITY;
                uint q0 = (row * HEADS + base_h + g) * DIM + lane * N;
                for (uint j = 0; j < N; ++j) qr[g][j] = float(query[q0 + j]);
            }

            uint row_base = row * pages_shape[1];
            for (uint p = p_start; p <= max_p; ++p) {
                int page = pages[row_base + p];
                uint count = min(uint(PAGE_SIZE), total_tok - p * PAGE_SIZE);
                for (uint t = sg; t < count; t += SIMDS) {
                    size_t offset = (((size_t(page) * PAGE_SIZE + t) * KV_HEADS + kv) * DIM) + lane * N;
                    const device bfloat* rk = keys;
                    const device bfloat* rv = values;
                    #if BORROWED
                    if (page < 0) {
                        offset = prefix_offset(page, t, kv, lane * N, prefix_keys_shape[2], PAGE_SIZE, DIM);
                        rk = prefix_keys;
                        rv = prefix_values;
                    }
                    #endif
                    float key[N], val[N];
                    for (uint j = 0; j < N; ++j) {
                        key[j] = float(rk[offset + j]);
                        val[j] = float(rv[offset + j]);
                    }
                    for (uint g = 0; g < QGROUP; ++g) {
                        float dotp = 0.0f;
                        for (uint j = 0; j < N; ++j) dotp += qr[g][j] * key[j];
                        float score = simd_sum(dotp) * scale;
                        if (score > peak[g]) {
                            float decay = fast::exp(peak[g] - score);
                            for (uint j = 0; j < N; ++j) acc[g][j] = fma(acc[g][j], decay, val[j]);
                            mass[g] = fma(mass[g], decay, 1.0f);
                            peak[g] = score;
                        } else {
                            float weight = fast::exp(score - peak[g]);
                            for (uint j = 0; j < N; ++j) acc[g][j] = fma(weight, val[j], acc[g][j]);
                            mass[g] += weight;
                        }
                    }
                }
            }

            threadgroup float sums[QGROUP][SIMDS][DIM];
            threadgroup float peaks[QGROUP][SIMDS], masses[QGROUP][SIMDS];
            for (uint g = 0; g < QGROUP; ++g) {
                if (!lane) { peaks[g][sg] = peak[g]; masses[g][sg] = mass[g]; }
                for (uint j = 0; j < N; ++j) sums[g][sg][lane * N + j] = acc[g][j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                for (uint g = 0; g < QGROUP; ++g) {
                    float top = peaks[g][0];
                    for (uint i = 1; i < SIMDS; ++i) top = max(top, peaks[g][i]);
                    float total = 0.0f, denom = 0.0f;
                    for (uint i = 0; i < SIMDS; ++i) {
                        float factor = masses[g][i] > 0.0f ? fast::exp(peaks[g][i] - top) : 0.0f;
                        total += sums[g][i][tid] * factor;
                        denom += masses[g][i] * factor;
                    }
                    size_t dst = size_t(r_local) * HEADS + base_h + g;
                    result[dst * DIM + tid] = denom > 0.0f ? (total / denom) : 0.0f;
                    if (!tid) lse[dst] = denom > 0.0f ? (top + log(denom)) : -INFINITY;
                }
            }
        """)


def logaddexp_merge_lse(
    o_prefix: mx.array,
    lse_prefix: mx.array,
    o_tail: mx.array,
    lse_tail: mx.array,
    out_dtype,
) -> mx.array:
    """Exact float32 online LSE merge: L = logaddexp(Lp, Lt), O = exp(Lp-L)*Op + exp(Lt-L)*Ot.

    Handles empty segments (`-inf` LSE) cleanly without producing NaNs.
    """
    lp = lse_prefix.astype(mx.float32)
    lt = lse_tail.astype(mx.float32)
    op = o_prefix.astype(mx.float32)
    ot = o_tail.astype(mx.float32)
    neg_inf = mx.array(-float("inf"), mx.float32)
    top = mx.maximum(lp, lt)
    valid_both = mx.isfinite(lp) & mx.isfinite(lt)
    valid_p = mx.isfinite(lp)
    valid_t = mx.isfinite(lt)
    l_merged = mx.where(valid_both, top + mx.log(mx.exp(lp - top) + mx.exp(lt - top)), mx.where(valid_p, lp, mx.where(valid_t, lt, neg_inf)))
    wp = mx.where(valid_p & mx.isfinite(l_merged), mx.exp(lp - mx.where(mx.isfinite(l_merged), l_merged, 0.0)), 0.0)
    wt = mx.where(valid_t & mx.isfinite(l_merged), mx.exp(lt - mx.where(mx.isfinite(l_merged), l_merged, 0.0)), 0.0)
    merged = op * wp[..., None, None] + ot * wt[..., None, None]
    return merged.astype(out_dtype)


def find_cascade_groups(blocks_per_row: list[list[int]], positions: np.ndarray, *, min_shared_pages: int = 4) -> list[dict]:
    """Group active rows that share an identical complete-page physical prefix.

    Only full `PAGE`-token pages qualify as shared prefix pages; any partial page
    remains in the row's private tail. Rows without a shared prefix of at least
    `min_shared_pages` are omitted so callers route them through single-row PA.
    """
    n_rows = len(blocks_per_row)
    if n_rows < 2 or min_shared_pages <= 0:
        return []
    complete_counts = [(int(positions[r]) + 1) // PAGE for r in range(n_rows)]
    remaining = set(range(n_rows))
    groups = []
    while len(remaining) >= 2:
        best_key = None
        best_rows = None
        best_score = 0
        rem_list = sorted(remaining)
        buckets: dict[tuple[int, ...], list[int]] = {}
        for r in rem_list:
            if complete_counts[r] >= min_shared_pages:
                key = tuple(blocks_per_row[r][:min_shared_pages])
                buckets.setdefault(key, []).append(r)
        for members in buckets.values():
            if len(members) < 2:
                continue
            max_common = min(complete_counts[r] for r in members)
            common = min_shared_pages
            while common < max_common:
                pid = blocks_per_row[members[0]][common]
                if all(blocks_per_row[r][common] == pid for r in members):
                    common += 1
                else:
                    break
            score = common * (len(members) - 1)
            if score > best_score:
                best_score = score
                best_rows = members
                best_key = tuple(blocks_per_row[members[0]][:common])
        if best_rows is None:
            break
        common = len(best_key)
        has_tail = [((int(positions[r]) + 1) > common * PAGE) for r in best_rows]
        groups.append({
            "rows": best_rows,
            "shared_pages": list(best_key),
            "shared_len": common,
            "has_tail": has_tail,
            "has_borrowed": any(pid < 0 for pid in best_key),
        })
        remaining.difference_update(best_rows)
    return groups


class PageCursor:
    """Shared per-step RoPE offsets, physical write locations and read table."""

    def __init__(
        self,
        positions,
        table,
        *,
        cascade_groups: list[dict] | None = None,
        adaptive_split: bool = False,
        allow_split_64: bool = False,
        chip: str | None = None,
        qgroup_override: int | None = None,
        simds_override: int | None = None,
        fused_slot_write: bool = False,
    ):
        self.positions_np = np.asarray(positions, dtype=np.int32)
        self.offsets = mx.array(self.positions_np, mx.int32)
        self.table = table
        self.writes = table[mx.arange(len(self.positions_np)), self.offsets // PAGE] * PAGE + self.offsets % PAGE
        self.max_pos = int(self.positions_np.max())
        self.min_pos = int(self.positions_np.min())
        # PR #19: opt-in direct 8:1 BF16 reads (strictly >=4 rows, all 0-based positions >= 4096).
        self.direct_gqa = (
            len(self.positions_np) >= 4
            and os.environ.get("DEEPINFER_DIRECT_GQA") == "1"
            and self.min_pos >= 4096
        )
        self.q8_pair_reads = os.environ.get("DEEPINFER_Q8_PAIR_READS") == "1"
        self.parts = min(32, self.max_pos // (PAGE * 4) + 1)
        self.cascade_groups = cascade_groups or []
        self.adaptive_split = adaptive_split
        self.allow_split_64 = allow_split_64
        self.chip = chip
        self.qgroup_override = qgroup_override
        self.simds_override = simds_override
        self.fused_slot_write = fused_slot_write
        self._split_plans: dict[int, RaggedSplitPlan] = {}

    def _get_split_plan(self, heads: int) -> RaggedSplitPlan:
        plan = self._split_plans.get(heads)
        if plan is None:
            plan = build_ragged_split_plan(
                self.positions_np, heads=heads, chip=self.chip, allow_64=self.allow_split_64
            )
            self._split_plans[heads] = plan
        return plan

    def _attend_ragged(self, q, keys, values, prefix, plan: RaggedSplitPlan):
        """Dispatch compact valid `(row, part)` tasks (#11) and reduce only valid slices."""
        rows, heads, _, dim = q.shape
        n_kv = keys.shape[1]
        is_q8 = keys.dtype == mx.uint32
        qgroup, simds = _choose_qgroup_simds(
            heads, n_kv, dim,
            qgroup_override=self.qgroup_override,
            simds_override=self.simds_override,
            chip=self.chip,
        )
        tg = 32 * simds
        inputs = [q, keys, values, self.table, self.offsets, plan.task_rows, plan.task_parts, plan.row_offsets]
        if prefix is not None:
            inputs.extend(prefix)
        template = [
            ("HEADS", heads), ("KV_HEADS", n_kv), ("DIM", dim),
            ("PAGE_SIZE", PAGE), ("QGROUP", qgroup), ("SIMDS", simds),
        ]
        kernel = (_ragged_q8_attention if is_q8 else _ragged_bf16_attention)(prefix is not None)
        partial, lse = kernel(
            inputs=inputs,
            template=template,
            grid=(tg, heads // qgroup, plan.num_tasks),
            threadgroup=(tg, 1, 1),
            output_shapes=[(plan.num_tasks, heads, dim), (plan.num_tasks, heads)],
            output_dtypes=[mx.float32, mx.float32],
        )
        merged = _merge_ragged_parts()(
            inputs=[partial, lse, plan.row_offsets],
            template=[("HEADS", heads), ("DIM", dim), ("OUT", q.dtype)],
            grid=(dim, rows * heads, 1),
            threadgroup=(dim, 1, 1),
            output_shapes=[q.shape],
            output_dtypes=[q.dtype],
        )[0]
        return merged

    def _attend_single_rows(self, q, keys, values, prefix, row_indices=None):
        """Standard single-row paged attention for all rows or a subset `row_indices`."""
        if row_indices is not None:
            r_idx = mx.array(row_indices, mx.int32)
            q_sub = q[r_idx]
            table_sub = self.table[r_idx]
            off_sub = self.offsets[r_idx]
            pos_sub = self.positions_np[row_indices]
            max_pos = int(pos_sub.max())
            if self.adaptive_split:
                parts = build_ragged_split_plan(
                    pos_sub, heads=q_sub.shape[1], chip=self.chip, allow_64=self.allow_split_64
                ).max_parts
            else:
                parts = min(32, max_pos // (PAGE * 4) + 1)
        else:
            q_sub, table_sub, off_sub = q, self.table, self.offsets
            max_pos = self.max_pos
            if self.adaptive_split:
                plan = self._get_split_plan(q_sub.shape[1])
                if plan.is_ragged:
                    return self._attend_ragged(q_sub, keys, values, prefix, plan)
                parts = plan.uniform_parts
            else:
                parts = self.parts
        rows, heads, _, dim = q_sub.shape
        n_kv = keys.shape[1]
        out_dtype = mx.float32 if parts > 1 else q.dtype
        is_q8 = keys.dtype == mx.uint32
        qgroup, simds = _choose_qgroup_simds(
            heads, n_kv, dim,
            qgroup_override=self.qgroup_override,
            simds_override=self.simds_override,
            chip=self.chip,
        )
        if is_q8:
            template = [
                ("HEADS", heads), ("KV_HEADS", n_kv), ("DIM", dim),
                ("PAGE_SIZE", PAGE), ("PARTS", parts), ("QGROUP", qgroup),
                ("SIMDS", simds), ("OUT", out_dtype),
            ]
            inputs = [q_sub, keys, values, table_sub, off_sub]
            if prefix is not None:
                inputs.extend(prefix)
            tg = 32 * simds
            paired = self.q8_pair_reads and dim == 128 and qgroup <= simds
            kernel = _paired_q8_attention if paired else _paged_q8_attention
            out, lse = kernel(prefix is not None)(
                inputs=inputs, template=template,
                grid=(tg * parts, heads // qgroup, rows), threadgroup=(tg, 1, 1),
                output_shapes=[(rows, heads, parts, dim), (rows, heads, parts)],
                output_dtypes=[out_dtype, mx.float32])
        else:
            # PR #19: opt-in direct 8:1 BF16 reads (no TG staging or tile barriers).
            eligible_direct = (
                self.direct_gqa
                and row_indices is None
                and keys.dtype == values.dtype == mx.bfloat16
                and dim == 128
                and heads == 8 * n_kv
                and (prefix is None or prefix[0].dtype == prefix[1].dtype == mx.bfloat16)
            )
            if eligible_direct:
                template = [
                    ("HEADS", heads), ("KV_HEADS", n_kv), ("DIM", dim),
                    ("PAGE_SIZE", PAGE), ("PARTS", parts), ("OUT", out_dtype),
                    ("GROUP", 8), ("TILE", PAGE),
                ]
                inputs = [q_sub, keys, values, table_sub, off_sub]
                if prefix is not None:
                    inputs.extend(prefix)
                out, lse = _grouped_attention_direct_8to1(prefix is not None, True)(
                    inputs=inputs, template=template,
                    grid=(256 * parts, n_kv, rows), threadgroup=(256, 1, 1),
                    output_shapes=[(rows, heads, parts, dim), (rows, heads, parts)],
                    output_dtypes=[out_dtype, mx.float32])
            elif qgroup > 1 and max_pos >= 512:
                template = [
                    ("HEADS", heads), ("KV_HEADS", n_kv), ("DIM", dim),
                    ("PAGE_SIZE", PAGE), ("PARTS", parts), ("QGROUP", qgroup),
                    ("SIMDS", simds), ("OUT", out_dtype),
                ]
                inputs = [q_sub, keys, values, table_sub, off_sub]
                if prefix is not None:
                    inputs.extend(prefix)
                tg = 32 * simds
                out, lse = _grouped_attention(prefix is not None)(
                    inputs=inputs, template=template,
                    grid=(tg * parts, heads // qgroup, rows), threadgroup=(tg, 1, 1),
                    output_shapes=[(rows, heads, parts, dim), (rows, heads, parts)],
                    output_dtypes=[out_dtype, mx.float32])
            else:
                template = [
                    ("HEADS", heads), ("KV_HEADS", n_kv), ("DIM", dim),
                    ("PAGE_SIZE", PAGE), ("PARTS", parts), ("OUT", out_dtype),
                ]
                inputs = [q_sub, keys, values, table_sub, off_sub]
                if prefix is not None:
                    inputs.extend(prefix)
                out, lse = _attention(prefix is not None)(
                    inputs=inputs, template=template,
                    grid=(256 * parts, heads, rows), threadgroup=(256, 1, 1),
                    output_shapes=[(rows, heads, parts, dim), (rows, heads, parts)],
                    output_dtypes=[out_dtype, mx.float32])
        if parts == 1:
            return out
        merger = _merge_parts_two_level() if parts > 32 else _merge_parts()
        return merger(
            inputs=[out, lse], template=[("PARTS", parts), ("DIM", dim), ("OUT", q.dtype)],
            grid=(dim, rows * heads, 1), threadgroup=(dim, 1, 1),
            output_shapes=[q_sub.shape], output_dtypes=[q.dtype])[0]

    def _attend_cascade(self, q, keys, values, prefix):
        """Cascade Attention (#08): Q2/Q4 shared full pages + fused LSE tail merge (zero row loop)."""
        rows, heads, _, dim = q.shape
        n_kv = keys.shape[1]
        repeats = heads // n_kv
        is_q8 = keys.dtype == mx.uint32
        outputs: dict[int, mx.array] = {}
        covered = set()

        for grp in self.cascade_groups:
            g_rows = grp["rows"]
            n_g = len(g_rows)
            shared_pages = grp["shared_pages"]
            shared_len = grp["shared_len"]
            has_tail = grp["has_tail"]
            row_tile, qgroup, simds = _choose_cascade_config(n_g, repeats, dim)
            if row_tile < 2 or shared_len <= 0:
                continue
            covered.update(g_rows)
            parts = min(32, max(1, shared_len // 4))
            use_borrowed = prefix is not None and grp["has_borrowed"]
            sp_arr = mx.array(shared_pages, mx.int32)
            rid_arr = mx.array(g_rows, mx.int32)
            h_subs = heads // qgroup
            r_blks = (n_g + row_tile - 1) // row_tile
            tg = 32 * simds
            inputs = [q, keys, values, sp_arr, rid_arr]
            if use_borrowed:
                inputs.extend(prefix)
            template = [
                ("HEADS", heads), ("KV_HEADS", n_kv), ("DIM", dim),
                ("PAGE_SIZE", PAGE), ("PARTS", parts),
                ("ROW_TILE", row_tile), ("QGROUP", qgroup), ("SIMDS", simds),
            ]
            kernel_fn = _cascade_shared_q8_kernel if is_q8 else _cascade_shared_bf16_kernel
            p_out, p_lse = kernel_fn(use_borrowed)(
                inputs=inputs, template=template,
                grid=(tg * parts, h_subs, r_blks), threadgroup=(tg, 1, 1),
                output_shapes=[(n_g, heads, parts, dim), (n_g, heads, parts)],
                output_dtypes=[mx.float32, mx.float32])

            any_tail = any(has_tail)
            if any_tail:
                # Run tail kernel for all rows in group that have tails (or all rows if dense).
                all_tail = all(has_tail)
                t_qgroup, t_simds = _choose_qgroup_simds(heads, n_kv, dim)
                t_use_borrowed = prefix is not None
                t_template = [
                    ("HEADS", heads), ("KV_HEADS", n_kv), ("DIM", dim),
                    ("PAGE_SIZE", PAGE), ("QGROUP", t_qgroup), ("SIMDS", t_simds),
                ]
                t_kernel = _paged_tail_q8_kernel if is_q8 else _paged_tail_bf16_kernel
                if all_tail:
                    t_start = mx.array([shared_len] * n_g, mx.int32)
                    t_inputs = [q, keys, values, self.table, self.offsets, rid_arr, t_start]
                    if t_use_borrowed:
                        t_inputs.extend(prefix)
                    t_out, t_lse = t_kernel(t_use_borrowed)(
                        inputs=t_inputs, template=t_template,
                        grid=(32 * t_simds, heads // t_qgroup, n_g),
                        threadgroup=(32 * t_simds, 1, 1),
                        output_shapes=[(n_g, heads, 1, dim), (n_g, heads)],
                        output_dtypes=[mx.float32, mx.float32])
                else:
                    # Set start_page past max_p for empty-tail rows so the tail kernel emits -INFINITY LSE.
                    start_list = [
                        shared_len if ht else (int(self.positions_np[r]) // PAGE + 1)
                        for r, ht in zip(g_rows, has_tail)
                    ]
                    t_start = mx.array(start_list, mx.int32)
                    t_inputs = [q, keys, values, self.table, self.offsets, rid_arr, t_start]
                    if t_use_borrowed:
                        t_inputs.extend(prefix)
                    t_out, t_lse = t_kernel(t_use_borrowed)(
                        inputs=t_inputs, template=t_template,
                        grid=(32 * t_simds, heads // t_qgroup, n_g),
                        threadgroup=(32 * t_simds, 1, 1),
                        output_shapes=[(n_g, heads, 1, dim), (n_g, heads)],
                        output_dtypes=[mx.float32, mx.float32])
                merged_grp = _merge_parts_and_tail_lse()(
                    inputs=[p_out, p_lse, t_out, t_lse],
                    template=[("PARTS", parts), ("DIM", dim), ("OUT", q.dtype)],
                    grid=(dim, n_g * heads, 1), threadgroup=(dim, 1, 1),
                    output_shapes=[(n_g, heads, 1, dim)],
                    output_dtypes=[q.dtype],
                )[0]
            elif parts == 1:
                merged_grp = p_out.astype(q.dtype)
            else:
                merged_grp = _merge_parts()(
                    inputs=[p_out, p_lse],
                    template=[("PARTS", parts), ("DIM", dim), ("OUT", q.dtype)],
                    grid=(dim, n_g * heads, 1), threadgroup=(dim, 1, 1),
                    output_shapes=[(n_g, heads, 1, dim)],
                    output_dtypes=[q.dtype],
                )[0]

            # Fast path: single group covers the entire batch in natural order (zero concat).
            if n_g == rows and g_rows == list(range(rows)):
                return merged_grp
            for local_i, global_r in enumerate(g_rows):
                outputs[global_r] = merged_grp[local_i:local_i + 1]

        uncovered = [r for r in range(rows) if r not in covered]
        if uncovered:
            u_out = self._attend_single_rows(q, keys, values, prefix, row_indices=uncovered)
            for idx, global_r in enumerate(uncovered):
                outputs[global_r] = u_out[idx:idx + 1]
        return mx.concatenate([outputs[r] for r in range(rows)], axis=0)

    def attend(self, q, k, v, keys, values, prefix=None):
        is_q8 = keys.dtype == mx.uint32
        if is_q8:
            if self.fused_slot_write:
                pk, pv = quantize_pair_for_slots(k, v)
                keys[self.writes] = pk
                values[self.writes] = pv
            else:
                pk, pv = quantize_pair(k, v)
                keys[self.writes] = pk.squeeze(2)
                values[self.writes] = pv.squeeze(2)
        else:
            keys[self.writes] = k.squeeze(2).astype(keys.dtype)
            values[self.writes] = v.squeeze(2).astype(values.dtype)
        if self.cascade_groups:
            return self._attend_cascade(q, keys, values, prefix)
        return self._attend_single_rows(q, keys, values, prefix)


class PagedWave:
    """Physical KV arena for one rolling batch (BF16 or packed affine Q8)."""

    def __init__(
        self,
        model,
        kv_bits: int = 16,
        *,
        reclaim_borrowed_prefix: bool = False,
        cascade: bool = False,
        min_cascade_pages: int = 4,
        adaptive_split: bool = False,
        allow_split_64: bool = False,
        chip: str | None = None,
        qgroup_override: int | None = None,
        simds_override: int | None = None,
        fused_slot_write: bool = False,
        on_demand_growth: bool = False,
        budget: "JointMemoryBudget | None" = None,
    ):
        if kv_bits not in (8, 16):
            raise ValueError(f"PagedWave supports kv_bits in (8, 16), got {kv_bits}")
        self.layers = range(model.lo, model.hi)
        self.n_kv_heads = model.a.n_kv_heads
        self.head_dim = model.a.head_dim
        self.kv_bits = kv_bits
        self.reclaim_borrowed_prefix = reclaim_borrowed_prefix
        self.cascade = cascade
        self.min_cascade_pages = min_cascade_pages
        self.adaptive_split = adaptive_split
        self.allow_split_64 = allow_split_64
        self.chip = chip
        self.qgroup_override = qgroup_override
        self.simds_override = simds_override
        self.fused_slot_write = fused_slot_write
        self.on_demand_growth = on_demand_growth
        self.budget = budget
        self.growth_events: list[dict] = []
        self.reclaimed_pages = 0
        self.peak_coexistence_bytes = 0
        if kv_bits == 8:
            if self.head_dim % Q8_GROUP != 0:
                raise ValueError(f"Paged-Q8 requires head_dim divisible by {Q8_GROUP}")
            self.shape = (self.n_kv_heads, (self.head_dim // Q8_GROUP) * Q8_WORDS)
            self.dtype = mx.uint32
        else:
            self.shape = (self.n_kv_heads, self.head_dim)
            self.dtype = mx.bfloat16
        self.k_cache, self.v_cache = {}, {}
        self.capacity = 0
        self.shared = 0
        self.prefix = None
        self.prefix_tags = {}
        self.next_tag = 0

    @property
    def arena_bytes(self) -> int:
        return sum(x.nbytes for pool in (self.k_cache, self.v_cache) for x in pool.values())

    @property
    def prefix_bytes(self) -> int:
        if self.prefix is None:
            return 0
        if isinstance(self.prefix, PagedQ8PrefixKV):
            return self.prefix.nbytes
        if isinstance(self.prefix, QuantizedPrefixKV):
            return sum(x.nbytes for pool in (self.prefix.qk, self.prefix.qv) for x in pool.values())
        return sum(x.nbytes for pool in (self.prefix.k, self.prefix.v) for x in pool.values())

    def _tag(self, tokens):
        parent = 0
        tags = []
        for end in range(PAGE, len(tokens) + 1, PAGE):
            key = parent, tuple(tokens[end-PAGE:end])
            if key not in self.prefix_tags:
                self.next_tag += 1
                self.prefix_tags[key] = self.next_tag
            parent = self.prefix_tags[key]
            tags.append(parent)
        return tags

    @property
    def bytes_per_page(self) -> int:
        elem_bytes = 4 if self.dtype == mx.uint32 else 2
        per_tensor_page = PAGE * self.shape[0] * self.shape[1] * elem_bytes
        return 2 * len(self.layers) * per_tensor_page

    def _grow(self, required):
        if required <= self.capacity:
            return
        before = self.capacity
        bpp = self.bytes_per_page
        if self.budget is not None:
            capacity = self.budget.plan_growth(
                before, required, bpp, on_demand=self.on_demand_growth
            )
        elif self.on_demand_growth:
            # Grow strictly to what live tokens need so short requests never starve expert slots.
            capacity = required
        else:
            capacity = max(required, before + max(4, before // 4))
        t0 = perf_counter()
        old_bytes = self.arena_bytes
        extra_bytes = (capacity - before) * bpp
        coexistence = old_bytes + (old_bytes + extra_bytes if before > 0 else extra_bytes)
        for pool in (self.k_cache, self.v_cache):
            for i in self.layers:
                extra = mx.zeros(((capacity - before) * PAGE, *self.shape), self.dtype)
                pool[i] = mx.concatenate([pool[i], extra]) if before else extra
        self.capacity = capacity
        new_bytes = self.arena_bytes
        if coexistence > self.peak_coexistence_bytes:
            self.peak_coexistence_bytes = coexistence
        self.growth_events.append({
            "before": before,
            "after": capacity,
            "required": required,
            "old_pool_bytes": old_bytes,
            "new_pool_bytes": new_bytes,
            "coexistence_peak_bytes": coexistence,
            "seconds": perf_counter() - t0,
        })

    def reclaim_wave_boundary(self, active_blocks: set[int] | None = None) -> int:
        """Reclaim trailing unused arena pages ONLY at a wave boundary.

        Never moves borrowed negative prefix pages (`< 0`) or any positive page still
        referenced by an active request.
        """
        if self.capacity == 0:
            return 0
        if active_blocks is None:
            blocks_attr = getattr(self, "blocks", [])
            active_blocks = {b for row_blocks in blocks_attr for b in row_blocks if b >= 0}
        else:
            active_blocks = {b for b in active_blocks if b >= 0}
        new_cap = (max(active_blocks) + 1) if active_blocks else 0
        if new_cap >= self.capacity:
            return 0
        reclaimed = self.capacity - new_cap
        if new_cap == 0:
            self.k_cache.clear()
            self.v_cache.clear()
        else:
            end_tok = new_cap * PAGE
            for pool in (self.k_cache, self.v_cache):
                for i in self.layers:
                    pool[i] = mx.contiguous(pool[i][:end_tok])
        self.capacity = new_cap
        self.free = [i for i in reversed(range(self.capacity)) if i not in active_blocks]
        self.reclaimed_pages += reclaimed
        return reclaimed

    def bind(self, states):
        # Live rows retain their page numbers. Rebuild ownership from live
        # references so the last departing reader releases a shared page.
        active = set()
        prefixes = {}
        for state in states:
            if state.kv is None:
                active.update(state.blocks)
                prefixes.update(zip(state.page_ids, state.blocks))
        if not any(block < 0 for block in active):
            self.prefix = None
        free = (i for i in range(self.capacity) if i not in active)
        high = self.capacity
        uploads = []
        borrowed_source = None
        for state in states:
            if state.kv is None:
                continue
            state.page_ids = self._tag(state.prompt_tokens)
            base = state.kv.base
            while base is not None and base.base is not None:
                base = base.base
            if not active and not prefixes and base is not None and base.length >= 8192:
                borrowed_source = base
                self.prefix = base
                for p, tag in enumerate(state.page_ids[:base.length // PAGE]):
                    prefixes.setdefault(tag, -p - 2)
            state.prompt_tokens = None
            state.blocks = []
            count = state.position // PAGE + 1
            fresh = []
            for p in range(count):
                key = state.page_ids[p] if p < len(state.page_ids) else None
                if key in prefixes:
                    state.blocks.append(prefixes[key])
                    continue
                block = next(free, None)
                if block is None:
                    block = high
                    high += 1
                if key is not None:
                    prefixes[key] = block
                state.blocks.append(block)
                if p * PAGE < state.position:
                    fresh.append((p, block))
            if fresh:
                uploads.append((state.kv, fresh))

        self._grow(high)
        for kv, fresh in uploads:
            src = np.concatenate([np.arange(p*PAGE, min(kv.length, (p+1)*PAGE)) for p, _ in fresh])
            dst = np.concatenate([b*PAGE + np.arange(min(PAGE, kv.length-p*PAGE)) for p, b in fresh])
            if self.kv_bits == 8 and isinstance(kv, (QuantizedPrefixKV, PagedQ8PrefixKV)):
                reads = mx.array(src, mx.int32)
                writes = mx.array(dst, mx.int32)
                for i in self.layers:
                    qk_i, qv_i = kv.q8_layer(i)
                    self.k_cache[i][writes] = qk_i[0].transpose(1, 0, 2)[reads]
                    self.v_cache[i][writes] = qv_i[0].transpose(1, 0, 2)[reads]
                continue
            for lo, hi, keys, values in kv.segments():
                begin, end = np.searchsorted(src, [lo, hi])
                if begin == end:
                    continue
                reads = mx.array(src[begin:end] - lo, mx.int32)
                writes = mx.array(dst[begin:end], mx.int32)
                if self.kv_bits == 8:
                    sample_val = next(iter(keys.values()), None)
                    already_q8 = sample_val is not None and sample_val.dtype == mx.uint32
                    for i in self.layers:
                        ks = mx.take(keys[i], reads, axis=2)
                        vs = mx.take(values[i], reads, axis=2)
                        qk_i, qv_i = (ks, vs) if already_q8 else quantize_pair(ks, vs)
                        self.k_cache[i][writes] = qk_i[0].transpose(1, 0, 2)
                        self.v_cache[i][writes] = qv_i[0].transpose(1, 0, 2)
                else:
                    for pool, cache in ((self.k_cache, keys), (self.v_cache, values)):
                        for i in self.layers:
                            pool[i][writes] = cache[i][0].transpose(1, 0, 2)[reads]

        if self.kv_bits == 8 and borrowed_source is not None:
            if not isinstance(borrowed_source, (QuantizedPrefixKV, PagedQ8PrefixKV)):
                self.prefix = QuantizedPrefixKV.from_seq_kv(
                    borrowed_source, self.layers, self.head_dim, reclaim=self.reclaim_borrowed_prefix
                )
            else:
                self.prefix = borrowed_source
            for state in states:
                if state.kv is not None and state.kv.base is borrowed_source:
                    state.kv.base = self.prefix

        self.blocks = [s.blocks for s in states]
        occupied = {b for blocks in self.blocks for b in blocks}
        self.free = [i for i in reversed(range(self.capacity)) if i not in occupied]
        self._update_table()
        self.positions = np.array([s.position for s in states], dtype=np.int32)
        self.shared = sum(len(s.page_ids) for s in states) - len(prefixes)
        self.prefix_tags = {key: tag for key, tag in self.prefix_tags.items() if tag in prefixes}
        self._cursor = None

    def _update_table(self):
        width = max(map(len, self.blocks))
        self.table = mx.array([blocks + [-1] * (width - len(blocks))
                               for blocks in self.blocks], mx.int32)

    @property
    def borrowed(self):
        return self.prefix.length // PAGE if self.prefix is not None else 0

    @property
    def pos(self):
        if self._cursor is None:
            changed = False
            for n, blocks in zip(self.positions, self.blocks):
                if n == len(blocks) * PAGE:
                    if not self.free:
                        old = self.capacity
                        self._grow(old + 1)
                        self.free.extend(reversed(range(old, self.capacity)))
                    blocks.append(self.free.pop())
                    changed = True
            if changed:
                self._update_table()
            cascade_groups = (
                find_cascade_groups(self.blocks, self.positions, min_shared_pages=self.min_cascade_pages)
                if self.cascade
                else None
            )
            self._cursor = PageCursor(
                self.positions,
                self.table,
                cascade_groups=cascade_groups,
                adaptive_split=self.adaptive_split,
                allow_split_64=self.allow_split_64,
                chip=self.chip,
                qgroup_override=self.qgroup_override,
                simds_override=self.simds_override,
                fused_slot_write=self.fused_slot_write,
            )
        return self._cursor

    def advance(self):
        self.positions = self.positions + 1
        self._cursor = None


class PagedQ8Wave(PagedWave):
    """Convenience subclass configuring `PagedWave` for packed affine 8-bit KV pages."""

    def __init__(
        self,
        model,
        *,
        reclaim_borrowed_prefix: bool = False,
        cascade: bool = False,
        min_cascade_pages: int = 4,
        adaptive_split: bool = False,
        allow_split_64: bool = False,
        chip: str | None = None,
        qgroup_override: int | None = None,
        simds_override: int | None = None,
        fused_slot_write: bool = False,
        on_demand_growth: bool = False,
        budget: "JointMemoryBudget | None" = None,
    ):
        super().__init__(
            model,
            kv_bits=8,
            reclaim_borrowed_prefix=reclaim_borrowed_prefix,
            cascade=cascade,
            min_cascade_pages=min_cascade_pages,
            adaptive_split=adaptive_split,
            allow_split_64=allow_split_64,
            chip=chip,
            qgroup_override=qgroup_override,
            simds_override=simds_override,
            fused_slot_write=fused_slot_write,
            on_demand_growth=on_demand_growth,
            budget=budget,
        )


# ---------------------------------------------------------------------------
# Roadmap #19: Joint KV / expert memory budget table
# ---------------------------------------------------------------------------

@dataclass
class JointMemoryBudget:
    """Shared unified-memory budget planner across resident weights, experts, #20 scratch, and KV."""

    total_bytes: int
    resident_weight_bytes: int = 0
    min_expert_slot_bytes: int = 0
    scratch_workspace_bytes: int = 0
    system_headroom_bytes: int = 0
    strict: bool = False

    @property
    def kv_budget_bytes(self) -> int:
        reserved = (
            self.resident_weight_bytes
            + self.min_expert_slot_bytes
            + self.scratch_workspace_bytes
            + self.system_headroom_bytes
        )
        return max(0, self.total_bytes - reserved)

    def max_kv_pages(self, bytes_per_page: int) -> int:
        if bytes_per_page <= 0:
            return 0
        return self.kv_budget_bytes // bytes_per_page

    def plan_growth(
        self,
        current_capacity: int,
        required_pages: int,
        bytes_per_page: int,
        *,
        on_demand: bool = True,
    ) -> int:
        """Compute target page capacity without crowding out reserved expert/system budgets."""
        if required_pages <= current_capacity:
            return current_capacity
        max_pages = self.max_kv_pages(bytes_per_page)
        if self.strict and required_pages > max_pages:
            raise MemoryError(
                f"KV demand ({required_pages} pages, {required_pages * bytes_per_page} B) exceeds "
                f"joint KV budget ({max_pages} pages, {self.kv_budget_bytes} B)"
            )
        if on_demand:
            target = required_pages
        else:
            target = max(required_pages, current_capacity + max(4, current_capacity // 4))
            if max_pages >= required_pages:
                target = min(target, max_pages)
        return target

    def to_dict(self, bytes_per_page: int | None = None) -> dict[str, int]:
        out = {
            "total_bytes": self.total_bytes,
            "resident_weight_bytes": self.resident_weight_bytes,
            "min_expert_slot_bytes": self.min_expert_slot_bytes,
            "scratch_workspace_bytes": self.scratch_workspace_bytes,
            "system_headroom_bytes": self.system_headroom_bytes,
            "kv_budget_bytes": self.kv_budget_bytes,
        }
        if bytes_per_page is not None:
            out["max_kv_pages"] = self.max_kv_pages(bytes_per_page)
        return out
