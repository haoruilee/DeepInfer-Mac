"""Page-table GQA for one-token Qwen decode on Apple Silicon."""
import os
from functools import lru_cache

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
            // Interleave whole pages across partitions, never across rows.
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
def _grouped_attention(borrowed=False, direct=False):
    """Stage each page tile once, or let all eight SIMD groups read it in place."""
    return mx.fast.metal_kernel(
        name=f"qwen_paged_gqa_grouped_{int(borrowed)}_{int(direct)}",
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
            threadgroup bfloat k_tile[TILE*DIM], v_tile[TILE*DIM];
            #endif
            float q[N], acc[N] = {};
            for (uint j = 0; j < N; ++j) q[j] = float(query[(row * HEADS+h)*DIM+lane*N+j]);
            float peak = -INFINITY, mass = 0;
            for (uint p = part; p <= uint(positions[row])/PAGE_SIZE; p += PARTS) {
                int page = pages[row*pages_shape[1]+p];
                uint count = min(uint(PAGE_SIZE), uint(positions[row])+1 - p*PAGE_SIZE);
                for (uint base = 0; base < count; base += TILE) {
                    uint n = min(uint(TILE), count-base);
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
                        size_t off = ((size_t(page)*PAGE_SIZE+base)*KV_HEADS+kv)*DIM;
                        k_tile = keys + off;
                        v_tile = values + off;
                        stride = KV_HEADS*DIM;
                    }
                    #else
                    constexpr uint stride = DIM;
                    for (uint i = tid; i < n*DIM; i += GROUP*32) {
                        size_t offset = ((size_t(page)*PAGE_SIZE+base+i/DIM)*KV_HEADS+kv)*DIM+i%DIM;
                        #if BORROWED
                        if (page < 0) {
                            offset = prefix_offset(page, base+i/DIM, kv, i%DIM, prefix_keys_shape[2], PAGE_SIZE, DIM);
                            k_tile[i] = prefix_keys[offset];
                            v_tile[i] = prefix_values[offset];
                            continue;
                        }
                        #endif
                        k_tile[i] = keys[offset];
                        v_tile[i] = values[offset];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #endif
                    for (uint i = 0; i < n; ++i) {
                        uint off = i*stride+lane*N;
                        float dotp = 0;
                        for (uint j = 0; j < N; ++j) dotp += q[j]*float(k_tile[off+j]);
                        float score = simd_sum(dotp)*rsqrt(float(DIM));
                        if (score > peak) {
                            float decay=exp(peak-score);
                            for (uint j=0; j<N; ++j) acc[j]=acc[j]*decay+float(v_tile[off+j]);
                            mass=mass*decay+1;
                            peak=score;
                        } else {
                            float weight=exp(score-peak);
                            for (uint j=0; j<N; ++j) acc[j]+=weight*float(v_tile[off+j]);
                            mass+=weight;
                        }
                    }
                    #if !DIRECT
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #endif
                }
            }
            uint dst=(row*HEADS+h)*PARTS+part;
            for (uint j=0; j<N; ++j) result[dst*DIM+lane*N+j]=mass>0 ? acc[j]/mass : 0;
            if (!lane) lse[dst]=mass>0 ? peak+log(mass) : -INFINITY;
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


class PageCursor:
    """Shared per-step RoPE offsets, physical write locations and read table."""

    def __init__(self, positions, table):
        self.offsets = mx.array(positions, mx.int32)
        self.table = table
        self.writes = table[mx.arange(len(positions)), self.offsets // PAGE] * PAGE + self.offsets % PAGE
        self.max_pos = int(positions.max())
        # Small batches and waves with short rows can lose more to extra loads than they save.
        self.direct_gqa = (len(positions) >= 4 and os.environ.get("DEEPINFER_DIRECT_GQA") == "1"
                           and int(positions.min()) >= 4096)
        self.parts = min(32, self.max_pos // (PAGE * 4) + 1)

    def attend(self, q, k, v, keys, values, prefix=None):
        rows, heads, _, dim = q.shape
        keys[self.writes] = k.squeeze(2)
        values[self.writes] = v.squeeze(2)
        parts = self.parts
        n_kv = keys.shape[1]
        out_dtype = mx.float32 if parts > 1 else q.dtype
        template = [("HEADS", heads), ("KV_HEADS", n_kv), ("DIM", dim),
                    ("PAGE_SIZE", PAGE), ("PARTS", parts), ("OUT", out_dtype)]
        grouped = self.max_pos >= 4096 and dim == 128 and heads == 8 * n_kv
        if grouped:
            # Direct loads bypass both the tile barriers and the cast into BF16 tiles.
            direct = self.direct_gqa and keys.dtype == values.dtype == mx.bfloat16
            if direct and prefix is not None:
                direct = prefix[0].dtype == prefix[1].dtype == mx.bfloat16
            template += [("GROUP", 8), ("TILE", PAGE if direct else 32)]
            kernel = _grouped_attention(prefix is not None, direct)
        else:
            kernel = _attention(prefix is not None)
        inputs = [q, keys, values, self.table, self.offsets]
        if prefix is not None:
            inputs.extend(prefix)
        out, lse = kernel(
            inputs=inputs, template=template,
            grid=(256 * parts, n_kv if grouped else heads, rows), threadgroup=(256, 1, 1),
            output_shapes=[(rows, heads, parts, dim), (rows, heads, parts)],
            output_dtypes=[out_dtype, mx.float32])
        if parts == 1:
            return out
        return _merge_parts()(
            inputs=[out, lse], template=[("PARTS", parts), ("DIM", dim), ("OUT", q.dtype)],
            grid=(dim, rows * heads, 1), threadgroup=(dim, 1, 1),
            output_shapes=[q.shape], output_dtypes=[q.dtype])[0]


class PagedWave:
    """Physical KV arena for one rolling batch. A row owns only its private tail."""

    def __init__(self, model):
        self.layers = range(model.lo, model.hi)
        self.shape = (model.a.n_kv_heads, model.a.head_dim)
        self.k_cache, self.v_cache = {}, {}
        self.capacity = 0
        self.shared = 0
        self.prefix = None
        self.prefix_tags = {}
        self.next_tag = 0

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

    def _grow(self, required):
        if required <= self.capacity:
            return
        capacity = max(required, self.capacity + max(4, self.capacity // 4))
        for pool in (self.k_cache, self.v_cache):
            for i in self.layers:
                extra = mx.zeros(((capacity - self.capacity) * PAGE, *self.shape), mx.bfloat16)
                pool[i] = mx.concatenate([pool[i], extra]) if self.capacity else extra
        self.capacity = capacity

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
        for state in states:
            if state.kv is None:
                continue
            state.page_ids = self._tag(state.prompt_tokens)
            base = state.kv.base
            while base is not None and base.base is not None:
                base = base.base
            if not active and not prefixes and base is not None and base.length >= 8192:
                # A warmed request can already have a segmented last chunk.
                # Borrow the contiguous root; later segments stay in the arena.
                self.prefix = base
                for p, tag in enumerate(state.page_ids[:base.length // PAGE]):
                    prefixes.setdefault(tag, -p - 2)
            state.prompt_tokens = None
            state.blocks = []
            # Allocate the prompt and first write, not the full output budget.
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
            # Transfer only prompt tokens not already present in the arena.
            src = np.concatenate([np.arange(p*PAGE, min(kv.length, (p+1)*PAGE)) for p, _ in fresh])
            dst = np.concatenate([b*PAGE + np.arange(min(PAGE, kv.length-p*PAGE)) for p, b in fresh])
            for lo, hi, keys, values in kv.segments():
                begin, end = np.searchsorted(src, [lo, hi])
                if begin == end:
                    continue
                reads = mx.array(src[begin:end] - lo, mx.int32)
                writes = mx.array(dst[begin:end], mx.int32)
                for pool, cache in ((self.k_cache, keys), (self.v_cache, values)):
                    for i in self.layers:
                        pool[i][writes] = cache[i][0].transpose(1, 0, 2)[reads]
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
            self._cursor = PageCursor(self.positions, self.table)
        return self._cursor

    def advance(self):
        self.positions = self.positions + 1
        self._cursor = None
