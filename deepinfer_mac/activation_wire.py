"""Lossless BF16 stage-activation wire codec (Metal GPU + GCD multi-core ARM64 + NumPy fallback).

Wire block format (per chunk of up to `_CHUNK = 262,144` uint16 elements, `n % 8 == 0`):
  - byte 0                  : `base` exponent in `0..249` maximizing 7-bin `[base, base+6]` count
  - bytes `1 .. n`          : `(sign << 7) | mantissa_7bit` (`1` byte per element)
  - bytes `1+n .. 1+n+3n/8` : `3` packed bytes per 8 elements (eight 3-bit exponent deltas in `0..7`,
                              where `7` marks an escaped exponent outside `[base, base+6]`)
  - trailing bytes          : raw `uint8` exponents for every escaped element in ascending index order

`pack_activation` / `unpack_activation` dispatch all 512 KiB chunks in parallel across Apple
Silicon CPU cores via macOS Grand Central Dispatch (`dispatch_apply`, zero external dependencies,
zero Metal GPU queue contention on background transport threads). `pack_activation_mlx` is a hybrid
path running the Metal GPU kernel (`di_bf16_wire_pack` via `mx.fast.metal_kernel`) for mantissa
and 3-bit exponent packing while computing per-chunk exponent histograms/bases and escape extraction
on CPU NumPy. `unpack_activation_mlx` allocates an `mx.zeros` unified-memory buffer and runs the GCD
ARM64 C decoder (`di_unpack_bf16_batch`) directly into it (there is no `di_bf16_wire_unpack` Metal
kernel). All paths are 100% bit-for-bit wire-compatible across all 65,536 BF16 bit patterns.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

_CHUNK = 1 << 18
_MIN_VALUES = 1 << 15
_ESCAPE = 7

_C_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#if defined(__APPLE__) && defined(__aarch64__)
#define DI_WIRE_NEON
#include <arm_neon.h>
#include <string.h>

// Eight values share one 24-bit code. Each escape mask describes which
// exponent bytes to gather, and where to put them back on decode.
typedef struct {
    uint8x8_t gather, scatter;
} di_escape_lanes;

static const di_escape_lanes* di_escape_table(void) {
    static di_escape_lanes table[256];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        for (unsigned mask = 0; mask < 256; ++mask) {
            uint8_t gather[8] = {0}, scatter[8];
            const unsigned start = 8 - __builtin_popcount(mask);
            unsigned n = 0;
            for (unsigned j = 0; j < 8; ++j) {
                scatter[j] = 0xff;
                if (mask & (1u << j)) {
                    gather[n] = (uint8_t)j;
                    scatter[j] = (uint8_t)(start + n);
                    ++n;
                }
            }
            table[mask] = (di_escape_lanes){vld1_u8(gather), vld1_u8(scatter)};
        }
    });
    return table;
}

// d is the saturated 3-bit delta. Bit j is set for an escape at lane j.
static inline unsigned di_escape_mask(uint8x8_t d) {
    const uint8x8_t bits = {1, 2, 4, 8, 16, 32, 64, 128};
    return vaddv_u8(vand_u8(vceq_u8(d, vdup_n_u8(7)), bits));
}
#endif

size_t di_pack_bf16_chunk(const uint16_t* restrict src, size_t n, uint8_t* restrict dst) {
    uint32_t hist[256] = {0};
    for (size_t i = 0; i < n; i += 32) {
        hist[(src[i] >> 7) & 0xFFu]++;
    }
    uint32_t win = hist[0] + hist[1] + hist[2] + hist[3] + hist[4] + hist[5] + hist[6];
    uint32_t best_sum = win;
    uint8_t base = 0;
    for (uint32_t b = 1; b <= 249; ++b) {
        win = win - hist[b - 1] + hist[b + 6];
        if (win > best_sum) {
            best_sum = win;
            base = (uint8_t)b;
        }
    }

    dst[0] = base;
    uint8_t* restrict mant_out = dst + 1;
    uint8_t* restrict bits_out = dst + 1 + n;
    uint8_t* restrict esc_out  = dst + 1 + n + (n / 8) * 3;
    size_t n_esc = 0;

    const size_t groups = n / 8;
#ifdef DI_WIRE_NEON
    const di_escape_lanes* table = di_escape_table();
    for (size_t g = 0; g < groups; ++g) {
        uint16x8_t x = vld1q_u16(src + g * 8);
        uint8x8_t e = vshrn_n_u16(x, 7);
        uint8x8_t d = vmin_u8(vsub_u8(e, vdup_n_u8(base)), vdup_n_u8(7));
        vst1_u8(mant_out + g * 8, vbsl_u8(vdup_n_u8(128), vshrn_n_u16(x, 8), vmovn_u16(x)));

        // Pack consecutive 3-bit digits into 6-bit pairs, then 12-bit halves.
        uint16x4_t pairs = vpaddl_u8(vmul_u8(d, (uint8x8_t){1, 8, 1, 8, 1, 8, 1, 8}));
        uint32x2_t halves = vpaddl_u16(vmul_u16(pairs, (uint16x4_t){1, 64, 1, 64}));
        uint32_t code = vget_lane_u32(halves, 0) | (vget_lane_u32(halves, 1) << 12);
        memcpy(bits_out + 3 * g, &code, 3);

        // The caller reserves n escape bytes. At most 8*g are in use, so
        // an 8-byte store fits even when only a prefix will go on the wire.
        unsigned mask = di_escape_mask(d);
        vst1_u8(esc_out + n_esc, vtbl1_u8(e, table[mask].gather));
        n_esc += __builtin_popcount(mask);
    }
#else
    for (size_t g = 0; g < groups; ++g) {
        const uint16_t* restrict v = src + g * 8;
        uint8_t* restrict m = mant_out + g * 8;
        uint8_t d[8];
        for (int j = 0; j < 8; ++j) {
            uint16_t x = v[j];
            m[j] = (uint8_t)((x & 0x7Fu) | ((x >> 8) & 0x80u));
            uint8_t e = (uint8_t)((x >> 7) & 0xFFu);
            uint8_t delta = (uint8_t)(e - base);
            if (delta >= 7u) {
                d[j] = 7u;
                esc_out[n_esc++] = e;
            } else {
                d[j] = delta;
            }
        }
        uint8_t* restrict bp = bits_out + g * 3;
        bp[0] = (uint8_t)(d[0] | (d[1] << 3) | (d[2] << 6));
        bp[1] = (uint8_t)((d[2] >> 2) | (d[3] << 1) | (d[4] << 4) | (d[5] << 7));
        bp[2] = (uint8_t)((d[5] >> 1) | (d[6] << 2) | (d[7] << 5));
    }
#endif
    return 1 + n + groups * 3 + n_esc;
}

void di_pack_bf16_batch(
    const uint16_t* restrict src,
    size_t total_n,
    size_t chunk_size,
    uint8_t* restrict scratch,
    size_t scratch_stride,
    size_t* restrict out_sizes
) {
    const size_t n_chunks = (total_n + chunk_size - 1) / chunk_size;
#ifdef __APPLE__
    if (n_chunks > 1) {
        dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t c) {
            size_t off = c * chunk_size;
            size_t n = (off + chunk_size <= total_n) ? chunk_size : (total_n - off);
            out_sizes[c] = di_pack_bf16_chunk(src + off, n, scratch + c * scratch_stride);
        });
        return;
    }
#endif
    for (size_t c = 0; c < n_chunks; ++c) {
        size_t off = c * chunk_size;
        size_t n = (off + chunk_size <= total_n) ? chunk_size : (total_n - off);
        out_sizes[c] = di_pack_bf16_chunk(src + off, n, scratch + c * scratch_stride);
    }
}

void di_unpack_bf16_chunk(const uint8_t* restrict block, size_t n, uint16_t* restrict dst) {
    const uint8_t base = block[0];
    const uint8_t* restrict mant_in = block + 1;
    const uint8_t* restrict bits_in = block + 1 + n;
    const uint8_t* restrict esc_in  = block + 1 + n + (n / 8) * 3;
    size_t esc_idx = 0;

    const size_t groups = n / 8;
#ifdef DI_WIRE_NEON
    const di_escape_lanes* table = di_escape_table();
    for (size_t g = 0; g < groups; ++g) {
        // Duplicate overlapping byte pairs and shift the corresponding
        // 3-bit fields to the bottom of their lanes. Only read three bytes.
        uint32_t code = 0;
        memcpy(&code, bits_in + g * 3, 3);
        const uint8x16_t pairs = {0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 3, 2, 3};
        const int16x8_t shifts = {0, -3, -6, -1, -4, -7, -2, -5};
        uint8x16_t bytes = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(code)), pairs);
        uint8x8_t d = vand_u8(vmovn_u16(vshlq_u16(vreinterpretq_u16_u8(bytes), shifts)), vdup_n_u8(7));

        unsigned mask = di_escape_mask(d);
        esc_idx += __builtin_popcount(mask);
        // End the load at the last consumed escape. For the first group
        // the preceding bytes belong to the same block (n >= 8). An index
        // of 0xff leaves non-escape lanes untouched, even in the final group.
        // With no escapes, use the local mantissas as a don't-care window.
        // This avoids repeatedly loading across the same page boundary.
        const uint8_t* mant = mant_in + 8 * g;
        uint8x8_t window = vld1_u8(mask ? esc_in + esc_idx - 8 : mant);
        uint8x8_t e = vtbx1_u8(vadd_u8(d, vdup_n_u8(base)), window, table[mask].scatter);
        uint8x8_t m = vld1_u8(mant);
        // Apple Silicon is little-endian: the exponent spans bytes 0 and 1.
        uint8x8x2_t words = {{vsli_n_u8(m, e, 7), vsri_n_u8(m, e, 1)}};
        vst2_u8((uint8_t*)(dst + g * 8), words);
    }
#else
    for (size_t g = 0; g < groups; ++g) {
        const uint8_t* restrict bp = bits_in + g * 3;
        const uint8_t a = bp[0], b = bp[1], c = bp[2];
        uint8_t d[8];
        d[0] = a & 7u;
        d[1] = (a >> 3) & 7u;
        d[2] = (uint8_t)((a >> 6) | ((b & 1u) << 2));
        d[3] = (b >> 1) & 7u;
        d[4] = (b >> 4) & 7u;
        d[5] = (uint8_t)((b >> 7) | ((c & 3u) << 1));
        d[6] = (c >> 2) & 7u;
        d[7] = (c >> 5) & 7u;

        const uint8_t* restrict m = mant_in + g * 8;
        uint16_t* restrict out = dst + g * 8;
        for (int j = 0; j < 8; ++j) {
            uint8_t e = (d[j] == 7u) ? esc_in[esc_idx++] : (uint8_t)(d[j] + base);
            uint16_t mj = m[j];
            out[j] = (uint16_t)((mj & 0x7Fu) | ((mj & 0x80u) << 8) | ((uint16_t)e << 7));
        }
    }
#endif
}

void di_unpack_bf16_batch(
    const uintptr_t* restrict block_ptrs,
    size_t n_chunks,
    size_t total_n,
    size_t chunk_size,
    uint16_t* restrict dst
) {
#ifdef __APPLE__
    if (n_chunks > 1) {
        dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t c) {
            size_t off = c * chunk_size;
            size_t n = (off + chunk_size <= total_n) ? chunk_size : (total_n - off);
            di_unpack_bf16_chunk((const uint8_t*)block_ptrs[c], n, dst + off);
        });
        return;
    }
#endif
    for (size_t c = 0; c < n_chunks; ++c) {
        size_t off = c * chunk_size;
        size_t n = (off + chunk_size <= total_n) ? chunk_size : (total_n - off);
        di_unpack_bf16_chunk((const uint8_t*)block_ptrs[c], n, dst + off);
    }
}
"""


@lru_cache(maxsize=1)
def _native_lib():
    cc = shutil.which("cc") or shutil.which("clang")
    if not cc:
        return None
    digest = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:12]
    out_dir = Path(tempfile.gettempdir()) / "deepinfer_mac_native"
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_path = out_dir / f"activation_wire_{digest}.dylib"
    if not lib_path.exists():
        src_path = None
        tmp_lib = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=out_dir,
                prefix=f"activation_wire_{digest}.{os.getpid()}.",
                suffix=".c",
                delete=False,
            ) as sf:
                sf.write(_C_SOURCE)
                src_path = Path(sf.name)
            with tempfile.NamedTemporaryFile(
                dir=out_dir,
                prefix=f"activation_wire_{digest}.{os.getpid()}.",
                suffix=".dylib",
                delete=False,
            ) as lf:
                tmp_lib = Path(lf.name)
            subprocess.run(
                [cc, "-O3", "-std=c11", "-shared", "-fPIC", str(src_path), "-o", str(tmp_lib)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            os.replace(tmp_lib, lib_path)
            tmp_lib = None
        except Exception:
            if not lib_path.exists():
                return None
        finally:
            if src_path is not None:
                try:
                    src_path.unlink(missing_ok=True)
                except OSError:
                    pass
            if tmp_lib is not None:
                try:
                    tmp_lib.unlink(missing_ok=True)
                except OSError:
                    pass
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.di_pack_bf16_chunk.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        lib.di_pack_bf16_chunk.restype = ctypes.c_size_t
        lib.di_pack_bf16_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ]
        lib.di_pack_bf16_batch.restype = None
        lib.di_unpack_bf16_chunk.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        lib.di_unpack_bf16_chunk.restype = None
        lib.di_unpack_bf16_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
        ]
        lib.di_unpack_bf16_batch.restype = None
        return lib
    except Exception:
        return None


def _pack_chunk_numpy(values: np.ndarray) -> np.ndarray:
    n = len(values)
    exp = (values >> 7).astype(np.uint8)
    hist = np.bincount(exp[::32], minlength=256)
    base = int(np.argmax(np.convolve(hist, np.ones(_ESCAPE, dtype=np.int32), mode="valid")))
    deltas = exp - base
    escaped = deltas >= _ESCAPE
    exceptions = exp[escaped]
    deltas[escaped] = _ESCAPE
    d = deltas.reshape(-1, 8)
    out = np.empty(1 + n + d.shape[0] * 3 + exceptions.size, dtype=np.uint8)
    out[0] = base
    out[1 : 1 + n] = (values & 127) | ((values >> 8) & 128)
    bits = out[1 + n : 1 + n + d.shape[0] * 3].reshape(-1, 3)
    bits[:, 0] = d[:, 0] | d[:, 1] << 3 | d[:, 2] << 6
    bits[:, 1] = d[:, 2] >> 2 | d[:, 3] << 1 | d[:, 4] << 4 | d[:, 5] << 7
    bits[:, 2] = d[:, 5] >> 1 | d[:, 6] << 2 | d[:, 7] << 5
    out[1 + n + d.shape[0] * 3 :] = exceptions
    return out


def pack_activation_numpy(values: np.ndarray):
    """Reference pure-NumPy encoder retained for differential verification and fallback."""
    if values.dtype != np.uint16 or values.size < _MIN_VALUES or values.size % 8:
        return None
    flat = values.reshape(-1)
    blocks = [_pack_chunk_numpy(flat[i : i + _CHUNK]) for i in range(0, flat.size, _CHUNK)]
    return blocks if sum(b.nbytes for b in blocks) < values.nbytes else None


def unpack_activation_numpy(shape, blocks) -> np.ndarray:
    """Reference pure-NumPy decoder retained for differential verification and fallback."""
    out = np.empty(shape, dtype=np.uint16)
    flat = out.reshape(-1)
    for i, block in enumerate(blocks):
        dest = flat[i * _CHUNK : (i + 1) * _CHUNK]
        n = dest.size
        end = 1 + n + n // 8 * 3
        mantissa = block[1 : 1 + n].astype(np.uint16)
        a, b, c = block[1 + n : end].reshape(-1, 3).T
        d = np.empty((n // 8, 8), dtype=np.uint8)
        d[:, 0] = a & 7
        d[:, 1] = a >> 3 & 7
        d[:, 2] = a >> 6 | (b & 1) << 2
        d[:, 3] = b >> 1 & 7
        d[:, 4] = b >> 4 & 7
        d[:, 5] = b >> 7 | (c & 3) << 1
        d[:, 6] = c >> 2 & 7
        d[:, 7] = c >> 5
        exponents = d.reshape(-1)
        escaped = exponents == _ESCAPE
        exponents += block[0]
        exponents[escaped] = block[end:]
        dest[:] = (mantissa & 127) | (mantissa & 128) << 8 | exponents.astype(np.uint16) << 7
    return out


def pack_activation(values: np.ndarray, *, compact: bool = True):
    """Pack BF16 values into independent blocks, or scratch views for immediate scatter/gather.

    With compact=False even one live block pins the full native scratch allocation.
    Use views only while sending a frame, never to queue or cache the encoded data.
    """
    if values.dtype != np.uint16 or values.size < _MIN_VALUES or values.size % 8:
        return None
    lib = _native_lib()
    if lib is None:
        return pack_activation_numpy(values)
    flat = np.ascontiguousarray(values, dtype=np.uint16).reshape(-1)
    total_n = flat.size
    n_chunks = (total_n + _CHUNK - 1) // _CHUNK
    stride = 1 + 2 * _CHUNK + (_CHUNK // 8) * 3
    scratch = np.empty((n_chunks, stride), dtype=np.uint8)
    sizes = np.empty(n_chunks, dtype=np.uintp)
    lib.di_pack_bf16_batch(
        flat.ctypes.data, total_n, _CHUNK, scratch.ctypes.data, stride, sizes.ctypes.data
    )
    total_bytes = int(sizes.sum())
    if total_bytes >= values.nbytes:
        return None
    blocks = [scratch[c, : int(sizes[c])] for c in range(n_chunks)]
    return [b.copy() for b in blocks] if compact else blocks


def unpack_activation(shape, blocks) -> np.ndarray:
    """Restore the original uint16 bit patterns without floating-point conversion."""
    lib = _native_lib()
    if lib is None:
        return unpack_activation_numpy(shape, blocks)
    out = np.empty(shape, dtype=np.uint16)
    flat = out.reshape(-1)
    c_blocks = [np.ascontiguousarray(b, dtype=np.uint8) for b in blocks]
    ptrs = np.array([b.ctypes.data for b in c_blocks], dtype=np.uintp)
    lib.di_unpack_bf16_batch(ptrs.ctypes.data, len(c_blocks), flat.size, _CHUNK, flat.ctypes.data)
    return out


# -- Hybrid Metal GPU Pack Kernel & GCD Unified-Memory MLX Unpack Entry Points

@lru_cache(maxsize=1)
def _metal_pack_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="di_bf16_wire_pack",
        input_names=["src", "bases", "chunk_lens"],
        output_names=["mantissa", "packed_bits", "esc_masks", "raw_exps"],
        source="""
            uint g = thread_position_in_grid.x;
            uint c = thread_position_in_grid.y;
            uint clen = chunk_lens[c];
            if (g * 8 >= clen) return;

            uint8_t base = bases[c];
            size_t in_base = size_t(c) * CHUNK + size_t(g) * 8;
            size_t b_base  = size_t(c) * (CHUNK / 8 * 3) + size_t(g) * 3;
            size_t m_idx   = size_t(c) * (CHUNK / 8) + size_t(g);

            uint8_t d[8];
            uint8_t emask = 0;
            for (uint j = 0; j < 8; ++j) {
                uint16_t x = src[in_base + j];
                mantissa[in_base + j] = uint8_t((x & 0x7Fu) | ((x >> 8) & 0x80u));
                uint8_t e = uint8_t((x >> 7) & 0xFFu);
                raw_exps[in_base + j] = e;
                uint8_t delta = uint8_t(e - base);
                if (delta >= 7u) {
                    d[j] = 7u;
                    emask |= uint8_t(1u << j);
                } else {
                    d[j] = delta;
                }
            }
            packed_bits[b_base + 0] = uint8_t(d[0] | (d[1] << 3) | (d[2] << 6));
            packed_bits[b_base + 1] = uint8_t((d[2] >> 2) | (d[3] << 1) | (d[4] << 4) | (d[5] << 7));
            packed_bits[b_base + 2] = uint8_t((d[5] >> 1) | (d[6] << 2) | (d[7] << 5));
            esc_masks[m_idx] = emask;
        """,
    )


def pack_activation_mlx(tensor):
    """Hybrid Metal GPU (`di_bf16_wire_pack`) + CPU NumPy (histogram/base and escape extraction)
    encoder producing wire blocks bit-identical to `pack_activation`."""
    import mlx.core as mx

    u16 = tensor.view(mx.uint16) if tensor.dtype == mx.bfloat16 else tensor
    if u16.dtype != mx.uint16 or u16.size < _MIN_VALUES or u16.size % 8:
        return None
    flat = mx.contiguous(u16.reshape(-1))
    total_n = flat.size
    n_chunks = (total_n + _CHUNK - 1) // _CHUNK
    padded_n = n_chunks * _CHUNK
    flat_pad = (
        mx.concatenate([flat, mx.zeros((padded_n - total_n,), dtype=mx.uint16)])
        if padded_n != total_n
        else flat
    )
    chunks = flat_pad.reshape(n_chunks, _CHUNK)

    sampled = np.asarray(((chunks[:, ::32] >> 7) & 0xFF).astype(mx.uint8))
    chunk_lens_np = np.array(
        [min(_CHUNK, total_n - c * _CHUNK) for c in range(n_chunks)], dtype=np.uint32
    )
    bases_np = np.empty(n_chunks, dtype=np.uint8)
    ones7 = np.ones(_ESCAPE, dtype=np.int32)
    for c in range(n_chunks):
        s_len = (int(chunk_lens_np[c]) + 31) // 32
        hist = np.bincount(sampled[c, :s_len], minlength=256)
        bases_np[c] = int(np.argmax(np.convolve(hist, ones7, mode="valid")))

    groups_per_chunk = _CHUNK // 8
    mant, pbits, emasks, rexps = _metal_pack_kernel()(
        inputs=[chunks, mx.array(bases_np, dtype=mx.uint8), mx.array(chunk_lens_np, dtype=mx.uint32)],
        template=[("CHUNK", _CHUNK)],
        grid=(groups_per_chunk, n_chunks, 1),
        threadgroup=(min(256, groups_per_chunk), 1, 1),
        output_shapes=[
            (n_chunks, _CHUNK),
            (n_chunks, groups_per_chunk * 3),
            (n_chunks, groups_per_chunk),
            (n_chunks, _CHUNK),
        ],
        output_dtypes=[mx.uint8, mx.uint8, mx.uint8, mx.uint8],
    )
    mx.eval(mant, pbits, emasks, rexps)

    mant_mv = memoryview(mant).cast("B")
    pbits_mv = memoryview(pbits).cast("B")
    emasks_np = np.asarray(emasks)
    rexps_np = np.asarray(rexps)

    blocks = []
    wire_bytes = 0
    raw_limit = total_n * 2
    for c in range(n_chunks):
        n = int(chunk_lens_np[c])
        g_cnt = n // 8
        cmask = emasks_np[c, :g_cnt]
        if np.any(cmask):
            escaped_bool = np.unpackbits(cmask, bitorder="little")
            exceptions = rexps_np[c, :n][escaped_bool.astype(bool)]
        else:
            exceptions = np.empty(0, dtype=np.uint8)
        blk = np.empty(1 + n + g_cnt * 3 + exceptions.size, dtype=np.uint8)
        blk[0] = bases_np[c]
        blk[1 : 1 + n] = np.frombuffer(mant_mv[c * _CHUNK : c * _CHUNK + n], dtype=np.uint8)
        blk[1 + n : 1 + n + g_cnt * 3] = np.frombuffer(
            pbits_mv[c * groups_per_chunk * 3 : c * groups_per_chunk * 3 + g_cnt * 3],
            dtype=np.uint8,
        )
        if exceptions.size:
            blk[1 + n + g_cnt * 3 :] = exceptions
        wire_bytes += blk.nbytes
        blocks.append(blk)
    return blocks if wire_bytes < raw_limit else None


def unpack_activation_mlx(shape, blocks, *, as_bfloat16: bool = True):
    """Unpack wire `blocks` via GCD ARM64 C (`di_unpack_bf16_batch`, falling back to NumPy) into a
    newly allocated, evaluated `mx.zeros` unified-memory buffer (not a Metal GPU kernel)."""
    import mlx.core as mx

    lib = _native_lib()
    if lib is None:
        t = mx.array(unpack_activation_numpy(shape, blocks))
        return t.view(mx.bfloat16) if as_bfloat16 else t
    out_mx = mx.zeros(shape, dtype=mx.uint16)
    mx.eval(out_mx)
    mv = memoryview(out_mx).cast("B")
    dst_np = np.frombuffer(mv, dtype=np.uint16)
    c_blocks = [np.ascontiguousarray(b, dtype=np.uint8) for b in blocks]
    ptrs = np.array([b.ctypes.data for b in c_blocks], dtype=np.uintp)
    lib.di_unpack_bf16_batch(ptrs.ctypes.data, len(c_blocks), dst_np.size, _CHUNK, dst_np.ctypes.data)
    return out_mx.view(mx.bfloat16) if as_bfloat16 else out_mx


# -- #29 Session-Negotiated Link-Benefit Compression Gate

SUPPORTED_WIRE_MODES: tuple[str, ...] = ("bf16", "cpu", "metal", "numpy")


@dataclass(frozen=True)
class LinkBenefitDecision:
    """Result of comparing `(raw_bytes - compressed_bytes) / measured_bw` vs codec + queue overhead."""

    selected_mode: str
    compress: bool
    raw_bytes: int
    compressed_bytes: int
    measured_bw_bytes_s: float
    transfer_saving_s: float
    unmasked_codec_s: float
    queue_overhead_s: float
    net_saving_s: float
    reason: str
    session_fixed: bool = True


def evaluate_link_benefit(
    raw_bytes: int,
    compressed_bytes: int,
    measured_bw_bytes_s: float,
    unmasked_codec_s: float,
    queue_overhead_s: float = 0.0,
    *,
    candidate_mode: str = "cpu",
) -> LinkBenefitDecision:
    """Enable compression only when saved transfer time strictly beats unmasked codec + queue time."""
    if candidate_mode not in SUPPORTED_WIRE_MODES:
        raise ValueError(f"unsupported wire mode {candidate_mode!r}; expected one of {SUPPORTED_WIRE_MODES}")
    raw_b = int(raw_bytes)
    comp_b = int(compressed_bytes)
    bw = float(measured_bw_bytes_s)
    codec_s = max(0.0, float(unmasked_codec_s))
    queue_s = max(0.0, float(queue_overhead_s))
    if candidate_mode == "bf16" or raw_b <= 0 or comp_b >= raw_b or bw <= 0.0:
        return LinkBenefitDecision(
            selected_mode="bf16",
            compress=False,
            raw_bytes=raw_b,
            compressed_bytes=comp_b,
            measured_bw_bytes_s=bw,
            transfer_saving_s=0.0,
            unmasked_codec_s=codec_s,
            queue_overhead_s=queue_s,
            net_saving_s=0.0,
            reason="no_byte_savings_or_invalid_bw" if candidate_mode != "bf16" else "raw_mode_requested",
        )
    saving_s = (raw_b - comp_b) / bw
    overhead_s = codec_s + queue_s
    net_s = saving_s - overhead_s
    if net_s > 0.0:
        return LinkBenefitDecision(
            selected_mode=candidate_mode,
            compress=True,
            raw_bytes=raw_b,
            compressed_bytes=comp_b,
            measured_bw_bytes_s=bw,
            transfer_saving_s=saving_s,
            unmasked_codec_s=codec_s,
            queue_overhead_s=queue_s,
            net_saving_s=net_s,
            reason="transfer_saving_exceeds_codec_and_queue",
        )
    return LinkBenefitDecision(
        selected_mode="bf16",
        compress=False,
        raw_bytes=raw_b,
        compressed_bytes=comp_b,
        measured_bw_bytes_s=bw,
        transfer_saving_s=saving_s,
        unmasked_codec_s=codec_s,
        queue_overhead_s=queue_s,
        net_saving_s=net_s,
        reason="codec_and_queue_exceed_transfer_saving",
    )


class WireSession:
    """Session-locked activation wire format (#29).

    Once negotiated at session establishment, the format cannot be switched mid-frame without
    explicitly creating a new `WireSession`.
    """

    def __init__(self, decision: LinkBenefitDecision, session_id: str = "default"):
        self.decision = decision
        self.mode = decision.selected_mode
        self.compress = decision.compress
        self.session_id = str(session_id)

    def assert_frame_mode(self, mode: str) -> None:
        if mode != self.mode:
            raise ValueError(
                f"wire session {self.session_id!r} is locked to {self.mode!r}; "
                f"mid-frame switch to {mode!r} rejected without renegotiation"
            )

    def encode_frame(self, values: np.ndarray, *, frame_mode: str | None = None):
        """Encode one uint16 BF16-bit activation using the locked session mode.

        Returns `(tag, payload)` where `payload` is raw `values` under `"bf16"`, packed blocks
        under a compressed mode, or `(f"{self.mode}:raw_passthrough", values)` when a single
        incompressible tensor must pass raw inside the negotiated compressed session envelope.
        """
        if frame_mode is not None:
            self.assert_frame_mode(frame_mode)
        if not self.compress:
            return ("bf16", values)
        if self.mode == "cpu":
            blocks = pack_activation(values)
        elif self.mode == "numpy":
            blocks = pack_activation_numpy(values)
        elif self.mode == "metal":
            import mlx.core as mx
            blocks = pack_activation_mlx(mx.array(values).view(mx.bfloat16))
        else:
            raise ValueError(f"unsupported compressed mode {self.mode!r}")
        if blocks is None:
            # Incompressible chunk under a compressed session: carry raw payload explicitly inside
            # the negotiated compressed framing envelope without renegotiating the session mode.
            return (f"{self.mode}:raw_passthrough", values)
        return (self.mode, blocks)

    def decode_frame(self, shape, tag: str, payload, *, frame_mode: str | None = None) -> np.ndarray:
        if frame_mode is not None:
            self.assert_frame_mode(frame_mode)
        if tag == f"{self.mode}:raw_passthrough" and self.compress:
            return np.asarray(payload, dtype=np.uint16).reshape(shape)
        self.assert_frame_mode(tag)
        if not self.compress:
            return np.asarray(payload, dtype=np.uint16).reshape(shape)
        if self.mode == "cpu":
            return unpack_activation(shape, payload)
        if self.mode == "numpy":
            return unpack_activation_numpy(shape, payload)
        if self.mode == "metal":
            return np.array(unpack_activation_mlx(shape, payload, as_bfloat16=False), copy=True)
        raise ValueError(f"unsupported compressed mode {self.mode!r}")


def negotiate_wire_session(
    local_supported: tuple[str, ...] | list[str] | set[str],
    remote_supported: tuple[str, ...] | list[str] | set[str],
    *,
    raw_bytes: int,
    compressed_bytes: int,
    measured_bw_bytes_s: float,
    codec_costs_s: dict[str, float] | None = None,
    queue_overhead_s: float = 0.0,
    forced_mode: str | None = None,
    session_id: str = "session-0",
) -> WireSession:
    """Negotiate and lock one mutually supported wire mode at session establishment."""
    common = [m for m in SUPPORTED_WIRE_MODES if m in set(local_supported) and m in set(remote_supported)]
    if not common:
        raise ValueError(f"no mutually supported wire modes between {local_supported!r} and {remote_supported!r}")
    costs = codec_costs_s or {}
    if forced_mode is not None:
        if forced_mode not in common:
            raise ValueError(f"forced mode {forced_mode!r} not in mutually supported modes {common!r}")
        dec = evaluate_link_benefit(
            raw_bytes, compressed_bytes, measured_bw_bytes_s,
            costs.get(forced_mode, 0.0), queue_overhead_s, candidate_mode=forced_mode,
        )
        if forced_mode == "bf16":
            return WireSession(dec, session_id=session_id)
        forced_dec = LinkBenefitDecision(
            selected_mode=forced_mode, compress=True, raw_bytes=int(raw_bytes),
            compressed_bytes=int(compressed_bytes), measured_bw_bytes_s=float(measured_bw_bytes_s),
            transfer_saving_s=dec.transfer_saving_s, unmasked_codec_s=dec.unmasked_codec_s,
            queue_overhead_s=dec.queue_overhead_s, net_saving_s=dec.net_saving_s,
            reason="forced_negotiated_mode", session_fixed=True,
        )
        return WireSession(forced_dec, session_id=session_id)

    best: LinkBenefitDecision | None = None
    for mode in common:
        if mode == "bf16":
            continue
        cand = evaluate_link_benefit(
            raw_bytes, compressed_bytes, measured_bw_bytes_s,
            costs.get(mode, float("inf")), queue_overhead_s, candidate_mode=mode,
        )
        if cand.compress and (best is None or cand.net_saving_s > best.net_saving_s):
            best = cand
    if best is None:
        if "bf16" not in common:
            raise ValueError(f"no beneficial compressed mode and 'bf16' unavailable in {common!r}")
        best = evaluate_link_benefit(
            raw_bytes, compressed_bytes, measured_bw_bytes_s, 0.0, queue_overhead_s, candidate_mode="bf16"
        )
    return WireSession(best, session_id=session_id)


def benchmark_codec_on_activation(
    values_u16: np.ndarray,
    *,
    modes: tuple[str, ...] = ("cpu", "metal"),
    reps: int = 3,
) -> dict:
    """Measure exact compressed size and encode/decode wall time across codecs on `values_u16`."""
    arr = np.ascontiguousarray(values_u16, dtype=np.uint16)
    out = {"shape": list(arr.shape), "raw_bytes": int(arr.nbytes), "reps": int(reps), "modes": {}}
    for mode in modes:
        if mode == "cpu":
            enc_fn = pack_activation
            dec_fn = unpack_activation
        elif mode == "numpy":
            enc_fn = pack_activation_numpy
            dec_fn = unpack_activation_numpy
        elif mode == "metal":
            import mlx.core as mx
            enc_fn = lambda a: pack_activation_mlx(mx.array(a).view(mx.bfloat16))  # noqa: E731
            dec_fn = lambda sh, bl: np.array(unpack_activation_mlx(sh, bl, as_bfloat16=False), copy=True)  # noqa: E731
        else:
            raise ValueError(f"unsupported benchmark mode {mode!r}")
        # Warmup
        wb = enc_fn(arr)
        if wb is not None:
            _ = dec_fn(arr.shape, wb)
        enc_ts, dec_ts, wire_b, ok = [], [], arr.nbytes, True
        for _ in range(reps):
            t0 = time.perf_counter()
            bl = enc_fn(arr)
            t1 = time.perf_counter()
            if bl is None:
                enc_ts.append(t1 - t0)
                dec_ts.append(0.0)
                wire_b = arr.nbytes
                continue
            rt = dec_fn(arr.shape, bl)
            t2 = time.perf_counter()
            enc_ts.append(t1 - t0)
            dec_ts.append(t2 - t1)
            wire_b = sum(b.nbytes for b in bl)
            ok = ok and bool(np.array_equal(rt, arr))
        enc_med = float(np.median(enc_ts))
        dec_med = float(np.median(dec_ts))
        out["modes"][mode] = {
            "wire_bytes": int(wire_b),
            "ratio": float(wire_b) / max(1, arr.nbytes),
            "encode_ms": enc_med * 1e3,
            "decode_ms": dec_med * 1e3,
            "total_codec_ms": (enc_med + dec_med) * 1e3,
            "bit_exact": ok,
        }
    return out
