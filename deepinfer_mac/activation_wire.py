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
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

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


def pack_activation(values: np.ndarray):
    """Store sign/mantissa in one byte and exponent in 3 bits, with exact escapes."""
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
    return [scratch[c, : int(sizes[c])].copy() for c in range(n_chunks)]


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
