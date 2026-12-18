#!/usr/bin/env python3
"""codec.py — exact ports of llama.cpp ggml reference quantization codecs.

Ported 1:1 from ~/llama.cpp/ggml/src/ggml-quants.c (2026-12 source tree):
  - quantize_row_q6_K_ref  (line ~1869)  + make_qx_quants (line ~628)
  - dequantize_row_q6_K    (line ~1939)
  - quantize_row_q8_0_ref  (line ~276)
  - dequantize_row_q8_0    (line ~553)
  - nearest_int            (line ~621)  [bit-trick round-to-nearest-even]

Block layouts (ggml-common.h):
  block_q6_K: ql[128] | qh[64] | scales[16] (int8) | d (fp16)   = 210 B / 256 w
  block_q8_0: d (fp16) | qs[32] (int8)                           =  34 B /  32 w

All float math is float32 (C `float`); fp16 is numpy float16 (IEEE binary16,
round-to-nearest-even — same as GGML_FP32_TO_FP16).

KNOWN fidelity caveats:
  - Sums in make_qx_quants use exact C-order sequential float32 accumulation
    (_seq_sum16), not numpy pairwise summation, so near-tie refinement
    decisions match C bit-for-bit. Verified vs the C reference via
    compare_c.py (python == C on all tested tensors).
  - No imatrix support (quant_weights=NULL path only). The working weights'
    Q6_K expert tensors were NOT produced by the plain ref codec (verified:
    C ref requant != original bytes, ~2.3% differ, float err ~1e-3..5e-3) —
    they carry imatrix/Unsloth-custom optimization. Implication: requantizing
    an untouched Q6_K block does NOT reproduce its original bytes. Edits must
    therefore be surgical: requantize only blocks actually changed, preserve
    all other bytes verbatim.
"""
import numpy as np

QK_K = 256
Q6_K_BLOCK = 210
QK8_0 = 32
Q8_0_BLOCK = 34
GROUP_MAX_EPS = np.float32(1e-15)
_MAGIC = np.float32(12582912.0)  # 1.5 * 2^23, nearest_int bit trick


def nearest_int(x):
    """Exact port of ggml-quants.c nearest_int: round-to-nearest-even via
    float32 bit trick. Input must be float32, |x| <= 4194303 (asserted in C)."""
    val = (x.astype(np.float32) + _MAGIC).astype(np.float32)
    i = val.view(np.int32)
    return ((i & np.int32(0x007fffff)) - np.int32(0x00400000)).astype(np.int64)


def _round_half_away(x):
    """C roundf(): round half away from zero (used by Q8_0 quantization)."""
    return np.sign(x) * np.floor(np.abs(x) + np.float32(0.5))


# ---------------------------------------------------------------- Q6_K ----
def dequant_q6_k(buf):
    """uint8 buffer (nb*210,) -> float32 array (nb*256,)."""
    buf = np.frombuffer(buf, dtype=np.uint8)
    nb = buf.size // Q6_K_BLOCK
    b = buf[: nb * Q6_K_BLOCK].reshape(nb, Q6_K_BLOCK)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(nb)  # (nb,)
    ql = b[:, 0:128]                                                 # (nb,128)
    qh = b[:, 128:192]                                               # (nb,64)
    sc = b[:, 192:208].view(np.int8).astype(np.float32)              # (nb,16)

    # scale index for each of the 128 positions within a group:
    #   p = l + 32k (k = p//32, l = p%32);  is = l//16;  sc_idx = is + 2k
    #   group g uses scales 8g..8g+7 (C: sc += 8 per group)
    p = np.arange(128)
    sc_idx = ((p % 32) // 16 + 2 * (p // 32)).astype(np.intp)  # values 0..7

    ql_g = ql.reshape(nb, 2, 64)
    qh_g = qh.reshape(nb, 2, 32)
    out = np.empty((nb, 256), dtype=np.float32)
    for g in range(2):
        lo_a = ql_g[:, g, 0:32] & 0xF       # weights l        (low nibble)
        hi_a = ql_g[:, g, 0:32] >> 4        # weights l+64     (high nibble)
        lo_b = ql_g[:, g, 32:64] & 0xF      # weights l+32
        hi_b = ql_g[:, g, 32:64] >> 4       # weights l+96
        q1 = (lo_a | ((qh_g[:, g, 0:32] & 3) << 4)).astype(np.float32) - 32
        q2 = (lo_b | (((qh_g[:, g, 0:32] >> 2) & 3) << 4)).astype(np.float32) - 32
        q3 = (hi_a | (((qh_g[:, g, 0:32] >> 4) & 3) << 4)).astype(np.float32) - 32
        q4 = (hi_b | (((qh_g[:, g, 0:32] >> 6) & 3) << 4)).astype(np.float32) - 32
        # C order: y[l + 32k] = q_{k+1}[l]  ->  stack on axis=1, then flatten
        q = np.stack([q1, q2, q3, q4], axis=1).reshape(nb, 128)
        s = sc[:, sc_idx + 8 * g]
        out[:, g * 128:(g + 1) * 128] = d[:, None] * s * q
    return out.reshape(-1)


def _seq_sum16(a):
    """Sum the last axis (16 elems) in exact C order: strict left-to-right
    float32 accumulation (numpy's pairwise summation can differ by ulps and
    flip near-tie refinement decisions)."""
    acc = a[..., 0].copy()
    for i in range(1, a.shape[-1]):
        acc = acc + a[..., i]
    return acc


def quant_q6_k(x):
    """float32 array (multiple of 256,) -> uint8 buffer (nb*210,).
    Faithful port of quantize_row_q6_K_ref (rmse_type=1, qw=NULL)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = x.size
    assert n % QK_K == 0
    nb = n // QK_K
    xb = x.reshape(nb, 16, 16)  # 16 sub-blocks of 16 elements

    # ---- pass 1: make_qx_quants(16, 32, ...) per sub-block ----
    ax = np.abs(xb)
    amax = ax.max(axis=2)                                   # (nb,16)
    idx = np.argmax(ax, axis=2)                             # first max wins, like C
    maxv = np.take_along_axis(xb, idx[..., None], axis=2)[..., 0]  # signed
    ok = amax >= GROUP_MAX_EPS

    iscale = np.where(ok, np.float32(-32.0) / np.where(ok, maxv, 1.0),
                      np.float32(0.0)).astype(np.float32)
    l = np.clip(nearest_int(iscale[..., None] * xb), -32, 31)
    lf = l.astype(np.float32)                 # float32 copy for arithmetic
    L = (l + 32).astype(np.int64)
    L[~ok] = 0

    w = (xb * xb).astype(np.float32)                        # rmse_type=1 weights
    # C: sumlx += w*x[i]*l  ->  (w*x)*l, sequential;  suml2 += w*l*l  ->  (w*l)*l
    sumlx = _seq_sum16(w * xb * lf)
    suml2 = _seq_sum16(w * lf * lf)
    scale = np.where(suml2 != 0, sumlx / np.where(suml2 != 0, suml2, 1.0),
                     np.float32(0.0)).astype(np.float32)
    best = (scale * sumlx).astype(np.float32)

    # ---- refinement: is in [-9..9], is != 0 ----
    for is_ in range(-9, 10):
        if is_ == 0:
            continue
        num = (np.float32(32.0) + np.float32(0.1) * np.float32(is_)).astype(np.float32)
        iscale2 = ((-num) / np.where(ok, maxv, 1.0)).astype(np.float32)
        iscale2 = np.where(ok, iscale2, np.float32(0.0)).astype(np.float32)
        l2 = np.clip(nearest_int(iscale2[..., None] * xb), -32, 31)
        l2f = l2.astype(np.float32)
        sumlx2 = _seq_sum16(w * xb * l2f)
        suml22 = _seq_sum16(w * l2f * l2f)
        better = (suml22 > 0) & ((sumlx2 * sumlx2) > (best * suml22)) & ok
        if not better.any():
            continue
        L = np.where(better[..., None], (l2 + 32).astype(np.int64), L)
        new_scale = np.where(suml22 != 0, sumlx2 / np.where(suml22 != 0, suml22, 1.0),
                             np.float32(0.0)).astype(np.float32)
        scale = np.where(better, new_scale, scale)
        best = np.where(better, (new_scale * sumlx2).astype(np.float32), best)

    # ---- block level ----
    abs_scale = np.abs(scale)
    bmax_idx = np.argmax(abs_scale, axis=1)                 # (nb,)
    max_scale = np.take_along_axis(scale, bmax_idx[:, None], axis=1)[:, 0]
    max_abs_scale = abs_scale[np.arange(nb), bmax_idx]
    zero_block = max_abs_scale < GROUP_MAX_EPS

    iscale_b = np.where(~zero_block, np.float32(-128.0) / np.where(~zero_block, max_scale, 1.0),
                        np.float32(0.0)).astype(np.float32)
    d_f32 = np.where(~zero_block, np.float32(1.0) / np.where(~zero_block, iscale_b, 1.0),
                     np.float32(0.0)).astype(np.float32)
    d_f16 = d_f32.astype(np.float16)
    # NOTE: second pass uses the fp16-ROUNDED d (as C does: GGML_FP16_TO_FP32(y[i].d))
    d_round = d_f16.astype(np.float32)

    sub_sc = np.minimum(127, nearest_int((iscale_b[..., None] * scale).astype(np.float32)))
    sub_sc = np.where(zero_block[:, None], 0, sub_sc).astype(np.int8)

    # ---- pass 2: re-quantize against d_eff = fp16(d) * sc ----
    d_eff = (d_round[:, None] * sub_sc.astype(np.float32)).astype(np.float32)  # (nb,16)
    nonzero = d_eff != 0
    with np.errstate(divide="ignore", invalid="ignore"):
        l3 = nearest_int(np.where(nonzero[..., None], xb / np.where(nonzero[..., None], d_eff[..., None], 1.0),
                                  np.float32(0.0)).astype(np.float32))
    l3 = np.clip(l3, -32, 31)
    L = np.where(nonzero[..., None], (l3 + 32).astype(np.int64), L)
    L = np.where(zero_block[:, None, None], 0, L)

    # ---- pack bits ----
    Lg = L.reshape(nb, 2, 128)  # two groups of 128
    ql = np.empty((nb, 128), dtype=np.uint8)
    qh = np.empty((nb, 64), dtype=np.uint8)
    for g in range(2):
        G = Lg[:, g, :]  # (nb,128)
        a = G[:, 0:32]      # L[l]
        b = G[:, 32:64]     # L[l+32]
        c = G[:, 64:96]     # L[l+64]
        dd = G[:, 96:128]   # L[l+96]
        ql[:, g * 64: g * 64 + 32] = (a & 0xF) | ((c & 0xF) << 4)
        ql[:, g * 64 + 32: g * 64 + 64] = (b & 0xF) | ((dd & 0xF) << 4)
        qh[:, g * 32:(g + 1) * 32] = ((a >> 4) | ((b >> 4) << 2) |
                                      ((c >> 4) << 4) | ((dd >> 4) << 6))

    out = np.empty((nb, Q6_K_BLOCK), dtype=np.uint8)
    out[:, 0:128] = ql
    out[:, 128:192] = qh
    out[:, 192:208] = sub_sc.view(np.uint8)
    out[:, 208:210] = d_f16.view(np.uint8).reshape(nb, 2)
    return out.reshape(-1)


# ---------------------------------------------------------------- Q8_0 ----
def dequant_q8_0(buf):
    buf = np.frombuffer(buf, dtype=np.uint8)
    nb = buf.size // Q8_0_BLOCK
    b = buf[: nb * Q8_0_BLOCK].reshape(nb, Q8_0_BLOCK)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(nb)
    qs = b[:, 2:34].view(np.int8).astype(np.float32)
    return (qs * d[:, None]).reshape(-1)


def quant_q8_0(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    assert x.size % QK8_0 == 0
    nb = x.size // QK8_0
    xb = x.reshape(nb, QK8_0)
    amax = np.abs(xb).max(axis=1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    id_ = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, 1.0),
                   np.float32(0.0)).astype(np.float32)
    qs = _round_half_away((xb * id_[:, None]).astype(np.float32))
    qs = qs.astype(np.int8)  # wraps like C assignment to int8_t
    out = np.empty((nb, Q8_0_BLOCK), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(nb, 2)
    out[:, 2:34] = qs.view(np.uint8)
    return out.reshape(-1)


# ------------------------------------------------------------- dispatch ---
def dequant(type_name, buf):
    if type_name == "Q6_K":
        return dequant_q6_k(buf)
    if type_name == "Q8_0":
        return dequant_q8_0(buf)
    if type_name == "F32":
        return np.frombuffer(buf, dtype=np.float32).copy()
    if type_name == "F16":
        return np.frombuffer(buf, dtype=np.float16).astype(np.float32)
    if type_name == "BF16":
        # bf16 = high 16 bits of f32
        u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).copy()
    raise ValueError(f"dequant: unsupported type {type_name}")


def quant(type_name, floats):
    if type_name == "Q6_K":
        return quant_q6_k(floats)
    if type_name == "Q8_0":
        return quant_q8_0(floats)
    if type_name == "F32":
        return np.ascontiguousarray(floats, dtype=np.float32).tobytes()
    if type_name == "F16":
        return np.ascontiguousarray(floats, dtype=np.float16).tobytes()
    if type_name == "BF16":
        u = np.ascontiguousarray(floats, dtype=np.float32).view(np.uint32) >> 16
        return u.astype(np.uint16).tobytes()
    raise ValueError(f"quant: unsupported type {type_name}")