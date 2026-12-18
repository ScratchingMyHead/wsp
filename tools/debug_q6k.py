#!/usr/bin/env python3
"""debug_q6k.py — isolate where Q6_K round-trip loses data."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import codec

rng = np.random.default_rng(42)
x = rng.normal(0, 0.02, 256 * 64).astype(np.float32)  # 64 blocks

# pass 1: quant -> dequant
b1 = codec.quant_q6_k(x)
f1 = codec.dequant_q6_k(b1)
e1 = np.abs(f1 - x)
print(f"pass1: max_err={e1.max():.6f} mean_err={e1.mean():.6f} "
      f"(x std={x.std():.4f}, max|x|={np.abs(x).max():.4f})")

# pass 2: requant -> dequant
b2 = codec.quant_q6_k(f1)
f2 = codec.dequant_q6_k(b2)
e2 = np.abs(f2 - f1)
print(f"pass2: max_err={e2.max():.6f} mean_err={e2.mean():.6f}")

# how many blocks changed bytes?
nb = len(x) // 256
B1 = b1.reshape(nb, 210); B2 = b2.reshape(nb, 210)
blk_diff = (B1 != B2).any(axis=1)
print(f"blocks differing after requant: {blk_diff.sum()}/{nb}")

# inspect one differing block in detail
if blk_diff.any():
    i = int(np.argmax(blk_diff))
    xb = x[i*256:(i+1)*256].reshape(16, 16)
    f1b = f1[i*256:(i+1)*256].reshape(16, 16)
    # per-subblock: original scale vs what requant picks
    print(f"\nblock {i}: first subblock values (dequantized):")
    print(np.array2string(f1b[0], precision=5, max_line_width=200))
    # dequant block fields
    blk = B1[i]
    d = blk[208:210].copy().view(np.float16)[0]
    sc = blk[192:208].view(np.int8)
    print(f"orig block: d={d} scales={sc.tolist()}")
    blk2 = B2[i]
    d2 = blk2[208:210].copy().view(np.float16)[0]
    sc2 = blk2[192:208].view(np.int8)
    print(f"requant block: d={d2} scales={sc2.tolist()}")
    # what does make_qx_quants give for subblock 0 of f1?
    sub = np.ascontiguousarray(f1b[0], dtype=np.float32)
    # replicate make_qx_quants rmse_type=1
    amax = np.abs(sub).max()
    idx = np.argmax(np.abs(sub))
    maxv = sub[idx]
    print(f"sub0: amax={amax} maxv={maxv}")
    iscale = np.float32(-32.0)/np.float32(maxv)
    l = np.clip(codec.nearest_int(iscale*sub), -32, 31)
    print(f"sub0 iscale={iscale} l={l.tolist()}")
    w = sub*sub
    lf = l.astype(np.float32)
    sumlx = float((w*sub*lf).sum(dtype=np.float32))
    suml2 = float((w*(lf*lf)).sum(dtype=np.float32))
    scale = sumlx/suml2 if suml2 else 0.0
    print(f"sub0 scale={scale} (expected ~ -maxv/32 = {-float(maxv)/32})")