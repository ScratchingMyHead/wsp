#!/usr/bin/env python3
"""debug_q80.py — why do ssm_beta_alpha Q8_0 bytes differ with float_err=0?"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import codec
from gguf_inspect import GGUFReader, tensor_size

SHARD1 = "/home/rj/models/Qwen4-35B-A3B-UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"

reader = GGUFReader(SHARD1)
info = reader.parse()
t = next(t for t in info["tensors"] if t["name"] == "blk.0.ssm_beta_alpha.weight")
size = tensor_size(t["type_name"], t["dims"])
reader.f.seek(info["data_start"] + t["offset"])
raw = reader.f.read(size)
print(f"tensor {t['name']} dims={t['dims']} type={t['type_name']} bytes={size}")

floats = codec.dequant_q8_0(raw)
requant = codec.quant_q8_0(floats)
orig = np.frombuffer(raw, dtype=np.uint8)
new = np.frombuffer(requant, dtype=np.uint8)
diff = orig != new
print(f"bytes differ: {diff.sum()}/{len(orig)}")

nb = len(raw) // 34
Ob = orig.reshape(nb, 34)
Nb = new.reshape(nb, 34)
blk_diff = (Ob != Nb).any(axis=1)
print(f"blocks differ: {blk_diff.sum()}/{nb}")

# examine first differing block
i = int(np.argmax(blk_diff))
o, n = Ob[i], Nb[i]
d_o = o[0:2].copy().view(np.float16)[0]
d_n = n[0:2].copy().view(np.float16)[0]
qs_o = o[2:34].view(np.int8)
qs_n = n[2:34].view(np.int8)
print(f"\nblock {i}: d_orig={d_o} d_new={d_n}  ratio={float(d_n)/float(d_o) if d_o else 'n/a'}")
print(f"qs_orig: {qs_o.tolist()}")
print(f"qs_new : {qs_n.tolist()}")
print(f"all qs_orig even? {bool((qs_o % 2 == 0).all())}  max|qs_orig|={np.abs(qs_o.astype(int)).max()}")
# products
prod_o = (qs_o.astype(np.float32) * np.float32(d_o))
prod_n = (qs_n.astype(np.float32) * np.float32(d_n))
print(f"products equal? {bool((prod_o == prod_n).all())}")
# what does requant of this block's floats give, step by step
x = prod_o  # dequantized floats of this block
amax = np.abs(x).max()
d_calc = np.float32(amax) / np.float32(127.0)
print(f"\nblock floats: amax={amax} d_calc=f32({d_calc}) fp16={d_calc.astype(np.float16)}")
print(f"d_orig={d_o}  d_calc==d_orig? {np.float32(d_calc) == np.float32(d_o)}")
id_ = np.float32(1.0) / d_calc
qs_calc = np.floor(np.abs(x * id_) + np.float32(0.5)) * np.sign(x * id_)
print(f"qs_calc: {qs_calc.astype(int).tolist()}")
print(f"qs_orig: {qs_o.tolist()}")
print(f"qs_calc==qs_orig? {bool((qs_calc == qs_o).all())}")

# check a few more differing blocks for a pattern
cnt = 0
for i in np.where(blk_diff)[0]:
    if cnt >= 5:
        break
    cnt += 1
    o, n = Ob[i], Nb[i]
    d_o = float(o[0:2].copy().view(np.float16)[0])
    d_n = float(n[0:2].copy().view(np.float16)[0])
    qs_o = o[2:34].view(np.int8).astype(int)
    qs_n = n[2:34].view(np.int8).astype(int)
    same_qs = bool((qs_o == qs_n).all())
    print(f"blk {i}: d {d_o:.6g} -> {d_n:.6g}  same_qs={same_qs}  "
          f"max|qs_o|={np.abs(qs_o).max()} max|qs_n|={np.abs(qs_n).max()}  "
          f"qs ratio new/orig={np.round(qs_n / np.where(qs_o != 0, qs_o, 1), 3).tolist()[:8]}")