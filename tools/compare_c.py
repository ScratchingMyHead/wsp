#!/usr/bin/env python3
"""compare_c.py — three-way byte comparison: original vs python requant vs C requant.

Extracts the first N bytes of a tensor, runs the C reference round-trip, and
reports whether:
  A) C requant == original      -> file was made with this exact ref codec
  B) python requant == C requant -> python port is faithful to the C reference
  C) python requant == original  -> (same as B in effect, since C==orig)
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import codec
from gguf_inspect import GGUFReader, tensor_size

SHARD1 = "/home/rj/models/Qwen4-35B-A3B-UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
TMP = Path("/tmp/opencode/wsp-cmp")
TMP.mkdir(parents=True, exist_ok=True)
BLOCK_BYTES = {"Q6_K": 210, "Q8_0": 34}


def extract(tensor_name, n_bytes, shard=SHARD1):
    reader = GGUFReader(shard)
    info = reader.parse()
    t = next(t for t in info["tensors"] if t["name"] == tensor_name)
    size = tensor_size(t["type_name"], t["dims"])
    bb = BLOCK_BYTES[t["type_name"]]
    n_bytes = (min(n_bytes, size) // bb) * bb
    reader.f.seek(info["data_start"] + t["offset"])
    raw = reader.f.read(n_bytes)
    return t, raw


def cmp_bytes(a, b):
    a = np.frombuffer(a, dtype=np.uint8)
    b = np.frombuffer(b, dtype=np.uint8)
    if len(a) != len(b):
        return None
    d = int((a != b).sum())
    return d


def run(tensor_name, n_bytes=8 * 1024 * 1024):
    t, raw = extract(tensor_name, n_bytes)
    tn = t["type_name"]
    mode = "q6_k" if tn == "Q6_K" else "q8_0"
    in_path = TMP / f"{tensor_name.replace('.', '_')}.in"
    out_path = TMP / f"{tensor_name.replace('.', '_')}.c"
    in_path.write_bytes(raw)
    r = subprocess.run(["./c_roundtrip", mode, str(in_path), str(out_path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        sys.exit(1)
    c_raw = out_path.read_bytes()

    # python requant
    floats = codec.dequant(tn, raw)
    py = codec.quant(tn, floats)
    if not isinstance(py, bytes):
        py = py.tobytes()

    d_c_orig = cmp_bytes(c_raw, raw)
    d_py_c = cmp_bytes(py, c_raw)
    d_py_orig = cmp_bytes(py, raw)
    # float error C vs original floats
    f_orig = codec.dequant(tn, raw)
    f_c = codec.dequant(tn, c_raw)
    ferr = float(np.abs(f_c - f_orig).max())

    print(f"{tensor_name} ({tn}, {len(raw)} B):")
    print(f"  C requant  vs original : {d_c_orig} bytes differ")
    print(f"  python     vs C        : {d_py_c} bytes differ")
    print(f"  python     vs original : {d_py_orig} bytes differ")
    print(f"  float err (C vs orig)  : {ferr:.6g}")
    verdict = []
    if d_c_orig == 0:
        verdict.append("C reproduces file => file made with ref codec (no imatrix); "
                       "ANY python mismatch = python bug")
    else:
        verdict.append(f"C does NOT reproduce file ({d_c_orig} B) => file used a "
                       "different quantization path (imatrix?); ref codec cannot "
                       "reproduce it byte-exactly")
    if d_py_c == 0:
        verdict.append("python == C => python port is FAITHFUL")
    else:
        verdict.append(f"python != C ({d_py_c} B) => python port DIVERGES from C reference")
    print("  verdict: " + "; ".join(verdict))


if __name__ == "__main__":
    names = sys.argv[1:] or [
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.20.ffn_gate_exps.weight",
        "blk.0.ssm_beta_alpha.weight",
        "blk.3.attn_q.weight",
    ]
    for n in names:
        run(n)
        print()