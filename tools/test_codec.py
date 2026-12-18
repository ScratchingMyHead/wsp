#!/usr/bin/env python3
"""test_codec.py — round-trip exactness test for codec.py.

For real tensors from the model weights: raw bytes -> dequant -> requant ->
compare against the original bytes. If the codec can reproduce the file's
existing quantized values, it is trustworthy for edits.

Usage:
  python3 test_codec.py --quick    # small tensors + synthetic only
  python3 test_codec.py            # + chunked tests on the big tensors
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import codec
from gguf_inspect import GGUFReader, tensor_size

SHARD1 = "/home/rj/models/Qwen4-35B-A3B-UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
BLOCK = {"Q6_K": 256, "Q8_0": 32}
BLOCK_BYTES = {"Q6_K": 210, "Q8_0": 34}


def read_tensor_bytes(reader, t, limit=None):
    size = tensor_size(t["type_name"], t["dims"])
    reader.f.seek(reader_info["data_start"] + t["offset"])
    n = size if limit is None else min(size, limit)
    # keep BLOCK-byte alignment
    if t["type_name"] in BLOCK_BYTES:
        n = (n // BLOCK_BYTES[t["type_name"]]) * BLOCK_BYTES[t["type_name"]]
    return reader.f.read(n)


def roundtrip(name, type_name, raw):
    floats = codec.dequant(type_name, raw)
    requant = codec.quant(type_name, floats)
    if not isinstance(requant, bytes):
        requant = requant.tobytes()
    orig = np.frombuffer(raw, dtype=np.uint8)
    new = np.frombuffer(requant, dtype=np.uint8)
    if len(orig) != len(new):
        return {"tensor": name, "type": type_name, "status": "SIZE MISMATCH",
                "orig": len(orig), "new": len(new)}
    diff = orig != new
    ndiff = int(diff.sum())
    # float-domain error
    f2 = codec.dequant(type_name, requant)
    ferr = float(np.abs(f2 - floats).max()) if f2.size else 0.0
    status = "EXACT" if ndiff == 0 else f"{ndiff}/{len(orig)} bytes differ " \
                                        f"({100.0*ndiff/len(orig):.4f}%)"
    return {"tensor": name, "type": type_name, "n_bytes": len(orig),
            "status": status, "max_float_err": ferr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--shard", default=SHARD1)
    ap.add_argument("--json-out", default=str(Path(__file__).parent.parent / "state" / "codec-roundtrip.json"))
    args = ap.parse_args()

    results = []

    # ---- synthetic sanity: smooth + spiky data through Q6_K and Q8_0 ----
    rng = np.random.default_rng(42)
    for name, gen in [
        ("synth_gaussian", lambda n: rng.normal(0, 0.02, n).astype(np.float32)),
        ("synth_spiky", lambda n: (rng.normal(0, 0.01, n) *
                                   (rng.random(n) < 0.02) * 50).astype(np.float32)),
        ("synth_zeros", lambda n: np.zeros(n, np.float32)),
    ]:
        for tn in ("Q6_K", "Q8_0"):
            n = 256 * 1024
            x = gen(n)
            rt = roundtrip(name, tn, codec.quant(tn, x))
            results.append(rt)

    # ---- real tensors ----
    global reader_info
    reader = GGUFReader(args.shard)
    info = reader.parse()
    reader_info = info
    tensors = info["tensors"]

    small = [t for t in tensors if tensor_size(t["type_name"], t["dims"]) <= 1_000_000]
    # pick a spread of small tensors across dtypes
    picked, seen = [], {}
    for t in small:
        key = t["type_name"]
        if seen.get(key, 0) < 3:
            picked.append(t)
            seen[key] = seen.get(key, 0) + 1
    # ensure some known-interesting ones are included (chunked if large)
    for want in ("blk.0.ssm_a", "blk.0.hc_attn_norm.weight", "blk.0.ffn_gate_inp.weight",
                 "blk.3.attn_q.weight", "token_embd.weight", "output.weight",
                 "blk.0.attn_qkv_gate.weight", "blk.0.ssm_conv1d.weight"):
        for t in tensors:
            if t["name"] == want and t not in picked:
                picked.append(t)
                break

    print(f"testing {len(picked)} tensors + chunks...")
    for t in picked:
        size = tensor_size(t["type_name"], t["dims"])
        limit = None
        if size > 1_000_000:
            bb = BLOCK_BYTES.get(t["type_name"], 1)
            limit = (min(8 * 1024 * 1024, size) // bb) * bb
        raw = read_tensor_bytes(reader, t, limit=limit)
        label = t["name"] + (f" [first {limit} B]" if limit else "")
        r = roundtrip(label, t["type_name"], raw)
        results.append(r)
        print(f"  {r['status']:>30s}  {r['type']:6s}  {label}")

    if not args.quick:
        # chunked tests on the big tensors: first 8M elements worth of blocks
        for want in ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight",
                     "blk.40.ffn_gate_exps.weight"):
            for t in tensors:
                if t["name"] == want:
                    n_bytes = tensor_size(t["type_name"], t["dims"])
                    bb = BLOCK_BYTES.get(t["type_name"], 1)
                    limit = (min(n_bytes, 8 * 1024 * 1024) // bb) * bb
                    raw = read_tensor_bytes(reader, t, limit=limit)
                    r = roundtrip(want + " [first 8M]", t["type_name"], raw)
                    results.append(r)
                    print(f"  {r['status']:>30s}  {r['type']:6s}  {r['tensor']}")
                    break

    exact = sum(1 for r in results if r["status"] == "EXACT")
    print(f"\n{exact}/{len(results)} exact round-trips")
    nonexact = [r for r in results if r["status"] != "EXACT"]
    if nonexact:
        print("non-exact cases:")
        for r in nonexact:
            print(f"  {r}")

    Path(args.json_out).write_text(json.dumps(results, indent=1))
    print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()