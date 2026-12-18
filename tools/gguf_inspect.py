#!/usr/bin/env python3
"""gguf_inspect.py — streaming GGUF inspector for the WSP project.

Reads ONLY the header (tensor table + metadata) of a GGUF file; tensor bytes
are touched only on explicit --dump-tensor. Safe on 30 GB shards with 13 GB
of free RAM.

Usage:
  gguf_inspect.py MODEL.gguf                       # summary
  gguf_inspect.py MODEL.gguf --json -o x.json      # + JSON dump
  gguf_inspect.py MODEL.gguf --grep "blk.15."      # filter tensor names
  gguf_inspect.py MODEL.gguf --dump-tensor NAME --dump-out raw.bin

Format reference: gguf spec + ~/llama.cpp/gguf-py/gguf/gguf_reader.py
dtype enum: ~/llama.cpp/ggml/include/ggml.h (enum ggml_type)
"""
import argparse
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

# --- ggml dtype enum (ggml.h, verified 2026-12-19) ---
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
    41: "Q1_0", 42: "Q2_0",
}

ELEM_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I8": 1, "I16": 2,
              "I32": 4, "I64": 8}

# block-quant types: (block_size, block_bytes) — from ggml-common.h
BLOCK_TYPES = {
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q2_K": (256, 84), "Q3_K": (256, 110),
    "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
    "Q8_K": (256, 292), "IQ4_XS": (32, 18), "IQ2_XXS": (256, 66),
    "IQ2_XS": (256, 74), "IQ3_XXS": (256, 94), "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18), "IQ3_S": (256, 96), "IQ2_S": (256, 76),
    "IQ1_M": (256, 66),
}

# --- gguf KV value types (gguf spec) ---
# (struct_fmt, size) for scalars; 8=str, 9=array
GUV_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
              6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
GUV_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                   10: 8, 11: 8, 12: 8}


def tensor_size(type_name, dims):
    n = 1
    for d in dims:
        n *= d
    if type_name in ELEM_BYTES:
        return n * ELEM_BYTES[type_name]
    if type_name in BLOCK_TYPES:
        bs, bb = BLOCK_TYPES[type_name]
        rows = (n + bs - 1) // bs
        return rows * bb
    raise ValueError(f"no size rule for {type_name}")


class GGUFReader:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.path = Path(path)

    def unpack(self, fmt):
        n = struct.calcsize(fmt)
        data = self.f.read(n)
        if len(data) != n:
            raise EOFError(f"unexpected EOF at offset {self.f.tell()}")
        return struct.unpack(fmt, data)

    def read_string(self):
        (n,) = self.unpack("<Q")
        data = self.f.read(n)
        if len(data) != n:
            raise EOFError("EOF in string")
        return data.decode("utf-8", errors="replace")

    def skip_or_read_value(self, vtype):
        """Returns the scalar value, the string, or ('array', etype, count)."""
        if vtype in GUV_SCALAR:
            (val,) = self.unpack(GUV_SCALAR[vtype])
            return val
        if vtype == 8:  # string
            return self.read_string()
        if vtype == 9:  # array — skip contents (never needed for tensor table)
            (etype,) = self.unpack("<I")
            (count,) = self.unpack("<Q")
            if etype == 8:
                for _ in range(count):
                    (ln,) = self.unpack("<Q")
                    self.f.seek(self.f.tell() + ln)
            else:
                self.f.seek(self.f.tell() + GUV_SCALAR_SIZE[etype] * count)
            return ("array", etype, count)
        raise ValueError(f"unknown gguf value type {vtype}")

    def parse(self):
        (magic,) = self.unpack("<I")
        if magic != 0x46554747:
            raise ValueError(f"not a GGUF file (magic {magic:#x})")
        (version,) = self.unpack("<I")
        (tensor_count,) = self.unpack("<Q")
        (kv_count,) = self.unpack("<Q")
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")

        metadata = {}
        for _ in range(kv_count):
            key = self.read_string()
            (vtype,) = self.unpack("<I")
            metadata[key] = self.skip_or_read_value(vtype)

        tensors = []
        for _ in range(tensor_count):
            name = self.read_string()
            (n_dims,) = self.unpack("<I")
            dims = list(self.unpack("<" + "Q" * n_dims)) if n_dims else []
            (dtype,) = self.unpack("<I")
            (offset,) = self.unpack("<Q")
            tensors.append({"name": name, "dims": dims, "type": dtype,
                            "type_name": GGML_TYPES.get(dtype, f"?{dtype}"),
                            "offset": offset})

        header_end = self.f.tell()
        # data section: first multiple of general.alignment (default 32) after header
        align = metadata.get("general.alignment", 32)
        if not isinstance(align, int) or align < 1:
            align = 32
        data_start = (header_end + align - 1) // align * align
        return {
            "path": str(self.path),
            "version": version,
            "tensor_count": tensor_count,
            "metadata": metadata,
            "tensors": tensors,
            "header_end": header_end,
            "data_start": data_start,
        }

    def dump_tensor(self, name, out_path):
        info = self.parse()
        for t in info["tensors"]:
            if t["name"] == name:
                size = tensor_size(t["type_name"], t["dims"])
                self.f.seek(info["data_start"] + t["offset"])
                data = self.f.read(size)
                if len(data) != size:
                    raise IOError(f"short read for {name}: {len(data)} != {size}")
                Path(out_path).write_bytes(data)
                print(f"wrote {out_path}: {name} {t['type_name']} "
                      f"{'x'.join(map(str, t['dims']))} = {size} bytes")
                return
        raise KeyError(f"tensor {name!r} not found")


def summarize(info):
    tensors = info["tensors"]
    by_type = Counter()
    bytes_by_type = Counter()
    for t in tensors:
        sz = tensor_size(t["type_name"], t["dims"])
        by_type[t["type_name"]] += 1
        bytes_by_type[t["type_name"]] += sz
    lines = [f"file: {info['path']}",
             f"gguf version: {info['version']}  tensors: {info['tensor_count']}",
             f"header_end: {info['header_end']}  data_start: {info['data_start']}",
             f"model: {info['metadata'].get('general.name')}  "
             f"arch: {info['metadata'].get('general.architecture')}",
             "\ndtype histogram (count, total bytes):"]
    for tn, cnt in by_type.most_common():
        lines.append(f"  {tn:8s} {cnt:6d}  {bytes_by_type[tn]/1e9:8.3f} GB")
    lines.append(f"  TOTAL    {sum(by_type.values()):6d}  "
                 f"{sum(bytes_by_type.values())/1e9:8.3f} GB")

    layers = defaultdict(list)
    for t in tensors:
        parts = t["name"].split(".")
        if len(parts) >= 2 and parts[0] == "blk":
            layers[parts[1]].append(t["name"])
    lines.append(f"\ntransformer blocks: {len(layers)}")
    if layers:
        first = sorted(layers, key=lambda x: int(x) if x.isdigit() else 1 << 30)[0]
        names = sorted(layers[first])
        lines.append(f"tensor names in block {first} ({len(names)}):")
        for n in names[:40]:
            lines.append(f"    {n}")
        if len(names) > 40:
            lines.append(f"    ... (+{len(names)-40} more)")

    sized = sorted(tensors,
                   key=lambda t: -tensor_size(t["type_name"], t["dims"]))[:15]
    lines.append("\nlargest tensors:")
    for t in sized:
        lines.append(f"  {tensor_size(t['type_name'], t['dims']):12,d}  "
                     f"{t['type_name']:6s} "
                     f"{'x'.join(map(str, t['dims'])):20s}  {t['name']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="streaming GGUF inspector")
    ap.add_argument("model", help="path to .gguf")
    ap.add_argument("--json", action="store_true", help="write JSON dump")
    ap.add_argument("-o", "--json-out", help="JSON output path")
    ap.add_argument("--grep", help="substring filter on tensor names")
    ap.add_argument("--dump-tensor", help="tensor name to dump raw bytes of")
    ap.add_argument("--dump-out", help="dump output path")
    args = ap.parse_args()

    r = GGUFReader(args.model)
    if args.dump_tensor:
        out = args.dump_out or (args.model + "." + args.dump_tensor + ".bin")
        r.dump_tensor(args.dump_tensor, out)
        return

    info = r.parse()
    if args.grep:
        rows = [t for t in info["tensors"] if args.grep in t["name"]]
        print(f"{len(rows)} tensors matching {args.grep!r}:")
        for t in rows:
            print(f"  {t['type_name']:6s} {'x'.join(map(str, t['dims'])):22s} "
                  f"off={t['offset']:12d}  {t['name']}")
        return

    print(summarize(info))

    if args.json:
        out = args.json_out or str(args.model) + ".tensors.json"
        meta = {}
        for k, v in info["metadata"].items():
            if isinstance(v, tuple) and v and v[0] == "array":
                meta[k] = f"<array len={v[2]}>"
            else:
                meta[k] = v
        payload = {
            "path": info["path"], "version": info["version"],
            "tensor_count": info["tensor_count"],
            "header_end": info["header_end"], "data_start": info["data_start"],
            "metadata": meta,
            "tensors": [
                {"name": t["name"], "dims": t["dims"], "type": t["type"],
                 "type_name": t["type_name"], "offset": t["offset"],
                 "bytes": tensor_size(t["type_name"], t["dims"])}
                for t in info["tensors"]
            ],
        }
        Path(out).write_text(json.dumps(payload, indent=1))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()