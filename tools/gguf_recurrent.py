#!/usr/bin/env python3
"""Targeted GGUF read: locate a metadata key by its bytes and parse the value that
follows it (avoids parsing every KV pair, which misaligned on an exotic type)."""
import struct, sys

path = sys.argv[1]
data = open(path, "rb").read(8 * 1024 * 1024)  # metadata is in the first few MB

def find_key(key: bytes):
    idx = data.find(key)
    if idx < 0:
        return None
    # key is stored as u64 length + bytes; verify length prefix
    ln = struct.unpack("<Q", data[idx-8:idx])[0]
    if ln != len(key):
        return None
    return idx + len(key)  # offset right after the key bytes

def read_u32(o): return struct.unpack("<I", data[o:o+4])[0], o+4
def read_u64(o): return struct.unpack("<Q", data[o:o+8])[0], o+8

TYPES = {0:"u8",1:"i8",2:"u16",3:"i16",4:"u32",5:"i32",6:"f32",7:"bool",8:"str",9:"array",10:"u64",11:"i64",12:"f64"}
ESZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:4,10:8,11:8,12:8}  # scalar element sizes (str/array handled separately)

def parse_value(o):
    t, o = read_u32(o)
    if t == 9:  # array
        et, o = read_u32(o)
        n, o = read_u64(o)
        elems = []
        if et == 8:  # array of strings
            for _ in range(n):
                sl, o = read_u64(o)
                elems.append(data[o:o+sl].decode("utf-8","replace")); o += sl
        elif et in ESZ:
            sz = ESZ[et]
            for _ in range(n):
                if et == 7:
                    elems.append(bool(struct.unpack("<I", data[o:o+4])[0])); o += 4
                else:
                    fmt = {4:"<I",5:"<i",6:"<f",10:"<Q",11:"<q",12:"<d",2:"<H",3:"<h",0:"<B",1:"<b"}[et]
                    elems.append(struct.unpack(fmt, data[o:o+sz])[0]); o += sz
        else:
            return f"<array of unknown type {et}>", o
        return elems, o
    # scalars
    if t == 7: return bool(struct.unpack("<I", data[o:o+4])[0]), o+4
    if t == 8:
        sl, o = read_u64(o); return data[o:o+sl].decode("utf-8","replace"), o+sl
    fmt = {4:"<I",5:"<i",6:"<f",10:"<Q",11:"<q",12:"<d",2:"<H",3:"<h",0:"<B",1:"<b"}[t]
    sz = ESZ[t]
    return struct.unpack(fmt, data[o:o+sz])[0], o+sz

for key in [b"qwen4exp.attention.recurrent_layers",
            b"qwen4exp.full_attention_interval",
            b"qwen4exp.attention.compress_ratios",
            b"qwen4m.full_attention_interval",
            b"qwen4m.attention.recurrent_layers"]:
    o = find_key(key)
    if o is None:
        print(f"{key.decode()}: NOT FOUND"); continue
    val, _ = parse_value(o)
    if isinstance(val, list) and len(val) > 60:
        print(f"{key.decode()}: [len={len(val)}]")
        s = "".join("G" if x else "A" for x in val)
        print(f"  G=gdn/recurrent A=full-attention: {s}")
        print(f"  full-attn indices: {[i for i,x in enumerate(val) if not x]}")
    else:
        print(f"{key.decode()}: {val}")