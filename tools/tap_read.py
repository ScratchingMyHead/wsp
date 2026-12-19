#!/usr/bin/env python3
"""Read WSP hidden-state tap dumps (engine side: qwen4.cpp wsp_tap_on_).

File format (one per run() chunk / "segment"):
  line 1: JSON header {"magic":"WSP1","call":id,"pos0":N,"n":R,"layers":[...],"n_embd":E,"hc":H,"format":...}
  then:   R × nt × E float32 little-endian, row-major [row][tap][n_embd],
          the hyper-connection mean of the residual at each tapped layer's output.

Segments tile the sequence: pos0 advances by n between consecutive segments of one pass.
The boot's slot-cache warm start re-runs the whole cached context twice — two passes appear
as duplicate pos0 ranges with increasing call ids; the later pass is the serving one.

Usage:
  python3 tools/tap_read.py <file.bin>                 # summary stats
  python3 tools/tap_read.py <dir> --list               # segment inventory
"""
import json
import sys
from pathlib import Path

import numpy as np


def read_tap(path):
    """-> (header dict, np.ndarray [n, n_taps, n_embd] float32)"""
    raw = Path(path).read_bytes()
    nl = raw.index(b"\n") + 1
    hdr = json.loads(raw[:nl])
    assert hdr["magic"] == "WSP1", f"bad magic in {path}"
    n, ne = hdr["n"], hdr["n_embd"]
    nt = len(hdr["layers"])
    arr = np.frombuffer(raw[nl:], dtype="<f4")
    assert arr.size == n * nt * ne, f"{path}: {arr.size} floats, expected {n * nt * ne}"
    return hdr, arr.reshape(n, nt, ne)


def list_segments(d):
    rows = []
    for p in sorted(Path(d).glob("tap-*.bin")):
        parts = p.stem.split("-")
        pos, n = int(parts[2][3:]), int(parts[3][1:])
        rows.append((pos, n, p.name))
    rows.sort()
    return rows


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    target = Path(sys.argv[1])
    if target.is_dir():
        if "--list" in sys.argv:
            for pos, n, name in list_segments(target):
                print(f"pos0={pos:>7} n={n:>5}  {name}")
            return 0
        print("directory given — pass a file, or --list for the inventory")
        return 1
    hdr, d = read_tap(target)
    print(f"{target.name}: pos0={hdr['pos0']} n={hdr['n']} layers={hdr['layers']} "
          f"n_embd={hdr['n_embd']} hc={hdr['hc']}")
    for t, layer in enumerate(hdr["layers"]):
        x = d[:, t, :]
        print(f"  layer {layer:>2}: std={x.std():.4f} mean={x.mean():+.4f} "
              f"absmax={np.abs(x).max():.2f} rownorm[min/med/max]="
              f"{np.linalg.norm(x, axis=1).min():.2f}/"
              f"{np.median(np.linalg.norm(x, axis=1)):.2f}/"
              f"{np.linalg.norm(x, axis=1).max():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())