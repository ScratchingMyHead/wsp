#!/usr/bin/env python3
"""spatial_map.py — read-only spatial mapping of the weight space.

Three modes (all stream the file; RAM bounded by chunk size):

  stats    per-tensor statistics (count/mean/std/absmax/min/max/zerofrac/
           Frobenius norm) for every tensor in both shards
           -> state/spatial-stats.jsonl

  gram     singular-value spectrum of one tensor.
           2D: Gramian on the smaller side, streamed row-aligned.
           3D (experts [d0, d1, ne]): per-expert Gramian on the smaller of
           d0/d1. If d1 <= d0 (gate/up): W^T W accumulated over row chunks
           (RAM ~ ne*d1^2). If d0 < d1 (down): whole tensor in one chunk,
           batched W W^T (RAM ~ tensor + ne*d0^2; ~4-5 GB peak for
           blk.*.ffn_down_exps — runs with ~13 GB free, documented risk).
           Top singular vectors optionally saved to .npy.

  experts  per-expert Frobenius norms of a block's ffn_{gate,up,down}_exps
           cross-referenced with the engine routing profile
           (expert-profile.txt: "block expert count") + Spearman correlations.

Layout notes (GGUF row-major, last dim fastest):
  element (i, j, e) of [d0, d1, ne] sits at ((i*d1)+j)*ne + e, so expert e
  is a strided slice; chunks are read contiguously and experts extracted
  vectorized via reshape (rows, d1, ne) — no gathers.
  All row-chunk sizes used here are multiples of 256, so quantized blocks
  (Q6_K=256, Q8_0=32 elems) stay aligned at every chunk boundary.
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
SHARD2 = "/home/rj/models/Qwen4-35B-A3B-UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
PROFILE = "/home/rj/PolyStrata-data/packs/qwen4-ud-q6_k_xl/expert-profile.txt"
STATE = Path(__file__).parent.parent / "state"


class TensorSource:
    """Streams a tensor's dequantized floats; chunks are exact element counts
    (caller must keep them block-aligned: multiples of 256 for Q6_K, 32 for
    Q8_0). Quantized types store block_bytes per blk_e elements — byte
    accounting goes through bytes_for()."""

    def __init__(self, shard, tensor):
        self.reader = GGUFReader(shard)
        self.info = self.reader.parse()
        self.t = tensor
        self.type = tensor["type_name"]
        # (block_bytes, elems_per_block)
        self.block_bytes, self.blk_e = {
            "Q6_K": (210, 256), "Q8_0": (34, 32),
            "F32": (4, 1), "F16": (2, 1), "BF16": (2, 1),
        }[self.type]
        # tensor_size() returns BYTES; keep element count and byte count
        # strictly separate (this mixup once made whole-tensor reads short).
        self.nelems = 1
        for d in tensor["dims"]:
            self.nelems *= d
        self.nbytes = tensor_size(tensor["type_name"], tensor["dims"])
        # same ceil-block rule as gguf_inspect.tensor_size
        assert self.nbytes == ((self.nelems + self.blk_e - 1) // self.blk_e) * self.block_bytes
        self.size = self.nelems  # canonical: element count
        self.base = self.info["data_start"] + tensor["offset"]

    def bytes_for(self, n_elems):
        assert n_elems % self.blk_e == 0
        return n_elems // self.blk_e * self.block_bytes

    def read(self, n_elems):
        """Read exactly n_elems dequantized floats (must be % blk_e == 0)."""
        assert n_elems % self.blk_e == 0 and n_elems <= self.size
        self.reader.f.seek(self.base)
        raw = self.reader.f.read(self.bytes_for(n_elems))
        return codec.dequant(self.type, raw)


def iter_tensors(shard):
    reader = GGUFReader(shard)
    info = reader.parse()
    for t in info["tensors"]:
        yield shard, t


# ---------------------------------------------------------------- stats ----
def mode_stats(shards, out_path):
    results = []
    for shard in shards:
        for shard_, t in iter_tensors(shard):
            src = TensorSource(shard_, t)
            cnt = zeros = 0
            s = sq = absmax = 0.0
            vmin, vmax = np.inf, -np.inf
            done = 0
            step = 1 << 22
            while done < src.size:
                n = min(step, src.size - done)
                n = (n // src.blk_e) * src.blk_e
                if n == 0:
                    break
                src.reader.f.seek(src.base + src.bytes_for(done))
                raw = src.reader.f.read(src.bytes_for(n))
                c = codec.dequant(src.type, raw)
                c64 = c.astype(np.float64)
                cnt += c.size
                s += float(c64.sum())
                sq += float((c64 * c64).sum())
                if c.size:
                    absmax = max(absmax, float(np.abs(c).max()))
                    vmin = min(vmin, float(c.min()))
                    vmax = max(vmax, float(c.max()))
                    zeros += int((c == 0).sum())
                done += n
            mean = s / cnt if cnt else 0.0
            var = max(sq / cnt - mean * mean, 0.0) if cnt else 0.0
            rec = {
                "name": t["name"], "type": t["type_name"], "dims": t["dims"],
                "bytes": src.nbytes, "count": cnt,
                "mean": mean, "std": var ** 0.5, "absmax": absmax,
                "min": vmin if cnt else 0.0, "max": vmax if cnt else 0.0,
                "zerofrac": zeros / cnt if cnt else 0.0,
                "fro_norm": sq ** 0.5,
                "shard": 1 if "00001" in shard_ else 2,
            }
            results.append(rec)
            print(f"  {t['name']:44s} {t['type_name']:5s} "
                  f"std={rec['std']:.5f} absmax={rec['absmax']:.4f} "
                  f"zero={100*rec['zerofrac']:.1f}%", flush=True)
    Path(out_path).write_text(json.dumps(results, indent=1))
    print(f"wrote {out_path} ({len(results)} tensors)")


# ----------------------------------------------------------------- gram ----
def _topk_from_gram(G, top_k):
    """G: (..., m, m) symmetric f64 -> (svals, evecs, total_energy) with
    descending singular values; evecs shape (..., m, top_k)."""
    w, v = np.linalg.eigh(G)
    w = w[..., ::-1]
    v = v[..., ::-1]
    sv = np.sqrt(np.maximum(w[..., :top_k], 0))
    ev = v[..., :top_k]
    total = float(np.maximum(w, 0).sum())
    return sv, ev, total


def mode_gram(shard, name, top_k=16, save_dir=None):
    reader = GGUFReader(shard)
    info = reader.parse()
    t = next((t for t in info["tensors"] if t["name"] == name), None)
    if t is None:
        sys.exit(f"tensor {name} not found in {shard}")
    src = TensorSource(shard, t)
    dims = t["dims"]
    print(f"{name}: type={t['type_name']} dims={dims}")
    safe = name.replace(".", "_")

    if len(dims) == 2:
        m, n = dims
        if m <= n:
            # wide (e.g. token_embd [2048, 248320]): G = X X^T (m x m).
            # Decomposes only over COLUMN chunks (strided); practical path is
            # a whole-tensor f32 load + one BLAS matmul. Precision caveat:
            # f32 accumulation over n terms — fine for mapping, not for math.
            if src.size * 4 > (4 << 30):
                sys.exit("2D wide gram: tensor too large for whole-load path "
                         f"({src.size} elems)")
            c = src.read(src.size)
            A = c.reshape(m, n)
            G = (A @ A.T).astype(np.float64)
            space = "X X^T (output/hidden space)"
        else:
            # tall: G = X^T X (n x n), accumulated over row chunks in f64.
            G = np.zeros((n, n), dtype=np.float64)
            chunk_rows = max(1, (1 << 23) // n)
            done = 0
            while done < m:
                nr = min(chunk_rows, m - done)
                src.reader.f.seek(src.base + src.bytes_for(done * n))
                raw = src.reader.f.read(src.bytes_for(nr * n))
                A = codec.dequant(src.type, raw).reshape(nr, n).astype(np.float64)
                G += A.T @ A
                done += nr
            space = "X^T X (input space)"
        small = min(m, n)
        sv, ev, total = _topk_from_gram(G, top_k)
        print(f"top-{top_k} singular values, Gramian {small}x{small} {space}:")
        for i, s in enumerate(sv):
            print(f"  s[{i:2d}] = {s:.6f}")
        print(f"energy fraction top-{top_k}: {(sv**2).sum() / total:.6f}")
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            np.save(Path(save_dir) / f"{safe}_svals.npy", sv)
            np.save(Path(save_dir) / f"{safe}_svecs.npy", ev)
            print(f"saved spectra to {save_dir}")
        return

    if len(dims) == 3:
        d0, d1, ne = dims
        if d1 <= d0:
            # gate/up [2048, 512, ne]: per-expert W^T W (d1 x d1), streamed
            G = np.zeros((ne, d1, d1), dtype=np.float64)
            row_elems = d1 * ne
            chunk_rows = max(1, (1 << 23) // row_elems)
            done = 0
            while done < d0:
                nr = min(chunk_rows, d0 - done)
                src.reader.f.seek(src.base + src.bytes_for(done * row_elems))
                raw = src.reader.f.read(src.bytes_for(nr * row_elems))
                A = codec.dequant(src.type, raw).reshape(nr, d1, ne).astype(np.float64)
                # CONTIGUOUS copies before batched matmul: the interleaved
                # layout gives transposed views with ~ne-sized inner strides;
                # matmul on those thrashes cache (measured: >15 min/tensor).
                AT = np.ascontiguousarray(A.transpose(2, 1, 0))   # (ne, d1, rows)
                G += np.matmul(AT, np.ascontiguousarray(A.transpose(2, 0, 1)))
                done += nr
            space = "W^T W (input/intermediate space)"
            small = d1
        else:
            # down [512, 2048, ne]: per-expert W W^T (d0 x d0) needs full rows;
            # load whole tensor (documented RAM risk).
            if src.size * 4 > (6 << 30):
                sys.exit("3D down gram: tensor too large for whole-load path")
            c = src.read(src.size)
            # f32 matmul (sgemm) to halve RAM; spectrum is for mapping only.
            A = np.ascontiguousarray(c.reshape(d0, d1, ne).transpose(2, 0, 1))
            G = np.matmul(A, A.transpose(0, 2, 1)).astype(np.float64)
            space = "W W^T (output space)"
            small = d0
        sv, ev, total = _topk_from_gram(G, top_k)  # sv: (ne, top_k)
        print(f"per-expert top-{top_k} singular values, Gramian {small}x{small} {space}:")
        for e in list(range(3)) + list(range(ne - 2, ne)):
            print(f"  expert {e:3d}: " + " ".join(f"{x:.4f}" for x in sv[e][:8]) + " ...")
        # per-expert energy fraction: top-k energy / full Gramian trace
        tr = np.array([np.trace(G[e]) for e in range(ne)])
        frac = (sv ** 2).sum(axis=1) / np.maximum(tr, 1e-30)
        print(f"energy fraction top-{top_k}: mean={frac.mean():.6f} "
              f"min={frac.min():.6f} max={frac.max():.6f}")
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            np.save(Path(save_dir) / f"{safe}_expert_svals.npy", sv)
            np.save(Path(save_dir) / f"{safe}_expert_topvecs.npy", ev)
            print(f"saved spectra to {save_dir}")
        return

    sys.exit(f"gram mode: unsupported rank {len(dims)}")


# -------------------------------------------------------------- experts ----
def mode_experts(shard, block, out_path=None):
    prof = {}
    for line in Path(PROFILE).read_text().splitlines():
        p = line.split()
        if len(p) == 3:
            prof[(int(p[0]), int(p[1]))] = int(p[2])

    reader = GGUFReader(shard)
    info = reader.parse()
    names = [f"blk.{block}.ffn_{k}_exps.weight" for k in ("gate", "up", "down")]
    norms = {}
    for name in names:
        t = next((t for t in info["tensors"] if t["name"] == name), None)
        if t is None:
            print(f"  {name}: NOT FOUND")
            continue
        src = TensorSource(shard, t)
        d0, d1, ne = t["dims"]
        row_elems = d1 * ne
        sq = np.zeros(ne, dtype=np.float64)
        done = 0
        step_rows = max(1, (1 << 22) // row_elems)
        while done < d0:
            nr = min(step_rows, d0 - done)
            src.reader.f.seek(src.base + src.bytes_for(done * row_elems))
            raw = src.reader.f.read(src.bytes_for(nr * row_elems))
            A = codec.dequant(src.type, raw).reshape(nr, d1, ne).astype(np.float64)
            sq += (A * A).sum(axis=(0, 1))
            done += nr
        norms[name] = np.sqrt(sq)
        nn = norms[name]
        print(f"  {name}: dims={t['dims']} norms min={nn.min():.3f} "
              f"med={np.median(nn):.3f} max={nn.max():.3f}")

    routing = np.array([prof.get((block, e), 0) for e in range(256)], dtype=np.float64)
    rows = []
    for e in range(256):
        rows.append({
            "expert": e,
            "routing": int(routing[e]),
            **{n.split(".")[-2].replace("_exps", ""): float(norms[n][e])
               for n in norms},
        })

    def spearman(a, b):
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        ra -= ra.mean()
        rb -= rb.mean()
        denom = np.sqrt((ra * ra).sum() * (rb * rb).sum())
        return float((ra * rb).sum() / denom) if denom else 0.0

    print(f"\nblk.{block} Spearman(weight-norm, routing) correlations:")
    for n in norms:
        short = n.split(".")[-2].replace("_exps", "")
        print(f"  {short:9s}: {spearman(norms[n], routing):+.4f}")

    if out_path:
        Path(out_path).write_text(json.dumps(rows, indent=1))
        print(f"wrote {out_path}")
    return rows


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["stats", "gram", "experts"])
    ap.add_argument("--shard", default=SHARD1)
    ap.add_argument("--shard2", default=SHARD2)
    ap.add_argument("--name", help="tensor name (gram mode)")
    ap.add_argument("--block", type=int, default=0, help="block index (experts mode)")
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.mode == "stats":
        out = args.out or STATE / "spatial-stats.jsonl"
        mode_stats([args.shard, args.shard2], out)
    elif args.mode == "gram":
        if not args.name:
            sys.exit("gram mode needs --name")
        mode_gram(args.shard, args.name, args.top_k, args.save_dir)
    elif args.mode == "experts":
        out = args.out or STATE / f"experts-blk{args.block}.json"
        mode_experts(args.shard, args.block, out)


if __name__ == "__main__":
    main()
