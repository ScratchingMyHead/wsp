#!/usr/bin/env python3
"""Sublayer attribution: is the correctness direction written by the attention/GDN
sublayer or by the MoE, at layers 15/16/18?

The tap files carry, per row, the hyper-connection mean of the residual at two points
per layer (header "points"): "attn" = right after the attention/GDN write (pre-MoE),
"ffn" = the block output (post-MoE).  Slot order is [ffn15, ffn16, ffn18, attn15,
attn16, attn18].

For each pair we take full-mean (and last-K) residual per tap, form the correct-minus-
wrong contrast, and ask where a CONSISTENT contrast first appears:
  * per-tap matched split-half OOS sign-accuracy + a mismatched-pair control;
  * per layer, the attn-vs-ffn direction norms / cosine and the MoE delta.
If the contrast is already consistent at a layer's attn tap, it was written at (or
before) that layer's attention; if it is only consistent at the ffn tap, the MoE wrote it.
"""
import json, os, random
import numpy as np

WSP = "/home/rj/su/wsp"
PAIRS = f"{WSP}/state/probe-perturb/pairs-sublayer.jsonl"
K = 32
# slot order from the header: points = [ffn,ffn,ffn,attn,attn,attn], layers = [15,16,18,15,16,18]
TAP_META = [(15, "ffn"), (16, "ffn"), (18, "ffn"), (15, "attn"), (16, "attn"), (18, "attn")]


def seg_feats(path):
    raw = open(path, "rb").read()
    nl = raw.index(b"\n") + 1
    h = json.loads(raw[:nl])
    d = np.frombuffer(raw[nl:], dtype="<f4")
    n, L, D = h["n"], len(h["layers"]), h["n_embd"]
    d = d.reshape(n, L, D)
    full = d.mean(axis=0).astype(np.float64)
    k = min(K, n)
    last = d[n - k:].sum(axis=0).astype(np.float64)
    return n, full, last


def load(rec, kind):
    segs = rec[kind]["segs"]
    if not segs:
        return None
    tap_dir = rec[kind].get("tap_dir") or f"{WSP}/state/taps-sublayer"
    order = sorted(segs, key=lambda f: int(f.split("-")[2][3:]))
    N = 0
    full = None
    for nm in reversed(order):
        n, f, _ = seg_feats(os.path.join(tap_dir, nm))
        N += n
        full = f * n if full is None else full + f * n
    full /= N
    remain = K
    last = np.zeros_like(full)
    for nm in reversed(order):
        if remain <= 0:
            break
        raw = open(os.path.join(tap_dir, nm), "rb").read()
        nl = raw.index(b"\n") + 1
        h = json.loads(raw[:nl])
        d = np.frombuffer(raw[nl:], dtype="<f4").reshape(h["n"], len(h["layers"]), h["n_embd"])
        k = min(remain, h["n"])
        last += d[h["n"] - k:].sum(axis=0).astype(np.float64)
        remain -= k
    return full, last / min(K, N)


def acc(dm, ut):
    return float((dm @ ut > 0).mean())


def split_half(dm, folds):
    res = []
    for tr, te in folds:
        ut = dm[tr].mean(axis=0)
        res.append(round(acc(dm[te], ut), 3))
    return res


def main():
    recs = [json.loads(l) for l in open(PAIRS) if l.strip()]
    data = []
    for r in recs:
        lc = load(r, "correct")
        lw = load(r, "wrong")
        data.append((r["id"], lc, lw))
    n = len(data)
    nt = data[0][1][0].shape[0]
    print(f"{n} pairs, {nt} taps: {TAP_META}\n")
    rng = random.Random(7)
    idx = list(range(n)); rng.shuffle(idx)
    half = n // 2
    folds = [(idx[:half], idx[half:]), (idx[half:], idx[:half])]
    rng2 = random.Random(8)
    perm = list(range(n))
    while len(set(perm)) < n or any(perm[i] == i for i in range(n)):
        perm = rng2.sample(range(n), n)

    for tag, fi in (("full", 0), ("lastk", 1)):
        print(f"=== {tag}: per-tap matched split-half OOS sign-acc + mismatched control ===")
        print("tap  layer point   matched_SH(OOS)     mismatched_in  mismatched_SH")
        for t in range(nt):
            L, pt = TAP_META[t]
            hc = np.array([d[1][fi][t] for d in data])
            hw = np.array([d[2][fi][t] for d in data])
            dm = hc - hw
            dmm = np.array([hc[i] - hw[perm[i]] for i in range(n)])
            xres = []
            for tr, te in folds:
                utm = dmm[tr].mean(axis=0)
                xres.append(round(acc(dmm[te], utm), 3))
            umm = dmm.mean(axis=0)
            print(f"{t}   L{L:>2}  {pt:>4}   {str(split_half(dm, folds)):>16}   {acc(dmm, umm):.3f}          {xres}")
        print()

    print("=== per-layer attn vs ffn (full readout) ===")
    print("layer  signacc_attn(SH)  signacc_ffn(SH)  ||U_attn||  ||U_ffn||  cos(Ua,Uf)  ||Uffn-Ua||")
    for L, fa, ff in ((15, 3, 0), (16, 4, 1), (18, 5, 2)):
        hc_a = np.array([d[1][0][fa] for d in data]); hw_a = np.array([d[2][0][fa] for d in data])
        hc_f = np.array([d[1][0][ff] for d in data]); hw_f = np.array([d[2][0][ff] for d in data])
        da = hc_a - hw_a
        df = hc_f - hw_f
        Ua = da.mean(axis=0); Uf = df.mean(axis=0)
        cos = float(Ua @ Uf / (np.linalg.norm(Ua) * np.linalg.norm(Uf)))
        print(f"L{L}   {str(split_half(da, folds)):>14}   {str(split_half(df, folds)):>14}   "
              f"{np.linalg.norm(Ua):.4f}     {np.linalg.norm(Uf):.4f}     {cos:+.3f}      {np.linalg.norm(Uf - Ua):.4f}")


if __name__ == "__main__":
    main()