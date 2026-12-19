#!/usr/bin/env python3
"""Onset localization: where in the residual stream does the correct-vs-wrong direction
FIRST appear?  Taps are at L12-L15, each at BOTH the post-attn point (before the MoE)
and the block-end point (after the MoE).

The tap header gives the real slot order, so we never hardcode it.  Two views:
  1. header order (block-end taps first, then post-attn taps) -- matches the raw file;
  2. RESIDUAL order (attn12 -> ffn12 -> attn13 -> ffn13 -> ...), which is the order the
     residual stream is actually written, and is what localizes the onset.

For each tap: matched split-half OOS sign-accuracy (a CONSISTENT correct-vs-wrong contrast,
direction learned on one half, tested on the other) plus a mismatched-pair control (correct
i vs wrong j!=i; should sit near chance if the direction is problem-specific).  The onset is
the first tap in residual order where the matched signal is high AND the control is clean.
"""
import json, os, random, sys
import numpy as np

WSP = "/home/rj/su/wsp"
# Overridable so one script serves every collection phase (onset L12-L15, early L9-L12, ...):
#   WSP_PAIRS=.../pairs-early.jsonl WSP_TAP_DIR=.../taps-early python3 tools/onset_analysis.py
PAIRS = os.environ.get("WSP_PAIRS", f"{WSP}/state/probe-perturb/pairs-onset.jsonl")
TAPDIR = os.environ.get("WSP_TAP_DIR", f"{WSP}/state/taps-onset")
K = 32
SIGNACC_HI = 0.80   # matched split-half OOS at/above this = "direction present"
CONTROL_LO = 0.45   # mismatched split-half OOS at/below this = "control clean"


def header_of(path):
    raw = open(path, "rb").read()
    nl = raw.index(b"\n") + 1
    return json.loads(raw[:nl])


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
    tap_dir = rec[kind].get("tap_dir") or TAPDIR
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
    # confirm slot order from an actual tap file, not by guessing
    sample_seg = next(r["correct"]["segs"][0] for r in recs if r["correct"]["segs"])
    h = header_of(os.path.join(TAPDIR, sample_seg))
    layers, points = h["layers"], h["points"]
    nt = len(layers)
    TAP_META = list(zip(layers, points))
    print(f"{len(recs)} pairs, {nt} taps (from header {sample_seg})")
    print(f"header slot order: {[(f'L{L}', p) for L, p in TAP_META]}\n")

    data = []
    for r in recs:
        lc = load(r, "correct")
        lw = load(r, "wrong")
        if lc is None or lw is None:
            continue
        data.append((r["id"], lc, lw))
    n = len(data)
    print(f"usable pairs: {n}\n")

    rng = random.Random(7)
    idx = list(range(n)); rng.shuffle(idx)
    half = n // 2
    folds = [(idx[:half], idx[half:]), (idx[half:], idx[:half])]
    rng2 = random.Random(8)
    perm = list(range(n))
    while any(perm[i] == i for i in range(n)):
        perm = rng2.sample(range(n), n)

    # per-tap stats in header order
    stats = {}  # (layer,point) -> dict
    for tag, fi in (("full", 0), ("lastk", 1)):
        print(f"=== {tag}: per-tap matched split-half OOS sign-acc + mismatched control (header order) ===")
        print("tap  layer point   matched_SH(OOS)      mismatched_in  mismatched_SH")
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
            sh_m = split_half(dm, folds)
            sh_x = xres
            stats[(tag, L, pt)] = {
                "matched_SH": sh_m, "matched_SH_mean": float(np.mean(sh_m)),
                "mism_in": acc(dmm, umm), "mism_SH": sh_x, "mism_SH_mean": float(np.mean(sh_x)),
            }
            print(f"{t}   L{L:>2}  {pt:>4}   {str(sh_m):>16}   {acc(dmm, umm):.3f}          {sh_x}")
        print()

    # residual order: within a layer attn is written before ffn; layers ascend
    res_order = []
    for L in sorted(set(layers)):
        for pt in ("attn", "ffn"):
            if (L, pt) in TAP_META:
                res_order.append((L, pt))
    print("=== RESIDUAL order (the order the stream is written) ===")
    print("step  layer point   matched_SH(mean)  mism_SH(mean)  verdict")
    onset = None
    for step, (L, pt) in enumerate(res_order):
        s = stats[("full", L, pt)]
        ok = s["matched_SH_mean"] >= SIGNACC_HI and s["mism_SH_mean"] <= CONTROL_LO
        verdict = "ONSET" if (ok and onset is None) else ("present" if ok else "-")
        if ok and onset is None:
            onset = (L, pt)
        print(f"{step:>4}  L{L:>2}  {pt:>4}   {s['matched_SH_mean']:.3f}            "
              f"{s['mism_SH_mean']:.3f}        {verdict}")
    print()
    if onset:
        print(f"ONSET: the correct-vs-wrong direction first appears consistently at L{onset[0]} {onset[1]}.")
        print(f"  => written by L{onset[0]}'s {'attention/GDN' if onset[1]=='attn' else 'MoE'} sublayer, or earlier.")
    else:
        print(f"ONSET: no tap reached sign-acc>={SIGNACC_HI} with control<={CONTROL_LO}; widen the tap range earlier.")

    # per-layer attn vs ffn (does the MoE add the direction, or carry it?)
    print("\n=== per-layer attn vs ffn (full readout): is the MoE a passenger? ===")
    print("layer  signacc_attn(SH)  signacc_ffn(SH)  ||U_attn||  ||U_ffn||  cos(Ua,Uf)  ||Uffn-Ua||")
    for L in sorted(set(layers)):
        if ("full", L, "attn") not in stats or ("full", L, "ffn") not in stats:
            continue
        hc_a = np.array([d[1][0][TAP_META.index((L, "attn"))] for d in data])
        hw_a = np.array([d[2][0][TAP_META.index((L, "attn"))] for d in data])
        hc_f = np.array([d[1][0][TAP_META.index((L, "ffn"))] for d in data])
        hw_f = np.array([d[2][0][TAP_META.index((L, "ffn"))] for d in data])
        da = hc_a - hw_a
        df = hc_f - hw_f
        Ua = da.mean(axis=0); Uf = df.mean(axis=0)
        cos = float(Ua @ Uf / (np.linalg.norm(Ua) * np.linalg.norm(Uf)))
        print(f"L{L}   {str(split_half(da, folds)):>14}   {str(split_half(df, folds)):>14}   "
              f"{np.linalg.norm(Ua):.4f}     {np.linalg.norm(Uf):.4f}     {cos:+.3f}      {np.linalg.norm(Uf - Ua):.4f}")


if __name__ == "__main__":
    main()