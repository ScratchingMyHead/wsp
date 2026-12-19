#!/usr/bin/env python3
"""Per-layer mismatched-pair control + burst-robustness for the 16-tap depth scan."""
import json, os, random, sys
import numpy as np

WSP = "/home/rj/su/wsp"
PAIRS = f"{WSP}/state/probe-perturb/pairs-depth.jsonl"
K = 32

def seg_feats(path):
    """Return (n, full_mean[L,D], lastk_sum[L,D])."""
    raw = open(path, "rb").read()
    nl = raw.index(b"\n") + 1
    h = json.loads(raw[:nl])
    d = np.frombuffer(raw[nl:], dtype="<f4")
    n, L, D = h["n"], len(h["layers"]), h["n_embd"]
    d = d.reshape(n, L, D)
    full = d.mean(axis=0).astype(np.float64)
    k = min(K, n)
    last = d[n-k:].sum(axis=0).astype(np.float64)
    return n, full, last

def load(rec, kind):
    segs = rec[kind]["segs"]
    if not segs:
        return None
    tap_dir = rec[kind].get("tap_dir") or f"{WSP}/state/taps"
    order = sorted(segs, key=lambda f: int(f.split("-")[2][3:]))
    N = 0
    full = None
    last = None
    # need last K rows of the *concatenation*: stream in reverse order
    tail_buf = []
    for nm in reversed(order):
        n, f, lsum = seg_feats(os.path.join(tap_dir, nm))
        N += n
        if full is None:
            full = f * n
            last = lsum.copy()
        else:
            full += f * n
            if sum(x[0] for x in tail_buf) < K:
                last += lsum  # approximate; exact below if needed
        # exact tail: recompute below from small buffers
        tail_buf.append((n, lsum))
    full /= N
    # exact last-K sum: need row-level data of final segments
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
        last += d[h["n"]-k:].sum(axis=0).astype(np.float64)
        remain -= k
    return full, last / min(K, N)

def acc(dm, ut):
    return float((dm @ ut > 0).mean())

def main():
    recs = [json.loads(l) for l in open(PAIRS) if l.strip()]
    data = []
    for r in recs:
        lc = load(r, "correct"); lw = load(r, "wrong")
        data.append((r["id"], r["source"], lc, lw))
    n = len(data)
    L = data[0][2][0].shape[0]
    print(f"{n} pairs, {L} layers")
    rng = random.Random(7)
    idx = list(range(n)); rng.shuffle(idx)
    half = n // 2
    folds = [(idx[:half], idx[half:]), (idx[half:], idx[:half])]

    # mismatched permutation (same scheme as tap_direction.py)
    rng2 = random.Random(8)
    perm = list(range(n))
    while len(set(perm)) < n or any(perm[i] == i for i in range(n)):
        perm = rng2.sample(range(n), n)

    for tag, fi in (("full", 0), ("lastk", 1)):
        print(f"\n=== {tag}: matched vs mismatched split-half OOS per layer ===")
        print("layer  matched_SH        mismatched_in  mismatched_SH")
        for t in range(L):
            hc = np.array([d[2][fi][t] for d in data])
            hw = np.array([d[3][fi][t] for d in data])
            dm = hc - hw
            dmm = np.array([hc[i] - hw[perm[i]] for i in range(n)])
            mres, xres = [], []
            for tr, te in folds:
                ut = dm[tr].mean(axis=0)
                mres.append(round(acc(dm[te], ut), 3))
                utm = dmm[tr].mean(axis=0)
                xres.append(round(acc(dmm[te], utm), 3))
            umm = dmm.mean(axis=0)
            print(f"{t:5d}  {mres}   {acc(dmm, umm):.3f}   {xres}")

    # burst-excluded: find pairs whose read overlapped another pair's window?
    # Read log has per-pair timestamps; inspect.
    logp = f"{WSP}/state/probe-perturb/pairs-depth.read.log"
    print("\nread.log tail:")
    os.system(f"tail -5 {logp}")

if __name__ == "__main__":
    main()
