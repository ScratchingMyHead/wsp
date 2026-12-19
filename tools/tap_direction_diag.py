#!/usr/bin/env python3
"""Diagnostics for the inverted-direction finding.

Questions:
1. Is the inversion real and sign-flippable? (accuracy with -u)
2. Which pairs dominate u? (per-pair ||d_i||, <d_i,u>, cos(d_i,u))
3. Is there a length confound? (n_rows correct vs wrong)
4. Norm hypothesis: does ||m_c|| vs ||m_w|| explain the sign accuracy?
5. Proper negative control: mismatched pairs (correct_i vs wrong_j, j != i).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WSP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from tap_direction import read_seg, load_variant, rowmean_lastk, auc  # noqa: E402

WSP = os.path.dirname(HERE)
recs = [json.loads(l) for l in open(os.path.join(WSP, "state/probe-perturb/pairs.jsonl")) if l.strip()]
K = 32
data = []
for r in recs:
    hc, hw = load_variant(r, "correct"), load_variant(r, "wrong")
    if hc is None or hw is None:
        continue
    data.append({"id": r["id"], "hc": hc, "hw": hw})
N = len(data)
layers, dim = data[0]["hc"].shape[1], data[0]["hc"].shape[2]
t = layers - 1  # last tapped layer

mc = np.array([rowmean_lastk(d["hc"], K)[t].astype(np.float64) for d in data])
mw = np.array([rowmean_lastk(d["hw"], K)[t].astype(np.float64) for d in data])
dvec = mc - mw
u = dvec.mean(axis=0)

print(f"N={N} layer={t} K={K}")
print(f"||u||={np.linalg.norm(u):.2f}")

# 1. flipped sign
ok = (dvec @ u) > 0
print(f"\nsign_acc(u)={ok.mean():.3f}  sign_acc(-u)={(~ok).mean():.3f}")
scores_c = (mc @ u)
scores_w = (mw @ u)
print(f"AUC(u)={auc(list(scores_c)+list(scores_w), [1]*N+[0]*N):.3f}")

# 2. per-pair structure
nrm = np.linalg.norm(dvec, axis=1)
proj = dvec @ u
cosu = proj / (nrm * np.linalg.norm(u))
ordr = np.argsort(-nrm)
print("\ntop-8 pairs by ||d_i||:  id, ||d_i||, <d_i,u>, cos(d_i,u)")
for i in ordr[:8]:
    print(f"  {data[i]['id'][:40]:42s} {nrm[i]:8.2f} {proj[i]:10.1f} {cosu[i]:+.3f}")
print(f"||u||*N = {np.linalg.norm(u)*N:.1f};  sum(proj) = {proj.sum():.1f} (= N*||u||^2 = {N*np.linalg.norm(u)**2:.1f})")
# cross-pair alignment
G = dvec @ dvec.T / np.outer(nrm, nrm)
off = G[~np.eye(N, dtype=bool)]
print(f"pairwise cos(d_i,d_j): mean={off.mean():+.3f} med={np.median(off):+.3f} min={off.min():+.3f} max={off.max():+.3f}")

# 3. length confound
nc = np.array([d["hc"].shape[0] for d in data])
nw = np.array([d["hw"].shape[0] for d in data])
print(f"\nrows: correct med={np.median(nc):.0f} wrong med={np.median(nw):.0f}; "
      f"wrong-longer in {(nw>nc).sum()}/{N}, wrong-shorter in {(nw<nc).sum()}/{N}")
dl = nw - nc
print(f"corr(dl, <d_i,u>): {np.corrcoef(dl, proj)[0,1]:+.3f};  corr(dl, cos(d_i,u)): {np.corrcoef(dl, cosu)[0,1]:+.3f}")

# 4. norm hypothesis: does ||m_c|| vs ||m_w|| explain sign accuracy?
normc = np.linalg.norm(mc, axis=1)
normw = np.linalg.norm(mw, axis=1)
norm_ok = normc > normw
print(f"\nnorm-based sign acc (||m_c||>||m_w||): {norm_ok.mean():.3f}; "
      f"agreement with u-direction sign: {(norm_ok == ok).mean():.3f}")
print(f"corr(<d_i,u>, ||m_c||^2-||m_w||^2): {np.corrcoef(proj, normc**2 - normw**2)[0,1]:+.3f}")

# 5. negative control: mismatched pairs (rng fixed)
rng = np.random.default_rng(7)
perm = rng.permutation(N)
dmis = mc - mw[perm]  # correct_i vs wrong_{perm(i)} (no fixed point in expectation)
umis = dmis.mean(axis=0)
# split-half on mismatched
h = N // 2
idx = rng.permutation(N)
accs = []
for tr, te in ((idx[:h], idx[h:]), (idx[h:], idx[:h])):
    ut = dmis[tr].mean(axis=0)
    accs.append(((dmis[te] @ ut) > 0).mean())
print(f"\nMISMATCHED control: sign_acc(full u)={((dmis @ umis) > 0).mean():.3f}  "
      f"split-half={np.round(accs, 3).tolist()}  (expect ~0.5)")
# and the REAL direction on mismatched pairs (should be ~0 if u is problem-specific)
print(f"real u on mismatched d: sign_acc={((dmis @ u) > 0).mean():.3f}")

# 6. last-row-only variant (K=1)
mc1 = np.array([d["hc"][-1][t].astype(np.float64) for d in data])
mw1 = np.array([d["hw"][-1][t].astype(np.float64) for d in data])
d1 = mc1 - mw1
u1 = d1.mean(axis=0)
ok1 = (d1 @ u1) > 0
print(f"\nK=1 (last row only): sign_acc(u)={ok1.mean():.3f} sign_acc(-u)={(~ok1).mean():.3f} ||u||={np.linalg.norm(u1):.2f}")
# split-half K=1
accs1 = []
for tr, te in ((idx[:h], idx[h:]), (idx[h:], idx[:h])):
    ut = d1[tr].mean(axis=0)
    accs1.append(((d1[te] @ ut) > 0).mean())
print(f"K=1 split-half: {np.round(accs1, 3).tolist()}")