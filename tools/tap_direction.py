#!/usr/bin/env python3
"""Direction extraction + validation from perturbation probe pairs.

For each pair (correct solution vs planted-error variant, same problem prefix):
  - read both TF tap dumps (prompt segments only; the gen window is ignored)
  - per-layer direction candidate:
      full :  u_t = mean_i( mean_rows(h_correct_i[t]) - mean_rows(h_wrong_i[t]) )
      lastK:  same but the row-mean taken over the last K rows only (answer region)

Validation (pilot):
  - per-problem sign accuracy:  <mean_lastK(h_correct), u_t>  >  <mean_lastK(h_wrong), u_t>
  - AUC over all variants (correct=1, wrong=0) with the last-K projection as feature
  - split-half: direction trained on half the pairs, sign-accuracy/AUC on the held-out half
  - random control: swap the labels of a random half of the pairs -> metrics must collapse
    to ~chance

Outputs: report.json + stdout summary.
"""
import argparse
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WSP = os.path.dirname(HERE)


def read_seg(path):
    raw = open(path, "rb").read()
    nl = raw.index(b"\n") + 1
    h = json.loads(raw[:nl])
    d = np.frombuffer(raw[nl:], dtype="<f4")
    n, layers, dim = h["n"], len(h["layers"]), h["n_embd"]
    return h, d.reshape(n, layers, dim)


def load_variant(rec, kind):
    """Concatenate the pair's prompt-segment rows in pos0 order -> [n_rows, layers, dim]."""
    segs = rec[kind]["segs"]
    if not segs:
        return None
    tap_dir = rec[kind].get("tap_dir") or os.path.join(WSP, "state/taps")
    parts = []
    for nm in sorted(segs, key=lambda f: int(f.split("-")[2][3:])):
        _, d = read_seg(os.path.join(tap_dir, nm))
        parts.append(d)
    return np.concatenate(parts, axis=0)


def auc(scores, labels):
    """Mann-Whitney AUC (probability a random correct scores above a random wrong)."""
    pos = np.asarray(scores)[np.asarray(labels) == 1]
    neg = np.asarray(scores)[np.asarray(labels) == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # rank-based
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty(len(all_s), dtype=float)
    ranks[order] = np.arange(1, len(all_s) + 1)
    # average ties
    sorted_s = all_s[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2
            for k in range(i, j + 1):
                ranks[order[k]] = avg
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def rowmean_lastk(d, k):
    return d[-k:].mean(axis=0) if d.shape[0] >= k else d.mean(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=os.path.join(WSP, "state/probe-perturb/pairs.jsonl"))
    ap.add_argument("--out", default=os.path.join(WSP, "state/probe-perturb"))
    ap.add_argument("--lastk", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--exclude", default="",
                    help="comma-separated pair ids to exclude (e.g. burst-contaminated reads)")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.pairs) if l.strip()]
    excl = set(x for x in args.exclude.split(",") if x)
    recs = [r for r in recs if r["id"] not in excl]
    print(f"{len(recs)} pairs from {args.pairs}" + (f" (excluded {sorted(excl)})" if excl else ""))

    # load all variants
    data = []
    for r in recs:
        hc = load_variant(r, "correct")
        hw = load_variant(r, "wrong")
        if hc is None or hw is None:
            print(f"  skip {r['id']}: missing segments")
            continue
        data.append({"id": r["id"], "source": r["source"], "hc": hc, "hw": hw})
    n_pairs = len(data)
    print(f"loaded {n_pairs} pairs")
    if n_pairs < 4:
        print("too few pairs")
        return

    layers = data[0]["hc"].shape[1]
    dim = data[0]["hc"].shape[2]
    K = min(args.lastk, min(min(d["hc"].shape[0], d["hw"].shape[0]) for d in data))

    report = {"n_pairs": n_pairs, "layers": layers, "dim": dim, "lastk": K,
              "sources": {}}
    for s in sorted(set(d["source"] for d in data)):
        report["sources"][s] = sum(1 for d in data if d["source"] == s)

    # ---- directions (full-mean and last-K), per layer ----
    dirs = {}
    for tag, fn in (("full", lambda d: d.mean(axis=0)), ("lastk", lambda d: rowmean_lastk(d, K))):
        u = np.zeros((layers, dim), dtype=np.float64)
        for d in data:
            u += fn(d["hc"]).astype(np.float64) - fn(d["hw"]).astype(np.float64)
        dirs[tag] = u / n_pairs
        # sanity: direction norm per layer vs typical activation norm
        norms = np.linalg.norm(dirs[tag], axis=1)
        act = np.mean([np.linalg.norm(fn(d["hc"]), axis=1).mean() for d in data[:5]])
        report[f"dir_norm_{tag}"] = [round(float(x), 3) for x in norms]
        report[f"act_norm_{tag}"] = round(float(act), 3)

    # ---- probe: feature = <last-K mean, u_t> per layer; sign accuracy + AUC ----
    def probe(u, subset, label_swap=False):
        signs, scores, labels = [], [], []
        last = layers - 1
        for i, d in enumerate(subset):
            fc = rowmean_lastk(d["hc"], K).astype(np.float64)
            fw = rowmean_lastk(d["hw"], K).astype(np.float64)
            sc = float(fc[last] @ u[last])
            sw = float(fw[last] @ u[last])
            signs.append(sc > sw)
            scores += [sc, sw]
            labels += [0, 1] if not label_swap else [1, 0]
        return np.mean(signs), auc(scores, labels)

    report["probe"] = {}
    for tag in ("full", "lastk"):
        u = dirs[tag]
        # per-layer sign accuracy + AUC (each layer's own direction on its states)
        per_layer, per_layer_auc = [], []
        for t in range(layers):
            signs, scores, labels = [], [], []
            for d in data:
                fc = rowmean_lastk(d["hc"], K)[t].astype(np.float64)
                fw = rowmean_lastk(d["hw"], K)[t].astype(np.float64)
                sc, sw = float(fc @ u[t]), float(fw @ u[t])
                signs.append(sc > sw)
                scores += [sc, sw]
                labels += [0, 1]
            per_layer.append(round(float(np.mean(signs)), 3))
            per_layer_auc.append(round(auc(scores, labels), 3))
        sa, a = probe(u, data)
        report["probe"][tag] = {"sign_acc_per_layer": per_layer,
                                "auc_per_layer": per_layer_auc,
                                "sign_acc_last_layer": round(float(sa), 3),
                                "auc_last_layer": round(float(a), 3)}

    # ---- split-half (direction from half, test on the other half) — per layer ----
    rng = random.Random(args.seed)
    idx = list(range(n_pairs))
    rng.shuffle(idx)
    half = n_pairs // 2
    folds = [(idx[:half], idx[half:]), (idx[half:], idx[:half])]
    report["split_half"] = {}
    for tag in ("full", "lastk"):
        fn = (lambda d: d.mean(axis=0)) if tag == "full" else (lambda d: rowmean_lastk(d, K))
        fc_all = np.array([fn(d["hc"]).astype(np.float64) for d in data])
        fw_all = np.array([fn(d["hw"]).astype(np.float64) for d in data])
        per_layer = []
        for t in range(layers):
            res = []
            for tr, te in folds:
                ut = (fc_all[tr, t] - fw_all[tr, t]).mean(axis=0)
                signs = [(fc_all[i, t] @ ut) > (fw_all[i, t] @ ut) for i in te]
                res.append(round(float(np.mean(signs)), 3))
            per_layer.append(res)
        report["split_half"][tag] = {"per_layer": per_layer,
                                     "last_layer": per_layer[layers - 1]}

    # ---- sign-flip + norm diagnostics ----
    report["flipped"] = {}
    for tag in ("full", "lastk"):
        u = dirs[tag]
        lt = layers - 1
        fc_all = np.array([rowmean_lastk(d["hc"], K)[lt].astype(np.float64) for d in data])
        fw_all = np.array([rowmean_lastk(d["hw"], K)[lt].astype(np.float64) for d in data])
        ok = np.array([bool(fc_all[i] @ u[lt] > fw_all[i] @ u[lt]) for i in range(n_pairs)])
        nc = np.linalg.norm(fc_all, axis=1)
        nw = np.linalg.norm(fw_all, axis=1)
        report["flipped"][tag] = {
            "sign_acc": round(float(ok.mean()), 3),
            "sign_acc_flipped": round(float((~ok).mean()), 3),
            "norm_explains_sign": round(float(((nc > nw) == ok).mean()), 3),
            "wrong_bigger_norm_frac": round(float((nw > nc).mean()), 3),
        }

    # ---- negative control: MISMATCHED pairs (correct_i vs wrong_perm(i)) ----
    # A label-swap control is degenerate (always 0.5 in expectation); mismatched
    # pairs break the problem link and must collapse to chance if the matched
    # contrast is what carries signal.
    report["control_mismatched"] = {}
    rng2 = random.Random(args.seed + 1)
    perm = list(range(n_pairs))
    while len(set(perm)) < n_pairs or any(perm[i] == i for i in range(n_pairs)):
        perm = rng2.sample(range(n_pairs), n_pairs)
    for tag in ("full", "lastk"):
        fn = (lambda d: d.mean(axis=0)) if tag == "full" else (lambda d: rowmean_lastk(d, K))
        dm = np.array([fn(data[i]["hc"]).astype(np.float64)[layers - 1]
                       - fn(data[perm[i]]["hw"]).astype(np.float64)[layers - 1]
                       for i in range(n_pairs)])
        um = dm.mean(axis=0)
        in_sample = float((dm @ um > 0).mean())
        accs = []
        for tr, te in folds:
            ut = dm[tr].mean(axis=0)
            accs.append(round(float((dm[te] @ ut > 0).mean()), 3))
        report["control_mismatched"][tag] = {"sign_acc_in_sample": round(in_sample, 3),
                                             "split_half": accs}

    os.makedirs(args.out, exist_ok=True)
    for tag in ("full", "lastk"):
        np.save(os.path.join(args.out, f"direction-{tag}.npy"), dirs[tag])
    out_path = os.path.join(args.out, "direction-report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()