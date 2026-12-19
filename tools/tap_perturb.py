#!/usr/bin/env python3
"""Perturbation probe pairs: baseline correct solutions vs planted-error variants.

Sampling natural wrong answers failed (model too consistent at temp 0.8: 1/16 yield).
Instead: take baseline-v1 correct solutions (equiv=True), corrupt every occurrence of
the gold answer with a randomized wrong value (a planted arithmetic error — consistent
throughout the solution text), verify the perturbed text extracts a wrong answer.

Outputs state/probe-perturb/pairs.jsonl:
  {id, source, problem, gold,
   correct: {text, segs, engine_rows}, wrong: {text, segs, engine_rows, corrupt}}
TF-reads both variants (max_tokens=1; prefill is the measurement).  Resumable.
"""
import argparse
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WSP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import mathqa_port as mq  # noqa: E402
from tap_probe import tf_read, TAPS  # noqa: E402  (reuses attribution logic + tap dir)

BASELINE = os.path.join(WSP, "state/baseline-v1/results.jsonl")

NUM_RE = re.compile(r"^\\?\$?([+-]?\d+(?:\.\d+)?)$")


def corrupt_simple(text, gold, rng):
    """Replace every occurrence of the gold number with a randomized wrong one.
    Handles integer and decimal golds (with optional leading $). Returns (new_text, info)
    or (None, reason)."""
    g = gold.strip()
    m = NUM_RE.match(g)
    if not m:
        return None, f"unsupported gold {g!r}"
    val_s = m.group(1)
    val = float(val_s)
    # wrong value: offset, randomized magnitude and sign; never equal to gold; keep
    # positive when gold is positive (avoids sign-flip confound)
    if val == int(val):
        val = int(val)
        span = max(3, abs(val) // 4)
        off = rng.randint(2, span) * rng.choice((1, -1))
        wrong = val + off
        if wrong == val or (val > 0 and wrong <= 0):
            wrong = val + abs(off) + 1
        wrong_s = str(wrong)
    else:
        span = max(0.5, abs(val) * 0.25)
        wrong = round(val + rng.choice((1, -1)) * rng.uniform(0.5, span), 2)
        if wrong == val:
            wrong = round(val + 0.5, 2)
        wrong_s = f"{wrong:g}"
    # replace the bare number everywhere (not inside longer numbers, not after a digit/dot)
    rx = re.compile(r"(?<![\d.])" + re.escape(val_s) + r"(?![\d])")
    new, n = rx.subn(wrong_s, text)
    if n:
        return new, {"occurrences": n, "wrong": wrong_s, "gold_num": val_s}
    return None, "gold number not found in solution text"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(WSP, "state/probe-perturb"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    out_dir = args.out if os.path.isabs(args.out) else os.path.join(WSP, args.out)
    os.makedirs(out_dir, exist_ok=True)
    pairs_path = os.path.join(out_dir, "pairs.jsonl")
    log_path = os.path.join(out_dir, "read.log")
    logf = open(log_path, "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    # load baseline correct records
    recs = [json.loads(l) for l in open(BASELINE) if l.strip()]
    ok = [r for r in recs if r.get("equiv") and not r.get("error")]
    rng = random.Random(f"{args.seed}:perturb")
    rng.shuffle(ok)

    done = {}
    if os.path.exists(pairs_path):
        for line in open(pairs_path):
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r

    built = 0
    skipped = {}
    with open(pairs_path, "a") as f:
        for r in ok:
            if built >= args.n:
                break
            prev = done.get(r["id"])
            if prev and prev.get("correct", {}).get("segs") and prev.get("wrong", {}).get("segs"):
                built += 1
                continue
            text = (r["reasoning"] + "\n" + r["content"]) if r.get("reasoning") else r["content"]
            new_text, info = corrupt_simple(text, r["gold"], rng)
            if new_text is None:
                skipped[info] = skipped.get(info, 0) + 1
                continue
            # verify: the perturbed text must extract a wrong answer
            pred, _ = mq.extract(new_text)
            gold_box = r["gold"] if mq.last_boxed(r["gold"]) is None else mq.last_boxed(r["gold"])
            if pred is None or mq.is_equiv(pred, gold_box):
                skipped["perturbation not detected as wrong"] = skipped.get("perturbation not detected as wrong", 0) + 1
                continue
            prefix = mq.build_prompt(r["problem"])
            rec = {"id": r["id"], "source": r["source"], "problem": r["problem"], "gold": r["gold"],
                   "correct": {"text": text}, "wrong": {"text": new_text, "corrupt": info}}
            for kind in ("correct", "wrong"):
                segs, rows = tf_read(rec[kind]["text"], prefix, log)
                rec[kind]["segs"] = segs
                rec[kind]["engine_rows"] = rows
                rec[kind]["tap_dir"] = str(TAPS)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            built += 1
            log(f"[{built}/{args.n}] {r['id']} ({r['source']}): gold={r['gold']!r} -> "
                f"wrong={info['wrong']!r} x{info['occurrences']}")
    log(f"done: {built} pairs. skipped: {skipped}")


if __name__ == "__main__":
    main()