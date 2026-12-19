#!/usr/bin/env python3
"""Re-read an existing perturbation pair set under a different tap configuration.

tap_perturb.py only *builds* pairs and skips any pair whose variants already have
`segs`, so it cannot refresh tap data after a tap-config change. This tool takes a
finished pairs.jsonl and re-feeds every prompt (correct + wrong variants) into the
engine, recording the segment files produced under the *current* tap config.

Usage:
  STRATA_WSP_TAP_DIR=state/taps-depth python3 tools/tap_reread.py \
      --pairs state/probe-perturb/pairs.jsonl \
      --out   state/probe-perturb/pairs-depth.jsonl \
      [--limit N] [--only id1,id2]

Resumable: pairs already present in --out (with segs for both variants) are skipped,
so an interrupted run can be resumed — but note the segs of a *different* tap config
are not comparable, hence always target a fresh --out per tap config.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WSP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import mathqa_port as mq  # noqa: E402
from tap_probe import tf_read, TAPS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=os.path.join(WSP, "state/probe-perturb/pairs.jsonl"))
    ap.add_argument("--out", default=os.path.join(WSP, "state/probe-perturb/pairs-depth.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    pairs_path = args.pairs if os.path.isabs(args.pairs) else os.path.join(WSP, args.pairs)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(WSP, args.out)
    logf = open(os.path.splitext(out_path)[0] + ".read.log", "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    pairs = [json.loads(l) for l in open(pairs_path) if l.strip()]
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        pairs = [p for p in pairs if p["id"] in want]
    if args.limit:
        pairs = pairs[: args.limit]

    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("correct", {}).get("segs") and r.get("wrong", {}).get("segs"):
                done.add(r["id"])

    log(f"tap_dir={TAPS} pairs={len(pairs)} already_done={len(done)}")
    n = 0
    with open(out_path, "a") as f:
        for p in pairs:
            if p["id"] in done:
                continue
            n += 1
            prefix = mq.build_prompt(p["problem"])
            rec = {"id": p["id"], "source": p["source"], "problem": p["problem"], "gold": p["gold"]}
            for kind in ("correct", "wrong"):
                src = p[kind]
                rec[kind] = {"text": src["text"]}
                if kind == "wrong" and "corrupt" in src:
                    rec[kind]["corrupt"] = src["corrupt"]
                segs, rows = tf_read(src["text"], prefix, log)
                rec[kind].update({"segs": segs, "engine_rows": rows, "tap_dir": str(TAPS)})
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            log(f"[{n}/{len(pairs) - len(done)}] {p['id']} ({p['source']}) "
                f"correct={rec['correct']['engine_rows']}rw wrong={rec['wrong']['engine_rows']}rw")
    log("done")


if __name__ == "__main__":
    main()
