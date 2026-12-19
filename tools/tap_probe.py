#!/usr/bin/env python3
"""Direction-extraction pilot: matched correct/wrong solution pairs -> TF tap reads.

Phase 1 (sample): for each problem, sample solutions at temperature T (server defaults
otherwise) until one correct and one wrong are found (mq.extract + is_equiv against the
practice gold).  Same-temperature pairs avoid a correctness-vs-style confound.

Phase 2 (read): TF-read each kept solution — re-feed problem + instruction + solution as
user content, max_tokens=1 (the prefill is the measurement; generation is discarded).
Tap segments are attributed by snapshotting the tap dir around each request.

Attribution rule (measured): engine rows = usage.prompt_tokens - 4 (consistent offset);
prompt segments tile [0, engine_rows) in pos0 order; a trailing window segment starts at
engine_rows and is ignored.

Outputs (under --out):
  pairs.jsonl     one record per problem: {id, source, problem, gold, correct:{text,segs,usage,...}, wrong:{...}}
  read.log        progress
Resumable: problems with both variants already read are skipped.
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
WSP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import mathqa_port as mq  # noqa: E402

PRACTICE = os.path.join(WSP, "traces/lm_understand-logs/exp8_math/practice")
SUITES = {"gsm8k": "gsm8k_train.jsonl", "math": "math_train.jsonl"}
URL = "http://127.0.0.1:8080/v1/chat/completions"
TAPS = Path(os.environ.get("STRATA_WSP_TAP_DIR") or (Path(WSP) / "state/taps"))
USAGE_OFFSET = 4   # usage.prompt_tokens - engine rows (measured: 249->245, 256->252, 259->255)


def load_suite(name):
    with open(os.path.join(PRACTICE, SUITES[name])) as f:
        return [json.loads(line) for line in f if line.strip()]


def post(payload, timeout=600):
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def label(resp, gold):
    """(correct?, solution_text) from a chat response, mirroring bench_quality.run_one."""
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    pred, _ = mq.extract(content)
    if pred is None:
        pred2, _ = mq.extract(reasoning)
        if pred2 is not None:
            pred = pred2
    gold_box = gold if mq.last_boxed(gold) is None else mq.last_boxed(gold)
    ok = bool(pred is not None and mq.is_equiv(pred, gold_box))
    return ok, (reasoning + "\n" + content if reasoning else content), ch.get("finish_reason"), pred


def sample_pair(item, temp, max_tokens, max_tries, log):
    """Sample until one correct and one wrong solution are found."""
    got = {"correct": None, "wrong": None}
    for try_i in range(max_tries):
        if got["correct"] and got["wrong"]:
            break
        resp = post({"model": "qwen4", "messages": [{"role": "user", "content": mq.build_prompt(item["problem"])}],
                     "temperature": temp, "max_tokens": max_tokens, "stream": False})
        ok, text, finish, pred = label(resp, item["answer"])
        kind = "correct" if ok else ("wrong" if pred is not None else None)
        if kind and got[kind] is None and finish != "length":
            got[kind] = {"text": text, "pred": pred, "finish": finish,
                         "tokens": resp.get("usage", {}).get("completion_tokens")}
        log(f"    try {try_i}: {'OK ' if ok else 'BAD'} pred={pred!r} finish={finish}")
    return got["correct"], got["wrong"]


def attribute_prompt_segs(new_files, engine_rows):
    """Pick the prompt-segment tiling for engine_rows rows out of new tap files.

    Measured engine behavior:
      - prompt <= 1024 rows: ONE segment pos0=0, n=engine_rows.
      - prompt > 1024 rows: the prompt tiles into 1024-row chunks and is tapped
        TWICE (warm-start double pass) -> take the LAST (highest-numbered) tiling.
      - unrelated traffic can land in the same window (session re-prefill bursts:
        n=1024 chunks at pos0=0) -> only the exact tiling matches.
    Returns the segment filenames in pos order, or raises if no tiling matches.
    """
    by_pos = {}
    for f in new_files:
        parts = os.path.splitext(f)[0].split("-")
        pos = int(parts[2][3:])
        n = int(parts[3][1:])
        by_pos.setdefault(pos, []).append((int(parts[1]), n, f))
    # expected chunk layout for a prompt of engine_rows rows
    exp = []
    pos = 0
    while pos < engine_rows:
        n = min(1024, engine_rows - pos)
        exp.append((pos, n))
        pos += 1024
    # a tiling matches iff every (pos, n) has a file; among matches prefer the
    # highest-numbered file per pos (the double pass's second copy = served one).
    # Ambiguity only if an unrelated burst chunk shares (pos, n) with a lower
    # file number — the true read's file is the highest there.
    cand = []
    for pos, n in exp:
        opts = [(fid, f) for fid, nn, f in by_pos.get(pos, []) if nn == n]
        if not opts:
            raise RuntimeError(f"no segment pos={pos} n={n} for engine_rows={engine_rows}")
        cand.append(max(opts)[1])
    return cand


def tf_read(text, prompt_prefix, log):
    """Re-feed problem + solution; return the prompt's tap segments (concatenated rows)."""
    prompt = f"{prompt_prefix}\n\nSolution:\n{text}\n"
    before = set(p.name for p in TAPS.glob("tap-*.bin"))
    t0 = time.time()
    resp = post({"model": "qwen4", "messages": [{"role": "user", "content": prompt}],
                 "temperature": 0, "max_tokens": 1, "stream": False})
    dt = time.time() - t0
    usage = resp.get("usage", {})
    engine_rows = (usage.get("prompt_tokens") or 0) - USAGE_OFFSET
    files = sorted(set(p.name for p in TAPS.glob("tap-*.bin")) - before,
                   key=lambda nm: int(nm.split("-")[1]))
    prompt_segs = attribute_prompt_segs(files, engine_rows)
    log(f"    tf-read: {dt:.1f}s prompt_tokens={usage.get('prompt_tokens')} engine_rows={engine_rows} "
        f"segs={prompt_segs} (all new: {len(files)} files)")
    return prompt_segs, engine_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(WSP, "state/probe-pilot"))
    ap.add_argument("--n-gsm", type=int, default=4)
    ap.add_argument("--n-math", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--max-tries", type=int, default=8)
    ap.add_argument("--skip-sample", action="store_true", help="only do TF reads for sampled pairs")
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

    rng = random.Random(f"{args.seed}:probe")
    items = (rng.sample(load_suite("gsm8k"), args.n_gsm) if args.n_gsm else []) + \
            (rng.sample(load_suite("math"), args.n_math) if args.n_math else [])
    log(f"pilot: {len(items)} problems ({args.n_gsm} gsm + {args.n_math} math), "
        f"temp={args.temp}, max_tokens={args.max_tokens}, max_tries={args.max_tries}")

    done = {}
    if os.path.exists(pairs_path):
        for line in open(pairs_path):
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r

    with open(pairs_path, "a") as f:
        for i, item in enumerate(items):
            prev = done.get(item["id"])
            if prev and prev.get("correct", {}).get("segs") and prev.get("wrong", {}).get("segs"):
                log(f"[{i+1}/{len(items)}] {item['id']} already done")
                continue
            log(f"[{i+1}/{len(items)}] {item['id']} ({item['source']}) sampling...")
            correct, wrong = sample_pair(item, args.temp, args.max_tokens, args.max_tries, log)
            if not correct or not wrong:
                log(f"  SKIP: correct={bool(correct)} wrong={bool(wrong)} after {args.max_tries} tries")
                continue
            prefix = mq.build_prompt(item["problem"])
            rec = {"id": item["id"], "source": item["source"], "problem": item["problem"],
                   "gold": item["answer"], "temp": args.temp,
                   "correct": correct, "wrong": wrong}
            for kind in ("correct", "wrong"):
                segs, rows = tf_read(rec[kind]["text"], prefix, log)
                rec[kind]["segs"] = segs
                rec[kind]["engine_rows"] = rows
                rec[kind]["tap_dir"] = str(TAPS)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            log(f"  done: correct pred={correct['pred']!r} ({correct['tokens']} tok), "
                f"wrong pred={wrong['pred']!r} ({wrong['tokens']} tok)")
    log("all done")


if __name__ == "__main__":
    main()