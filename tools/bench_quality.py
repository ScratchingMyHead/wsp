#!/usr/bin/env python3
"""WSP quality baseline / regression harness.

Runs a frozen problem set against the live server (the model under test), scores
with Astra's mathqa checkers (ported, tools/mathqa_port.py), and records generation
behavior metrics (cut share, loop signals, duplicate-8-gram tail share, tokens).

The same suite + seed + sampling params re-run after a change (engine binary or
weights) gives the comparison.  Results are append-only JSONL; re-running resumes
(problems already done are skipped), so a suite interrupted by a restart can finish.

Usage:
  bench_quality.py --out state/baseline-v1 --limit 4            # pilot
  bench_quality.py --out state/baseline-v1                      # full frozen suite
  bench_quality.py --out state/baseline-v1 --summary-only       # recompute summary
"""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
WSP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import mathqa_port as mq  # noqa: E402

PRACTICE = os.path.join(WSP, "traces/lm_understand-logs/exp8_math/practice")
SUITES = {"gsm8k": "gsm8k_train.jsonl", "math": "math_train.jsonl", "aime": "aime.jsonl"}
DEFAULT_SEED = 20261219
URL = "http://127.0.0.1:8080/v1/chat/completions"


def load_suite(name):
    path = os.path.join(PRACTICE, SUITES[name])
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pick(items, n, seed, salt):
    rng = random.Random(f"{seed}:{salt}")
    return rng.sample(items, min(n, len(items)))


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dup8_tail_share(text, tail_words=512):
    """Share of 8-grams in the last `tail_words` words that occurred earlier in the text
    (exp8's cut-tail duplication metric, whitespace tokenization)."""
    w = text.split()
    if len(w) < 16:
        return 0.0
    tail_start = max(0, len(w) - tail_words)
    seen = set()
    dup = tot = 0
    for i in range(len(w) - 7):
        g = tuple(w[i:i + 8])
        if i >= tail_start:
            tot += 1
            if g in seen:
                dup += 1
        else:
            seen.add(g)
    return dup / tot if tot else 0.0


NUM_RE = re.compile(r"^[+-]?\d*\.?\d+$")


def numeric_match(pred, gold):
    """Lenient numeric equality: strip $ , % spaces and trailing .0, compare as floats."""
    def norm(s):
        s = s.replace("$", "").replace(",", "").replace("%", "").replace(" ", "")
        s = s.rstrip("+")
        try:
            return float(s)
        except ValueError:
            return None
    a, b = norm(pred or ""), norm(gold or "")
    if a is None or b is None:
        return False
    if a == b:
        return True
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def post(url, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run_one(args, item, gold):
    prompt = mq.build_prompt(item["problem"])
    payload = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": args.max_tokens, "stream": False}
    t0 = time.time()
    last_err = None
    for attempt in range(2):
        try:
            resp = post(args.url, payload, timeout=args.req_timeout)
            break
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            time.sleep(5 * (attempt + 1))
    else:
        return {"id": item["id"], "error": str(last_err)}
    dt = time.time() - t0
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    usage = resp.get("usage") or {}
    full = reasoning + "\n" + content

    # Answer: last boxed in content; fall back to reasoning if content has none.
    pred, nbox = mq.extract(content)
    where = "content"
    if pred is None:
        pred2, nbox2 = mq.extract(reasoning)
        if pred2 is not None:
            pred, nbox, where = pred2, nbox2, "reasoning"
    gold_box = gold if mq.last_boxed(gold) is None else mq.last_boxed(gold)
    equiv = bool(pred is not None and mq.is_equiv(pred, gold_box))
    num = bool(pred is not None and numeric_match(pred, gold))
    loops = mq.loop_signals(full)
    rec = {
        "id": item["id"], "source": item["source"],
        **({"subject": item["subject"], "level": item.get("level")} if "subject" in item else {}),
        "problem": item["problem"], "gold": gold,
        "pred": pred, "boxed": pred is not None, "boxed_in": where if pred is not None else None,
        "boxes": nbox, "equiv": equiv, "numeric": num,
        "finish_reason": ch.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "reasoning_chars": len(reasoning), "content_chars": len(content),
        "seconds": round(dt, 1),
        "verbatim_loop_end": loops["verbatim_loop_end"], "repetitive_end": loops["repetitive_end"],
        "dup8_tail": round(dup8_tail_share(full), 4),
        "reasoning": reasoning, "content": content,
    }
    return rec


def summarize(records):
    out = {}
    ok = [r for r in records if "error" not in r]
    for src in sorted({r["source"] for r in ok}):
        rs = [r for r in ok if r["source"] == src]
        n = len(rs)
        out[src] = {
            "n": n,
            "acc_equiv": round(sum(r["equiv"] for r in rs) / n, 4),
            "acc_numeric": round(sum(r["numeric"] for r in rs) / n, 4),
            "no_boxed": round(sum(not r["boxed"] for r in rs) / n, 4),
            "cut_share": round(sum(r["finish_reason"] == "length" for r in rs) / n, 4),
            "mean_completion_tokens": round(sum(r["completion_tokens"] or 0 for r in rs) / n, 1),
            "loop_end_share": round(sum(r["verbatim_loop_end"] or r["repetitive_end"] for r in rs) / n, 4),
            "mean_dup8_tail": round(sum(r["dup8_tail"] for r in rs) / n, 4),
        }
    n = len(ok)
    if n:
        out["overall"] = {
            "n": n, "errors": len(records) - n,
            "acc_equiv": round(sum(r["equiv"] for r in ok) / n, 4),
            "acc_numeric": round(sum(r["numeric"] for r in ok) / n, 4),
            "cut_share": round(sum(r["finish_reason"] == "length" for r in ok) / n, 4),
            "mean_completion_tokens": round(sum(r["completion_tokens"] or 0 for r in ok) / n, 1),
            "total_seconds": round(sum(r["seconds"] for r in ok), 1),
        }
    return out


def write_manifest(args, items, out_dir):
    man_path = os.path.join(out_dir, "manifest.json")
    if os.path.exists(man_path):
        return
    eng_bin = "/home/rj/polystrata/terminal/engine-poly-readdbg/strata-poly"
    man = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "purpose": "WSP quality baseline before engine modification / weight edits",
        "sampling": {"temperature": 0, "max_tokens": args.max_tokens, "stream": False,
                     "thinking": "server default (on)"},
        "suite": {"seed": args.seed, "n": {k: v for k, v in
                                           zip(("gsm8k", "math", "aime"), (args.n_gsm, args.n_math, args.n_aime))}},
        "problem_ids": [it["id"] for it in items],
        "scoring": {"equiv": "mathqa_port.is_equiv (original MATH checker)",
                    "numeric": "lenient float match", "gold": "practice 'answer' field",
                    "dup8_tail": "share of 8-grams in last 512 words seen earlier (whitespace tokens)"},
        "engine_binary_md5": md5_of(eng_bin) if os.path.exists(eng_bin) else None,
        "weights_sha256": None,
        "engine_git": None,
    }
    wsha = os.path.join(WSP, "state/weights-sha256.txt")
    if os.path.exists(wsha):
        with open(wsha) as f:
            man["weights_sha256"] = f.read().strip()
    try:
        man["engine_git"] = subprocess.run(
            ["git", "-C", "/home/rj/polystrata", "log", "--oneline", "-1"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        pass
    with open(man_path, "w") as f:
        json.dump(man, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-gsm", type=int, default=100)
    ap.add_argument("--n-math", type=int, default=60)
    ap.add_argument("--n-aime", type=int, default=20)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--req-timeout", type=int, default=900)
    ap.add_argument("--limit", type=int, default=0, help="pilot: stop after N problems")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out if os.path.isabs(args.out) else os.path.join(WSP, args.out)
    os.makedirs(out_dir, exist_ok=True)
    res_path = os.path.join(out_dir, "results.jsonl")

    if args.summary_only:
        records = [json.loads(l) for l in open(res_path) if l.strip()]
        summary = summarize(records)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        print(json.dumps(summary, indent=1))
        return

    items = []
    for name, n, salt in (("gsm8k", args.n_gsm, "g"), ("math", args.n_math, "m"), ("aime", args.n_aime, "a")):
        if n <= 0:
            continue
        items += pick(load_suite(name), n, args.seed, salt)
    if args.limit:
        items = items[:args.limit]

    write_manifest(args, items, out_dir)

    done = set()
    if os.path.exists(res_path):
        with open(res_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if "error" not in rec:      # errors are retried on a re-run
                        done.add(rec["id"])
                except Exception:
                    pass
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(items)} problems, {len(done)} done, {len(todo)} to run", flush=True)

    with open(res_path, "a") as f:
        for i, it in enumerate(todo):
            rec = run_one(args, it, it["answer"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if "error" in rec:
                print(f"[{i+1}/{len(todo)}] {it['id']} ERROR {rec['error']}", flush=True)
            else:
                print(f"[{i+1}/{len(todo)}] {it['id']} equiv={rec['equiv']} num={rec['numeric']} "
                      f"finish={rec['finish_reason']} toks={rec['completion_tokens']} "
                      f"{rec['seconds']}s dup8={rec['dup8_tail']}", flush=True)

    records = [json.loads(l) for l in open(res_path) if l.strip()]
    summary = summarize(records)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
