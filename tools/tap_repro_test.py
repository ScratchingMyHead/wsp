#!/usr/bin/env python3
"""Reproducibility experiment: send the SAME TF-read prompt twice, compare tap dumps.

If identical-text rows match closely across requests, paired contrasts are viable
(noise floor quantified); the divergence structure also validates row alignment.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

TAPS = Path("/home/rj/su/wsp/state/taps")
URL = "http://127.0.0.1:8080/v1/chat/completions"


def post(payload, timeout=300):
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def new_files(before):
    return sorted(set(p.name for p in TAPS.glob("tap-*.bin")) - before)


def read_seg(path):
    raw = Path(path).read_bytes()
    nl = raw.index(b"\n") + 1
    hdr = json.loads(raw[:nl])
    arr = np.frombuffer(raw[nl:], dtype="<f4")
    return hdr, arr.reshape(hdr["n"], len(hdr["layers"]), hdr["n_embd"])


def main():
    # pick a baseline correct solution (gsm8k, equiv=True, short-ish)
    rec = None
    for line in open("/home/rj/su/wsp/state/baseline-v1/results.jsonl"):
        r = json.loads(line)
        if r.get("equiv") and r.get("source") == "gsm8k" and 100 < len(r["content"]) < 600:
            rec = r
            break
    sol = rec["reasoning"] + "\n" + rec["content"]
    prompt = f"Solve the problem and put your final answer in \\boxed{{}}.\n\n{rec['problem']}\n\nSolution:\n{sol}\n"
    payload0 = None  # built per-request now
    segs = []
    rid = int(time.time()) % 100000   # run-unique marker so the slot cache can't hit across runs
    for k in range(2):
        before = set(p.name for p in TAPS.glob("tap-*.bin"))
        # A suffix AFTER the solution: identical prompts hit the slot cache (no re-prefill,
        # no taps); the suffix is causally downstream of every solution row, so shared rows
        # remain comparable.
        p = prompt + f" ({rid})" + (" (end)" if k else "")
        payload = {"model": "qwen4", "messages": [{"role": "user", "content": p}],
                   "temperature": 0, "max_tokens": 1, "stream": False}
        t0 = time.time()
        resp = post(payload)
        dt = time.time() - t0
        usage = resp.get("usage", {})
        files = new_files(before)
        print(f"request {k}: {dt:.1f}s  prompt_tokens={usage.get('prompt_tokens')}  "
              f"completion={usage.get('completion_tokens')}  files={files}", flush=True)
        # prompt-row segments: pos0=0 ones (the gen-window segment has pos0=prompt_tokens)
        seg = [f for f in files if "-pos0-" in f]
        assert len(seg) == 1, f"expected 1 pos0=0 segment, got {seg}"
        hdr, d = read_seg(TAPS / seg[0])
        # NOTE: usage.prompt_tokens can exceed the engine's row count (server vs engine
        # tokenizer counting — observed 249 vs 245); the segment tiling is ground truth.
        if hdr["n"] != usage.get("prompt_tokens"):
            print(f"  (segment n={hdr['n']} vs usage prompt_tokens={usage.get('prompt_tokens')})", flush=True)
        segs.append(d)
        time.sleep(1)

    a, b = segs
    n = min(a.shape[0], b.shape[0])   # compare the common prefix (suffix rows are causally downstream)
    print(f"\nrows a={a.shape[0]} b={b.shape[0]} -> comparing first {n}; layers={a.shape[1]} dim={a.shape[2]}")
    for t in range(a.shape[1]):
        x, y = a[:n, t, :], b[:n, t, :]
        cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
        rel = np.linalg.norm(x - y, axis=1) / np.linalg.norm(x, axis=1)
        print(f"layer {t}: cos min/med={cos.min():.6f}/{np.median(cos):.6f}  "
              f"rel-diff min/med/max={rel.min():.2e}/{np.median(rel):.2e}/{rel.max():.2e}")
    print("\nlast 6 common rows cos (per layer):")
    for t in range(a.shape[1]):
        x, y = a[n-6:n, t, :], b[n-6:n, t, :]
        cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
        print(f"  layer {t}: {np.round(cos, 5)}")


if __name__ == "__main__":
    sys.exit(main())