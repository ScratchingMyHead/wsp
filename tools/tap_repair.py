#!/usr/bin/env python3
"""Repair pairs.jsonl segment attribution (post-hoc, offline).

Keeps only segments that belong to a valid prompt tiling of engine_rows rows:
  - prompt <= 1024 rows: one segment (pos0=0, n=engine_rows)
  - prompt > 1024 rows: chunks of 1024 (+ remainder); if recorded twice (warm-start
    double pass), keep the highest-numbered copy.
Drops unrelated burst chunks (session re-prefill traffic that landed in the
attribution window during the run).

Backs up each pairs.jsonl to .pre-repair before rewriting.
"""
import json
import os
import shutil
import sys

WSP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAPS = os.path.join(WSP, "state/taps")


def expected_layout(engine_rows):
    exp, pos = [], 0
    while pos < engine_rows:
        n = min(1024, engine_rows - pos)
        exp.append((pos, n))
        pos += 1024
    return exp


def repair_segs(segs, engine_rows):
    """-> (kept_segs, dropped_segs). kept is the valid tiling (one copy)."""
    def fn(f):
        return int(f.split("-")[1])

    def pos_n(f):
        p = os.path.splitext(f)[0].split("-")
        return int(p[2][3:]), int(p[3][1:])

    exp = expected_layout(engine_rows)
    # group recorded segs by their (pos, n) signature matching the layout
    matches = {pn: [] for pn in exp}
    dropped = []
    for f in segs:
        pn = pos_n(f)
        if pn in matches:
            matches[pn].append(f)
        else:
            dropped.append(f)
    if not all(matches.values()):
        missing = [pn for pn, v in matches.items() if not v]
        raise RuntimeError(f"incomplete tiling for engine_rows={engine_rows}: missing {missing}; recorded {segs}")
    kept = [max(v, key=fn) for v in matches.values()]  # one copy per chunk, highest number
    kept.sort(key=lambda f: pos_n(f)[0])
    dropped += [f for v in matches.values() for f in v if f not in kept]
    return kept, dropped


def repair_file(path):
    if os.path.exists(path):
        shutil.copy2(path, path + ".pre-repair")
    recs = [json.loads(l) for l in open(path) if l.strip()]
    changed = 0
    kept_files = set()
    for r in recs:
        for kind in ("correct", "wrong"):
            v = r.get(kind, {})
            if not v.get("segs"):
                continue
            kept, dropped = repair_segs(v["segs"], v["engine_rows"])
            if kept != v["segs"]:
                v["segs"] = kept
                changed += 1
                print(f"  {r['id']} {kind}: {len(v['segs'])} segs kept, dropped {dropped}")
            kept_files.update(kept)
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(recs)} records, {changed} variant-seg lists repaired")
    return kept_files


def main():
    referenced = set()
    for p in (os.path.join(WSP, "state/probe-perturb/pairs.jsonl"),
              os.path.join(WSP, "state/probe-pilot/pairs.jsonl"),
              os.path.join(WSP, "state/probe-perturb-smoke/pairs.jsonl"),
              os.path.join(WSP, "state/probe-smoke/pairs.jsonl")):
        if os.path.exists(p):
            referenced |= repair_file(p)
    print(f"\nreferenced tap files: {len(referenced)}")
    # sanity: all exist
    missing = [f for f in referenced if not os.path.exists(os.path.join(TAPS, f))]
    if missing:
        print(f"MISSING: {missing}")
        sys.exit(1)
    # delete unreferenced tap files (bursts, gen windows, old phases)
    if "--clean" in sys.argv:
        removed = 0
        freed = 0
        for nm in os.listdir(TAPS):
            if nm.startswith("tap-") and nm.endswith(".bin") and nm not in referenced:
                sz = os.path.getsize(os.path.join(TAPS, nm))
                os.remove(os.path.join(TAPS, nm))
                removed += 1
                freed += sz
        print(f"cleaned: removed {removed} unreferenced files, freed {freed/1e9:.2f} GB")


if __name__ == "__main__":
    main()