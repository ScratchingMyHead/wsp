#!/bin/bash
# refine-early.sh — WSP writer-pinning refinement (pin the exact writing layer/sublayer).
#
# The onset run (L12-L15, both tap points) put the correct-vs-wrong direction's onset at L12 — our
# floor — so the writer is L12's GDN, L11's full-attention, or earlier.  The GGUF recurrent_layers
# array says L11/L23/L34 are the only full-attention layers; L11 is the sole full-attn layer in the
# L9-L15 window and sits in the gap the depth scan skipped (L9 block-end ~0.70 -> L12 ~0.85).
#
# run-taps.sh now taps L9-L12 at BOTH points (post-attn + block-end) into state/taps-early.
# This script: restart engine -> wait for UP -> clear warm-start tap files -> re-collect the 40
# perturbation pairs -> run the onset analysis against the new dir.  Resumable collection.
set -u
cd /home/rj/su/wsp

echo "== [1/5] restart engine (run-taps.sh -> L9-L12 taps, state/taps-early) =="
BEFORE=$(wc -l < state/restart-status.txt 2>/dev/null || echo 0)
./restart-model.sh

echo "== [2/5] wait for the new engine to report UP =="
UP=0
for i in $(seq 1 100); do
    sleep 3
    NOW=$(wc -l < state/restart-status.txt 2>/dev/null || echo 0)
    if [ "$NOW" -gt "$BEFORE" ]; then
        LAST=$(tail -1 state/restart-status.txt)
        case "$LAST" in
            *" | UP | "*)   echo "UP: $LAST"; UP=1; break;;
            *" | FAIL "*)   echo "FAIL: $LAST"; break;;
        esac
    fi
done
if [ "$UP" != "1" ]; then
    echo "ERROR: engine did not report UP; restart-status tail:"
    tail -6 state/restart-status.txt
    exit 1
fi

echo "== [3/5] clear warm-start files from state/taps-early =="
mkdir -p state/taps-early
rm -f state/taps-early/tap-*.bin
echo "tap files remaining: $(ls state/taps-early 2>/dev/null | wc -l)"

echo "== [4/5] re-collect 40 perturbation pairs (attn+ffn at L9-L12) =="
STRATA_WSP_TAP_DIR=/home/rj/su/wsp/state/taps-early python3 tools/tap_reread.py \
    --pairs /home/rj/su/wsp/state/probe-perturb/pairs.jsonl \
    --out /home/rj/su/wsp/state/probe-perturb/pairs-early.jsonl 2>&1 | tail -6

echo "== [5/5] onset analysis on pairs-early (L9-L12) =="
WSP_PAIRS=/home/rj/su/wsp/state/probe-perturb/pairs-early.jsonl \
WSP_TAP_DIR=/home/rj/su/wsp/state/taps-early \
python3 tools/onset_analysis.py 2>&1 | tee state/probe-perturb/early-onset-report.txt
echo "== refine-early done =="