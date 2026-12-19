#!/bin/bash
# refine-onset.sh — WSP onset-localization refinement (option 1).
# run-taps.sh now taps L12-L15 at both points (post-attn + post-MoE) into state/taps-onset.
# This script: restart the engine -> wait for it to report UP -> clear warm-start tap files ->
# re-collect the 40 perturbation pairs so we can see where the correctness direction FIRST appears
# in the residual stream (bracketed between L12 and L15 by the depth scan; L15/16/18 showed the MoE
# is only a passenger).  Resumable collection: pairs already in --out with both variants are skipped.
set -u
cd /home/rj/su/wsp

echo "== [1/4] restart engine (run-taps.sh -> L12-L15 taps, state/taps-onset) =="
BEFORE=$(wc -l < state/restart-status.txt 2>/dev/null || echo 0)
./restart-model.sh

echo "== [2/4] wait for the new engine to report UP =="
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

echo "== [3/4] clear warm-start files from state/taps-onset =="
mkdir -p state/taps-onset
rm -f state/taps-onset/tap-*.bin
echo "tap files remaining: $(ls state/taps-onset 2>/dev/null | wc -l)"

echo "== [4/4] re-collect 40 perturbation pairs (attn+ffn at L12-L15) =="
STRATA_WSP_TAP_DIR=/home/rj/su/wsp/state/taps-onset python3 tools/tap_reread.py \
    --pairs /home/rj/su/wsp/state/probe-perturb/pairs.jsonl \
    --out /home/rj/su/wsp/state/probe-perturb/pairs-onset.jsonl 2>&1 | tail -6
echo "== refine-onset done =="