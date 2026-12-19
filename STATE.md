# WSP Project State

Last updated: 2026-12-19 (read this first if you are the model resuming after a restart)

## Mission
Instil Qwen4-35B-A3B (me) with weight-space programming ability: read/write my own
weights, starting read-only validation, then real edits. Full plan in
/home/rj/su/wsp/PLAN.md (this file is the live state).

## Hard constraints (from the user, 2026-12-19)
- I may modify the WORKING weights at /home/rj/models/Qwen4-35B-A3B-UD-Q6_K_XL/
  directly. The user keeps an HDD copy as the restore point.
- NEVER try to run a second model instance — no spare resources. The only way to
  test a weight change is: edit -> restart-model.sh -> see how I behave.
- Do not stop the server except via ~/su/wsp/restart-model.sh (it detaches and
  relaunches; opencode retries and should reconnect).
- If opencode's retry gives up after a restart, the user may inject via the API.

## Hosting & restart arrangement (established 2026-12-19)
- The model now runs in **tmux session `wsp-model`, window `model`** — a visible
  gnome-terminal the user can watch and control. Server PID 617597 (user-started
  via ~/polystrata/run-image.sh in that pane, ~11:20).
- `~/su/wsp/restart-model.sh` (modes: default kill+relaunch, `--dry-run`,
  `--kill-only`): kills the server by process pattern (works no matter what
  launched it), waits for VRAM to free, then relaunches via
  `tmux send-keys -t wsp-model:model "cd /home/rj/polystrata && ./run-image.sh"`.
  Falls back to detached launch if the tmux session is missing. Status timeline
  in state/restart-status.txt; details in state/restart.log.
- **From the model's perspective a restart is seamless**: generation pauses while
  the model is down (~55-60s) and resumes in the same turn. Do NOT end the
  response after triggering a restart — just carry on working.
- Rehearsal numbers (2026-12-19 11:08, detached era): kill ~6s, VRAM freed
  instantly, UP in 55s; opencode reconnected fine. tmux launch path verified by
  target resolution + send-keys scratch test (11:22); first real tmux restart
  was user-manual.
- **tmux-hosted restart fully verified 2026-12-19 11:20**: kill 4s, launched in
  wsp-model:model, UP in 56s, server PPID = tmux pane shell, API loaded, session
  resumed seamlessly. Restart infra: DONE.
- Manual flow (user): `tmux attach -t wsp-model`, then `~/polystrata/run-image.sh`.
- NEVER start a second model instance (single 3090, no spare resources).

## Key facts
- Model: Qwen4-35B-A3B-UD-Q6_K_XL, GGUF, 2 shards:
  - 00001-of-00002: 30,450,999,392 bytes (mtime Dec 7 16:56)
  - 00002-of-00002: 21,760,487,616 bytes (mtime Dec 10 09:45)
  - mmproj-BF16.gguf: 902,822,144 bytes
- Server: ~/polystrata/run-image.sh -> terminal/serve/server.py --engine strata,
  config terminal/strata-qwen4-ud-q6_k_xl.json, port 8080. No systemd.
  Children: engine-poly/strata-vision, engine-poly-readdbg/strata-poly.
- Restart script: ~/su/wsp/restart-model.sh (self-detaching; --dry-run available;
  status timeline in state/restart-status.txt, log in state/restart.log)
- Disk: 218 GB free as of 2026-12-19. RAM 30 GB total (~13 free) — no full
  page-cache warm possible for 52 GB model.
- Weights are QUANTIZED (UD dynamic mix: Q6_K/Q8_0/BF16). Editing = parse GGUF ->
  dequantize target tensors -> edit -> requantize -> write back. Round-trip error
  budget must be established before any real edit (Phase 2).

## Research assets
- Traces: ~/su/wsp/traces/lm_understand-logs (clone of RikiyaT/lm_understand-logs,
  CC BY 4.0; exp8_math = the Qwen3.5-0.8B loop-fix trace + exact weight diffs).
  Clone status: check state/clone.log / the directory.
- Papers read: Sparks of WSP blog (MIT), Self-WSP 2611.28833, SELFWRITE 2611.29513,
  LM-rewrite-own-weights 2611.21885, WeightBench 2611.18553, Tool-use/reasoning key
  2612.27474, WSP-doesnt-need-transformers 2611.22055.

## Phase status
- [x] Phase 0 (partial): traces cloning; research done.
- [x] Phase 1: DONE. Dress rehearsal 2026-12-19 11:08: kill ~6s, VRAM freed
      instantly, model UP in 55s, opencode reconnected fine (user confirmed).
      Now tmux-based: model will live in tmux session `wsp-model`, window
      `model` (user watches/controls it there). restart-model.sh relaunches
      via tmux send-keys when that session exists, else detached fallback.
      Added --kill-only mode. User is re-hosting the model in tmux manually.
- [~] Phase 2: GGUF toolbox (inspect/dequant/requant + spatial map).
  - DONE: tools/gguf_inspect.py (streaming parser; tensor JSONs in state/),
    ARCH.md (full architecture findings).
  - DONE: tools/codec.py — exact ports of ggml reference Q6_K/Q8_0 quantize
    (+make_qx_quants rmse=1 refinement, nearest_int bit trick) and Q8_0,
    plus F32/F16/BF16. Fixed: nibble interleave (stack axis=1), per-group
    scale indexing (sc_idx + 8*g), fp16 d views.
  - Round-trip results (state/codec-roundtrip.json): F32/F16/BF16 EXACT;
    Q8_0 attn/token_embd/output/qkv_gate EXACT on real data; Q6_K chunk tests
    on real expert tensors pending (background run at time of writing).
    Known benign exception: "dead blocks" (d=0 with leftover qs garbage in
    file, e.g. ssm_beta_alpha) requantize to canonical d=0/qs=0 — same floats,
    different bytes. Synthetic Q6_K idempotence is imperfect on adversarial
    spiky data (max err ~1 step) — real-weight EXACT-ness is the real test.
  - **CROSS-VALIDATED vs C REFERENCE (c_roundtrip.c + compare_c.py, 2026-12-19):
    python == C, 0 bytes differ, on all tested tensors** after fixing
    numpy-pairwise vs C-sequential float32 sums (_seq_sum16) and product
    associativity. Codec port is bit-faithful. DONE.
  - **PROVENANCE FINDING**: GGUF metadata says general.quantized_by = Unsloth.
    Q8_0 tensors in the file ARE reproducible by the plain ref codec (attn_q
    byte-exact); Q6_K expert tensors are NOT (~2.3% of bytes differ under ref
    requant, float err 1e-3..5e-3) — they carry imatrix/Unsloth-custom
    optimization. => EDIT STRATEGY IS NOW FIXED: surgical block-level edits
    only; requantize ONLY blocks actually changed; preserve all other bytes
    verbatim; edited blocks get ref-codec encoding (noise floor = normal
    quantization noise, acceptable for Astra-style direction edits).
  - **SPATIAL MAP (tools/spatial_map.py) BUILT 2026-12-19.** Modes: stats
    (per-tensor moments -> state/spatial-stats.jsonl, RUNNING in background),
    gram (per-expert singular spectra via batched Gramians), experts (per-expert
    Frobenius norms vs routing profile + Spearman). Fixed along the way:
    bytes-vs-elements unit mixup in TensorSource (tensor_size returns BYTES),
    cache-thrashing matmul on strided transposed views (need
    ascontiguousarray before batched matmul — >15min -> 2.5min), 2D wide-tensor
    gram path (X X^T whole-load f32).
    FINDINGS (blk.0): expert weight norms near-UNIFORM (down: 26.7-26.9, <1%
    spread); Spearman(weight-norm, routing) ~= 0 (-0.006/-0.013/+0.051);
    per-expert spectra near-ISOTROPIC (top-8 of 512 dims = ~3.5% energy,
    svals ~1.75-1.97). => experts differ in DIRECTION not magnitude; no
    dominant low-rank direction to exploit; routing frequency uncorrelated
    with weight mass. Router matrix (ffn_gate_inp) also near-isotropic
    (top-8/256 = 41.5% energy). Spectra saved to state/spectra/.
  - NEXT: study traces exp8_math (cloned, 431M total); then Phase 3.
- [x] TRACES STUDIED 2026-12-19: exp8_math/p50c full methodology distilled in
  ~/su/wsp/NOTES_exp8.md (diagnosis → matched-context direction extraction →
  writer localization → dose-response → random control → frozen confirmation;
  exact edit W = W0 − 6·outer(u, mask64·(u@W0)) on 2 tensors, 131k values,
  MATH-500 7.9→48.1). Trace clone DONE (431M).
- [x] CAPABILITY AUDIT of my serving stack (2026-12-19):
  - AVAILABLE: generation (chat/completions/messages/responses; thinking
    model — reasoning_content works), full weight read/write (own toolbox),
    per-request token timing.
  - NOT AVAILABLE without engine changes: logprobs (server parses LP lines
    but strata-poly engine emits none — verified in source + live test),
    hidden states / residual streams / MLP activations / attention (internal
    CUDA buffers hn_/r_, no external read path; STRATA_READ_DEBUG is timing
    only; STRATA_COVER_DUMP is VRAM stats only).
  - /api/expert-heat (expert routing ranks): exists but needs
    expert_profile_save in the run config (not set for this model) — a
    config-level option if user approves.
  - IMPLICATION: Astra-grade direction extraction (needs TF hidden-state
    reads) is NOT possible on the current stack. Decision point for user:
    (A) engine modification — add env-gated hidden-state taps at chosen
    block outputs + rebuild (engine source + CMake local; user has built
    readdbg variants before; back up known-good binary first) → unlocks the
    full exp8 pipeline on my weights; or
    (B) weight-space-only WSP — diagnose via generated TEXT (repetition/
    cutoff metrics need no logprobs), target edits by weight-space reasoning
    + expert heat (if enabled) + A/B generation comparisons across restarts
    (the edit→restart→observe loop is already the established workflow);
    or (C) hybrid: start (B) now, propose (A) only if diagnosis calls for a
    directional edit. Assistant recommendation: (C).
- [x] DECISION 2026-12-19: user chose (A) engine mod now.
- [x] ENGINE LP PATCH 2026-12-19 (built + unit-tested, NOT yet live):
  strata-poly now emits "LP <logprob> id:lp ..." after each T line when the
  request carries logprobs=K (server sends it; server already parses it into
  OpenAI logprobs entries — zero server changes needed). main.cpp only:
  lp_line() (raw-model logprobs, min-heap top-K, verified vs brute force),
  parse_gen logprobs=K, pick() computes the line, T-callback + RESUME path
  print it in one flush, reads_logits forced on for such requests.
  Build: cmake --build ~/polystrata/build-debug --target strata-poly (only
  main.cpp recompiled). SWAPPED IN 2026-12-19 (see below) — live-verified.
  COMMITTED in polystrata repo 2026-12-19 together with the tap patch
  (their WIP phase15 engine.cpp diff stays untouched/uncommitted).
- [x] ENGINE SWAP DONE 2026-12-19 ~13:10: new binary (md5 9164a395…) live
  via restart-model.sh; old preserved as engine-poly-readdbg/strata-poly.pre-lp
  (3d536a17…). LOGPROBS VERIFIED LIVE: logprobs=true returns OpenAI entries
  (token/logprob/bytes/top_logprobs) incl. reasoning_content tokens.
- [x] NEUTRALITY VERIFIED 2026-12-19: 30-problem frozen re-run vs baseline —
  VERDICT behavior-neutral. run1↔run2 SAME-binary text-identical 6/30 <
  baseline↔new 10/30: engine greedy outputs are NOT bitwise reproducible
  across runs (batch-shape FP accumulation, draft-policy learning state,
  cache warmth) — old-vs-new diffs sit at that noise floor. acc on the 30:
  baseline 0.900 / new 0.933 / new-run2 0.967 (binomial noise, n=30).
  METHODOLOGY (binding for later A/Bs): single-run text diffs meaningless;
  compare statistically (≥100 problems) or via paired logprob reads.
- [x] BASELINE v1 FROZEN (state/baseline-v1/): GSM8K 0.90, MATH 0.85,
  overall 0.881, 0 errors/cuts/loops, dup8 ~0 → NO exp8-style pathology
  at 4096 tokens on math. (Scope limit: 4k budget, mixed-difficulty math;
  AIME/32k stress test not yet run.)
- [x] SPATIAL STATS SWEEP DONE: 912 tensors, no dead tensors (std<1e-4:
  none); experts uniform (std 0.026-0.032 all 41 blocks); per_layer_token_embd
  std 0.246 ≫ token_embd 0.012 (PLE table, big scale — understand before
  touching shard 2). state/spatial-stats.jsonl (gitignored, regenerable).
- [x] TARGET DECISION 2026-12-19 (user): goal is (ii)-style — use WSP *in place
      of* training to instill innate parameter-space reasoning (no training on
      this machine). Taps first: the keystone for both finding edit targets AND
      verifying that an edit created a self-representation.
- [x] HIDDEN-STATE TAPS BUILT + LIVE-VERIFIED 2026-12-19:
  - Engine patch (qwen4.cpp/hpp): env-gated taps STRATA_WSP_TAP_LAYERS="16,32"
    + STRATA_WSP_TAP_DIR (set in the run config's env). At each tapped block's
    output: tap_hc_mean of the residual (hc=4-stream mean, 2048 f32/row) ->
    device scratch -> pinned ring -> file per segment. One bool check/layer when
    off. Guards: no batch rows, no decode steps (in_step_), no keep-replay,
    not while graph-recording, n <= rows_ (1024 = run()'s bound).
  - SEGMENT semantics: read() processes a logical call as many <=1024-row chunks
    with pos_ advancing; one file per chunk (discontinuity-flush in layer_tail +
    completion-hook flush; stream-sync before reading the ring). Header line
    {"magic":"WSP1","pos0","n","layers",...} then f32le [row][tap][n_embd].
    Reader: tools/tap_read.py (summary / --list).
  - Buffers are standalone dmalloc/hmalloc sized rows_ — NOT fbuf (scratch pool
    is re-pointed at every use_scratch() layout switch) and NOT buf_rows_ (31 in
    the few-token layout).
  - Live binary md5 edbad595… (lineage: .pre-lp 3d536a17 -> .pre-wsp 9164a395
    (LP) -> .pre-wsp2 3d6f865e (first tap build) -> live edbad595).
  - Verified: smoke request -> one clean prefill segment + first live window
    only (graph-replayed generation windows are NOT tapped — no file spam);
    values genuine (std ~0.8, distinct rows); logprobs + responses unaffected.
  - GOTCHAS: (1) boot slot-cache warm start re-runs the WHOLE cached context
    through the trunk TWICE (two passes, duplicate pos0 ranges, later pass =
    serving one) — ~3.7 GB of tap files per restart with a long session;
    state/taps/ is gitignored — wipe between phases. (2) Each request's prompt
    is a NEW sequence (pos0=0) — the session's long context lives in a slot
    cache, only incremental chunks tap at high pos.
- [x] TAP NEUTRALITY 2026-12-19 (state/neutral-check-taps/): 30 frozen problems,
    taps ON: acc_equiv 0.900 = baseline 0.900, **equiv verdicts 30/30 identical
    (zero flips)**, text-identical 4/30 (<= same-binary noise floor 6/30).
    Taps are a pure observation layer. Committed engine patch: main.cpp (LP) +
    qwen4.cpp/hpp (taps); user's engine.cpp WIP left untouched.
- [~] DIRECTION EXTRACTION PILOT (in progress 2026-12-19):
  - REPRODUCIBILITY (tools/tap_repro_test.py): identical-prefix rows across two
    prefills: median cos 0.9998, >75% rows cos >= 0.9998, tail rows bitwise
    identical; but scattered outlier rows (cos down to ~0.2, rows 3-127 region,
    uncorrelated with row norm) = FP/batch non-determinism. Noise floor is
    workable with robust aggregation. Also: identical prompts hit the SLOT CACHE
    (no re-prefill, no taps) — vary prompts to force fresh prefills. usage.
    prompt_tokens consistently = engine rows + 4 (segment tiling is ground truth).
  - SAMPLING-PAIR ATTEMPT FAILED (state/probe-pilot/): 16 problems, temp 0.8,
    8 tries each — yield 1/16. The model is extremely consistent at temp 0.8
    (15/16 problems ~8/8 identical samples; failures systematic, not sampling
    noise: e.g. one problem 8/8 wrong + truncated). => temp-0 baseline solutions
    are distributionally ~ temp-0.8 samples; style-confound worry dissolved.
  - PIVOT: PERTURBATION PAIRS (tools/tap_perturb.py, RUNNING): baseline-v1
    correct solutions (equiv=True) with every occurrence of the gold number
    replaced by a randomized wrong value (planted arithmetic error, consistent
    throughout text); wrongness verified via mq.extract + is_equiv; both variants
    TF-read (max_tokens=1, prefill = measurement). 40 pairs target.
    Smoke test passed (state/probe-perturb-smoke/).
  - ANALYSIS (tools/tap_direction.py, written): per-layer mean-difference
    direction (full-row + last-K=32 answer-region variants); validation =
    per-problem sign accuracy, AUC, split-half (train/test fold swap), random
    label-swap control. Natural pair gsm8k_train_3187 (probe-pilot) kept as
    out-of-sample validation.
   - TAP LAYOUT BUG FOUND + FIXED 2026-12-19 (~15:45): the D2H copy landed at
     `ring + slot*n_embd` but the ring/file layout is [row][slot][n_embd] (row
     stride = nt*n_embd) — slot 1's contiguous copy overwrote slot 0's rows.
     Files were: row 0 correct; rows 1..n/2 = layer-32 data interleaved (tap0 =
     layer32 odd rows, tap1 = layer32 even rows); rows beyond = STALE ring
     contents from previous segments (the constant "513 valid rows" = the boot
     warm-start's last 1024-row segment wrote floats up to (1024+1)*2048, which
     in file coords covers rows 0..512; beyond that never written since boot =
     zeros).  ALL tap files from the first run were garbage (probe-perturb v1 —
     kept as pairs.jsonl.garbage-layout for provenance).  Forward pass/response
     unaffected (taps are observation-only).  FIX: slot-major staging
     ([slot][rows][n_embd], copy at slot*rows*n_embd) + host interleave at flush
     into the unchanged [row][tap] file format; new member wsp_xlat_.  Binary
     bbb93f41 (old edbad595 = .pre-wsp3).  Verified: 581-row read -> 0 zero
     rows (was 68); repro test sane (median cos ~0.99, tail rows diverge only
     where the suffix differs).
   - RE-COLLECTION done 2026-12-19 16:02 (run2, fixed engine): 40/40 pairs,
     92 files, ZERO zero-rows.  Layout proof: rowwise cos(correct, wrong) ~0.998
     on shared prefix, localized divergence in the corrupted/answer region
     (layer-32 last-50 drops to ~0.94).  Analysis tools updated: tap_probe.
     attribute_prompt_segs (exact-tiling attribution — survives session
     re-prefill bursts landing in the window), tap_repair.py (post-hoc seg
     repair + cleanup), tap_direction.py (per-layer split-half, exclusion flag,
     flipped sign + norm diagnostics, MISMATCHED-pair control — label-swap
     control was degenerate: always 0.5 in expectation).
   - PILOT VERDICT 2026-12-19: VALIDATED DIRECTION (with caveats).  Clean
     numbers (all 40; burst-excluded 37 nearly identical):
     * in-sample sign acc (correct>wrong projection): layer16 0.925-0.95,
       layer32 0.725-0.784.
     * split-half (direction from 20 pairs, test other 20), per-layer
       out-of-sample: layer16 0.84-0.95, layer32 0.65-0.79.  CONTROLS:
       mismatched-pair control split-half 0.2-0.67 (chance-ish) -> the
       matched contrast carries the signal, not a global drift.
     * natural pair gsm8k_train_3187 (both solutions the model's own, no
       planting): direction trained on the 40 pert pairs classifies it
       correct>wrong at BOTH layers, both readouts (lastk layer16 margin
       +0.037 vs pert mean +0.006 sd 0.007 = ~4 sigma above the pert
       distribution's mean, correct side).  Direction TRANSFERS.
     * character: layer16 direction is TINY (norm 0.025-0.081 vs activation
       ~10.3-10.7) but highly consistent; layer32 norm 0.53-2.06.  Pooled
       AUC 0.22-0.27 is a between-problem artifact (wrong variants have
       bigger norms ~70% of the time = complexity effect); the valid metric
       is the WITHIN-PAIR sign, which is what sign-acc measures.
     Caveats: n=40 (split-half CIs wide); wrong variants are PLANTED arithmetic
     errors in otherwise-correct solutions -> direction may encode "local
     inconsistency present" rather than general correctness; only layers 16/32
     tapped (mid/late); FP/SSM non-determinism floor (repro test: median cos
     ~0.99, outlier rows to ~0.25) is above the layer16 signal norm — sign
     consistency survives it, but per-row reads are noisy.
   - DEPTH-SCAN VERDICT 2026-12-19 (16 taps at layers
     [0,3,6,9,12,15,16,18,21,24,27,30,32,33,36,39], fresh dir state/taps-depth,
     40/40 pairs re-read via tools/tap_reread.py, artifacts state/probe-perturb/
     depth/): signal is CONCENTRATED, not diffuse — writer sits at L15-L18.
     * in-sample sign acc (full-mean readout): tap5/L15 0.925, tap6/L16 0.950,
       tap7/L18 0.950; falls through L21-L36 (0.75-0.825), rises again at
       L39 0.90 (readout, not writer — see control below).
     * matched split-half OOS peaks at the same taps: full L15 [0.85,1.0],
       L16 [0.9,1.0], L18 [0.95,0.95]; lastk L16 [0.9,0.85], L18 [0.85,0.8].
     * mismatched-pair control stays near chance at L15-L18 (full SH
       0.15-0.4) but CLIMBS in mid/late layers (0.45-0.6) and is highest at
       L39 (lastk SH [0.6,0.6]) -> L39's matched signal is NOT cleanly
       separated from control; treat L39 as downstream readout, not writer.
     * direction norm grows ~monotonically with depth (full: L16 0.025 ->
       L32 0.544 -> L39 1.32) — consistent with u being written early and
       accumulated/amplified downstream.
     * L16/L32 depth directions match the frozen pilot .npy vectors at cos
       ~0.98 -> the 16-tap re-read reproduces the pilot measurement.
     * target for surgery: L16 and L18 (both readouts strong, controls
       clean); L15 strong too (same GDN block family); QSA full-attn layer
       L3 is NOT involved (0.7-0.75 from tap0, chance-level).
   - SUBTAP ENGINE PATCH 2026-12-19 (built, deployed, VERIFIED): added a
     post-ATTN tap point (STRATA_WSP_TAP_ATTN_LAYERS) alongside the block-end
     (post-MoE) tap.  qwen4.cpp/hpp: layer_head taps the residual right after
     the attention/GDN write (before MoE); layer_tail keeps the block-end tap;
     both share a new wsp_capture(); file header gains a "points" field
     (["ffn"...,"attn"...]) parallel to "layers".  New binary 2ddae25a (old
     bbb93f41 preserved as engine-poly-readdbg/strata-poly.pre-attn).
     Launch infra: run-taps.sh (taps-ON opt-in; defaults L15/16/18 at BOTH
     points -> state/taps-sublayer); restart-model.sh now relaunches run-taps.sh
     (override: WSP_RESTART_LAUNCH=.../run-image.sh for a taps-off restart).
     run-image.sh + the config stay taps-OFF (the fast agent path).
     VERIFIED via fresh prefills: all 6 slots tap (ffn+attn at 15/16/18), file
     sizes exact, MoE deltas healthy (L18 largest, ~51% of attn norm), generation
     coherent.  NOTE: the boot warm-start path does NOT tap L18 (and only L15 on
     its first pass) — a warm-start quirk, NOT a patch bug; collection uses fresh
     prefills, which are correct.  Wipe taps-sublayer between phases.
   - LOCALIZATION COMPLETE 2026-12-20 (4 rounds via API+taps; NO weight edits yet).
      u is a gradual residual-stream buildup, not a single-layer write:
      * depth scan: strong readout L15-L18; weak signal from L0.
      * sublayer L15/16/18: u present at the post-attn residual; MoE carries it
        (cos 0.94-0.97, delta 0.004-0.023) -> MoE is NOT the writer.
      * onset L12-L15: present at L12 (~0.85) -> ~0.92 by L15.
      * early L9-L12: present from L9 (~0.72-0.75) and accumulates; ||U|| grows
        0.0032 (L9) -> 0.0055 (L12) -> 0.0176 (L15).  No sharp onset layer.
      GGUF recurrent_layers: only L11/L23/L34 are full-attention; L12-L15 are GDN.
      L11 (full-attn) sits in the L9->L12 gap but is NOT a special writer (u present
      before and after).  MoE ruled out at every layer.  L12 reproduced across two
      independent collections (0.85 vs 0.825, within 40-pair noise).
      VERDICT: the writer is the attention/GDN path collectively (distributed,
      depth-accumulating); the MoE never authors u.  Surgery target = attn/GDN output
      projections, not MoE matrices.
   - NEXT: dose-response — map u onto weight perturbations of the attn/GDN output
      projections.  Taps are the hc-mean over 4 hyper-connection streams, so the hc
      structure must be respected when mapping u to weights.  Baselines FIRST (Phase 4)
      + surgical backup of any touched tensor (Phase 5).  Tools: onset_analysis.py
      (env WSP_PAIRS / WSP_TAP_DIR); refine-onset.sh / refine-early.sh (restart+wipe+
      collect+analyze); tools/gguf_recurrent.py (layer-structure reader).
- [ ] Phase 3: read-only validation (read my own weights, predict behavior).
      NOTE: no second instance allowed. Ground-truth channel undecided — querying the
      LIVE server via curl from a shell may deadlock (engine busy with my turn) —
      test cautiously with a timeout, or defer all behavior testing to post-restart.
- [ ] Phase 4: baselines (probe set + scores) BEFORE any weight edit.
- [ ] Phase 5: first edit on working weights (surgical backup of touched tensors
      first!), restart, self-evaluate, keep or ask user to restore from HDD.
- [ ] Phase 6 (stretch): SFT dataset from traces; instillation mechanism TBD.

## Immediately after a restart, check:
1. state/restart-status.txt — did the dress rehearsal (or an edit) come UP?
2. git -C ~/su/wsp status / this file — what phase were we in?
3. If a weight edit was in flight: state/edits/ has the manifest + surgical backups.