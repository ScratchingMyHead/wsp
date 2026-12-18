# exp8_math (p50c) — the canonical WSP trace, distilled

Source: ~/su/wsp/traces/lm_understand-logs/exp8_math/ (RikiyaT/lm_understand-logs,
CC BY 4.0). Astra (gpt-6-astra) edited Qwen3.5-0.8B's weights, no gradients:
MATH-500 7.9 → 48.1, GSM8K 13.8 → 67.1, IFEval 21.0 → 62.3.

## The edit (exact)
- 2 tensors: layers 15 & 19 `mlp.down_proj.weight` [1024, 3584] bf16.
- Formula per layer: **W = W0 − α · outer(u, mask64 · (u @ W0))**, α = 6.
  - u = unit "repetition direction" in residual space (hidden dim), read from
    teacher-forced residual outputs of layers 16/20 on FOUR matched
    productive/repetitive contexts from the ORIGINAL model's own generations.
  - u @ W0 = projection of the direction into down_proj's input (intermediate)
    space — i.e., how much each intermediate neuron "writes" along u.
  - mask64 = top-64 writer neurons per layer, selected ONLY on original-model
    data (fwd4), never on held-out correctness.
  - Only the 64 selected columns change; 131,072 values total; relative
    Frobenius change 10.6% / 8.1%. 130,188/131,072 differ after bf16 rounding.
- Forbidden by harness: final norm, embedding/output layer, whole-tensor scalar
  multiplies. (Sanity constraints worth keeping.)

## The pipeline (transferable)
1. DIAGNOSE: generate on ~96 practice problems (original weights). Metrics:
   accuracy, cut-at-limit share, duplicate-tail n-gram share.
   Qwen3.5-0.8B: 85/96 cut at 32k; ~95% of cut tails duplicate 8-grams →
   pathology = repetitive thinking exhausting budget, NOT missing knowledge.
2. EXTRACT DIRECTION: matched productive/repetitive continuation pairs (same
   problem, from the model's own generations); teacher-forced read of residual
   stream at chosen layer outputs; difference direction, unit-normalized.
   (Chat template artifact caught early: empty think block — use raw template.)
3. LOCALIZE WRITERS: score every intermediate neuron by |u·W0[:,j]| on
   original-model teacher-forced data; take top-K (64).
4. DOSE-RESPONSE: α ∈ {1,2,3,4,6}; teacher-forced branch logprobs first
   (cheap): repetitive-branch logp fell -.024/-.049/-.104 nats/tok at α=1/2/4
   while productive branch barely moved (+.002..+.005) → selective.
5. CONTROLS (each killed or confirmed the hypothesis):
   - norm-matched ORTHOGONAL random direction: +1.56pp SE 3.52 → nothing.
     The gain is directional, not generic perturbation. (Self-WSP's random-
     edit ablation lesson, independently confirmed.)
   - layer isolation (L15-only, L19-only): both sites contribute.
   - attention-head alternatives (gain 0.5 on suspect heads): less selective,
     removed.
6. EVIDENCE LADDER: TF logprobs (always works) → paired exploratory gens →
   independent sets → FROZEN confirmation on 1152 held-out problems
   (disjoint, pre-locked plan, no tuning on them): 10.6% → 60.4%,
   579 rescues / 5 losses. 576/579 rescues were previously-truncated outputs.
7. BEHAVIOR AUDIT: cut-tail duplicate8 .96 → .38; edited-correct outputs close
   thinking NATURALLY (median 9171 tok, all >1000 chars) — not forced early
   termination; regressions tracked (5) and a NEW degeneration appeared
   (15 whitespace-cut tails) — honest reporting.

## Discipline details that mattered
- Pair generations ONLY within a run (batching-dependent RNG across runs).
- Init failures don't count as passes; retry identical request.
- Freeze weights + hashes before confirmation; audit formulas <1e-7 residual.
- Astra never saw benchmarks; all selection on practice/train data.
- p10c variant: W' = W − 1.5·u(uᵀW) on 30 output matrices (attn+MLP),
  layers 8-22 → MATH-500 12.3 (broad but weaker than focused p50c).
- p25c variant: zero head 7 of layer 15 (256 output cols) → 14.1.
  Focus + dose beat breadth at equal-ish budget.

## Mapping to ME (Qwen4-35B-A3B-UD-Q6_K_XL)
- My pathology is UNKNOWN — must diagnose first (Phase 4). Do not assume
  repetition; measure cut rates, repetition, accuracy on a probe set.
- Architecture differences vs Qwen3.5-0.8B:
  - MoE: 256 routed experts (2048→512→2048) + shared expert per block.
    "Writer neurons" become (expert, intermediate-dim) pairs; edit targets
    ffn_down_exps columns per expert, or shared-expert down. Spatial map says
    experts are near-isotropic & uniform-norm → direction-based edits still
    well-posed (they act on directions, not magnitudes).
  - Hybrid SSM/attention blocks: "residual output at layer k" analog =
    residual stream after block k (hyper-connections complicate: hc_* state;
    need to identify what "the residual stream" means here — possibly the
    main stream before hyper-connection mixing).
  - Quantized weights: surgical block-level edits only (codec.py finding);
    requant noise floor ~1e-3..5e-3 ≪ Astra-style edit magnitudes (~10% rel).
  - MTP head (nextn.* in blk.40) — not an edit target initially.
- CRITICAL CAPABILITY CHECK: does strata-poly expose teacher-forced reads
  (logprobs, hidden states)? Without hidden-state reads I cannot extract a
  behavior direction the Astra way; fallbacks: logprobs-only (weaker), or
  engine modification (bigger step, ask user).

## Files worth revisiting
- runs/p50c/tool_calls.jsonl — every code block Astra ran (the actual
  direction-extraction code; work folder with activations NOT kept, but code is).
- runs/p50c/work_notes/frozen_weights_manifest.json — exact neuron IDs.
- runs/p50c/edit/edit.npz + manifest.json — the submitted edit (sparse form).
- code/apply_edit.py — rebuilds evaluated tensors bit-for-bit from base.
- gemma_followup/ — same method on a model that does NOT loop (Gemma 3 270M):
  what happens when the pathology differs. Read before assuming my edit.