# Qwen4-35B-A3B (qwen4exp) — architecture notes from weight inspection

Inspected 2026-12-19 with tools/gguf_inspect.py. Tensor tables:
state/tensors-shard1.json (911 tensors, 30.44 GB), state/tensors-shard2.json
(1 tensor, 21.76 GB).

## Global
- hidden = 2048, vocab = 248,320, 41 blocks (blk.0..blk.40), GGUF v3.
- dtype mix (UD-Q6_K_XL): Q6_K = 120 tensors/26.42 GB (most expert weights,
  blk.0-39), Q8_0 = 431 tensors/3.85 GB (embeddings, output head, attn,
  blk.40 experts, norms-ish), F32 = 335 small tensors, BF16 = 24, F16 = 1.
- token_embd.weight + output.weight: Q8_0, 2048 x 248320 (tied? separate).
- shard2 = per_layer_token_embd.weight ONLY: Q8_0, 128 x 160,003,584 (21.7 GB).
  Factorization 2^9 * 3^2 * 34723 — not an obvious vocab*layers product.
  UNKNOWN SEMANTICS — ask/inspect engine; do not touch blindly.
- SSM config (metadata): state_size=128, group_count=16, time_step_rank=32,
  inner_size=4096, conv_kernel=4.

## Block taxonomy (two kinds, interleaved)
- SSM/linear-attention blocks (0,1,2,4,5,6,8,9,10,12,...):
  attn_qkv_gate.weight, ssm_a, ssm_beta_alpha.weight, ssm_conv1d.weight,
  ssm_dt.bias, ssm_norm.weight, ssm_out.weight  (Gated DeltaNet-ish:
  conv1d + dt projection + beta/alpha gating + decay a + out proj)
  + blk.1 also has ple_* (ple_conv1d/key/value/norm_*) — semantics unknown.
- Full-attention blocks (3,7,11,15,19,23,27,31,35,39,40):
  attn_q/k/v/output.weight + attn_q_norm/k_norm.weight +
  indexer.q_proj/k_proj + indexer.q_norm/k_norm.weight (DeepSeek-style
  sparse-attention indexer). NO ssm_* in these blocks.
- ALL blocks: MoE — ffn_gate_inp (router), ffn_gate_inp_shexp (shared-expert
  router), ffn_{gate,up,down}_exps (256 routed experts; dims 2048x512x256),
  ffn_{gate,up,down}_shexp (shared experts).
- ALL blocks: hyper-connections — hc_attn_{up,down_inject,norm},
  hc_ffn_{up,down_inject,norm}.
- blk.40 extra: nextn.* (eh_proj, enorm, hnorm, hc_head_{up,down,norm})
  = MTP / next-N prediction head (Qwen3-Next style).
- Model-level: output_hc_{up,down,norm}.weight.

## Expert count sanity check
2048*512*3 matrices * 256 experts * 41 blocks ~= 33B params in experts alone
-> consistent with "35B total, 3B active" (top-k routing + shared expert).

## Edit targets ranked by observability (for Phase 5)
1. Attention blocks' indexer/attn_qkv_gate — dense, shared across tokens.
2. Routers (ffn_gate_inp) — small, control which experts fire.
3. Shared experts (ffn_*_shexp) — always active.
4. hc_* hyper-connection weights — global signal routing.
5. Routed experts (blk.N.ffn_*_exps) — only fire when routed to; largest,
   hardest to evaluate; Q6_K (26 GB of the model).
6. per_layer_token_embd — UNKNOWN semantics; avoid until understood.

## Quantization notes for the codec
- Q6_K: block 256 elems, 210 bytes/block (verified via size math).
- Q8_0: block 32 elems, 34 bytes/block.
- Round-trip exactness test required before trusting requantization
  (dequantize tensor -> requantize -> compare bytes to original).