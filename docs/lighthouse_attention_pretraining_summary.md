# Lighthouse Attention: Long-Context Pre-Training Summary

## Core concept

Lighthouse Attention is a **training-time hierarchical selection wrapper** around standard scaled dot-product attention (SDPA) designed to reduce long-context pre-training cost.

- It targets the quadratic bottleneck of full attention during pre-training.
- It is removed for final dense-attention recovery and inference, preserving architectural compatibility.

## Key features

1. **Symmetrical selection:** pools **Q, K, and V** across pyramid levels (not only K/V).
2. **Gradient-free selection:** parameter-free, non-differentiable hierarchical selection path.
3. **Kernel compatibility:** wraps standard SDPA kernels (e.g., FlashAttention), rather than replacing their internals.
4. **Two-stage training:** long Stage-1 Lighthouse pre-training followed by Stage-2 SDPA recovery.

## Four-stage pipeline

1. **Pyramid pool:** average-pool Q/K/V into an `L`-level hierarchy.
2. **Score + Top-K:** rank candidates with parameter-free scores (for example, norm-based) and choose Top-K.
3. **Dense subsequence attention:** gather selected elements into a dense subsequence and run SDPA/FlashAttention.
4. **Scatter-back:** map outputs back to original positions while preserving causality.

## Empirical behavior (as reported)

- Faster total training than full-attention-only pre-training.
- Lower final loss after SDPA recovery versus dense-only from scratch at matched budgets.
- Full-attention inference remains available.

## Torchtitan integration notes

The integration described in the provided material consists of:

- A patch that wires Lighthouse-specific config and model flavors into Torchtitan.
- Dedicated selection implementations (Triton + CUDA/NVRTC path).
- Training configs using Stage-1 Lighthouse (`steps = 10000`) and Stage-2 SDPA continuation (`steps = 16000`) with shared checkpoints.

Key integration surfaces include:

- compile/fullgraph controls
- context-parallel load-balance toggles
- model flavor registration for Lighthouse ablations
- attention-module scorer + layer-level full-attention overrides
- CP runtime wiring in train loop

## NVRTC CUDA selection kernel highlights

From the included `lighthouse_selection_cuda.py` snippet:

- Runtime kernel generation keyed by `(pooling_factor, topk_per_tile)`.
- Shared-memory bitonic Top-K merging over chunked candidate sets.
- Hierarchical parent-to-child refinement across levels.
- Encoded keys used to preserve deterministic intra-level ordering before final sort.
- Output assembled as sorted selected indices per `(batch, kv_head)`.

## Example training config characteristics

The provided TOML example uses:

- model flavor: `ablation_270m_lighthouse_topk1536_pool4_lvl3`
- context length: `seq_len = 98304`
- optimizer: AdamW with `lr = 2e-3`
- Stage-1 horizon: `steps = 10000`
- checkpoint interval at stage boundary (`interval = 10000`)
- compilation enabled with `fullgraph = false`

## Reproduction references

- Paper: *Long Context Pre-Training with Lighthouse Attention* (arXiv:2605.06554)
- Repositories:
  - `umairsiddiquie/lighthouse-attention`
  - `umairsiddiquie/torchtitan`
