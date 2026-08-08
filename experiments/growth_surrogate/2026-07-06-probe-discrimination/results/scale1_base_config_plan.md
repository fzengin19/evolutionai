# Scale-1 Base Config Plan (pilot_5m_scale1)

PROPOSAL ONLY -- no training started. Built with the real base builder and counted; batch is left to the runtime autofit engine.

## Proposed config

| Field | Value |
|---|---:|
| dim | 192 |
| n_layers | 7 |
| n_heads | 3 |
| head_dim | 64 |
| ffn_mult | 3 |
| factorized_emb_rank | 64 |
| seq_len | 256 |
| vocab_size | 26112 |
| **param count (built)** | **5,566,098** |
| param count (profile) | 5,566,098 |
| matches profile | True |
| param scale vs reference | 0.0970x |

## Why it lands near 5M

- Embedding-like params (fixed vocab 26112 x rank 64 + rank x dim): **1,683,456** (30% of the model). The vocab is a FIXED floor -- it cannot scale with the model, so the embedding is shrunk by cutting the rank (320->64), a SEPARATE rule.
- Transformer body (7 layers x dim 192): **3,882,642** (70%). Width and depth both ~0.43x the reference -> the body scales ~0.185x.
- Net: 5,566,098 ~= 0.097x the 57.36M reference.

## Resolver rules (separate, not one scalar)

- **Width**: arch.width.headcount: width via head count (head_dim fixed 64): 7 heads @scale10 (dim448) -> 3 @scale1 (dim192, ~0.43x).
- **Depth**: arch.depth.layers: depth: 16 @scale10 -> 7 @scale1 (~0.44x). Width+depth together -> body ~0.185x.
- **Embedding rank**: arch.embed_rank: factorized-embedding rank shrinks HARDER than width/depth (320->64, 0.2x) because the vocab is a fixed floor -- a SEPARATE rule.
- **seq_len**: held at 256 -- a training-regime constant, not scaled with model size (keeps the probe comparable across scales).
- **Batch**: defer to autofit (autofit_target_vram_gb=14.0). Expect a micro_batch well above the 57M base's mb128 given the ~10x smaller model; accum=1 for the most optimizer updates. Do NOT pin a number here.

## Rule IDs (every resolved value is stamped)

| axis | rule id |
|---|---|
| width | `arch.width.headcount` |
| depth | `arch.depth.layers` |
| head_dim | `arch.head_dim.const64` |
| embed_rank | `arch.embed_rank` |
| ffn_mult | `arch.ffn_mult.const3` |
| seq_len | `regime.seq_len.const256` |
| island_warmup | `warmup.island.const200` |
| probe_ladder | `probe.ladder.const` |
| lego_min_frac | `lego.min_frac.ref_band` |
| lego_max_frac | `lego.max_frac.ref_band` |
| lego_depth_range | `lego.depth_range.const` |
| hyper_ports | `lego.hyper_ports.const` |
| candidate_mix | `candidate.mix` |
| cost_budget_id | `cost.budget_id` |
| base_param_target | `base.param_target` |
| base_param_observed | `base.param_observed.measured` |
| scale_profile_id | `id.scale_profile` |

