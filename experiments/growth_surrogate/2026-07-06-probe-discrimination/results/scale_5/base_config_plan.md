# Scale 5 Base Config Plan (scale_5, measured)

PROPOSAL ONLY -- no training started. The arch was chosen by a real param-targeted search (built + counted); batch is left to autofit.

## Proposed config

| Field | Value |
|---|---:|
| dim | 384 |
| n_layers | 13 |
| n_heads | 6 |
| head_dim | 64 |
| ffn_mult | 3 |
| factorized_emb_rank | 16 |
| seq_len | 256 |
| vocab_size | 26112 |
| **target param count** | 28,682,154 |
| **built param count** | **29,678,490** |
| param gap (built - target) | 996,336 (+3.5%) |
| target scale vs reference | 0.5000x |
| **built scale vs reference** | **0.5174x** |

## Why built != target

- Embedding-like params (fixed vocab 26112 x rank 16): **423,936** (1%). The vocab is a FIXED floor, so a small scale lands ABOVE strict proportionality -- the built ratio (0.517x) is the truth, not the target ratio (0.500x).
- Transformer body (13 layers x dim 384): **29,254,554** (99%).

## Rule IDs

| axis | rule id |
|---|---|
| arch | `arch.search.param_targeted_build` |
| head_dim | `arch.head_dim.const64` |
| ffn_mult | `arch.ffn_mult.const3` |
| seq_len | `regime.seq_len.const256` |
| island_warmup | `warmup.island.const200` |
| probe_ladder | `probe.ladder.const` |
| lego_min_frac | `lego.min_frac.ref_band` |
| lego_max_frac | `lego.max_frac.ref_band` |
| lego_depth_range | `lego.depth_range.const` |
| hyper_ports | `lego.hyper_ports.const` |
| candidate_mix | `candidate.mix.coverage_heavy` |
| cost_budget_id | `cost.budget_id.autofit` |
| base_param_target | `base.param_target.proportional` |
| base_param_built | `base.param_built.searched_measured` |

