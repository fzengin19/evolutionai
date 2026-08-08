# Scale 20 Base Config Plan (scale_20, measured)

PROPOSAL ONLY -- no training started. The arch was chosen by a real param-targeted search (built + counted); batch is left to autofit.

## Proposed config

| Field | Value |
|---|---:|
| dim | 512 |
| n_layers | 19 |
| n_heads | 8 |
| head_dim | 64 |
| ffn_mult | 3 |
| factorized_emb_rank | 1479 |
| seq_len | 256 |
| vocab_size | 26112 |
| **target param count** | 114,728,614 |
| **built param count** | **114,739,264** |
| param gap (built - target) | 10,650 (+0.0%) |
| target scale vs reference | 2.0000x |
| **built scale vs reference** | **2.0002x** |

## Why built != target

- Embedding-like params (fixed vocab 26112 x rank 1479): **39,376,896** (34%). The vocab is a FIXED floor, so a small scale lands ABOVE strict proportionality -- the built ratio (2.000x) is the truth, not the target ratio (2.000x).
- Transformer body (19 layers x dim 512): **75,362,368** (66%).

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

