# Scale 1 Base Config Plan (scale_1, validated)

PROPOSAL ONLY -- no training started. The arch was chosen by a real param-targeted search (built + counted); batch is left to autofit.

## Proposed config

| Field | Value |
|---|---:|
| dim | 192 |
| n_layers | 7 |
| n_heads | 3 |
| head_dim | 64 |
| ffn_mult | 3 |
| factorized_emb_rank | 0 |
| seq_len | 256 |
| vocab_size | 26112 |
| **target param count** | 5,736,431 |
| **built param count** | **8,896,146** |
| param gap (built - target) | 3,159,715 (+55.1%) |
| target scale vs reference | 0.1000x |
| **built scale vs reference** | **0.1551x** |

## Why built != target

- Embedding-like params (fixed vocab 26112 x rank 0): **5,013,504** (56%). The vocab is a FIXED floor, so a small scale lands ABOVE strict proportionality -- the built ratio (0.155x) is the truth, not the target ratio (0.100x).
- Transformer body (7 layers x dim 192): **3,882,642** (44%).

## Rule IDs

| axis | rule id |
|---|---|
| arch | `arch.anchor.measured_table` |
| head_dim | `arch.head_dim.const64` |
| ffn_mult | `arch.ffn_mult.const3` |
| seq_len | `regime.seq_len.const256` |
| island_warmup | `warmup.island.const200` |
| probe_ladder | `probe.ladder.const` |
| lego_min_frac | `lego.min_frac.ref_band` |
| lego_max_frac | `lego.max_frac.ref_band` |
| lego_depth_range | `lego.depth_range.const` |
| hyper_ports | `lego.hyper_ports.const` |
| candidate_mix | `candidate.mix.anchor_table` |
| cost_budget_id | `cost.budget_id.anchor_table` |
| base_param_target | `base.param_target.proportional` |
| base_param_built | `base.param_built.anchor_measured` |

