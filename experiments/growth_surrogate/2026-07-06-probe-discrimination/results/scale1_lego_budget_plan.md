# Scale-1 Lego Budget Plan (pilot_5m_scale1)

PROPOSAL ONLY. The band is held equal to the reference (same graft-to-base ratio for a fair transfer test); the floor is then raised to what is actually buildable at this width.

## Resolved budget

| Field | Value |
|---|---:|
| base params | 5,566,098 |
| naive band (frac) | 0.0349 .. 0.3138 |
| naive band (abs) | 194,061 .. 1,746,552 |
| smallest buildable (depth-1) | 331,969 |
| **effective min lego params** | **331,969** (frac 0.0596) |
| **effective max lego params** | **1,746,552** |
| floor raised for buildability | True |
| depth range | [1, 4] |
| cheapest deepest block | 1,217,281 (fits under cap: True) |
| hyper port count range | [1, 2] |
| probe ladder | [20, 50, 200, 400] |

## Axis pools (FULL -- evolution space is NOT narrowed)

- attention (7): softmax, sparse, differential, sigmoid, relu2, mamba, mamba2
- ffn (4): swiglu, geglu, vanilla, relu2_ffn
- norm (4): pre_rms, post_rms, sandwich, deep
- ffn_hidden_mult: [2.0, 2.5, 3.0, 3.5, 4.0]

## Candidate mix policy

- >= 70% random / least-seen coverage
- <= 30% predictor-guided (57m_seed0 tabular predictor (train_tabular_predictor.py) -- steers only the <=30% minority; the rest is random / least-seen)

## Warnings

- FLOOR RAISED: naive 0.0349x base = 194,061 is BELOW the smallest buildable island at dim192 (331,969); floor raised to 331,969 (effective frac 0.0596). This is a separate-rule instance: the Lego floor scales with BUILDABILITY, not with the fraction.
- NOTE: the max graft (1,746,552) is 31.4% of the 5,566,098 base -- the same band as the reference, but a big absolute perturbation at this scale. Expect the largest depth-4/high-mult combos to be budget-rejected (as at scale 10).
