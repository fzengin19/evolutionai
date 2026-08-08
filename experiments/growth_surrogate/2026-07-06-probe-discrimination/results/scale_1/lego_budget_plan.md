# Scale 1 Lego Budget Plan (scale_1)

PROPOSAL ONLY. Band held equal to the reference; floor raised to buildable.

## Resolved budget

| Field | Value |
|---|---:|
| base params (built) | 8,896,146 |
| naive band (frac) | 0.0349 .. 0.3138 |
| naive band (abs) | 310,163 .. 2,791,468 |
| smallest buildable (depth-1) | 331,969 |
| **effective min lego params** | **331,969** (frac 0.0373) |
| **effective max lego params** | **2,791,468** |
| floor raised for buildability | True |
| depth range | [1, 4] |
| cheapest deepest block | 1,217,281 (fits under cap: True) |
| hyper port count range | [1, 2] |
| probe ladder | [20, 50, 200, 400] |

## Axis pools (FULL -- evolution space NOT narrowed)

- attention (7): softmax, sparse, differential, sigmoid, relu2, mamba, mamba2
- ffn (4): swiglu, geglu, vanilla, relu2_ffn
- norm (4): pre_rms, post_rms, sandwich, deep
- ffn_hidden_mult: [2.0, 2.5, 3.0, 3.5, 4.0]

## Candidate mix policy

- >= 70% random / least-seen coverage
- <= 30% predictor-guided (57m_seed0 tabular predictor -- steers only the <=30% minority)

## Warnings

- FLOOR RAISED: naive 0.0349x base = 310,163 is BELOW the smallest buildable island at dim192 (331,969); floor raised to 331,969 (effective frac 0.0373).
- NOTE: the max graft (2,791,468) is 31.4% of the 8,896,146 base -- the reference band, but a big absolute perturbation at this scale.
