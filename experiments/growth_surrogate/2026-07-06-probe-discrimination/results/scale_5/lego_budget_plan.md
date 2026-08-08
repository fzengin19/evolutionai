# Scale 5 Lego Budget Plan (scale_5)

PROPOSAL ONLY. Band held equal to the reference; floor raised to buildable.

## Resolved budget

| Field | Value |
|---|---:|
| base params (built) | 29,678,490 |
| naive band (frac) | 0.0349 .. 0.3138 |
| naive band (abs) | 1,034,737 .. 9,312,634 |
| smallest buildable (depth-1) | 1,327,489 |
| **effective min lego params** | **1,327,489** (frac 0.0447) |
| **effective max lego params** | **9,312,634** |
| floor raised for buildability | True |
| depth range | [1, 4] |
| cheapest deepest block | 4,867,585 (fits under cap: True) |
| hyper port count range | [1, 2] |
| probe ladder | [20, 50, 200, 400] |

## Axis pools (FULL -- evolution space NOT narrowed)

- attention (7): softmax, sparse, differential, sigmoid, relu2, mamba, mamba2
- ffn (4): swiglu, geglu, vanilla, relu2_ffn
- norm (4): pre_rms, post_rms, sandwich, deep
- ffn_hidden_mult: [2.0, 2.5, 3.0, 3.5, 4.0]

## Candidate mix policy

- >= 70% random / least-seen coverage
- <= 30% predictor-guided (non-anchor scale: coverage-heavy random / least-seen; any predictor steer is the <=30% minority only)

## Warnings

- FLOOR RAISED: naive 0.0349x base = 1,034,737 is BELOW the smallest buildable island at dim384 (1,327,489); floor raised to 1,327,489 (effective frac 0.0447).
- NOTE: the max graft (9,312,634) is 31.4% of the 29,678,490 base -- the reference band, but a big absolute perturbation at this scale.
