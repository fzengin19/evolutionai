# Scale 20 Lego Budget Plan (scale_20)

PROPOSAL ONLY. Band held equal to the reference; floor raised to buildable.

## Resolved budget

| Field | Value |
|---|---:|
| base params (built) | 114,739,264 |
| naive band (frac) | 0.0349 .. 0.3138 |
| naive band (abs) | 4,000,371 .. 36,003,342 |
| smallest buildable (depth-1) | 2,359,809 |
| **effective min lego params** | **4,000,371** (frac 0.0349) |
| **effective max lego params** | **36,003,342** |
| floor raised for buildability | False |
| depth range | [1, 4] |
| cheapest deepest block | 8,652,801 (fits under cap: True) |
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

- NOTE: the max graft (36,003,342) is 31.4% of the 114,739,264 base -- the reference band, but a big absolute perturbation at this scale.
