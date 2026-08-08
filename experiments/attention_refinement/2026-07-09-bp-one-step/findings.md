# Findings: Adaptive BP Attention Refinement at Sequence Length 1024

## Verdict

`bp_adaptive_t4` passes the pre-registered promotion gate as an experiment
candidate. `bp_refine_t1` is parked.

This is not a production promotion. It authorizes a larger, project-native
follow-up with the same controls.

## Claim-Grade Run

- Data: document-internal windows from `data/data.bin`
- Model: 384 dimensions, 3 blocks, 8 heads
- Context: 1024 tokens
- Budget: 61,440,000 tokens per arm
- Seeds: 42, 43, 44
- Arms: `softmax`, `softmax_wide`, `bp_refine_t1`, `bp_adaptive_t4`

Mean end validation loss:

| Arm | Parameters | Validation loss | Tokens/s | Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| `softmax` | 15,395,712 | 6.4960 | 108,712 | 8,155 MB |
| `softmax_wide` | 20,120,448 | 6.4232 | 98,912 | 8,572 MB |
| `bp_refine_t1` | 15,395,736 | 6.4931 | 99,468 | 7,985 MB |
| `bp_adaptive_t4` | 15,432,672 | 6.4839 | 70,040 | 8,329 MB |

`bp_adaptive_t4` beat plain softmax on all three seeds. The paired mean
softmax-minus-adaptive loss delta was `+0.0121`, with bootstrap interval
`[+0.0056, +0.0185]`. Its gate moved substantially (`mean |gate| = 0.4535`),
speed was `0.64x` softmax, VRAM was `1.02x`, and no NaN/Inf occurred.

The FLOP-matched wide control remained better on average by `0.0607`, but the
paired interval included zero, so it did not trigger the pre-registered
`reference_better` rejection condition. This matters: adaptive refinement
shows a real advantage over equal-parameter softmax, but ordinary capacity is
still the stronger mean result in this run.

`bp_refine_t1` tied plain softmax and lost consistently to `softmax_wide`; it
is parked despite its lambda moving away from zero.

## Interpretation

The useful signal comes from content-dependent depth, not a fixed second
message-passing hop. The adaptive arm used progressively smaller gates across
its four hops (`0.6096, 0.4715, 0.3932, 0.3398`) and beat plain softmax across
all difficulty quintiles on average. The experiment does not establish a
long-context or reasoning claim, and it does not justify replacing production
attention yet.

## Next Gate

Run a project-native A/B with:

1. the same initialized trunk and data order,
2. plain softmax, a parameter-matched control, a compute-matched wide control,
   and adaptive BP,
3. equal-token and equal-wall-clock readouts,
4. at least three seeds,
5. explicit gate-use and per-hop compute telemetry.

Promotion into `evolutionai/` requires that follow-up; experiment code remains
isolated until then.
