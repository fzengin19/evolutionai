# Findings -- growth-rejection surrogate

Status: **SEED-0 AUTONOMOUS DATASET CLOSED** (2026-07-07). The first real-scale,
pre-gate autonomous progressive-fidelity run produced a complete 455-row
dataset. It is preserved in `results/autonomous_growth_dataset.jsonl`, with the
context summary in `autonomous_growth_seed0_summary.md`.

Gate for execution: the base must reach `>=8B` tokens with val-slope
`< 0.003/2B` and a larger eval battery confirming the accuracy axes are truly
flat. The base is at ~2.65B as of writing, so only Phase-1 dry-run harness
validation is eligible now (and its data is discarded for the predictor).

## Harness build (Phase 0) -- COMPLETE, all acceptances GREEN

M1 base_loader, M2 lego catalog + known-bad controls, M3 injector +
commit-path parity, M4 probe runner (CRN base-vs-grown), M5 metrics + objective
rules (pure lane), M6 single-writer logger, M7 Phase-1 driver -- all built and
acceptance-GREEN on the live base (offline, CPU, live training untouched).

## Phase 1 CPU DRY-RUN (harness validation only -- data discarded for predictor)

On the current ~4.6B (unsaturated) base, ladder N=3, subset (2 reasonable +
all 4 controls). Result: **all 4 control failure types flag on the RIGHT
reason and no reasonable candidate flags** ->

| candidate | objective_broken | reason |
|---|---|---|
| softmax_d1 (reasonable) | False | clean |
| mamba2_d1 (reasonable) | False | clean |
| control_non_fp_init | True | gate_delta_fail |
| control_dead_island | True | dead_gradient |
| control_divergent | True | diverge |
| control_construct_fail | True | construct_fail |

Verdict: **GO at N=3** for the OBJECTIVE filter -- i.e. the deterministic
loser-filter cleanly separates every broken failure type from reasonable
candidates even at a tiny probe length (the objective failures manifest
immediately; they do not need the island to learn). This empirically validates
the "punish losers early" thesis for the objective tier.

**This is a DRY-RUN**: it validates the pipeline, not the real question. The
real Phase-1b (below) runs at the `>=8B` gate on the GPU, and the AMBIGUOUS
"looks-fine-but-loses" separation (the predictor's actual job) is a Phase-2/N
question, not an objective-filter one.

## Phase 1b verdict (real; at the >=8B gate, GPU, user-paused)

_To be filled at the gate: full candidate set, N in {50,100,200,400}, whether
the objective filter still separates and whether any AMBIGUOUS separation
appears; the derived fidelity N._

## Phase 2-style autonomous bootstrap run (pre-gate; seed 0)

The autonomous data loop completed on base snapshot `ckpt_step_0000157204`
(`5,151,260,672` tokens, step `157,204`). This is still pre-gate relative to
the original `>=8B` saturation rule, so it should be treated as bootstrap /
analysis evidence rather than a final commit gate.

Rows:

| Tier | Probe steps | Rows |
|---:|---:|---:|
| 0 | 20 | 200 |
| 1 | 50 | 200 |
| 2 | 200 | 40 |
| 3 | 400 | 15 |

The N=400 terminal set was uniformly positive on the recorded CRN probe:
median `loss_drop_vs_base_last=0.007595`, max `0.007848`, min `0.006494`.

Top raw N=400 candidate:

- `rl_s0_482765fd16231a74`: `+4,417,281` trainable params,
  N=400 drop `0.007848`, attention `relu2/sigmoid`.

Top parameter-efficient N=400 candidates:

- `rl_s0_a5fd22a457b21595`: `+2,208,641` params, drop/Mparam `0.003333`,
  attention `softmax`.
- `rl_s0_8b86f9fb31f85c4e`: `+2,409,345` params, drop/Mparam `0.003032`,
  attention `relu2`.
- `rl_s0_c40970b87b75c29f`: `+2,614,081` params, drop/Mparam `0.002856`,
  attention `mamba`.

Interpretation: append-Lego growth is visibly trainable under the probe, and
the best cost-normalized terminal candidates are mostly shallow, cheap blocks.
This supports training a first conservative tabular predictor, but it does not
yet justify direct autonomous commit decisions without real-base verification.

Immediate follow-up:

1. add scale-profile metadata to future samples,
2. change the writer to persist each completed candidate immediately,
3. train a first tabular predictor on the 455-row dataset,
4. optionally run a 5M-scale surrogate pilot only as a labeled transfer test,
   never as a replacement for real-scale verification.

## Phase 3 (predictor)

_Gated; not started._
