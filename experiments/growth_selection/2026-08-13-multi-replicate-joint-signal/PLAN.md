# Plan: multi-replicate campaign + joint loss+gradient admission signal (2026-08-13)

Status: DRAFT -- written for an ai-team council to pressure-test before any
implementation. Nothing in this file is committed to yet.

## 0. Why this plan exists (the mistake it corrects)

Today's session tuned `RelativeSlowdownDetector`'s admission trigger
(`ratio_threshold`, `smoothing`, a token floor) against **one single
run** (`runs/kosu_a_gateless_debug_v2`/`v3`, arm C gateless growth).
Late in that run's 2nd Lego segment, the trigger fired on what turned
out to be a noise artifact (recomputing the same recorded rounds with
a wider smoothing window shows the ratio never actually crossed the
threshold -- see `experiments/growth_selection/2026-08-12-gateless-
residual-growth/code/run_kosu_a_gateless_debug_v3.py`'s docstring for
the full trace).

Pulling up this project's own earlier work
(`experiments/growth_surrogate/2026-07-29-predictor-feasibility/
findings.md`) shows we already discovered and documented the SAME
failure class months ago, at a different layer of the system:

- A 471-label ladder analysis found that once you control for
  candidate size (parameter count), **no signal survives**
  (permutation-null p=0.44) -- loss-based probe features carry
  essentially nothing beyond "bigger candidate, bigger raw number".
- Per-depth measurement-noise vs. target-spread comparison
  (`sd(hedef)` vs `ölçüm gürültüsü`) showed the target's own spread
  is BELOW the measurement noise floor at shallow depth (0.00093 vs
  0.00095) -- i.e. the exact "signal swallowed by noise" failure this
  session rediscovered live, already caught and written down once.
- Per-Mparam efficiency was already shown to DECLINE with depth in
  that dataset (0.02235 -> 0.01145 across 4 depth tiers) -- the same
  qualitative shape as today's live Lego1->Lego2->Lego3 per-added-
  param efficiency numbers.

**The mistake: designing/tuning a live production trigger against a
single noisy run repeats a failure mode this project already paid to
discover once.** This plan's job is to stop doing that.

## 1. Two independent fixes, not one

### 1a. Statistical power: replicate the campaign, don't tune on N=1

Run the SAME growth campaign (same base architecture/spec, growing
through several Lego stages -- base -> Lego1 -> Lego2 -> Lego3 at
minimum, further if affordable) **multiple independent times**, not
once. Collect at least as much round-level telemetry as the earlier
`growth_surrogate` campaigns did (ideally more, since we now log
richer per-round detector state than that campaign did).

- Target replicate count: **10** if GPU-time allows: **3-4 is the
  floor**, per the user's explicit fallback.
- Each replicate is a full, independently-seeded run through the SAME
  number of growth stages, using the EXISTING `KosuADriver` +
  `GatelessResidualMaskedBlock` + `TokenFloorGatedTrigger` machinery
  (no new training-loop code needed -- this is an orchestration/
  fan-out problem, not a new mechanism).
- From the N replicates' round-level logs, evaluate CANDIDATE
  admission criteria (ratio thresholds, smoothing widths, joint
  loss+gradient rules -- see SS1b) not against one run's trace, but
  against **all N replicates at once**, and select whichever
  criterion gives the most CONSISTENT behavior across all of them
  (doesn't fire prematurely on noise in some replicates while firing
  too late in others). This is retrospective/offline analysis on
  already-collected `round_log.jsonl` data -- it does not require a
  new live trigger per candidate criterion; the SAME recorded
  per-round (loss, grad) time series can be replayed offline against
  any candidate rule, exactly the way `g5_measurement.py`'s
  `_ratio_trajectory` already recomputes ratios offline from logged
  data.

**Open question for the council:** is 10 full replicates (each
through 3+ Lego stages) affordable on one RTX 5060 Ti in reasonable
wall-clock time? Today's SINGLE v2 run took ~28h of GPU time to reach
2 committed Legos. 10x that is not obviously affordable. Candidate
mitigations to evaluate:
  - Shrink the per-stage token floor / round budget for THIS
    diagnostic campaign specifically (accept noisier individual
    replicates in exchange for more of them -- the whole point is
    that noise averages out across replicates, so each one does not
    need to be as clean as a single "final" run).
  - Use a smaller scale than `scale_1` for this specific
    signal-design campaign (this project's own convention already
    tests at multiple scales; the admission-criterion design question
    does not obviously require full `scale_1` size to answer).
  - Reduce Lego stages per replicate (e.g. 2 stages instead of 3-4)
    if the earliest transitions are the ones most informative for
    calibrating the criterion.

### 1b. Signal design: loss-rate alone is an insufficient criterion

User's concrete counterexample: loss could reach some plateau value
while gradient flow into the Lego's own trainable parameters is
STILL healthy/substantial -- a pure loss-improvement-ratio trigger
would call that "saturated" and stop growth even though the
parameters are still being meaningfully updated. Loss-rate and
gradient-flow are different observables and can disagree; relying on
either ALONE repeats the "no signal beyond the obvious dominant
variable" failure this project's predictor work already found for
loss/prob-only features.

Proposed joint criterion (draft, for the council to refine):

  ```
  fire when:
    loss_ratio  = current_smoothed_loss_drop / peak_smoothed_loss_drop_this_segment <= ratio_threshold
    AND
    grad_ratio  = current_smoothed_grad_rms   / peak_smoothed_grad_rms_this_segment  <= grad_ratio_threshold
  ```

  i.e. the SAME peak-tracked-ratio mechanism already built and fixed
  this session for loss, applied a second time to the Lego's own
  trainable-parameter gradient RMS (already computed every round via
  `grad_balance`/`per_block_grad_rms` in `relative_slowdown_detector.py`
  -- the raw numbers exist in telemetry today, just are not currently
  used as a decaying trend, only as a static balance/liveness check).

Open questions for the council:
  - Is `grad_rms` (already computed) the right gradient-health
    observable, or should it be gradient NORM, a per-parameter-group
    breakdown, or something else (e.g. the SF-NorMuon optimizer's own
    internal step-size signal, `x_norm`/`xz_rel_dist`, already logged
    in `grad_rms_per_block` telemetry events)?
  - AND vs. OR vs. a weighted combination of the two ratios -- AND is
    the conservative/safe default (only stop when BOTH signals agree
    growth has saturated) but may over-delay; the council should
    weigh this against the token-cost data from today's single run.
  - Does gradient RMS have its OWN noise-floor problem symmetric to
    loss's (this needs the SAME kind of noise-floor measurement this
    session did for loss, applied to grad_rms, before trusting it as
    a second signal rather than just adding a second noisy signal on
    top of the first).

## 2. What this plan does NOT do

- Does not touch `evolutionai/` production code -- this is
  entirely an `experiments/` lane investigation per this project's
  A/B convention (PLAN_EVOLUTIONAI_REBUILD.md SS3.9-A).
- Does not commit to a specific replicate count, scale, or signal
  formula yet -- those are exactly what the council is asked to
  pressure-test.
- Does not resume or restart `runs/kosu_a_gateless_debug_v2` -- that
  run is stopped (per explicit instruction) and stays as a diagnostic
  record, same as the arm-C-v1 run before it.

## 3. Deliverable asked of the council

1. A concrete, numbered decision on replicate count (10 vs. 3-4 vs.
   something between) and what to shrink (scale / stages / round
   budget) to make it affordable on one GPU in the wall-clock the
   user is willing to spend -- ask, do not assume, if unstated.
2. A concrete joint-signal formula (loss ratio AND/OR grad ratio,
   which gradient observable, what threshold pair) -- with reasoning
   tied to the noise-floor evidence already collected this session
   AND the predictor-feasibility findings cited in SS0, not
   re-derived from scratch.
3. A concrete cross-replicate evaluation methodology: given N
   replicates' round_log.jsonl files, how exactly do we score a
   candidate criterion's "consistency" across them? (e.g. variance in
   the round-count-to-fire across replicates for the "same" logical
   transition, or agreement with a human-labeled "obviously saturated"
   point per replicate, or something else -- the council should
   propose and justify one, not leave it open again).
4. A go/no-go read on whether this is worth doing before returning to
   arm C's original growth-vs-from-scratch compute comparison, or
   whether it is itself now the higher-priority open question.
