# Pre-registration — frozen at Phase A, before any data exists

Everything in this file was fixed BEFORE the first probe was run. Nothing
here may be revised in the light of collected data. A change requires a new
dated pre-registration file recording what changed and why, and every row
carries the pre-registration id it was collected under.

    preregistration_id: scale1_line_prereg_a
    frozen_on: 2026-08-24

---

## 1. Candidate pool and strata

Pool per event: **100**.

| horizon | probed | top | random | bottom |
|---|---|---|---|---|
| N50 | 100 | everyone | — | — |
| N125 | 44 | 24 | 12 | 8 |
| N400 | 14 | 6 | 4 | 4 |
| N1000 | 6 | 2 | 2 | 2 |

Fractions used when the pool comes up short: 0.24 / 0.12 / 0.08 at N125 and
0.06 / 0.04 / 0.04 at N400, rounded up; N1000 fixed at 2 / 2 / 2, floored at
the eligible pool. Quotas are CAPS; a shortfall is recorded and never
reallocated across strata. Pool floor for the `degraded_pool` flag: **60**.

Additive lanes: rescue (<= 10 at N125, then N400 for those meeting the
recovery criterion, never N1000 -- BOTH tiers run; the deep tier alone
would let the recovery criterion decide nothing), reference (2 candidates
through N50/N125/N400),
null canary (1 at N50).

Diversity cap: at most **6** candidates per attention signature per
stratum; a rank-eligible candidate displaced by the cap is recorded as
`diversity_cap_displaced`.

## 1.1 Candidate parameter band — scale-derived, recomputed every event

The band a candidate block must fall inside is a RATIO, not a number:

    min_frac = 0.03486488558120296     # 2,000,000 / 57,364,307
    max_frac = 0.31378397023082666     # 18,000,000 / 57,364,307

These are the scale profile's own `lego.min_frac.ref_band` /
`lego.max_frac.ref_band` rules: a graft may be between 3.5% and 31.4% of
the model it is being added to.

**The denominator is the LIVE model at that event, not the initial base.**
The chain grows, so the band grows with it and the ratio means the same
thing at event 15 as at event 1. Freezing the denominator to the starting
base would make late-event candidates systematically smaller in proportion,
confounding block size with chain depth — and chain depth is one of the
variables this line exists to measure.

    event 1,  model ~ 8,896,146 -> band   310,163 ..  2,791,468
    event 5,  model ~14,000,000 -> band   488,108 ..  4,392,976
    event 10, model ~21,000,000 -> band   732,163 ..  6,589,463
    event 15, model ~30,000,000 -> band 1,045,947 ..  9,413,519

Consequence, recorded rather than engineered away: at dim 192 a single
layer already costs 1.6-2.7M parameters, so at the start of a tour only
depth-1 blocks fit the band. Deeper blocks become admissible as the chain
grows. Block depth is therefore a function of chain depth in this line —
an observed property of the scale, not an imposed constant.

Note on the engine's own default: the live growth driver leaves the band
unset, which falls through to the generator's hardcoded 2,000,000 ..
18,000,000 — the REFERENCE scale's absolute numbers applied unscaled, under
which a single block at scale 1 could be twice the whole base. This line
does not inherit that: its own campaign driver computes the band from the
fractions above against the live model and passes it explicitly.

## 2. Ranking and tie-break

Ranking is raw loss drop over the trailing window. Ties are broken by the
candidate's position in the generation order, which is a pure function of
the recorded generator seed. `top` and `bottom` are the two ends of this
same ordering.

## 3. The fixed reference block — draw rule

The reference block is drawn from the SAME generator that produces the
candidate pool, so it is a member of the population it is used to measure.

    generator: the project's constrained-random lego generator
    config:    the scale-1 pool config (residual width pinned to the base
               dim, the scale-1 parameter band, depth range and hyper-port
               range as used for the pool), with target_candidates = 1
    draw_seed: 20260824
    rule:      the FIRST accepted candidate of that draw, at the EVENT-1
               band (section 1.1). No depth restriction: at the starting
               band only depth-1 blocks are admissible anyway, so a depth
               filter would have been unsatisfiable.

The draw is deterministic in (config, seed), so it is fixed by this file
even before it is materialized. The resulting spec and its architecture
hash are written into section 3.1 below at the first opportunity and are
then immutable for the campaign.

### 3.1 Materialized reference block

    status: MATERIALIZED 2026-08-24, before any probe was run
    band used: 310,163 .. 2,791,468  (event-1 band, section 1.1)

    candidate_id      rl_s20260824_3220449c6885ff64
    architecture_hash 3220449c6885ff64
    depth             1
    trainable_params  2,509,263
    spec              position kerple / attention sigmoid / ffn geglu /
                      norm deep / cross none / ffn_hidden_mult 2.5
                      hyper_ports [0] / gate_type plastic

This block is FROZEN for the campaign. It is probed at every event of every
tour through N50/N125/N400 and is never re-drawn, even as the band grows
around it — a ruler that changed with the thing it measures would not be a
ruler. If Phase D shows it unfit as an invariant reference, the reference
series is restarted under a new pre-registration rather than spliced.

## 4. The probe region

All probe common-random-number batches are drawn from ONE fixed token range
of the training corpus, identical for every event of every tour:

    token_range: [19_780_000_000, 19_980_000_000)   # the last 200M tokens
    size:        200,000,000 tokens ~ 781,250 windows at seq_len 256

The choice of WHICH range is arbitrary and is recorded as arbitrary: the
training stream is a global permutation over the whole file, so no range
can be disjoint from training (protocol section 8.7). What matters is that
it is FIXED, so probe text stops being a source of between-event variance.
The per-event `corpus_consumed_fraction` is recorded so the residual
seen-versus-unseen effect stays an explicit covariate.

## 5. Seeds

Derived per tour and per event; every one is written into every row:

    candidate_generator_seed = base_seed + 10000 * chain_index + event_index
    crn_seed                 = candidate_generator_seed + rung_index
    corpus_shuffle_seed      = frozen in the per-tour base variant
    torch_seed               = per tour
    fold_assignment_seed, permutation_null_seed, bootstrap_seed = analysis-time

    base_seed: 20260824

Never one shared seed. Cross-tour cohorts differ by construction.

## 6. Statistics

- **Estimand.** For a stated horizon and a stated chain-depth stratum, the
  distribution of that horizon's measured outcomes over candidates drawn
  from the generator and surviving the health gate at the previous horizon.
  A population statement without both qualifiers is not supported.
- **Which lane may carry a population claim.** The outcome-blind random
  lane only. `top` and `bottom` are purposive case-control arms; the
  reference, rescue and canary lanes are non-representative by
  construction.
- **Inclusion probability**, per lane: quota over eligible pool for the
  outcome-blind lane; quota over the quarantined pool for rescue; quota
  over stratum size for the extreme-horizon cohort; **null** with origin
  `deterministic_rank_selection` for top and bottom; **null** with origin
  `fixed_by_protocol` for reference and canary. Never 1.0 for a
  deterministic selection. Staged promotions carry both the per-stage value
  and the cumulative product along the promotion chain; only the cumulative
  value may be used to weight.
- **Effective sample size.** Kish design effect,
  `ESS = n / (1 + (m_bar - 1) * ICC)`, computed on the unbiased lane with
  the cluster set to the EVENT, and reported a second time with the cluster
  set to the TOUR. The raw row count is never presented as a sample size.
- **Data sufficiency before any cross-horizon transfer claim.** At least
  120 paired (N125, N400) and 40 paired (N400, N1000) observations in the
  unbiased lane, counted in ESS rather than rows. Until then the correct
  report is "not yet measurable".

## 7. Tour and admission

    committed growths per tour: 15
    consecutive rollbacks that seal a tour: 3
    tours per base before the corpus pass is exhausted: 4
    admission: stall&grow only, K=3, ratio 0.10, gradient floor ratio 0.01,
               minimum 4 windows per segment, 20-window no-reference grace,
               2-window reference confirmation
    batch: pinned, autofit OFF — training micro 64 x accum 2 (32,768 tokens
           per step at seq 256), probes at micro-batch 128
    extreme-horizon stage: one seeded-random event index per tour, drawn at
           tour start; 4 members, one per stratum; never relocated

## 8. The health gate

    sustained-divergence margin:   0.05 nats above the dock-time loss
    dead-gradient floor:           finite, non-zero island gradient in
                                   >= 90% of probe steps
    spike bound:                   0.50 nats above the dock-time loss
    recovery excess multiple:      3.0 x the spike bound (so 1.50 nats)
    recovery criterion id:         joint_recovery_1

These four numbers decide who is eliminated, who is quarantined and who
comes back, and until 2026-08-25 not one of them was written down here —
they lived inline in `health.py`. A threshold outside the pre-registration
can be revised in the light of the data it produced, which is the single
thing pre-registration exists to prevent.

### 8.1 Where the spike bound came from — measured, not inherited

The value arrived from the earlier PARALLEL lego work, where docking a
block genuinely shocked the model. **It does not shock the model here.**
The gate initialises at 1e-4, so a docked candidate starts at the base's
own loss and everything above it afterwards is training-induced. That made
the inherited number an open question rather than a safe default.

So the noise floor was measured directly rather than argued about. On the
real device, at this scale's geometry (dim 192, 7 blocks, the pinned
batch), with **no growth at all**: warm the base for 1,500 steps — a dock
happens at a STALL, not at initialisation — then record
`max(loss_t − loss_0)` over the next 1,000 steps. Three seeds, 2026-08-25:

| seed | noise ceiling | dock-time loss |
|---|---|---|
| 0 | 0.1971 | 5.5837 |
| 1 | 0.1993 | 5.5474 |
| 2 | 0.1914 | 5.5581 |

An untouched base wanders up to ~0.20 nats on its own, and the three seeds
agree closely enough that the ceiling is a real property rather than a
sample. A bound at or below 0.20 would therefore quarantine healthy
candidates for ordinary batch-to-batch variation.

**0.50 is 2.5x the measured floor**, and the margin is wanted rather than
merely tolerated: a docked candidate carries the ramping gate's variance on
top of this, and that part is NOT measured here. An honest reading is that
0.50 is bounded below by evidence and above by judgement.

A second reading from the same run: in every seed the maximum fell inside
the first 50 steps, identically at all four horizons. `max_loss_spike` is
therefore an N50 statistic in practice; the deeper rungs add nothing to it.

The raw `max_loss_spike` is recorded on every row regardless (H6), so this
threshold can be re-examined in analysis without re-collecting anything.

No time budget exists anywhere in this line.
