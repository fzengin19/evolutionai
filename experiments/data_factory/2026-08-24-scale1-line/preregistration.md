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
               (what these are ratios OF is written out in protocol section
               6.5, added 2026-08-27. Six constants with no statement of the
               quantity they bound are not a pre-registration -- they are a
               rule that can still be chosen after the data is seen.)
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

## 9. Measurement family schedules — which family runs at which horizon

Frozen 2026-08-26, when the three families of sections 5.D, 5.E and 5.F were
wired into the row. They are here for the same reason the health gate's four
numbers are: a schedule that lives only in code is a schedule that can be
relaxed after the data is seen, and relaxing one of these does not look like
tampering — it looks like a run that completed.

This is an ADDITION made before the first probe, not a revision in the light
of data: no row has been collected under `scale1_line_prereg_a`, so the id
stays as it is and there is nothing to back-fill.

    row contract id:               scale1_line_row_v2

### 9.1 Analytic cost (section 5.D)

    scheduled at:                  EVERY horizon, including PROPOSAL
    required even when:            the candidate never constructed

It is computed from the SPEC, so no probe outcome can excuse its absence. On
an unbuildable candidate's row it is the only cost fact that exists, and how
often the generator produces unbuildable blocks is itself a finding.

The measured half (step time, throughput, forward-only latency) and the
memory decomposition are recorded in sub-blocks named `measured` and `memory`,
kept apart from `analytic`, so no reader can mistake a model for a reading.

### 9.2 Representation effect (section 5.E)

    scheduled at:                  N50 and every horizon below it in the
                                   ladder -- i.e. wherever a candidate is
                                   actually docked
    not scheduled at:              PROPOSAL

Read on a small activation sample while the candidate is STILL DOCKED. A
reading taken after the restore would describe the base.

### 9.3 Capability minimal pairs (section 5.F)

    four small Turkish sets:       from N125 onward
      makulluk_tr, dunya_bilgisi_tr, tutarlilik_tr, winograd_tr
    two large sets:                from N400 onward
      blimp, turblimp
    pooled Turkish score:          required wherever the four are, and named
                                   on the row as the primary signal
    not scheduled at:              PROPOSAL and N50

N50 is excluded deliberately: a hundred candidates are screened there and the
suite would be paid for a hundred times to produce a reading no deeper rung
would lack.

### 9.4 Three states, and which one wins

Every family reports `measured`, `not_scheduled` or `not_measurable`, and
`not_measurable` always carries a reason.

**Not scheduled beats not measurable.** At N50 no candidate is scored, so an
unbuildable candidate's capability block reads `not_scheduled` like every
other N50 row rather than claiming a gap where nothing was ever planned.

**A completed probe may never claim a family was not measurable.** A
candidate that trained for its full horizon demonstrably had a network to
look at, so an empty family there is a SKIPPED measurement wearing the label
of an impossible one. The row contract refuses it and the run halts.

### 9.5 Field roles and presence, at field granularity

Frozen 2026-08-26 with the raw-capture hardening (protocol section 18).

Section 9.4's three states apply per measurement FAMILY. They now also apply
per FIELD and per STEP:

    every field declares a role:   raw | derived | label | audit
    every measurement declares:    measured | not_scheduled | not_measurable
    not_measurable always carries: a reason

    forbidden everywhere:          a bare NaN standing for "unmeasured"
    forbidden everywhere:          a 0.0 standing for "unmeasured"

Only `raw` is a collection obligation. `derived` is regenerated offline and is
never a reason to re-run a probe — which is what keeps the choice of predictor
target an open question until the data exists.

The forbidden-substitution rule is not stylistic. A training step that was
DISCARDED by the loop currently reports a loss of exactly `0.0`, which is
indistinguishable from a genuine zero and ranks as the best possible result. A
candidate that poisons every window would therefore top the pool. This is the
defect the rule exists to make impossible.

### 9.6 Sparse-capture schedule for expensive pictures

Frozen 2026-08-26. Pinned here rather than in code for the reason section 9
already gives: a schedule that lives only in code can be relaxed after the
data is seen, and relaxing it does not look like tampering — it looks like a
run that completed.

**What is NOT governed by this schedule.** The per-step series — loss,
gradient RMS per island and per layer, gate values, learning rate, optimizer
distance, step time, and everything else section 6 of the protocol lists — are
recorded at EVERY step of EVERY probe at EVERY horizon. Nothing here reduces
them. This section governs only the expensive full pictures, whose per-step
capture would slow the probe and charge the candidate for its own instruments.

    captured at steps:             0, 1, 2, 4, 8, 16, 32, 64, ...
                                   (powers of two) AND the final step
    scheduled at:                  EVERY horizon
    identical for:                 every candidate, every lane, every stratum

    captured on that schedule:     representation activation input/output
                                     samples
                                   weight and gradient direction sketches
                                   token-level diagnostics on the fixed
                                     diagnostic batch

    fixed diagnostic batch:        drawn ONCE per tour from the probe region
                                   diagnostic_batch_seed =
                                       base_seed + 900000000 + chain_index
                                   identical for every candidate in the tour
                                   token-level metrics: target NLL, rank,
                                     entropy, top-k margin

The offset is 900000000 and not something small for a reason worth stating,
because the small version was written first and was wrong. Section 5 derives
`candidate_generator_seed = base_seed + 10000 * chain_index + event_index` and
`crn_seed = candidate_generator_seed + rung_index`, so the occupied band is
`base_seed + 10000*chain + event + rung`. A diagnostic seed of `base_seed + 77`
therefore COLLIDES with chain 0 / event 77, and again with chain 0 / event 73 /
rung 4, and with every other pair that sums to 77 — which would silently make
the diagnostic batch identical to a probe's own training batch and turn a
held-out diagnostic into a memorised one. Section 5 already says *never one
shared seed*; the 900000000 band is unreachable by `10000 * chain_index` for
any chain count this line will ever run, so the rule holds by arithmetic
rather than by care.

**The schedule may not depend on the candidate.** It does not open up for
promising candidates, it does not close for candidates that look broken, and
it does not vary by lane. Telemetry that appears only where the outcome is
good manufactures outcome-dependent missingness, and missingness correlated
with the outcome is indistinguishable in the data from a real effect — which
is the same error, in a new place, that H5 exists to prevent.

Powers of two rather than a fixed interval because the interesting motion is
at the start: a docked block does most of its adapting in the first tens of
steps, and a uniform grid would either miss it or pay for it everywhere.

**Clarification added 2026-08-27, before any data exists.** Three things the
paragraphs above left to the implementation, pinned here because the
implementation was about to choose them silently:

    activation sample input:       the fixed diagnostic batch above, NOT the
                                   step's own training batch. A sample read on
                                   drifting text moves for two reasons at once
                                   and no later analysis can separate them.
    step 0 means:                  post-dock, pre-first-update. It is the
                                   baseline every later capture is a
                                   displacement from, and it is taken by the
                                   runner rather than by the per-step callback,
                                   which fires only after a step has happened.
    sample geometry:               256 token positions x the block output
                                   width, float32. 256 because effective rank
                                   over a `dim`-wide output is capped at the
                                   row count, and at scale_1 dim is 192 -- a
                                   128-row sample would report a bound as a
                                   measurement.

If the storage cost is ever judged unacceptable, the number that moves is the
sample geometry. The SCHEDULE does not move, for the reason the paragraph
above this one gives: a schedule that can be relaxed is a schedule that can be
relaxed for the candidates whose readings are inconvenient.

A capture point that fails records `not_measurable` with a reason FOR THAT
POINT. It does not void the family and it does not void the row: a probe with
eleven good pictures and one failure is eleven pictures of data (H4).

### 9.7 Data identity — what is recorded, and how often it is computed

Frozen 2026-08-27. Pinned here because one of these numbers is expensive
enough that a later reader would be tempted to weaken it, and the weakening
would not look like tampering.

    probe window starts:      recorded ONCE per (horizon, crn_seed), not per
                              arm. Both arms draw with the same seed, so one
                              stored list makes the common-random-number
                              guarantee CHECKABLE: an auditor can confirm the
                              base and the candidate saw identical windows
                              rather than taking the seed's word for it.

                              It therefore lands on the EVENTS stream, not on
                              the candidate row: `crn_seed` is shared by every
                              candidate in a rung, so a per-row copy would
                              repeat one fact a hundred times and would state
                              the invariant rather than evidence it. Named
                              here so the composition root does not have to
                              guess.

    batch geometry:           batch size, micro-batch count, sequence length,
                              tokens per step -- cheap reads, recorded per probe

    tokenizer identity:       vocabulary size and the sha256 of
                              `data/tokenizer_assets/tokenizer.json`, once per
                              tour. The file was CONFIRMED to exist before this
                              was frozen -- promising a hash that never
                              arrives would have pre-registered a permanent
                              gap into every row.

    corpus identity:          sha256 of the ENTIRE token file, once per TOUR,
                              cached on (absolute path, byte length, mtime)

    pair-set identity:        sha256 of each minimal-pair JSON, once per tour

The corpus rule is the one that needs its cost stated so nobody quietly
softens it: the training file is roughly 40 GB, so a full digest costs minutes
of sequential read. Once per tour that is negligible against a tour's compute;
once per event it would be absurd, and once per probe it would dominate the
measurement. A sampled or size-only fingerprint was rejected -- it cannot
distinguish a corpus that was regenerated with the same length, which is
exactly the confusion the field exists to prevent.

Why a seed is not enough on its own, stated once: `ProbeRegion.batch` is a
pure function of `(seed, batch_size, region)` TODAY. Any change to the RNG
path, to the region arithmetic, or to the corpus file silently redefines what
"the same batch" means, and nothing stored would reveal it. The recorded
starts and digests are what turn reproducibility from a claim into evidence.
