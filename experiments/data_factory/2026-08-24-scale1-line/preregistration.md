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

Additive lanes: rescue (<= 10 at N125, N400 for those meeting the recovery
criterion, never N1000), reference (2 candidates through N50/N125/N400),
null canary (1 at N50).

Diversity cap: at most **6** candidates per attention signature per
stratum; a rank-eligible candidate displaced by the cap is recorded as
`diversity_cap_displaced`.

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
    rule:      the FIRST accepted candidate of that draw, restricted to
               depth 2 so the ruler is mid-complexity rather than extreme

The draw is deterministic in (config, seed), so it is fixed by this file
even before it is materialized. The resulting spec and its architecture
hash are written into section 3.1 below at the first opportunity and are
then immutable for the campaign.

### 3.1 Materialized reference block

    status: NOT YET MATERIALIZED
    reason: the GPU environment is not installed in the session where this
            file was frozen; the generator constructs a real block to count
            its parameters and therefore needs it.
    contract: materializing this uses ONLY the frozen inputs above. It is a
            transcription step, not a decision. The spec and hash are
            appended here and the file is committed before the first probe.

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

No time budget exists anywhere in this line.
