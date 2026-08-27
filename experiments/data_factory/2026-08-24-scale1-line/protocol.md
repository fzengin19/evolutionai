# PLAN — Scale-1 Growth Data Factory (serial chain)

> Status: DRAFT 3, 2026-08-24. Every open decision has been answered by the
> user (§13), and the document has since been through a line-by-line review
> and a three-way cross-analysis — an adversarial council plus an
> independent fact-check audit and an independent feasibility audit (§17).
> Analysis + design only; no production code touched yet.
>
> **What this is:** a data factory. At every growth moment of a real,
> serially growing model it runs a stratified, multi-horizon measurement
> campaign over a pool of candidate blocks and records EVERYTHING that can
> be recorded about each one. Choosing the winner is a BY-PRODUCT.
>
> **What this is NOT:** a tournament that picks a winner and logs the
> leftovers; and not an experiment asking whether growth helps.

---

## 0. HARD RULES (user-set; they override every other number here)

| # | Rule |
|---|---|
| H1 | **NO TIME BUDGET ANYWHERE.** No per-event seconds cap, no ladder deadline, no tour wall-clock ceiling, no budget-expiry degradation path. Every ladder runs to completion. Any line containing a seconds-based cut is wrong by construction. |
| H2 | **NO fixed token budget gates growth admission.** Growth fires only on the stall&grow rule. The one-off base initialization budget (§3.3) is provenance, not a gate. |
| H3 | **The data is the product.** A design choice that improves winner quality but shrinks or biases the dataset is rejected. |
| H4 | **Failure data is first-class.** The worst candidates are carried to deep horizons on purpose. Nothing is silently dropped; every exclusion is ledgered. |
| H5 | **Never pool cohorts in analysis.** Unbiased measurement = the outcome-blind lane ONLY. The bottom and rescue lanes are non-representative by construction and are always reported separately. |
| H6 | **Collect the maximum.** If a signal can be produced and stored, produce and store it. Storage is cheap; re-running a probe to recover a signal we chose not to record is not. Raw series are always kept verbatim so any future feature can be re-derived offline. |
| H7 | **No growth-versus-no-growth control arm.** Under this project's core principle, correctly-executed growth adds capacity and therefore cannot be worse; a non-improvement is a bug in HOW we grew. The open question is WHICH block to add, never WHETHER to add one. No paired treatment/control lane, no A/B against a non-growing baseline. |
| H8 | **No identical-data replicate runs.** A byte-identical repeat measures the system's response to one particular dataset, not its generalization. Every tour reads a different region of the corpus — literally so within one pass, which is why a base is capped at four tours (§8.4). |
| H9 | **Fixed batch geometry, autofit off.** Data collection runs on one pinned, pre-validated batch plan for the whole campaign (§8.6). |
| H10 | **A CLEAN LINE, WRITTEN FRESH.** Its only dependency is the `evolutionai` library. It has **no import edge to any other experiment**, and it **inherits no code from one**: every module in this line is written fresh here (§9.3). Old code may be READ while writing — it is evidence, not a dependency — and behavioural parity with it is proven by tests, never by reuse. Every existing file outside the line stays byte-identical. |
| H10a | **Experiments never depend on experiments.** A dated experiment folder is a frozen audit record, not a library: this line may not import from one, and may not carry a file lifted from one. The one narrow exception is a pure DATA CONTRACT that other tools must agree with; it is re-implemented here under this line's own English name, and an equivalence test against the existing consumer is what proves it (§9.3). Nothing else crosses an experiment boundary. |
| H11 | **English only in every file of this line, and nothing named after a prior run, a version number, or a legacy driver.** This governs everything the line CREATES: its directories, modules, symbols, run directories, ledger fields and prose. It does not govern CITATIONS: an existing module, class or file this line imports is referred to by its real name, because a reference is not a name we chose. |
| H12 | Nothing launches without explicit per-phase approval. |
| H13 | **Tests run on the real device with the real components.** No CPU stand-in for a GPU pipeline, no mocked network, no simulated probe. A short test is fine; a fake one is not. A pipeline whose cost, memory and numerics are GPU-shaped cannot be validated by something that never touches the GPU — this project has already been bitten by exactly that. |

Every cost figure in §11 is a PLANNING ESTIMATE. None of them is a limit.

---

## 1. Why this line exists

A predictor that only forecasts "loss will drop by X" is not enough: past
a point, loss stops explaining whether the model is still learning. The
predictor must be able to forecast a VECTOR of quantities — quality,
retention, stability, cost, gradient health, optimizer motion, capability,
and how long the next learning segment lasts — and a separate decision
function combines whichever of them turn out to matter.

**There is no committed prediction target yet, and that is deliberate.**
This line's job is to record every label that can be recorded, honestly
and without leakage, so the target question can be answered with data
instead of guessed in advance. §5 is therefore a catalog of RECORDED
LABELS, not a fixed target list.

The old campaign built exactly this contract but collected it in
parallel-island isolation: candidates were docked to a frozen base,
measured, detached, never committed, and the dynamics never matched
deployment. This line keeps the whole contract and moves it onto the REAL
serial chain, where the winner actually commits and the base grows deeper
under the campaign's feet.

Reference documents (all present in-repo, all still authoritative):
`docs/plans/2026-07-13-ladder2-data-protocol.md`,
`docs/plans/2026-07-09-multi-target-growth-predictor-roadmap.md`,
`docs/plans/2026-07-15-n1000-predictor-confirmation-protocol.md`,
`docs/plans/2026-07-05-capability-eval-ladder-plan.md`,
`experiments/growth_surrogate/2026-07-06-probe-discrimination/`
(`rescue_policy_preregistration.md`, `code/promotion_policy.py`,
`code/campaign_schema.py`, `code/continuation.py`, `code/anchor_suite.py`,
`code/autonomous_data_loop.py`).

---

## 2. The anchors (measured, not assumed)

| item | value | source |
|---|---|---|
| scale-1 architecture | dim 192 / 7 layers / 3 heads / head_dim 64 / ffn_mult 3 / direct tied embedding / seq 256 | `scale_profile.py:107-118` |
| scale-1 parameters | **8,896,146** (measured by the real builder) | `scale_profile.py:115` |
| pinned training batch | micro 64 x accum 2 = 32,768 tokens/step | §8.6 |
| pinned probe batch | 128 (the measured scale-1 anchor) | `scale_profile.py:141` |
| round | 50 steps = 1.64M tokens | spec field |
| corpus | 19.98B tokens, EN + TR, globally shuffled single pass, ~78.05M windows at seq 256 | `data/manifest.json`, `ShuffledSinglePassCorpus` |
| capability sets | blimp 1340, turblimp 800, makulluk_tr 28, dunya_bilgisi_tr 24, tutarlilik_tr 20, winograd_tr 21 | `data/eval_minimal_pairs/` |
| probe unit cost | 0.229-0.283 s per candidate-step. DERIVED, not logged: event wall-clock divided by the event's candidate-steps (1802 s / 7,875 and 857 s / 3,025). `cost.step_time` is NULL in those rows, which is one of the gaps §6 closes | live run, events 0 and 1 |
| round time | median ~13 s, mean ~24 s at scale 0.5 — a skewed distribution with a long tail (rounds that contain a growth event run far longer). The mean is the planning number; the median is what a quiet round costs | live run, 879 rounds |
| segment length | 109 -> 199 rounds, RISING with chain depth | live run, segments 1-6 |
| gain multiplier (drop@125 / drop@50) | depth1 9.47x, depth4 3.03x | `gain_multiplier_scale_1.json` |

## 2.5 Location and isolation

```
experiments/data_factory/2026-08-24-scale1-line/
  protocol.md          # this plan, frozen at Phase A
  code/                # the line's modules (section 9.3) -- all written fresh
  tests/
  results/             # small, size-bounded QA outputs only
runs/scale1_line/tour_<k>/         # live artifacts of ONE tour (fresh dir per tour)
runs/scale1_line_archive/tour_<k>/ # sealed tours (+ post-seal pruned checkpoints)
runs/scale1_line_store/            # the ledger streams
```

Each tour gets its OWN fresh run directory. Note precisely WHO enforces
that: the growth engine itself does NOT refuse a dirty directory — the
freshness check lives in the previous campaign's launcher, not in the
engine. **This line therefore implements its own fresh-run guard**, reusing
that launcher's closed artifact list (round log, event log, checkpoints,
checkpoint manifest, base snapshot, run state, status file, telemetry,
results) and refusing before any GPU work begins. It is a §9.4 module and a
Phase-B test, not something inherited for free. The ledger lives under
`runs/` because `.gitignore` excludes that tree wholesale — an ever-growing
store must not enter git history.

Do-not-touch: `evolutionai/**`, every existing experiment code tree,
`scripts/**`, `data/**`, `tests/**`, `.gitignore`, and every existing
directory under `runs/`. The ONLY tree this line imports at runtime is
`evolutionai/**`; every other tree listed here is read-only in the literal
sense — a human or an agent may open a file in it to learn what it does,
and nothing in it is imported, copied, moved or edited (H10, H10a).

**One named exception, granted by the user on 2026-08-26 (§18).** Four
quantities are destroyed inside `TrainLoop._effective_step` before any
callback can observe them, so no amount of work in this line can recover
them: the true outcome of a step (four abort paths all return a bare
`0.0`), the pre-clip gradient norm, whether the step was clipped or
non-finite, and the gate value before projection. `evolutionai/` may
therefore be amended in exactly three files —
`evolutionai/training/loop.py`, `evolutionai/training/grad_guard.py`,
`evolutionai/core/types/progress.py` — under four standing conditions:

1. **Observation only.** No control flow changes, no schedule changes, no
   optimizer changes. The transport is `ProgressSnapshot.extras`, which
   already exists and which the loop currently fills with `{}`.
2. **Additive.** No existing consumer may change behaviour. Today every
   consumer receives an empty dict.
3. **The dependency edge is unchanged.** `evolutionai/` still imports
   nothing from `experiments/`; §3.9's ban on monkey-patching and on
   copying the step loop stands unweakened.
4. **Bit-identical proof.** A fixed-seed segment must produce a
   byte-identical loss curve before and after, on the real device. Not
   close — identical. A curve that moves means the change is reverted, not
   explained.

Everything else in the do-not-touch list stays exactly as strict as it was.
The exception is this list of four quantities in these three files, and it
does not generalize.

**How the gate value is read, and why it does not need a fourth file.** The
pre-projection gate lives on the model's block wrappers, not on the loop:
`project_learnable_gates_` is defined on `MindNetwork` and iterates
`self.blocks`. Two ways to reach it were considered and one is chosen:

- REJECTED: the loop duck-types into `net.blocks` and reads wrapper gates
  itself. It would pass the layer check (`training` sits above `model`), but
  it puts model internals into the step loop permanently, for one
  observation, and it makes the loop's correctness depend on a wrapper's
  private shape.
- CHOSEN: the loop invokes an INJECTED observer callable at the
  pre-projection point. The reader knows how to find gates; the loop knows
  only when to ask. The reader lives in this line, so `evolutionai/` gains
  no knowledge of gates it did not already have, no fourth file is touched,
  and the cost is naturally conditional — no observer attached, nothing
  read, and the loop's single-sync-per-window budget is untouched for every
  production run.

If implementation shows the chosen route cannot work without editing a
fourth file, the work STOPS and the user is asked to widen the exception by
that one named file. It is not widened silently; "does not generalize" is
meant literally.

**Where the tests for this live.** In THIS LINE's `tests/`, not in the
repository's `tests/**`, which remains do-not-touch. There is precedent:
this line already asserts library behaviour from its own suite —
`test_step_series` is written to fail on the real device if the loop's hook
ordering ever changes. The library's own suite is not edited; it is RUN, and
it must be green, which the §12 A-2 gate now requires.

Naming: the project's lint does not scan `experiments/`, and the tree-wide
lint is already red from pre-existing violations, so enforcement here is
manual — the Phase-B gate lints ONLY the files this line adds.

---

## 3. Structure of a run

### 3.1 Tour
A **tour** is one serial chain grown from a base snapshot through
**15 COMMITTED growths**, then sealed. Fifteen rather than ten because
chain DEPTH is itself one of the most valuable variables in the dataset:
the measured evidence already shows behaviour changing with depth (segment
length 109 -> 199 rounds; gain multiplier 9.5x at depth 1 versus 3.0x at
depth 4), and a deeper chain is the only way to see where that curve goes.

Tours are the unit of independence: they let the analysis report an honest
effective sample size instead of pretending thousands of rows from one
chain are thousands of independent observations.

A tour ends when the commit counter reaches 15, or on an early exit (round
cap, health hold, operator stop, infrastructure fault). Early exits are
FIRST-CLASS outcomes — a partial tour is valid data, sealed with an
explicit stop reason, never discarded. No clock ever ends a tour (H1).

### 3.2 Event
An **event** is one growth moment inside a tour: the stall&grow rule fires,
the data factory runs one full stratified campaign (§4), the winner
commits, the chain grows by one block, training resumes.

### 3.3 Base, and the second base
The scale-1 base is trained ONCE (initialization budget ~178M tokens =
20 tokens/parameter, roughly 109 rounds) and snapshotted. Every tour
receives a VARIANT of that snapshot: weights byte-identical, corpus
position rewritten so each tour reads a different region (§8.4).

**Planned second base.** After the first group of tours has accumulated,
a SECOND base is trained with different seeds and its own tours are
collected. One base's idiosyncrasies would otherwise be baked into every
row in the store; two independent bases are the cheapest available way to
show which findings survive a change of starting point. The switch is a
deliberate, approved step (§12, phase E-2), not an automatic one.

---

## 4. The data protocol (LADDER-2, transplanted)

### 4.1 Horizons
Five measurement horizons. These are STEP counts, not time budgets:

```
N50  ->  N125  ->  N400  ->  N1000        (the four RANKING rungs)
                              N3000       (the extreme-horizon stage, §4.6)
```

`N50` is the safety screen and the ranking input; `N125` the main deep
label tier (rank saturation was replay-validated at rho 0.929 on the
unbiased cohort); `N400` the long-horizon calibration tier; `N1000` the
deep-horizon anchor tier; `N3000` the extreme-horizon stage, run once per
tour on a frozen, outcome-blind cohort — see §4.6.

The original parallel campaign retained and hashed the terminal checkpoint
of every N1000 probe, because its N3000 run RESUMED from it. This line does
not resume (§4.6), so those checkpoints would have no consumer — and at
roughly 90 MB each, six per event and fifteen events per tour, retaining
them would silently add about 8 GB per tour for nothing. They are NOT
retained; the raw series in the row are the durable record.

Every candidate that reaches a horizon produces a FULL row at that
horizon: the same candidate appears once per horizon it reached, so the
dataset carries the trajectory of a block across horizons, not just its
endpoint.

### 4.2 Strata — who advances, and why it is never just the winners

| lane | who | purpose |
|---|---|---|
| `top` | best by RAW loss drop | efficiency data + it produces the winner |
| `outcome_blind_random` | seeded uniform draw from health-passed candidates, drawn BEFORE the deeper outcome is observed | **the unbiased measurement cohort** — the only lane population claims may use |
| `bottom` | the WORST candidates by the same ordering, deliberately carried deep | guaranteed failure labels: the predictor must learn how bad blocks behave at depth, not only how good ones do |
| `quarantine_rescue` | capped seeded draw from shock-then-recover candidates | the only source of shock/recovery labels; never enters ranked selection |
| `reference` | a fixed reference block, the previous event's winner re-instantiated, and the null canary | turns chain drift from a modelled nuisance into a measured quantity, and checks the instrument itself (§4.9) |
| ~~`birth_random`~~ | RETIRED in the serial setting — see §4.2.1 | — |

Ledger rules, load-bearing:
- Every promotion decision records its **inclusion probability**
  (quota / eligible pool), its stratum and its reason.
- A lane member lost to quarantine or a hard flag is recorded as
  **attrition**, never silently dropped.
- The unbiased draw at each horizon happens BEFORE that horizon's outcome
  is observed, from the health-passed pool of the previous horizon. It is
  unbiased CONDITIONAL ON HEALTH, and the report header must say so — the
  old campaign documented the same property and it is correct, not a
  defect.

Historical justification (measured): in the old campaign ~77% of deep
labels went to N50 winners, and bottom behaviour was known from only 20
blind observations. LADDER-2 was written to fix exactly that.

### 4.2.1 Why the birth lane is retired here (council finding, accepted)

In the parallel campaign the candidate pool was born ONCE PER GENERATION
and the birth draw preceded the entire ladder, so it was structurally
distinct from the per-horizon blind draw. In this line the pool is
generated FRESH AT EVERY EVENT, so a birth draw and the N50 blind draw
sample the same population at the same moment: the lane degenerates into
`outcome_blind_random`. Keeping both would double-count the same evidence
and invite pooling errors. Retired, with the reason recorded so it is
never reintroduced by habit.

The rescue lane is KEPT (dissent from the council's consensus, recorded in
§14 and confirmed by the user): it samples a population no other lane
touches — candidates that were SHOCKED and recovered. Those rows are the
only evidence of a class that a loss-only view is blind to, and they cost a
capped handful of probes per event.

### 4.3 Quotas

Quotas are pre-registered and proportional to the pool. They are NEVER
tuned to the data that comes back.

How these reach the code: the promotion policy takes the strata budget as
a CALL ARGUMENT, so this line passes its own dict at the call site and the
historical `strata_counts()` helper is simply never used. Nothing is
patched, and no copy is needed for the quotas — the deviation lives in this
line's constants, where it can be read next to the reasoning below.

**Pre-registered quotas for this line (pool P = 100):**

| horizon | probed | top | random | bottom |
|---|---|---|---|---|
| N50 | 100 | everyone | — | — |
| N125 | 44 | 24 | 12 | 8 |
| N400 | 14 | 6 | 4 | 4 |
| N1000 | 6 | 2 | 2 | 2 |
| rescue lane | <= 10 (pool-limited) | — | N125 for all drawn members; N400 for those meeting the recovery criterion; never N1000 | — |
| reference lane | 2 | the fixed reference block and the prior winner re-instantiated, both through N50/N125/N400 (§4.9a, §4.9b) | | |
| null canary | 1 | N50 only (§4.9c) | | |

The rescue lane is ADDITIVE: its members never occupy a stratum slot and
never displace a top, random or bottom candidate. It stops at N400 by
design — the N1000 budget is small enough that mixing a non-representative
lane into it would cost more unbiased depth than the rescue rows are worth.

This deliberately DEVIATES from the historical fraction table at the deep
horizons: the formula would give 4/2/2 at N400, leaving only TWO unbiased
deep observations per event — too few to say anything. The deviation buys
statistical power exactly where the old campaign was weakest, and it is
pre-registered here, before any data exists. The N125 density (24/12/8)
stays close to the historical 24%/10%/6% shape.

N1000 is raised from the historical 1/1/1 to 2/2/2 deliberately. The
extreme-horizon transfer claim is the thinnest evidence in the whole
protocol, and one unbiased observation per event cannot support it. Six
costs 3,000 extra candidate-steps per event (~0.5 h) and doubles the
unbiased deep sample.

Pool 100 is the starting point, not a conviction: it is falsified if
confidence intervals stabilize at a smaller pool across tours, or fail to
stabilize at 100.

**Pool shortfall (pre-registered).** The generator can return fewer than
100 unique, budget-valid candidates. When it does, the event proceeds with
what it has, records `candidate_shortfall`, and the strata scale against
the ACTUAL pool by THIS plan's own pre-registered fractions — 0.24 / 0.12 /
0.08 at N125 and 0.06 / 0.04 / 0.04 at N400, rounded up, with N1000 fixed
at 2 / 2 / 2 and floored at the eligible pool. (These are not the
historical table's fractions; §4.3's deviation is what is pre-registered
here, and a shortfall must not silently fall back to the older shape.) If the pool falls below a
pre-registered floor of 60 the event is additionally flagged
`degraded_pool` — flagged, not skipped, because a thin pool is itself
information about the generator (H4).

**Stratum shortfall rule (pre-registered).** Quotas are CAPS, not
guarantees. When
the health gate leaves fewer eligible candidates than a stratum's quota,
that stratum takes the whole eligible pool and the difference is recorded
as `stratum_shortfall`. **A shortfall is NEVER reallocated to another
stratum** — reallocating would let an unhealthy event silently change the
top/random/bottom ratio, which is exactly the bias the strata exist to
prevent.

### 4.3.1 The candidate parameter band is scale-derived and recomputed every event

A candidate must fall inside a band expressed as a RATIO of the model it is
being added to — 3.5% to 31.4%, the scale profile's own graft-to-base rule.
**The denominator is the LIVE model at that event**, so the band grows with
the chain and the ratio means the same thing at event 15 as at event 1.
Freezing it to the starting base would shrink late candidates in proportion
and confound block size with chain depth.

Measured consequence at this scale: one dim-192 layer already costs 1.6-2.7M
parameters, so at the start of a tour only depth-1 blocks fit; deeper blocks
become admissible as the chain grows. Block depth is thus a function of
chain depth here — an observed property, not an imposed constant. The
per-layer credit-assignment features of §5.E are therefore degenerate early
in a tour and become informative later, and any analysis of them must
condition on chain depth.

The engine's own default leaves this band unset, falling through to the
generator's hardcoded 2M..18M — the reference scale's absolute numbers
applied unscaled, under which one block could be twice the scale-1 base.
This line does not inherit it: its campaign driver computes the band from
the fractions against the live model and passes it explicitly. Exact values
are in the line's pre-registration.

### 4.4 Promotion rule
Ranking is **raw loss drop** over the trailing window. A slope-blended
composite was measured WORSE than raw drop in replay and was abandoned;
`late_slope` stays a recorded label and never becomes a promotion rule.
Dividing by parameter count breaks the ranking at scale 5 and is not used.
The `top` and `bottom` strata are the two ends of this SAME ordering.

### 4.5 Health gate and the rescue criterion

All four thresholds are pre-registered (§8 of the pre-registration):
divergence margin 0.05, dead-gradient floor 0.90, **spike bound 0.50**,
recovery excess multiple 3.0. The spike bound is the one that had no number
anywhere until 2026-08-25 — it was carried inline in the code, inherited
from the parallel lego work where a dock genuinely shocked the model. It
does not shock the model here (the gate starts at 1e-4), so the bound was
MEASURED against this scale's own noise floor rather than assumed;
§8.1 of the pre-registration records the run and the three readings.

- **HARD** (candidate eliminated): construct failure, identity failure,
  sustained divergence (margin 0.05), dead gradient, NaN/Inf.
- **QUARANTINE** (excluded from ranked selection, NOT deleted, eligible
  for rescue): gate-delta shock, transient loss spike.
- **Rescue continuation** requires all four of the pre-registered
  `joint_recovery_1` conditions — no hard flag; loss excess closed to
  within 3x the spike bound; loss returned to its dock-time value; island
  alive (finite gradient in >= 90% of steps). Never loss alone.

### 4.6 The extreme-horizon stage (N3000) — what it is, when, and against what

Once per tour, a frozen, outcome-blind cohort of one event's N1000
survivors is probed at 3,000 steps, stratified over
`top_finite` / `middle_finite` / `bottom_finite` / `random_finite` — one
member per stratum, each carrying its inclusion probability. This is the
only evidence that short-horizon ranking transfers to a genuinely long
horizon.

**The recorded probability is the UNCONDITIONAL one.** The draw excludes
what earlier strata already took, so the cohort holds four distinct
candidates; the number written down is `1 / |band|` using the band's
ORIGINAL size. That is not an approximation — marginalising over the
anchor's pick gives exactly `1 / |band|` whether or not the anchor landed
inside the band. Recording the post-exclusion value would overstate the
weight of roughly a third of the cohort.

**The strata are BANDS of the N1000 ordering, and the anchor is drawn
first.** The three named bands are disjoint thirds — best, middle, worst —
and `random_finite` is uniform over the whole finite set. Two properties
are pinned because the first implementation got both wrong and neither
would have announced itself:

*Every band holds more than one candidate wherever the ordering allows it.*
Single-candidate pools make the recorded inclusion probability 1/1, so a
"draw" with nothing to choose between becomes a number a weighted estimator
will happily consume. Thirds give two candidates per band at the
pre-registered N1000 size of six, which is the smallest split that still
leaves a choice.

*`random_finite` is drawn BEFORE the bands take anything.* It is the
cohort's unbiased anchor, so it must be uniform over the whole set; drawn
last, after three picks had been removed, it would be uniform over the
remainder — a different population than its recorded probability claims.

The fourth stratum was originally named `finite_tail`, which described
nothing the other three did not, and was implemented as the same single
candidate as `bottom_finite`: four names over three populations. It is
`middle_finite` — the body of the ordering. Without it the cohort sees only
the extremes, and a rank correlation estimated from extremes alone is
inflated, which is precisely the question this stage exists to answer
honestly.

A band the ordering cannot fill is recorded as UNFILLED. It is never
refilled from the whole set under the old label: that would put a lie in
the stratum column, and the stratum column is the entire instrument.

**It is a FRESH probe, not a resumed one.** A member is docked and trained
for 3,000 steps from the base, exactly like every other rung. The original
parallel campaign instead RESUMED its N3000 run from the candidate's stored
N1000 probe checkpoint; that alternative is deliberately not taken here for
three reasons: every other horizon in this ladder is an independent probe
from the same base, so resuming would make N3000 the only horizon measured
on a different footing; resuming introduces a hidden dependency on exact
restoration of probe optimizer, RNG and data-order state, and a partial
restore would look correct while silently being a different run; and the
cost saving that motivated it is irrelevant under H1.

**Timing.** The stage runs inside its designated event, AFTER N1000 and
BEFORE the winner commits, so it is measured against the SAME base state as
every other probe in that event. The designated event index is drawn by a
seeded uniform draw at TOUR START — before any outcome exists — and written
into the tour row. Drawing it (rather than fixing it at the last event)
means that across tours the extreme-horizon evidence lands at DIFFERENT
chain depths, which is the only way it ever covers more than one depth.

**It never participates in selection.** Its cohort deliberately contains
bottom-stratum members, so treating it as a ranking rung would let a
candidate that was chosen FOR being bad become the event's winner. The
winner is decided exclusively by the ranking rungs (§4.8).

**Two edge cases, pinned so they are not decided in the moment.**
If the designated event's winner is later ROLLED BACK, the stage's rows
stay valid and stay counted as that tour's extreme-horizon evidence: every
one of them was measured before the commit, against the base state the
event actually had, and the rollback changes nothing about them.
If the tour ENDS before reaching the designated event index — an early
exit, or a draw that landed late — the tour simply has no extreme-horizon
stage, the tour row records `extreme_horizon_stage = not_reached` with the
drawn index, and the stage is NOT relocated to another event. Relocating it
would make the stage's depth a function of how the tour ended, which is
exactly the outcome-dependent selection the seeded draw exists to avoid.

### 4.7 Diversity cap
At most 6 candidates sharing one attention signature may occupy a stratum,
so a single architecture family cannot consume the deep-label budget.

A candidate that WOULD have been promoted on rank but was displaced by the
cap is recorded as `diversity_cap_displaced` with the signature that
displaced it. Under H4 nothing is silently dropped, and "did not advance"
and "was capped out" are different facts with different meanings for any
later analysis of coverage.

### 4.8 The winner, and WHEN it commits
**The ranking rungs are N50, N125, N400 and N1000 — and only those.** The
winner is `top[0]` of the deepest completed RANKING rung. The
extreme-horizon stage (§4.6), the rescue lane, the reference lane and the
null canary are data-only: none of them can produce a winner, by
construction, because their membership is chosen for reasons other than
being good.

The winner commits through the existing controller with its commit gate and
rollback net intact. **The ladder does not exist to produce it.**

**Ordering: the ENTIRE ladder runs, THEN the winner commits.** Every probe
in one event — top, random, bottom, rescue, reference, the null canary,
N1000 and the extreme-horizon stage — is measured against ONE base state, which is what
makes rows within an event mutually comparable.

The alternative (commit early, then finish the non-winner strata against
an archived pre-commit snapshot) was examined by the council and rejected:
its only benefit is getting the chain moving sooner, which is a TIME
argument, and there is no time budget here (H1); and it would first have to
prove that a restored snapshot is not merely byte-equal but SEMANTICALLY
equal. If that equivalence is ever demonstrated, the variant may be
adopted later as a pure throughput optimization with an audit-only
`probed_against_archive` flag that is never a predictor input.

### 4.9 The reference lane, and the instrument canary

The chain gets deeper at every event, so a drop measured at event 14 is not
on the same scale as one measured at event 1. Three constant probes make
that drift MEASURABLE instead of merely modelled.

**(a) The fixed reference block.** ONE architecture, byte-identical spec,
probed at every event of every tour through N50/N125/N400.

*Selection is pre-registration, not a Phase-D afterthought.* It is chosen
at Phase A, BEFORE any data exists, from the generator's own distribution:
a median-complexity block (depth 2) whose components are all
well-represented in the pool, drawn by a recorded seed and then FROZEN by
spec hash in the protocol. It is never re-chosen inside a campaign; if
Phase D shows it unfit (below), the campaign restarts its reference series
rather than silently swapping rulers.

**(b) The previous event's winner, re-instantiated.** This is a probe of an
ARCHITECTURE, not of a weight set. Once the winner has committed, its
trained weights are part of the base; docking those same weights again
would measure "what happens when you add a second, already-trained copy of
a block the base already has" — a different question entirely, and not the
one the reference lane asks.

So the rule is explicit: **the previous winner is re-probed as a
spec-identical, FRESHLY INITIALIZED candidate**, through the same
identity-preserving dock and the same horizons as any other candidate. It
answers "this exact architecture scored X at depth d; what does it score at
depth d+1?" — a moving ruler tied to the chain's own history, complementing
the fixed one. Its rows carry `reference_kind = prior_winner_respawn` and
the source event index, so nobody can mistake them for the committed block.

**(c) The null canary — an instrument check, not a control arm.** A
candidate that cannot change anything is docked and probed at N50 every
event. Its measured drop must be **EXACTLY zero**, because nothing
trainable exists.

Its construction is pinned, because the obvious version is impossible: a
zero-layer block cannot be expressed (the spec type rejects it). The canary
is instead a ONE-layer block whose parameters all carry
`requires_grad=False` with a static gate, wrapped so that the gate is a
buffer rather than a parameter and set to zero. At zero the wrapper
short-circuits its forward to the base branch, so the added branch is never
evaluated; the probe's island-parameter filter returns an empty list, so
the optimizer receives no candidate parameters; and the grown loss series
is therefore identical to the base loss series element by element. The
recipe builds this wrapper itself inside its own event, exactly as it docks
every other candidate — the production commit path is never involved,
because the canary is never committed. If it is not zero, something
is wrong with the CRN alignment, the base-series computation, the sign
convention or the drop math — and the run halts loudly rather than
producing a campaign's worth of quietly wrong labels.

This is NOT the growth-versus-no-growth control arm that H7 rejects. That
arm asks a scientific question the project treats as already answered. This
asks an engineering question: *is the measuring instrument reading zero on
a zero input?* It costs 50 forward passes per event.

Each candidate row also carries an AUDIT-ONLY `depth_normalized_drop_at_N50`
(this event's drop divided by the fixed reference block's drop at the same
event), recorded for normalization studies, never used to rank, never
replacing the raw drop.

Open verification (Phase D): the fixed reference block must be shown to be
depth- and capacity-invariant enough to serve as a ruler. If its own
behaviour drifts more than the effect it is meant to measure, it is a
thermometer with a moving scale and must be re-chosen — with the reference
series restarted, not spliced.

### 4.10 What happens when the winner is rolled back

The commit gate can reject the winner (validation regression). The data
semantics are pre-registered, because an undefined answer here would
corrupt both the dataset and the tour accounting:

- **The event's campaign data is fully VALID and is kept.** Every probe in
  it ran against the pre-commit base and is unaffected by what happened
  afterwards. Nothing is discarded.
- **The rollback is itself a label.** The winner's row records
  `commit_outcome = rolled_back` with the gate's measured margin. A block
  that wins a probe ladder and then fails the real commit gate is one of
  the most informative rows the factory can produce.
- **It does not count toward the tour's 15.** The governor counts committed
  growths only.
- **The chain resumes training from the restored pre-commit state.** No
  immediate re-campaign is forced: the stall&grow rule owns the decision
  and will fire again on its own merits. The next event draws a different
  candidate pool by construction (the generator seed includes the event
  index), so it is not a repeat of the same draw.
- **Loop guard.** If a pre-registered number of CONSECUTIVE events roll
  back (default 3), the tour seals with `stop_reason = rollback_loop`.
  Repeated rollback means the chain is in a state where nothing admissible
  helps, and burning further events on it produces near-duplicate data.

### 4.11 What `inclusion_probability` means, per lane — and what it is for

The ledger records an inclusion probability on every promotion decision.
That field is only meaningful if the thing it is a probability OF is
declared, so both are pinned here.

**The estimand.** The population of interest is *the blocks this generator
produces at a given chain state* — concretely, for a stated horizon and a
stated chain depth, the distribution of that horizon's measured outcomes
over candidates drawn from the generator and surviving the health gate at
the previous horizon. Every population statement must name its horizon and
its depth stratum; "blocks are like X" without those two qualifiers is not
a claim this dataset can support.

**Per lane, pinned:**

| lane | probability | origin tag |
|---|---|---|
| the N50 screen (a CENSUS) | **1.0**, and legitimately so | `census_all_candidates` |
| `outcome_blind_random` | quota / eligible pool at that horizon — a genuine sampling probability | `quota_over_eligible_pool` |
| `top`, `bottom` | **null**, NOT 1.0 | `deterministic_rank_selection` |
| `quarantine_rescue` | quota / quarantined pool | `quota_over_quarantine_pool` |
| extreme-horizon cohort | quota / stratum size within that cohort | `frozen_stratum_design` |
| `reference`, null canary | **null** | `fixed_by_protocol` |

Recording 1.0 for a deterministically chosen candidate would be a lie
dressed as data: it would let a downstream weighted estimator silently
treat a purposive case-control arm as a probability sample. A null with an
origin tag makes the impossibility explicit at the point of use.

**The screen is the one place 1.0 is the truth, and recording null there
was the original error.** At N50 nothing is selected: every candidate the
generator produced is measured. Membership is certain BY CONSTRUCTION
rather than by anyone's choice — the exact opposite of the purposive cut
the rule guards against. The ORIGIN TAG, not the lane, is what tells the
two apart, which is why the tag is checked alongside the value rather than
derived from the lane.

Recording null at the screen looked conservative and was destructive: null
propagates through the cumulative product below, so every candidate sampled
at a later rung inherited a null cumulative and the unbiased lane — the only
lane that may carry a population claim at all — could weight nothing. A
stage that includes everyone contributes a factor of exactly one.

A census also SUPPORTS a population claim, and the strongest kind: at the
screen there is no sampling error to carry. The claim is refused only where
the row's origin is a rank cut, never merely because the lane column reads
`top`.

**Staged promotions compound.** A candidate at N400 was already sampled
into N125. Its per-stage probability is therefore not its overall one, so
each row carries BOTH: the probability at that stage, and the cumulative
product along its promotion chain. Only the cumulative value may be used to
weight; the per-stage value exists for auditing the draw itself.

**This is why H5 exists.** Population claims come from the unbiased lane
alone; the deterministic lanes are legitimate for conditional and
discriminative work and illegitimate for weighting. §16.1 states the
inference rule; this section states the field semantics it relies on.

### 4.12 Fail-loud validation after every event

An event is validated before its rows are accepted. The validator RAISES
unless all of these hold:

- at least one candidate was actually probed, and no preset-rotation
  fallback was used (two independent checks for the same failure, because
  a silent rotation fallback is a defect this project has already been
  bitten by);
- an event summary row exists and a winner was declared by the ranking
  rungs;
- every planned ranking rung was ATTEMPTED, and each one either executed or
  recorded an explicit shortfall because its eligible pool was empty. Under
  H1 a ladder truncated for any OTHER reason is not a budget outcome, it is
  a bug;
- the null canary read exactly zero (§4.9c);
- every recorded inclusion probability matches its lane's pinned form
  (§4.11): a deterministic lane must carry null, never 1.0;
- attempt stamps are internally consistent, and any multi-attempt cell is
  REPORTED rather than quietly deduplicated;
- every promoted candidate carries a stratum, a reason and an inclusion
  probability, and every non-promoted health-passed candidate carries an
  attrition or displacement reason (H4).

Degraded conditions that are NOT failures — a short pool, a stratum
shortfall, a rollback — are recorded with flags and continue. The
distinction is deliberate: a fact about the run is data; an inconsistency
in the record is a bug.

**How a fail-loud actually stops the run.** An exception raised inside the
recipe's own call is CAUGHT by the growth controller and converted into a
rollback — so a naive raise would be silently downgraded to "that event
rolled back", which is exactly the quiet failure this plan exists to
prevent. Therefore an integrity failure FIRST writes a halt marker and
touches the stop sentinel, and only THEN raises: the controller handles the
exception as it always does, and the run stops at the next round boundary
with an unambiguous reason on disk.

---

## 5. Recorded labels (the catalog — no target is committed yet)

Everything below is RECORDED. Which of these ever becomes a prediction
target is a separate, later decision made with the data in hand (Phase F).
Each field carries two stamps: the earliest stage whose features may serve
as INPUT for it, and the stage at which it is MEASURED. A model trained for
one stage fails validation if a later-stage field appears in its matrix.

### 5.A Quality
Loss improvement at N50 / N125 / N400 / N1000, and late loss slope at N125
and N400 — six probe-time labels.

The historical catalog carried a seventh, "long-horizon validation
improvement after integration". In this line that quantity is measured on
the serial chain itself and is recorded ONCE, under §5.G, as the realized
validation gain across the committed block's segment boundary. It is named
in one place only, so no analysis can accidentally treat the same
measurement as two independent labels.

### 5.B Retention
Fixed-anchor mean and worst loss delta, plus the fraction of anchors
improved, at EVERY horizon a candidate reaches — N50, N125, N400, N1000 and
the extreme-horizon stage. (The historical catalog stopped at N400 because
its deeper tiers were one candidate wide; here they are not.) A positive
delta means the grown candidate is WORSE than the frozen base on the
control set. Monitoring only: anchors never gate a decision.

### 5.C Stability (4)
Max loss spike; steps to recover the dock-time loss; dead-gradient
probability; divergence probability.

### 5.D Cost and efficiency (extended — see §6 for what must be built)
Existing: step time, peak reserved memory, optimizer-state bytes.

Added by this line, because the current set cannot distinguish two blocks
with equal loss and wildly different real cost:

- **`flops_per_token`** — computed ANALYTICALLY from the spec (dim,
  seq_len, ffn multiplier, attention family). It needs no measurement,
  which makes it the only cost signal available at PROPOSAL stage, before
  a single step is spent.
- **`state_bytes_per_token`** and **`kv_growth_class`** (constant versus
  linear in context) — also analytic. The generator mixes softmax
  attention, mamba/mamba2/mamba3, gated delta, differential, sparse and
  others; at serving time a constant-state block and a linearly-growing
  KV block differ enormously, and today that difference is INVISIBLE in
  our data.
- **`throughput_tokens_per_second`** and **`step_time_std`** — real speed
  and its stability (the latter catches recompiling or unstable kernels).
- **`forward_only_latency`** — inference cost, which is not training cost.
- Memory decomposition: parameter bytes, optimizer-state bytes, and
  **activation bytes** (peak minus the other two), instead of one opaque
  peak number.

### 5.E Mechanism — gradient, optimizer, gate
Because loss stops explaining learning once the chain is deep, the
mechanism is recorded directly:

- island gradient RMS median, alive ratio, per-layer imbalance
  (coefficient of variation), and **dead-layer count** — which gene is
  receiving no signal at all;
- optimizer relative distance (median and slope) — how far the optimizer
  actually travelled for the loss it bought — and the update-to-weight
  ratio;
- island weight-norm growth over the probe;
- gate trajectory summary and boundary-hit fraction;
- **block effect on the representation**: cosine similarity and relative
  residual norm between the block's input and output, plus the effective
  rank of its output. Together with the gate value these answer "is this
  block actually transforming anything, or is it a decorated pass-through?"

### 5.F Capability
The repository already has a capability harness (`scripts/eval_probes.py`)
and, closer to what this line needs, a working in-memory scorer used by an
earlier experiment: a small class that takes a batch of texts and returns
length-normalized log-probabilities from the LIVE network under no-grad.
That scorer is the one to copy, because it scores the network in memory
rather than a checkpoint on disk. Six minimal-pair sets, no training at
all — forward passes only. The corpus is bilingual (EN + TR), and the sets split
along that line, so this axis is also a per-language axis.

- the four small Turkish sets (93 pairs total) are scored for EVERY
  candidate at N125 and deeper — the cost is a couple of forward batches;
- the two large sets (blimp 1340 + turblimp 800) are scored for the deep
  cohort at N400 and N1000.

Each set reports accuracy, its own chance baseline, and the delta against
the frozen base.

**Power, stated up front.** The individual Turkish sets are TOO SMALL to be
labels on their own: at 20-28 pairs the standard error near chance is
roughly 0.10, i.e. a two-sigma band of about +/-20 accuracy points. They are
recorded as DIAGNOSTICS. The primary Turkish signal is the POOLED score
over all four sets (93 pairs, standard error ~0.05), and even that is only
usable as a trend across many events, never as a single-candidate verdict.
`blimp` (1340) and `turblimp` (800) are adequately powered for
single-measurement use. Every capability field carries its own n and
standard error so no downstream analysis can forget this. This is the only recorded family that evaluates the model's
OUTPUT independently of the training objective: a block can lower loss
without moving grammar accuracy at all, or the reverse, and no loss-derived
number can tell those apart.

### 5.G Serial-only labels

Both computations are pinned here, because "realized gain" is the kind of
phrase that quietly becomes three different numbers in three modules.

- **segment persistence** = the COUNT OF ROUNDS carried by the segment
  whose index is one greater than the segment in which this block
  committed, taken from the round rows (segment index advances on commit
  only and does not reset on rollback). Right-censored for the last
  committed block of a tour, with the partial count recorded (§10).
- **realized validation gain** = `val_loss` of the LAST round row of the
  committing segment, minus `val_loss` of the FIRST round row of the next
  segment. Positive means the chain improved across the boundary. This is
  the same boundary-pair definition the existing campaign helper already
  computes, so the two cannot drift apart. It is also the home of the
  historical catalog's "long-horizon validation improvement" (§5.A),
  recorded here once and only here. Null while the next segment does not
  exist yet; never imputed.
- chain-depth context at the moment of measurement.

These have no counterpart in the parallel campaign and are arguably the
most honest available measures of "was this a good thing to add".

### 5.H Leakage and identity discipline
Identity and selection fields (candidate id, hashes, seeds, chain index,
selection reason, predicted rank, audit membership) are recorded but are
predictor-INELIGIBLE. Raw per-step series are stored for offline rebuilds
and are never flattened index-by-index into a feature matrix.

Ineligibility covers OUTCOME as well as identity. A field that reveals what
happened to a candidate after the horizon being predicted teaches the
predictor to read the answer instead of measuring the candidate, and the
resulting model scores well offline and is worthless at the growth moment.
The ineligible set therefore also contains: whether the candidate was
committed, whether it won its event, its membership in any stratum or
cohort, every §5.G serial label, and every late label backfilled onto an
already-written row.

Ineligibility is MECHANICAL, not a convention: the set lives in one
declared tuple, the row carries it, and the feature matrix drops those
paths by construction. A reviewer must be able to check the rule by reading
one list, not by auditing every consumer.

---

## 6. Measurement work that is a PRECONDITION

The current serial probe emits exactly 17 telemetry keys. Measured on the
live scale-0.5 run (300 candidate rows): of 112 predictor-eligible fields,
28 vary, 46 are constant and 38 are permanently NULL. Everything in §5.D,
§5.E and §5.F therefore has to be built BEFORE collection starts —
deferring it would gut the plan.

**The `today` column is a snapshot taken 2026-08-26, not a live status.**
It is kept as written because it is the evidence for why each row is
required; a column edited as work lands stops being evidence and becomes a
progress bar. What has landed since, and where each is now governed:
per-layer gradient, optimizer distance and LR series, step outcome truth,
pre-clip norm and clip flags, pre-projection gate, weight and update
dynamics, observer-free step time (§6, §2.5); per-pair capability records
(§6.2); activation samples (§6.3); probe window identity (§6.1, §9.7);
identity deviation (§5.C); memory decomposition and the four-point trace
(§6.4); the growth moment (§6.5); the rounds stream (§6.6). Every row of the
table above now has a section that governs it. What remains is not capture
but WIRING: the modules that must produce these records — `admission`,
`round_loop`, the composition root — are on the line's own unwritten list,
and until they run the families they feed report themselves unmeasured.

| item | today | required | cost |
|---|---|---|---|
| per-layer island gradient series | one aggregate RMS | per-layer series per step | NOT free: needs a patched per-step callback in our probe copy. One reduction plus one host sync per layer per step |
| optimizer relative-distance series | absent during probes | per-step series | the optimizer exposes a `state_metrics()` accessor whose docstring warns against per-step use; measured cost is ~10 microseconds per call, roughly 6 seconds across a whole tour. Bounded, not free |
| optimizer LR series | absent, and the obvious source is WRONG | per-step series read from the optimizer, not from the hook | the progress hook's `lr` is `0.0` for the whole segment on the schedule-free path (the loop skips the LR clobber when `schedule is None`), so recording it would store a confident zero while a non-zero eta is applied. The correct source is the optimizer's own `state_metrics()["current_lr"]`, documented as the eta ACTUALLY applied this step. Bounded, not free: one host sync per call, folded into the relative-distance call already made |
| step outcome truth | a bare `0.0` on four abort paths | per-step outcome: stepped or not, token count, finite flag, abort reason | §2.5 exception E1. Free: the values already exist inside the step; only the reporting is missing |
| pre-clip gradient norm and clip event | computed, then discarded | per-step norm, clipped flag, finite flag | §2.5 exception E2/E3. Free: the guard already computes the norm. Note the guard currently RETURNS `max_norm` when it clips, so the true value must be recorded inside the guard, not inferred from its return value |
| gate value before projection | only the post-projection value is observable | both values, per step | §2.5 exception E4. One scalar read, taken only when an observer is attached, so production segments keep the loop's single-sync-per-window budget |
| island weight norm, update norm, update-to-weight | promised in §5.E, measured nowhere | per-step series | the callback holds the live island parameters; the update norm needs it to keep its own copy of the previous step's weights. The island is small by construction |
| step time free of observer cost | wall clock between callbacks, so it CHARGES the candidate for the previous callback's own reductions and syncs | pure step time plus a separate observer-cost series | free, and it removes a bias correlated with depth — the very structure being ranked |
| per-pair capability records | computed, then collapsed into a correct/scored counter | both sentence log-probs, margin, token counts, drop reason, per pair | free: every number already exists at the moment it is discarded |
| representation activation samples | two matrices reduced to five scalars, matrices dropped | the small sample kept verbatim in the side-file store | the sample is already materialized; storing it is what makes every future spectral, sparsity, moment and outlier feature derivable offline |
| probe window identity | starts drawn, used, and dropped; a seed is the only record | window starts, batch and micro-batch geometry, corpus and tokenizer hashes | free. A seed alone stops being sufficient the moment the RNG path or the region arithmetic changes, and nothing stored would detect it |
| identity preservation | a boolean | max and mean output deviation, relative deviation, tolerance | free: the deviation is computed to produce the boolean, then thrown away. A candidate at the tolerance edge and one at exactly zero currently look identical |
| chain context history | scalars and counters only | the pre-growth train and validation trajectories, the trigger's own input window, optimizer saturation at the growth moment | free: read from live objects the resolver already holds references to |
| post-commit round stream | two derived outcome scalars, unwired | the raw per-round train/val/trigger/gate stream after the commit | without the raw stream no alternative future horizon can ever be defined; the label set would freeze at collection time instead of at analysis time |
| memory decomposition | one opaque peak | parameter, optimizer-state and activation bytes; allocator snapshots before dock, after dock, at peak, after restore | free reads, and recoverable only at collection time |
| gate value series | one scalar at dock time | per-step series | one scalar read per step from the wrapper's mask |
| step time, throughput, step-time std | `None` by design | derived from the probe's own clock | free |
| optimizer-state bytes | never measured | read from optimizer state | free |
| trainable-param count in the cost dict | in metadata, absent where the feature math reads it | injected | free |
| VRAM scoping and units | one event-global peak, in bytes but declared in gigabytes | per-candidate scope (or event-scoped and MARKED so), converted | free |
| flops/token, state bytes/token, KV growth class | absent | analytic from the spec | free |
| activation memory | absent | peak minus parameter and optimizer bytes | free |
| forward-only latency | absent | a few timed forward passes | seconds per candidate |
| block input/output change, effective rank | absent | forward-only on a small activation sample | seconds per candidate |
| anchor retention suite | absent in the serial engine | 8 fixed batches per candidate per horizon | seconds per candidate |
| capability minimal pairs | absent in the serial engine | small sets at N125+, large sets at N400+ | ~1 s and ~10 s per candidate |

All of this lives in this line's own probe runner and row builder. The one
exception is §2.5's four engine-side quantities, which cannot be observed
from here at all and which the named exception covers; everything else is
built in this line and nothing else reaches upstream. The per-step series
are the one item that is real work rather than a read: the library's train loop exposes a per-step progress hook but
does not capture these quantities, so this line's probe runner installs its
own callback on that hook. Measured against a
four-hour event, the entire added measurement load is on the order of ten
to fifteen minutes of compute — which is why H6 says collect everything.

### 6.1 The raw-record contract

H6 says collect the maximum. This section says what "maximum" means, because
the word has a failure mode: maximum FILE SIZE is not maximum information,
and a probe slowed down by its own instruments is a different experiment
from the one the row claims to describe.

> **Maximum means: the maximum of information that cannot be reproduced
> later, stored without perturbing the measurement.**

Five rules follow, and they bind every measurement family in §5.

**R1 — Field roles.** Every field declares exactly one role: `raw`,
`derived`, `label`, or `audit`. Only `raw` is a collection obligation.
`derived` is regenerated offline from `raw` and is therefore never a reason
to re-run a probe — which is what lets the feature set stay an open question
until the data is in hand, as §1 requires.

**R2 — Presence semantics, extended down to the field.** The line already
has the right vocabulary: `MeasurementStatus` with `MEASURED`,
`NOT_SCHEDULED` and `NOT_MEASURABLE`, and §9.4 of the pre-registration
already pins which one wins. Today it applies per measurement FAMILY. It now
applies per FIELD and per STEP. No bare `NaN` and no substituted `0.0`
anywhere: a value that was not measured says so and says why. This is the
rule that makes a discarded training step legible instead of laundering it
into a loss of zero — the single most dangerous defect this section closes,
because a candidate that poisons every window would otherwise present as the
best candidate in the pool.

**R3 — Alignment.** Every step-aligned series carries one entry per step,
every series in a row shares one length, and that length reconciles with
`steps_requested` and `probe_status`. A reader joining step 40 of one series
to step 39 of another produces plausible, wrong features, which is worse
than a missing series.

**R4 — Stage discipline.** Every field carries `measured_at_stage` and
`eligible_from_stage`, validated against the `Horizon` rungs. A quantity
measured at N1000 can never enter an N50 feature. Without this the short
probe appears to predict the deep outcome because it was quietly handed it.

**R5 — Sparse capture is scheduled, never opportunistic.** Cheap summaries
and sketches are taken on EVERY step of EVERY probe at EVERY horizon — that
is what the per-step series are, and nothing here reduces them. Expensive
full pictures (activation samples, weight and gradient direction sketches,
token-level diagnostics) are taken on a PRE-REGISTERED step schedule inside
the probe, identical for every candidate at every horizon, regardless of how
that candidate is performing. Telemetry that opens up only for promising
candidates manufactures outcome-dependent missingness, which is
indistinguishable in the data from a real effect.

**Out of scope, recorded so it is not reintroduced:** full vocabulary logits
per step; full gradient, activation, attention or SSM state per step; a
synchronizing profiler or a full-model `state_metrics()` sweep every step;
anything that reads optimizer privates or patches the step loop; and any
intermediate evaluation that does not restore model mode, RNG and sampler
state. Each of these buys a marginal signal at the cost of changing the
measurement, and H6 does not ask for that trade.

### 6.2 The side-file store

Small scalars and short series stay in the JSONL row. Everything large is
content-addressed in a companion store under `runs/scale1_line_store/`, and
the row references it by hash. Every entry carries its hash, shape, dtype and
schema id, so a stored tensor stays readable without the code that wrote it.

| entry | cadence | note |
|---|---|---|
| initial and final island weights | per candidate per horizon | island only |
| final optimizer `state_dict` | per candidate per horizon | the probe optimizer holds island parameters only, so this is bounded |
| initial and final RNG states | per candidate per horizon | tiny, and it is the evidence that a replay is a replay |
| representation activation input/output samples | R5 schedule | with sample ids, shape and dtype |
| weight and gradient direction sketches | R5 schedule | sketches, not full tensors |
| token-level diagnostics on a fixed batch — target NLL, rank, entropy, top-k margin | R5 schedule | the batch is fixed and pre-registered, identical for every candidate |
| sparse weight and gate snapshots of committed blocks | per round after a commit | needs the round loop |
| per-pair capability records of the LARGE sets (`blimp`, `turblimp`) | per candidate per horizon from N400 | thousands of pairs; see below |

Where the per-pair capability records live is decided HERE rather than in
code, because the two halves of that family differ by three orders of
magnitude and a single rule would be wrong for one of them:

- the four small Turkish sets stay **in the row**. They are small enough to
  read without tooling, and they are the pooled signal §5.F names as primary;
- `blimp` and `turblimp` go **in the store**, referenced by hash.

What is NOT acceptable for either is the current behaviour: both sentence
log-probabilities, the margin and the drop reason are computed for every pair
and then collapsed into a correct/scored counter. Margin distribution,
per-pair movement and calibration are all derivable from numbers that already
exist at the moment they are discarded, which makes this the cheapest
unclaimed measurement in the whole line.

The base model is NEVER copied per candidate: it is referenced by a shared
checkpoint hash. This is what separates the store from the whole-model
candidate checkpoints §11 rejected — those were 75–90 MB each and duplicated
a base that never changed.

### 6.3 The activation-sample capture — geometry, input, encoding, cost

§6.1 says the representation family's two activation matrices must survive
collection. §9.6 of the pre-registration says WHEN they are taken. Four things
neither of them pins are pinned here, before the code exists, for the reason
§9 gives about thresholds: a capture geometry that lives only in code can be
shrunk after the data is seen, and shrinking it looks like a run that
completed.

**The input is the fixed diagnostic batch, not the training batch.** §9.6
attaches the diagnostic batch to the token-level metrics by name; it governs
the activation samples too. A sample read on whatever text the step happened
to draw would move for two reasons at once — the block changed, and its input
changed — and no offline analysis can separate them afterwards. One fixed
batch across every capture point and every candidate makes the sample series
a reading of the block alone.

**Step 0 is post-dock, pre-first-update.** It is the freshly docked block,
before any gradient has touched it, and it is the baseline every later point
is a displacement from. It cannot come from the per-step callback, which by
construction fires after a step; the runner takes it directly. When the final
step is itself a power of two the two schedule entries collapse to one
capture, not two.

**Sample geometry: 256 token positions × the block's output width, float32.**
256 rather than a smaller number because the effective rank of a `dim`-wide
output cannot be estimated from fewer than `dim` rows without capping the
statistic at the sample size — at scale_1 that is 192, and a 128-row sample
would report a bounded rank as though it were a measured one. The knob that
moves if the cost is unacceptable is this number, never the schedule: a
schedule that varies is a schedule that can vary by outcome.

**Encoding: raw float32, base64, inside the JSON envelope.** The store's
JSON-not-torch argument (§6.2) is about a reader ten months from now, and
base64 keeps it — `base64` and `struct` are standard library, no numpy, no
torch. What it does not keep is the bloat: measured on a 256×192 float32
sample, nested JSON lists compress to 443 KB while base64 compresses to
196 KB, because a float printed as text costs three times the four bytes it
is. The store therefore carries a declared binary payload path alongside the
JSON one, and the entry says which it is in its `dtype`.

That ratio is a property of the regime, not a law, and it is written down
here because the test that guards it had to learn the difference: a
degenerate matrix — sixty-four copies of one arithmetic sequence — compresses
BETTER as text than as packed floats, because zlib finds the repetition and
cannot find it in the float bytes. Real activation samples are not degenerate,
which is why the measurement above was taken on a random-normal sample of the
real shape; the fully-identical case is handled a level up, by
content-addressing, which stores one copy rather than compressing two.

**The family's three scalars are read off the final capture's own matrices.**
Not off a fresh forward pass taken a moment later. With a deterministic
sampler the two are the same bytes, so this costs nothing and buys an auditor
invariant: the cosine, the residual norm and the effective rank a row carries
can be recomputed from the entries that same row points at. A number that can
be checked is different in kind from a number that has to be trusted. When
every capture point failed there is nothing to read off, and only then does
the family take a reading of its own.

**Measured cost, stated rather than discovered later.** 196 KB per matrix,
two matrices per capture point. Capture points per horizon are 8 at N50, 9 at
N125, 11 at N400, 12 at N1000 and 14 at N3000. Against §1's quotas that is
1422 points per event, ≈ 557 MB, so **≈ 5.6 GB per tour** plus 22 MB for the
one extreme-horizon stage. The real figure will be lower and the reason is
structural rather than hopeful: the block's input is a function of the frozen
base and a fixed batch, so for a candidate docked above everything its input
depends on, every candidate at an event produces the SAME input matrix and
content-addressing stores it once. That is a property to verify in the data,
not to assume — the upper bound above is the number this line is committing
to carry.


---

### 6.4 The memory trace — four points, and what each one answers

One opaque peak was already split into parameters, optimizer state and the
activation residual. That split says what the memory was made of. It does not
say WHEN it was held, and the four moments below answer four different
questions that the peak alone cannot separate.

    before_dock:    taken after the snapshot is captured and immediately
                    before the candidate is docked. The chain alone. The
                    snapshot's own copies are on THIS side of the line, so a
                    candidate is not billed for the instrument that made it
                    safe to probe -- the same rule section 6.3 applies to
                    step time.
    after_dock:     immediately after docking. Subtracting the point above
                    gives the cost of HOLDING this candidate, before a single
                    step has run.
    peak:           the high-water mark across the probe. The cost of RUNNING
                    it, which is a different number from holding it and the
                    only one a naive reading collects.
    after_restore:  in the `finally`, after the base has been put back.

The fourth point exists for one reason: `leak_bytes = after_restore -
before_dock` is the only measurement in the line that can notice a probe
which does not give the memory back. A leaking probe corrupts every event
after it, slowly, and today nothing would see it -- the next candidate simply
starts higher and looks more expensive than it is. A nonzero leak is
**flagged**, in the row and in the integrity report, and does not halt the
run: halts are pre-registered, and inventing one here would be a threshold
that lives in code.

**The peak is reset once per probe, by the reader, at probe start.** This is
a contract on the reader and not a suggestion. A `max_memory_allocated()`
read with no reset is monotonic over the whole PROCESS, so every candidate
after the event's biggest one reports that candidate's peak: the field is
filled, the number is wrong, and the row validates. The reset is at the probe
boundary rather than mid-run precisely so it cannot corrupt anything else --
a per-step peak would need a reset every step, which mutates allocator state
inside the segment being measured.

Per-step, ONE memory series is recorded beside the other twenty: currently
allocated bytes. It is a counter read -- no host synchronisation, no state
mutated -- and it shows where in the probe the memory went, which the
probe-level peak cannot. Per-step PEAK is deliberately not recorded, for the
reset reason above. An absent reader yields a non-finite value, never a zero:
a zero there would read as a probe that used no memory.

Each point carries its own status and reason, like a section 6.3 capture
point. A candidate that never constructed has `before_dock` and nothing after
it, and says why -- the family is not voided by the points that could not
exist.


### 6.5 What the growth moment has to leave behind

The chain context records where in the chain's life a candidate was tried:
counters, a parameter count, the last validation loss. It cannot answer the
question an analyst will actually ask, which is **what learning regime was
this candidate tried in**. A candidate docked onto a chain that had been flat
for twelve windows is not the same experiment as one docked onto a chain
still improving, and today the two rows are indistinguishable.

Three things are recorded at the growth moment. The boundary is the growth
moment itself: what happens AFTER the commit is §5.G's business, and keeping
that sentence here is what stops the two from bleeding together.

**1. The trigger's own input window, not its verdict.** The event row today
carries `{"rule": "stall_and_grow", "windows": 3}` — the name of the rule and
a constant from the pre-registration. That is identical on every event of
every tour and contains no measurement. What must be recorded is what the
rule CONSUMED and what it COMPUTED: the per-window drop series it read, the
confirmed reference it compared against, the ratio it produced, the gradient
statistics and the floor they were tested against, each sub-verdict
separately, and the final decision. The statistic is then derivable from the
inputs, which is the §6.1 rule applied to a decision instead of to a tensor.

**The observation is emitted by whatever makes the decision.** Not
reconstructed alongside it. A reconstruction can drift from the decision path
and then the row records a decision that did not happen, which is worse than
recording nothing — the reader has no way to tell.

**§8.1's rule, written out.** The pre-registration cites `K=3`, `ratio 0.10`,
`gradient floor ratio 0.01`, `minimum 4 windows per segment`, `20-window
no-reference grace`, `2-window reference confirmation` — six constants and no
statement of what they are ratios OF. Constants without semantics are not a
pre-registration; they are a rule that can still be chosen after the data is
seen. The semantics below are read off the earlier tournament's documented
trigger, which is where these six numbers came from. It is read as EVIDENCE
under H10a: this line writes its own `admission` module and proves the match
by test, never by import or copy.

    stalled window:      a CONFIRMED positive reference drop exists, and
                         this window's drop divided by it is below 0.10.
                         A non-positive drop is the strongest stall evidence
                         there is, never a refusal to fire.
    confirmed reference: the segment opens with the mean of its first
                         smoothing windows' drops. A RAISE is accepted only
                         after 2 consecutive windows show it, so one lucky
                         window cannot inflate the denominator and trivialise
                         the ratio.
    healthy gradient:    a measurable island gradient at or above 1% of this
                         segment's own gradient-RMS peak, with at least one
                         live block. Relative, because an absolute floor sat
                         orders of magnitude below the measured band and
                         could never fire.
    the verdict:         the last K=3 (stalled, healthy) observations decide.
                         Three stalled-and-healthy means GROW; three
                         stalled-and-unhealthy is HOLD evidence, and the same
                         K on both sides deliberately -- an asymmetry there
                         was a measured race in the earlier campaign. Mixed
                         evidence waits, because acting destructively on
                         oscillating evidence is the one failure worse than
                         waiting.
    no-reference grace:  if no positive confirmed reference appears within 20
                         evaluated windows, stall is forced true and the fire
                         is marked as having come through the grace path. A
                         fire that reached the row through grace must be
                         distinguishable from one that did not.

**2. The pre-growth trajectories, verbatim.** The train and validation loss
series of the CURRENT SEGMENT — since the last commit, which is the boundary
§8.1 already uses when it says "minimum 4 windows per segment". Not a summary
of them: the shape of the approach to a plateau is exactly the thing a
summary destroys.

**3. The optimizer at the growth moment.** Per-layer moment summaries read
once at event open, not an invented "saturation" scalar. Saturation is not a
defined quantity in this line and inventing one here would be a threshold
living in code, decided before anyone has seen what the moments look like.
Store the readings; let the statistic be chosen when there is data to choose
it against.

**Where they live.** All three are per-EVENT, not per-candidate: the hundred
candidates of one event share one chain history, one trigger window and one
optimizer state. So they are stored ONCE per event in the §6.2 store, and
every CANDIDATE row of that event carries the same references — the same
economy the base gets from being referenced by checkpoint hash rather than
copied. No geometry compromise is needed here and none is made.

The references are on the candidate rows and not only on the event's opening
row, deliberately. A row that can only reach its own growth context by
joining an event log is a row whose context an offline reader has to
reconstruct, and a reconstruction is a step where it can go missing. It is
also predictor-eligible, which the lane and stratum fields of §5.H are not:
the growth moment is fixed before any candidate is probed, so it cannot carry
the outcome back into the features. It is identical across the candidates of
one event, so it discriminates nothing WITHIN an event — it is event-level
context, and that is exactly what "what regime was this tried in" means.

**Cadence travels with every series here.** Validation is not evaluated every
step and rounds are not steps, so each trajectory carries its own index list.
A series whose cadence is left to the writer is a series that has to be
paired by guess later, which is the same defect as an unpairable validation
curve — named once, then allowed back in through the other series.


### 6.6 The rounds stream — the record §5.G reads and nobody writes

`late_labels` already derives both serial labels from `round_rows`. It reads
three fields out of them: `segment_index`, `round_index` and `val_loss`.
Nothing produces those rows, and that is the smaller half of the problem. The
larger half is that if the first thing to produce them were written against
its only consumer, the round record would BE those three fields — and the
label set would then be frozen at collection time rather than at analysis
time, which is precisely what §5.G exists to avoid.

**One continuous stream, not a stream per commit.** The chain is serial, so
every round belongs to exactly one segment; a block committed at segment K has
its post-commit life recorded in the rounds whose `segment_index` exceeds K's.
One stream therefore serves every committed block's late labels at once. This
keeps §6.5's boundary intact rather than blurring it: §6.5 records the growth
MOMENT, §5.G CONSUMES this stream, and the stream itself is neither — it is
just the tour's round-by-round record of its own training.

This is a SIXTH stream. §9.7's table listed five and phase C says "all five
stream kinds"; both now say six.

**What one record carries.**

    identity:        round_index, segment_index, global_step, tokens
                     consumed. Every record carries its own indices, so
                     alignment holds by construction rather than by a
                     reader's reconstruction.
    training:        the round's train-window loss.
    validation:      val_loss AND the step it was evaluated at. Validation
                     does not run every round; a value with no evaluated-at
                     index cannot be paired with anything later, which is the
                     rule §6.5 already states for its trajectories.
    admission:       the round's own trigger evaluation, as the §6.5
                     `TriggerObservation` -- the SAME type, not a second one.
                     The rule is evaluated every round, and two shapes for one
                     reading is two schemas to keep in step forever.
    gates:           the gate value of every committed block, keyed by block.
                     A block whose gate decays toward zero over the rounds
                     after its commit has been rejected by the chain in a way
                     no label derived from validation loss can see.

**Home: a ledger stream, not the side-file store.** These records are small
and arrive one per round, which is what a JSONL ledger is for. The store
exists for things too large to sit in a line.

**Censoring is a property of the stream's end, and the derivation must say
so.** A block committed near the end of a tour has a following segment that
was cut short by the tour ending, not by the chain rejecting it. It is
recorded as censored-at-N and never as survived-N: those are opposite
findings, and a truncated stream that produced a survival label would state
the opposite of what happened.

**An invariant worth having: two paths to the same numbers.** §6.5's
`SegmentHistory` is emitted by the decider at event open. The same
trajectories are reconstructable from this stream by filtering on
`segment_index`. They are produced by different code at different times, so
when they disagree one of them is wrong — and without both, neither would
ever be checked.

**The comparison is over FINITE entries on both sides.** A diverged round
writes a NaN; the decider's history keeps it and the rebuild drops it, so an
unfiltered comparison would report a disagreement on a correct run. A gate
that cries wolf is a gate that gets loosened by hand, which is the failure
this line is least able to afford. The rule lives in one function that both
sides pass through rather than in two places that must remember it.

**The stream's ordering watermark is read from the FILE, not held in memory.**
This line is built around resume — attempt indices, torn tails — so a tour
restarted mid-way opens a fresh writer over an existing stream. A watermark
starting at nothing would let it append a round that comes before rounds
already on disk, which is the out-of-order pairing the ordering rule exists to
refuse, reopened by the one path most likely to take it.


### 6.7 The chunk journal — what §9.6 leaves open

§9.6 states the rule: each probe appends to a hashed, append-only chunk
journal as it runs, and the row seals those chunks by hash on completion. The
arithmetic behind it is the whole argument — an N3000 probe that dies at step
2900 loses 2900 steps of measurement that cost real GPU time and can never be
re-measured, because the candidate, the optimizer state and the corpus window
are gone with it. What §9.6 does not say is how often, what a chunk holds, or
who can read one afterwards. Those are pinned here.

**Chunk size: 50 steps, pre-registered.** 50 because it is the SHORTEST
horizon this line probes, so no probe is ever cut into pieces smaller than the
smallest thing the line measures. N50 is one chunk; N3000 is sixty. The last
chunk of a horizon that is not a multiple of 50 is short — N125 is 50, 50, 25
— and the seal includes it.

**The journal is a manifest; the bytes are in the store.** One append-only
ledger line per flush, carrying the probe's identity, the chunk index, the
step range and the digest. The payload itself goes to the §6.2 store, which
is where "hashed" comes from for free. Without the manifest, recovering the
chunks of a probe whose row was never written means walking the entire store;
with it, it means reading one file.

**A chunk carries its own identity.** An orphan chunk is the evidence of a
probe whose row does not exist, and one that cannot say whose it is cannot be
recovered. So the payload holds the candidate id, the horizon, the seed, the
chunk index and the step range beside the slices of the twenty-three series.

**The tail is flushed on the way out, in the `finally`.** Without this the
worst-case claim above would be false: a clean exception would still lose
everything since the last flush. Stated exactly — a clean death writes its
tail and loses nothing; only a hard kill, a signal or a power cut, loses at
most the 49 steps not yet flushed.

**Verification splits across two layers, because the validator cannot reach
the store.** The row contract checks what the ROW can prove: the seal exists,
its digests are ordered, and its step ranges cover the probe contiguously with
no gap and no overlap — a completed probe's ranges must cover exactly
`steps_requested`. Byte equality, that the chunks concatenate to the series
the row carries, is checked where both are reachable: the integrity pass and
the §12 gate. Two independent paths to one set of numbers, which is the same
discipline §6.6 applies to the segment trajectories.

**The flush is billed to the instrument and cannot kill the probe.** It runs
inside the collector's own timed window, like every other observation (§6.3);
a flush that runs after the release would land in the next step's step time,
which is the defect §6 opened L3 for. And a failed flush is recorded with its
reason rather than raised: a telemetry error must not cost a candidate's
entire data.

**Cost, stated rather than discovered.** Roughly 464 chunks per event against
§1's quotas, plus 240 for the once-per-tour extreme-horizon stage. At 15-30 KB
a chunk that is 10-15 MB per event — small beside the activation samples, and
worth naming so nobody later discovers it as a surprise.


## 7. The chain context (what makes this line different from the old one)

Every row must answer: **where in the chain's life was this measured?**

Required per-row context, refreshed at EVERY event: chain index, event
index, segment index, committed block count, live parameter count of the
grown network, layer count, tokens consumed, true global step, last
validation loss, per-block residual projection norms, gradient-health
triple, optimizer motion, and the full seed matrix.

**A trap this line is built to be immune to, learned from the earlier
work.** In that earlier driver the event context was resolved ONCE, when
the campaign object was constructed at session setup, and stored as a
value. Every event of a fresh run therefore reused the context of event
zero: the collected rows all report a step count of zero, a single layer
and a frozen parameter count even after six committed blocks, and the whole
anchor-observation family is empty across all 300 rows. The data looks
complete and is silently constant.

This line owns its round loop and resolves the context at ROW-BUILD TIME,
so the failure has no place to occur. It is still tested for, at ROW level,
by comparing two consecutive events' rows — a module-level test would pass
while a pipeline stayed frozen, which is exactly how the original went
unnoticed.

---

## 8. Serial mechanics

### 8.1 Growth admission
Stall&grow only: K=3 consecutive stalled windows, ratio 0.10, with a
healthy-gradient condition (relative floor ratio 0.01, minimum 4 windows
per segment, 20-window no-reference grace, 2-window reference
confirmation). No token or time gate (H1, H2).

### 8.2 Commit governor
The tour ends at 15 COMMITTED events. The engine's own counter counts
event-log ENTRIES (attempts), not commits, so a separate governor tails the
event log, counts entries whose outcome is `committed`, and requests a
graceful stop at the target. The stop is read at a round boundary, so an
in-flight campaign always finishes. The governor writes its own stop marker
so a target-reached stop is distinguishable from a human stop.

Consequence, stated rather than discovered later: because the sentinel is
only read between rounds, a tour can collect ONE extra event's worth of
data after its fifteenth commit. That data is kept — it was measured
honestly and H6 says keep what was measured — and the tour row records both
the commit count and the event count so the two are never conflated.

### 8.3 Seeds
Derived per tour AND per event, and written into every row:
candidate-generator seed, CRN seed, corpus-shuffle seed, torch seed,
fold-assignment seed, permutation-null seed, bootstrap seed. Never one
shared seed.

### 8.4 Corpus regions
The base checkpoint carries the sampler position `(base_seed, epoch,
cursor)` and the growth phase restores it mandatorily. Each tour therefore
gets a base VARIANT whose stored cursor is advanced deterministically by
tour index (keeping the same permutation seed, so "region" is literally
true), with wrap into the next epoch handled explicitly against the real
window count (~78.05M at seq 256).

**Every tour reads a different region — no exceptions (H8).** A tour that
repeated another tour's exact data would only tell us how this system
responds to that one slice of text; it would say nothing about
generalization, and the dataset is poorer for spending a tour on it.

**Tours never read backwards into the base's own training region.** The
base consumed roughly 178M tokens before the growth phase began, and each
tour's cursor is advanced FORWARD from the position the base checkpoint
stored. A tour that re-read the base's training text would measure
memorization, not learning. This is correct by construction and is asserted
explicitly at tour start rather than assumed.

At 15 commits a tour consumes roughly 2,300-3,000 rounds, so **about four
tours fit in one pass of the corpus.** Beyond that a tour enters a SECOND
pass: the tiling offset and the permutation differ, so its windows are not
the previous tours' windows — but the underlying TEXT is text earlier tours
already trained on. That is not an identical-data replicate (H8 is not
violated), and it is also not fresh text.

The campaign is therefore planned as **at most four tours per base**, and
the second base (§3.3, phase E-2) begins its own pass. Eight tours across
two bases stay inside one pass each. If a base is ever pushed past four
tours, the crossing tour index is recorded and every downstream analysis
treats pre-crossing and post-crossing tours as different strata.

Accepted confound: because every tour differs in BOTH its corpus region and
its seed matrix, the two cannot be separated after the fact. That is a
consequence of H8 and is accepted deliberately — the alternative spends a
whole tour on a question nobody has asked yet. It is recorded in §16 so no
later analysis attributes a tour difference to one of them.

### 8.7 Where probe batches come from

The probe uses its own corpus handle, separate from the training stream, so
probing never consumes the training pass. But the default handle draws
window starts uniformly over the ENTIRE corpus, and that has a drift the
plan must not inherit: as tours consume more of the pass, an ever-larger
share of probe text is text the model has ALREADY trained on, so the
absolute loss level of every probe shifts systematically from the first
tour to the last.

Two pre-registered measures:

1. **A fixed probe region.** All CRN batches are drawn from ONE recorded
   window range of the corpus, identical for every event of every tour. The
   CRN seed still varies per event and per rung, so the batches differ; what
   no longer varies is which part of the corpus they come from. This is a
   thin wrapper over the existing memmap corpus in this line's own code —
   not an upstream edit.
2. **The consumed fraction is a recorded covariate.** Each event row carries
   how much of the corpus pass has been consumed, so the residual
   seen-versus-unseen effect is an explicit variable rather than a hidden
   trend.

Honest limitation: the training stream is a GLOBAL permutation over the
whole file, so a probe region cannot be made truly disjoint from training
without changing the training corpus — which is out of scope (H10). What
the two measures buy is that the probe text is CONSTANT across the campaign
and the remaining effect is measured.

On what memorization does and does not do to the metric, stated precisely
rather than waved away: the drop is `base_loss - grown_loss` on IDENTICAL
batches, so any level shift common to both arms cancels EXACTLY. What does
not cancel is an INTERACTION — if already-memorized text leaves less
headroom for the added capacity to exploit, the drop shrinks; if it leaves
more, the drop grows. The direction is not obvious and is not asserted
here. Fixing the region removes the between-event variance of this effect;
the recorded consumed fraction is what a later analysis would regress
against to bound whatever remains.

### 8.5 Retention anchors
The fixed-anchor suite takes the FIRST 8 batches of the base checkpoint's
persisted validation stream definition (`FixedValStream.payload()` — an
exact interface match, no adaptation needed). Base anchor losses are
computed once per snapshot and cached against a fingerprint; every
candidate is scored on the same 8 batches at every horizon it reaches.
Anchors are MONITORING ONLY and never gate a decision.

### 8.6 Batch geometry — pinned, autofit OFF
Data collection runs on ONE pre-validated batch plan for the entire
campaign: training at micro 64 x accum 2 (32,768 tokens per step, seq 256)
and probes at micro-batch 128, the measured scale-1 anchor.

Rationale: a collection run wants a known, unchanging geometry. The
engine's autofit re-fits the micro/accumulation split after every commit as
the model grows. It does hold tokens-per-step constant, so the effective
batch would not drift — but the numerics of the accumulation order would,
the geometry would differ between events, and a failed re-fit aborts the
run. None of that is worth accepting in exchange for VRAM utilization we do
not need.

Two consequences that must be honoured:
- `base_autofit` is documented as an internal test seam, not a production
  knob. Pinning it off for this line is a deliberate, recorded deviation.
- With autofit off there is no automatic protection as the chain deepens,
  so the pinned plan must be validated at the DEEPEST expected point —
  base plus 15 committed blocks plus the largest candidate probe — during
  Phase C, BEFORE collection starts. If it does not fit, the pinned value
  is lowered once and then frozen for the whole campaign.

---

## 9. Architecture

### 9.0 What this line depends on, and what it does not

**The line is built on the `evolutionai` library and nothing else.** It has
ZERO runtime dependency on the earlier growth-tournament driver, its
recipe, its recorder, its round logger, or its run-state machinery. Those
were an experiment-lane driver wrapped around the same library; this line
wraps the library itself.

That is a deliberate break, not an oversight. A line whose purpose is to
produce a clean dataset cannot inherit a driver whose defects this project
has already had to diagnose one at a time — a context object resolved once
per run and reused for every event, a stop condition counting attempts
instead of commits, a batch band left unset and falling through to another
scale's absolute numbers. Every one of those was found by reading that
driver. **What this line takes from the old work is the KNOWLEDGE, not the
code.**

Concretely:

| taken | left behind |
|---|---|
| the library: network construction, train loop, optimizer, state store, corpora, fixed validation stream, growth controller, composition root | the old driver and its session/base-phase orchestration |
| the PROTOCOL, as a specification this line implements from scratch (§9.3): stratified promotion, the health and recovery criteria, feature derivation, the anchor plan and delta math, the extreme-horizon cohort selector, the label catalog, the feature registry | every line of code that expressed them elsewhere — the old recipe, recorder, round logger, run-state and manifest machinery included |
| the lessons: what the ladder semantics really were, which telemetry was missing, where the context froze, why the band must scale | every line of the driver that contained them |

### 9.1 Composition

The line has its OWN composition root. It calls the library's
`build_graph(...)`, which returns a wired session — network, train loop,
optimizer factory, state store, evaluator, growth controller — and injects
at the seams the library already exposes: the corpora, a fixed validation
evaluator, the stall&grow detector, and the line's own campaign as the
recipe.

The campaign is a `LegoRecipe` implementation. The growth controller calls
it once per growth event; inside that call the entire stratified campaign
runs and the winner spec is returned. That is the only place the line
touches the controller's contract.

The line owns everything the old driver used to own: its round loop, its
event log, its checkpoints and their manifest, its resume path, its base
hand-off, its probe runner, and its ledger. Owning them is the point — each
is a place where the old driver's behaviour would otherwise have to be
inherited and then worked around.

Note that the controller still catches exceptions raised inside the
recipe and converts them into a rollback, so the halt discipline of §4.12
stands: an integrity failure writes its marker and touches the sentinel
BEFORE raising.

### 9.2 Imported from the library (unchanged, read-only)

`build_graph` and the base-network builder; `TrainLoop`; the optimizer
factory; the state store for byte-exact capture and restore; the corpus
classes; `FixedValStream`; the growth controller with its commit gate and
rollback net; the masked-block wrapper and the lego block builder.

Nothing else is imported at runtime. In particular, no module from the
earlier growth-tournament or full-feature-campaign trees is on the line's
import graph.

### 9.3 Everything in this line is written fresh

**No module of this line is copied from another experiment, and none is
imported from one.** A dated experiment folder is a frozen audit record —
it exists to say what was measured on a given day under given conditions.
Depending on one, in either direction, turns evidence into infrastructure
that nobody owns. An import edge would at least be visible to a linter; a
copy is worse, because the two files then diverge silently and the line's
own §17.1 already declined to run a drift check. So neither is taken.

Older code MAY BE READ while writing this line, and should be: it is the
cheapest available description of what the protocol means in practice.
Reading is not depending. What crosses the boundary is understanding, and
the crossing is one-way and offline.

The logic that has to exist here — and which is therefore SPECIFIED in this
document rather than inherited:

1. **stratified promotion** — the strata, quotas, seeded draws, diversity
   cap and attrition ledger (§4.2, §4.3, §4.7, §4.11);
2. **health, recovery and feature derivation** — the hard/quarantine
   verdicts, the four-part recovery criterion, and the pure feature math
   over raw probe series (§4.5, Appendix B);
3. **the anchor suite** — plan, fingerprint, cache and delta math (§8.5);
4. **the extreme-horizon cohort selector** (§4.6);
5. **the label catalog and row contract**, including the row validator
   (§5, §9.5);
6. **the feature registry**, carrying the chain-context fields and the
   §5.D/§5.E/§5.F/§5.G families under this line's own registry id;
7. **the capability scorer**, which must score a LIVE in-memory network
   rather than a checkpoint on disk (§5.F).

Writing them fresh is not duplicated effort dressed up as principle. The
protocol this line runs has already DIVERGED from the older one at every
one of these points: the quotas deviate from the historical fraction table
(§4.3) and reach the code as this line's own constants; the extreme-horizon
stage is a fresh probe where the older design resumed from a checkpoint
(§4.6); the birth lane is retired and the rescue lane kept (§4.2.1); the
candidate band is scale-derived and recomputed per event (§4.3.1). A copy
would have arrived half-disabled, and the disabled half would be the part
nobody reads.

**Parity is proven, not assumed — and still without an edge.** Where an
older implementation computes a quantity this line also computes, the
expectation is RESTATED in this line's test tree as frozen literal data: the
required field names, the accepted values, the reference numbers, each
recorded with the file and date it was read from. The line's own
implementation must satisfy that frozen expectation. This inherits the
behaviour and not the code, it fails loudly when the two disagree, and — the
part a test-only import would still get wrong — it does not make this line's
test suite depend on another experiment continuing to exist or to keep
working. Nothing outside `evolutionai/` is imported from anywhere in this
line, tests included.

**The one narrow exception, and why it is narrow.** The row shape is a DATA
CONTRACT: the existing dataset analyzer, the predictor dataset builder and
this line must all agree on it, or the store fragments. A contract cannot
be "written fresh" in the sense of being invented anew — it has to match.
So this line defines it once, in its own module and under its own English
name, and an equivalence test against the existing analyzer's expectations
is what proves the match. If that test cannot be made to pass, the honest
outcome is a NEW, explicitly versioned contract owned by this line — never
two undeclared versions of the same one.

### 9.4 The module list

`launcher` (the composition root; fresh-tour and resume entrypoints),
`base_builder` (the one-off base and the per-tour variants),
`round_loop` (rounds, validation, round rows),
`admission` (the stall&grow trigger),
`campaign` (the `LegoRecipe` implementation: the stratified ladder),
`probe_runner` (dock, probe, restore, with the §6 per-step series),
`probe_region` (the bounded-window corpus wrapper of §8.7),
`null_canary` (the zero-drop instrument block of §4.9c),
`cost_model` (the analytic §5.D quantities),
`representation_probe`, `capability_probe`, `retention_probe`,
`chain_context` (live context, resolved at row-build time),
`feature_row` (the schema-7 row builder),
`event_log`, `checkpoints` (write and manifest), `resume`,
`fresh_run_guard`, `ledger`, `integrity`, `tour_governor`,
`late_labels`, `analysis_adapter`.

Larger than a plug-in would have been. That is the cost of not inheriting a
driver, and it is the cost this line pays deliberately.

### 9.5 The row contract

The existing dataset analyzer speaks ONE row shape (dataset schema
version 7), and this line's row contract (§9.3) must match it. The probe produces a much smaller one. The
single most important module in §9.4 is therefore the ADAPTER that turns
one probe result into a schema-7 rich row:

- top-level `N` (the horizon) and the dataset schema version;
- the five required blocks: `candidate_genome`, `base_context`,
  `selection_context` (all 17 fields), `observation_context`,
  `anchor_observation`;
- `probe.*` including `probe_status` and `steps_requested` — the analyzer
  reads both and the extreme-horizon selector filters on `probe_status`;
- `objective_broken`, `hard_broken`, `quarantined`, `recovery`, and the six
  `broken.*` flags;
- `features.*` derived by this line's feature math, plus the new
  §5.D/§5.E/§5.F blocks.

Two consistency rules the adapter must honour:
- the promotion policy takes a `composite_fn`; this line passes RAW DROP as
  that function, so `top` and `bottom` are two ends of the SAME ordering;
- the durable key is `(chain_index, event_index, candidate_id, horizon,
  attempt_index)`; each row is appended, flushed and fsynced BEFORE it is
  visible in memory, so a crash costs at most the one in-flight candidate;
  and promotion membership is always RECOMPUTED from the logged rows rather
  than trusted from a cached plan, which is what makes resume drift-free.

The validator ENFORCES §6.1, and it refuses rather than repairs. Its
obligations, stated so that a green test suite cannot mean an empty row:

- a row whose probe completed must carry every `raw` field the schedule
  planned for its horizon — a completed probe missing a scheduled raw field
  is a failed run, not a degraded row;
- absence is typed and reasoned (R2). A field may not be silently null, and
  a `0.0` standing in for an unmeasured quantity is a contract violation;
- every step-aligned series is checked for length against every other and
  against `steps_requested` (R3) — not just the one series that happens to
  be checked today;
- `measured_at_stage` and `eligible_from_stage` are validated (R4);
- no ineligible path (§5.H) reaches the feature matrix.

This list exists because the line's recurring defect is a row that validates
while carrying nothing. On 2026-08-26 every candidate that failed to
construct was promoted to N125, N400 and N1000, filling the bottom quota at
every deep horizon with rows that carried no series at all — and nothing in
the run looked wrong, because the quota was met and the rows were present.
A contract that accepts a hollow row is not a contract.

### 9.6 Writing is incremental, not end-of-probe

A row is sealed when the probe completes, but its measurements become
durable BEFORE that. Each probe appends to a hashed, append-only chunk
journal as it runs; on completion the row seals those chunks by hash.

The reason is arithmetic: an N3000 probe that dies at step 2900 currently
loses 2900 steps of measurement that cost real GPU time and can never be
re-measured — the candidate, the optimizer state and the corpus window are
all gone. An incomplete probe still never enters ranking, and
`probe_status` still says what happened. But its raw data survives, because
under H3 the data is the product and under H4 a failure is a record rather
than an error.

---

## 10. Data model

Append-only JSONL streams under `runs/scale1_line_store/`, each row stamped
with schema version, registry id, source run, chain index and a hash of its
source bytes. A resumed event re-probes and appends a new attempt rather
than overwriting; readers take the last attempt and integrity reports any
multi-attempt cell.

| stream | one row per | carries |
|---|---|---|
| `candidates` | candidate x horizon | genome, raw series, derived features, all §5 families, health verdicts, anchor observation, capability scores, cost model, selection context (17 fields incl. inclusion probability), chain context |
| `events` | growth event | trigger audit, chain context snapshot, promotion plan with full stratum membership, attrition ledger, rescue ledger, reference-lane results, winner, commit outcome |
| `rounds` | round | round and segment index, global step, tokens, train-window loss, val_loss with its evaluated-at step, the round's own admission evaluation as a §6.5 trigger observation, and the gate value of every committed block. The record §5.G reads; see §6.6 |
| `segments` | segment | rounds, validation trajectory, and the segment-persistence label for the block committed at its start. The LAST committed block of a tour has no following segment, so its label is right-CENSORED: the row carries `persistence_censored = true` and the partial observed length, and any later analysis must treat it as censored rather than as a short segment |
| `tours` | tour | committed growths, stop reason, tokens, rollbacks, base identity, archive path and hash |
| `extreme_horizon` | N3000 cohort member | stratum, inclusion probability, terminal metrics |

Large artifacts do not live in these streams. They live in the §6.2
content-addressed side-file store and are referenced from a row by hash, so
a JSONL line stays small enough to read and stream while an activation
sample or an optimizer state stays recoverable.

Effective sample size is stamped on every shard and is computed with
within-event candidate correlation accounted for — never as a raw row
count.

---

## 11. Planning estimates (never limits — H1)

Per event at pool 100, scale 1, using the measured unit cost scaled
conservatively by 2.5x (0.57-0.71 s per candidate-step).

**These figures are NOT depth-corrected.** The unit cost was measured on a
shallow chain; by the fifteenth commit the network carries fifteen extra
blocks, so late events cost materially more per candidate-step than early
ones. The tour totals below therefore UNDERSTATE, and by an amount only
phase D can measure — which is why phase D's acceptance explicitly includes
a per-candidate-step cost measured at more than one chain depth. Under H1
none of this is a constraint; it only means the calendar is softer than the
table looks.

| item | candidate-steps | estimate |
|---|---|---|
| N50 (100 candidates) | 5,000 | 0.8-1.0 h |
| N125 (44) | 5,500 | 0.9-1.1 h |
| N400 (14) | 5,600 | 0.9-1.1 h |
| N1000 (6) | 6,000 | 1.0-1.2 h |
| reference lane (2 x N50+N125+N400) | 1,150 | 0.2 h |
| null canary (1 x N50) | 50 | negligible |
| rescue lane at N125 (<= 10) | 1,250 | 0.2 h |
| rescue lane at N400 (those that recover, ~4) | 1,600 | 0.3 h |
| anchor + capability + representation probes | forward-only | ~0.2 h total |
| **one event** | **~26,150** | **~4.1-5.2 h** |
| segment between events | ~150 rounds, rising with depth | ~2-4 h |
| extreme-horizon stage (4 x N3000) | 12,000 | 1.9-2.4 h, once per tour |
| **one tour (15 commits)** | — | **~110-130 h (5-6 days)** |
| rows per event | **~185 candidate-horizon cells**: 100 at N50 + 44 at N125 + 14 at N400 + 6 at N1000 = 164 ranking cells, plus 6 reference cells (2 candidates x 3 horizons), 1 null canary, up to 10 rescue cells at N125 and ~4 more at N400 | — |
| rows per tour | ~2,775 + 4 extreme-horizon rows | — |
| two tours | ~11 days, ~5,550 rows | — |

Storage, derived properly rather than averaged: a row's size is dominated
by its raw per-step series, so it scales with the horizon. At N1000 a
candidate carries roughly 10,000 stored floats (seven scalar series plus a
per-layer series), which is on the order of 200 KB of JSON text — not
25 KB. The TOTAL still lands in the same place only because deep rows are
few: per event roughly 100x500 + 44x1,250 + 14x4,000 + 6x10,000 floats
plus the reference and rescue lanes, about 4-5 MB; per tour about 75 MB,
plus ~4 MB of extreme-horizon rows. Two pre-registered measures keep it there:
series are written at reduced precision (7 significant digits, which is
already beyond the precision of a bf16 training signal), and the raw series
stay in the candidate stream only — no stream duplicates them.

Checkpoints dominate:
~75-90 MB each; periodic snapshots are pruned only AFTER a tour is sealed
(a sealed tour is never resumed), because the checkpoint manifest validates
every entry's existence, containment and hash on load — so files may be
neither deleted nor moved while a tour can still resume. Sealed tour ~1 GB.

---

## 12. Phases and gates

| phase | content | accepted when |
|---|---|---|
| A | Freeze this plan as the line's protocol; create the skeleton; **pre-register the fixed reference block** (§4.9a) by recorded seed and spec hash; **pre-register the probe region** (§8.7) and the statistics of §16 | user approves |
| A-1 | **Raw-capture hardening, documents (§18).** Freeze §6.1's raw-record contract, §6.2's side-file store, §9.5's validator obligations, §9.6's chunk journal, and the pre-registration's §9.5/§9.6 field-role and sparse-capture rules. Documents only; no code, no engine | user approves |
| A-2 | **The engine window (§2.5 exception).** The four quantities that die inside `TrainLoop`: step outcome truth, pre-clip gradient norm, clip and finite flags, gate value before projection — carried out on `ProgressSnapshot.extras`. Test-first, three files, observation only. The phase is NOT complete when the engine emits them; it is complete when this line's collector STORES them, because an engine that reports truth into a recorder that drops it is this line's own defect wearing a new costume | **bit-identical loss curve** on the real device, before versus after, across a MATRIX and not a single case: observer attached AND detached (the conditional gate read makes these different code paths), schedule-free AND scheduled optimizer, and with an island docked so the guard's clip path actually executes. Plus: **the library's own test suite green**, import-linter, `check_naming.py`, `test_layering.py` and `test_line_isolation.py` green |
| B-0 | **The first gate.** A small fixture on the REAL device with the REAL components (H13): a two-block network, two rounds of the real growth controller with a stub campaign, the live context read between rounds, then one row built through the line's own builder and round-tripped through this line's own row validator. Accept when the row validates AND the two rounds' rows differ in exactly the chain-context fields they should. Small does not mean simulated — it is the real network, the real loop, the real device, just short. This one fixture de-risks the row contract, the registry extension and the context-freshness trap together. Two sampling checks ride along: a frequency test that runs every seeded draw thousands of times over a small universe and asserts the empirical inclusion frequency matches the recorded probability for each lane of §4.11, checked against an independently written oracle so the test cannot pass by agreeing with itself; and an `attempt_index` collision test that replays an interrupted event and asserts the ledger keys do not collide and the reader takes the last attempt | fixture green |
| B | Implement §6 measurements + the §9.3 logic + the §9.4 modules, all written fresh, with tests: **an equivalence test against the existing analyzer's row expectations** (§9.3 parity oracle); an adapted row passes the existing schema-7 validator unchanged and carries `probe.probe_status` / `probe.steps_requested` / top-level `N`; strata quotas match the pre-registered table; lane attrition is ledgered; rescue continuation obeys the four-part criterion; inclusion probabilities recorded; the registry extension admits every new field; ROW-level context freshness (two consecutive events differ); anchor fingerprint round-trips; capability scoring reproduces the existing harness's numbers on a known checkpoint; analytic cost model matches a hand-computed FLOP count for two known block types; base variant yields distinct corpus positions with byte-identical weights; the governor stops exactly at 15 commits and never mid-round; promotion membership recomputed from logged rows reproduces the original plan after a simulated crash; **the null canary reads zero** on a synthetic fixture; **the shortfall rule never reallocates** across strata; **the effective-sample-size estimator of §16 reproduces a hand-computed value** on a synthetic clustered fixture; **every measurement family proves it MEASURES, not merely that it records** — for each family, values must MOVE across candidates and across steps, and the check must itself be proved by disconnecting a family on purpose and watching the gate fail. This last one is not one more test among many: §17 records four defects of exactly this shape, every one of which passed a green suite, so a gate that only asks "is the field populated" has already been shown not to work here. And it tests BEHAVIOUR, not text — a guard that greps source for a forbidden token does not enforce a rule: the clock guard missed `perf_counter` and the language guard knew only Turkish letters | scoped suite green |
| B-1 | **The growth moment reports itself (§6.5).** `admission` exists, is injected into the growth controller as a `SaturationDetector` subclass, and EMITS its own observation: the window drops it read, the confirmed reference, the computed ratio, the gradient statistics and their floor, each sub-verdict separately, and whether the fire came through the grace path. The observation is produced BY the decider, never reconstructed beside it. The segment trajectories and the optimizer moments reach the store, once per event. The phase is complete when the integrity report of a live event raises NO `growth_moment_*_unobserved` flag — while any event raises one, the trigger's input window is unrecorded and no tour may run | flags absent on a live event; equivalence test against the §8.1 rule written out in §6.5 |
| B-2 | **The movement gate runs on REAL rows.** The gate itself is built and proves itself by disconnecting each family in turn and failing; what it cannot do yet is run on rows from a real event, because the live readers the families need — the activation sampler, the capability scorer, the memory reader — are the composition root's to supply and the root is unwritten. Running it on stub rows would prove that the stub moves, which is the question it exists to avoid answering, so `certify` refuses a cohort too small to have come from an event and this phase is where it first sees a real one | the gate certifies one real event's rows with no family reported constant, and the disconnection proof re-run against that same cohort |
| C | Dry run at tiny horizons: one full event lands all six stream kinds; every horizon executes — under H1 the only legitimate reason a rung does not run is an empty eligible pool, and that must appear as an explicit shortfall (§4.11); every §5.D/§5.E/§5.F field is populated and non-degenerate; features re-derive offline byte-identically; **pinned batch validated at the deepest expected chain point** (§8.6). The deep artifact is CONSTRUCTED, not waited for: fifteen generator-drawn blocks at the upper end of the parameter budget are docked onto the base WITHOUT training, purely to occupy memory, and the largest candidate probe plus the extreme-horizon and rescue probe shapes are then run against it. This is a memory measurement, not a training run, so it costs minutes and needs no tour to have happened; kill/resume drill on a copy of the existing half-cohort directory | checklist signed |
| D | Soak: at least 2 natural growth fires at scale 1; per-candidate-step cost measured AT TWO OR MORE CHAIN DEPTHS so the depth correction of §11 is quantified; unbiased-cohort census matches the pre-registered quotas; segment-persistence label produced for at least one committed block; partial-tour path exercised; reference-block invariance checked; effective sample size computed with within-event correlation; raw versus depth-normalized cross-depth calibration compared | soak report |
| E-1 | Up to FOUR tours on base A accumulate (§8.4 pass cap); weekly report includes cohort census, effective-n, capability trajectory and pass-boundary tracking | running |
| E-2 | Train a SECOND base with independent seeds; collect its tours; report which findings survive the base change | approved separately |
| F | (separate plan) choose prediction targets from the recorded catalog and fit; admission requires beating nuisance-only and loss-only baselines under grouped folds and permutation nulls | out of scope here |

---

## 13. Decisions (all answered — 2026-08-24)

| # | decision | resolution |
|---|---|---|
| Q1 | candidate pool per event | **100**, quotas 24/12/8 -> 6/4/4 -> **2/2/2** (N1000 raised above the historical 1/1/1, §4.3); revisit only if confidence intervals fail to stabilize |
| Q2 | commit target per tour | **15** — depth is itself a variable worth buying |
| Q3 | base provenance | **one shared base now; a SECOND base trained later** to break base bias (phase E-2) |
| Q4 | corpus regions | **every tour a different region.** The identical-data replicate is REJECTED: it measures the response to one dataset, not generalization (H8) |
| Q5 | extreme-horizon stage | once per tour, as an extra RUNG of one seeded-random event, before that event's commit; 4 members, one per stratum (§4.6) |
| Q6 | §6 measurements | PRECONDITION, built before collection starts |
| Q7 | growth-versus-no-growth control arm | **REJECTED (H7).** Correct growth adds capacity and must improve; the question is WHICH block, not whether. No paired control lane |
| Q8 | batch regime | **pinned, autofit OFF** (§8.6); validated at the deepest chain point in phase C |
| Q9 | ladder ordering | full ladder, THEN commit (§4.8) |
| Q10 | rescue lane | **KEPT** — the only source of shock-then-recover labels |
| Q11 | reference lane | **KEPT** — fixed reference block (pre-registered at Phase A) + previous winner **re-instantiated with fresh weights** + the null canary, every event (§4.9) |
| Q12 | extended cost / mechanism metrics (§5.D, §5.E) | **ADDED** — nearly all analytic or forward-only |
| Q13 | capability evaluation (§5.F) | **ADDED** — small sets at N125+, large sets at N400+ |
| Q14 | is capability a prediction target? | **Recorded as a label; target selection deferred.** No target is committed anywhere in this plan (§5) — capability is simply one of the few signals that judges the model's output independently of the training objective |
| Q15 | energy measurement | **REJECTED** — noisy and contaminated by other processes |

---

## 14. Multi-model review record (2026-08-24)

An independent three-model council (two rounds plus a judge round)
reviewed the transplant questions; transcript under the ai-team run
`20260824-001058-council-822`.

**Accepted:** full ladder before commit; pool 100 with the stated quotas (N1000 later raised to 2/2/2, §4.3);
retirement of the birth lane; a mandatory reference block plus prior-winner
re-probe with depth-normalized drop kept audit-only; effective sample size
computed with within-event correlation; and verification that the reference
block is itself invariant before it is trusted as a ruler.

**Not accepted (recorded dissent, confirmed by the user):** the council also
voted to drop the quarantine rescue lane together with the birth lane. The
two are not alike. The birth lane degenerates because it samples the same
population as the blind draw; the rescue lane samples a DIFFERENT
population — candidates that were shocked and recovered — which no other
lane reaches, at a cost of a capped handful of probes per event.

## 15. Source audit record (2026-08-24)

An independent read-only source audit (ai-team scout
`20260824-001119-2076073-c72eec`, verdict PASS) mapped every old-protocol
capability to its file and line and classified it REUSE or REWRITE.

Confirmed PURE — no torch, no `evolutionai` import — and therefore cheap
to READ as a specification and to run offline as a parity oracle (§9.3).
None of them is imported or copied:
`promotion_policy`, `campaign_schema`, `continuation`, `metrics`,
`feature_registry`, `predictor_dataset`, `candidate_mix`, and the
analyzer's statistics. `anchor_suite`'s plan/score/delta math is pure; only
its cache does I/O. `random_legos` DOES import evolutionai — expected, since
it must build blocks to count parameters.

Confirmed to have no counterpart worth even reading closely: the old
ladder driver and the GPU/IO runners. The row adapter (§9.5) has no
equivalent at all and is new work.

It verified independently that the serial probe emits exactly 17 telemetry
keys and that `attached_loss_source`, the whole `cost` block,
`island_layer_grad_rms_series`, `xz_rel_dist_series` and `gate_value_series`
are ABSENT — matching §6. It also found two row-shape requirements this plan
had missed: the analyzer reads `probe.steps_requested` and
`probe.probe_status`, and the continuation selector filters on
`probe_status` and a top-level `N`. Both are now in §9.5.

Not verified by that audit, and therefore still open: runtime GPU
behaviour, actual resume, and end-to-end compatibility. Those are exactly
what Phases C and D exist to establish.

---

## 16. Pre-registered statistics and accepted limitations

### 16.1 Statistics fixed before any data exists

A protocol that names a statistic without defining it is not
pre-registered. These are fixed now:

- **The estimand and the per-lane probability semantics** are pinned in
  §4.11 and are a precondition for everything below.
- **Which lane may carry a population claim.** Only the
  `outcome_blind_random` lane. The `top` and `bottom` strata are PURPOSIVE
  case-control arms: they were selected precisely BECAUSE of their measured
  outcome, so no weighting scheme recovers a population estimand from them.
  They are legitimate for conditional and discriminative modelling — "given
  a block that looks like this, what happens at depth" — and illegitimate
  for any statement of the form "blocks in general do X". The reference,
  rescue and null lanes are likewise non-representative by construction.
  Every reported quantity names the lane it came from.
- **Effective sample size.** Computed on the unbiased lane, in the
  design-effect (Kish) form,
  `ESS = n / (1 + (m_bar - 1) * ICC)`, where the cluster is the EVENT and
  `m_bar` is the mean number of rows per event; the intra-cluster
  correlation is estimated from a one-way random-effects decomposition of
  the label in question. The same quantity is reported a second time with
  the cluster set to the TOUR. Both numbers appear on every shard and in
  every report; the raw row count is never presented as a sample size.
- **Tie-break.** Equal raw drops are broken by the candidate's position in
  the generation order, which is itself a pure function of the recorded
  generator seed. The existing ranker is already stable in exactly this
  way; the plan states it so nobody replaces it with an unstable sort.
- **Shortfall.** Quotas are caps; an under-filled stratum takes its whole
  eligible pool, records `stratum_shortfall`, and never borrows from
  another stratum (§4.3).
- **Data sufficiency.** Before any transfer claim across horizons is
  evaluated in a later phase, the unbiased cohort must contain at least
  120 paired (N125, N400) observations and at least 40 paired
  (N400, N1000) observations, counted in ESS rather than rows. Until then
  the correct report is "not yet measurable", not a weak point estimate.
  Under the quotas of §4.3 that is roughly 3 tours for the first and
  roughly 4 for the second.

### 16.2 Limitations accepted deliberately

These are real, they are not fixable within this design, and writing them
down now is the point — so that a future reader finds them stated rather
than discovers them.

1. **The chain is endogenous.** Each event's winner is the top of one noisy
   ladder, and every later event is conditioned on that choice. A tour is
   therefore ONE trajectory of a stochastic policy, not a sample from the
   space of chains. This is why the tour — not the row — is the unit of
   independence, and why the ESS above clusters at both levels. Policy
   variance can be bounded, but only across tours: comparing tours at equal
   depth is the only handle we have on it, and with a handful of tours that
   handle is coarse.
2. **Region and seed are confounded across tours.** Every tour differs in
   both, by design (H8), so a difference between tours cannot be attributed
   to one of them. Accepted; the alternative spends a tour answering a
   question nobody has asked.
3. **The deep tail stays thin.** Even at 2/2/2, an event yields two
   unbiased N1000 observations and a tour yields one extreme-horizon cohort.
   Extreme-horizon transfer will rest on tens of observations, not
   hundreds, for a long time. §16.1's sufficiency thresholds exist so this
   is reported honestly instead of over-claimed.
4. **Base generalization will be shown with two bases, not many.** The
   second base (phase E-2) can show that a finding is not an artifact of
   ONE starting point. It cannot establish that a finding holds across
   bases in general. n=2 is a structural limit of the compute available,
   not an oversight.
5. **Probe text overlaps training text.** The training stream permutes the
   whole corpus, so a probe region cannot be made disjoint without changing
   the training corpus (§8.7). Fixing the region and recording the consumed
   fraction turns the residual into a measured covariate rather than a
   hidden trend.
6. **Public capability sets may be contaminated.** `blimp` is a published
   dataset and the corpus is web text, so some of its sentences may appear
   in training. This inflates ABSOLUTE accuracy; it does not
   straightforwardly bias the base-versus-candidate DELTA, which is what
   this line records. Stated as an interpretation caveat on absolute
   capability numbers, not treated as a blocker.
7. **A registry extension mid-campaign splits the schema.** If a field must
   be added after collection starts, it gets a NEW registry id and rows
   carry the id they were written under. Old rows are never back-filled.
   Analyses either restrict to one id or use the intersection of fields,
   and say which.

## 17. Review triage

### 17.1 First line-by-line review

Sixteen points; ten changed the document.

**Adopted, with spec changes:** prior-winner re-probe semantics (§4.9b);
extreme-horizon stage timing (§4.6); rollback data semantics and the loop
guard (§4.10); the stratum shortfall rule (§4.3); end-of-tour censoring
(§10); probe-region drift (§8.7); the null canary (§4.9c); the
deepest-point validation covering the deep probe shapes (phase C); the
effective-sample-size estimator (§16.1); capability set power (§5.F);
reference-block selection as pre-registration (§4.9a); tie-break
documentation (§16.1); the N1000 quota raised to 2/2/2 (§4.3); the base
region ordering assertion (§8.4); and the storage derivation, which was
right in total but wrong in its per-row reasoning (§11).

**Recorded as limitations rather than fixed:** chain endogeneity, the
region/seed confound, deep-tail thinness, and n=2 base generalization
(§16.2).

**Superseded:** a periodic job to diff this line's copied files against
their upstream originals. There are no copied files any more (§9.3), so
there is nothing to diff; the concern that motivated it — silent divergence
from behaviour established elsewhere — is now answered by the parity
oracles, which fail loudly in CI instead of drifting quietly. **Reframed:** the
eval-contamination scan — the recorded quantity is a delta against the
frozen base and contamination moves both arms, so it is written as a
caveat on ABSOLUTE capability numbers (§16.2.6) rather than a scan job.

### 17.2 Cross-analysis: adversarial council + two independent audits

Three parallel reviews were run against this document: an adversarial
three-model council instructed to find what is still wrong, a fact-check
audit of every code-referencing claim, and an implementation-feasibility
audit of every module the plan proposes to build.

**Fact-check result: all twenty code-referencing claims CONFIRMED**
against the repository, including the parameter count, the corpus
composition, the mandatory sampler-state restore, the manifest's per-entry
validation, the entries-not-commits stop condition, the once-per-run
context resolution, the schema version and target count, the strata
constants, the recovery criterion, and the minimal-pair set sizes. Two
narrative numbers were corrected as a result: the round-time range (the
distribution is skewed — median ~13 s, mean ~24 s — so a single range was
misleading) and the probe unit cost (it is DERIVED from event wall-clock
rather than logged, and the plan now says so).

**Feasibility result: all twelve proposed modules BUILDABLE** with no edit
to any existing module. Four findings changed the plan: the per-step series
are NOT free and need this line's own callback on the train loop's progress
hook (§6); the row-enrichment path hard-codes a registry id, so this line's
registry and its row builder must be designed as one unit rather than two
(§9.3, §9.5); the null canary cannot be a
zero-layer block and its exact construction is now pinned (§4.9c); the
capability scorer that scores a LIVE network already exists in an earlier
experiment and is the one to copy (§5.F); and a fail-loud raise inside the
recipe would be swallowed by the controller and converted into a rollback,
so the halt path now writes its marker and touches the sentinel BEFORE
raising (§4.12). The audit also named the single highest-risk item — the
schema-7 row builder, whose chain context is scattered across several live
objects — and the cheapest experiment that settles it, which is now the
phase B-0 gate.

**Council findings adopted:** the winner rule contradicted the
extreme-horizon stage, because that stage deliberately contains
bottom-stratum members and would have been "the deepest completed horizon"
(§4.8 now names the ranking rungs explicitly, and §4.6 is data-only); the
N3000 stage's semantics were undefined between a fresh probe and a resumed
one (§4.6 now pins the fresh probe and states why the original design's
resume path is not taken); pool-level shortfall had no protocol (§4.3);
diversity-cap displacement was a silent drop (§4.7); the deep-artifact
memory check had no construction method (phase C); the single-pass claim
and the epoch-wrap claim disagreed (§8.4 now caps at four tours per base);
population inference was not restricted to the unbiased lane (§16.1); the
memorization-cancellation argument was hand-waved (§8.7 now separates the
level shift, which cancels exactly, from the interaction, which does not);
and the cost table was not depth-corrected (§11).

**Council findings not adopted:** the recommendation to define the
extreme-horizon stage as a resume from the N1000 checkpoint. It is coherent
and it is what the original parallel campaign did, but it would make N3000
the only horizon in this ladder not measured as an independent probe from
the base, and it would introduce a dependency on exact restoration of probe
optimizer, RNG and data-order state — a partial restore looks correct while
silently being a different run. The cost saving that motivated it does not
apply under H1. Recorded here so the alternative is visible.

A separate review also caught a REGRESSION introduced by an earlier
rewrite: the fail-loud post-event validation had been dropped from the
document entirely. It is restored as §4.12.

### 17.3 Readiness round

A closing round asked one question — is this ready to implement? — with new
design proposals ruled out of scope. Both reviews returned NO-GO, and both
were right; six defects are now fixed:

1. The reuse map listed the row schema module as imported unchanged while
   the copy set required it copied — one module under two conflicting
   instructions, and the same conflict for the capability scorer. The
   conflict is now dissolved rather than arbitrated: nothing is imported
   from an experiment and nothing is copied from one (§9.3, H10a).
2. The claim that "the engine refuses to start in a dirty directory" was
   mis-attributed: that check lives in the previous campaign's LAUNCHER,
   not in the engine. This line must build its own, and now does (§2.5).
3. "Realized validation gain" was named but never computed; the label
   module could not have been written without inventing policy. Both serial
   labels are now pinned to exact row-level definitions (§5.G).
4. The schema copy would have carried a label whose source field this line
   never produces — an early symptom of inheriting a contract instead of
   defining one. This line defines the label against its own serial
   measurement (§5.G).
5. The pre-registered quotas deviate from the historical helper's numbers
   and the plan never said how the deviation reaches the code. It does not
   have to: this line's promotion module takes the strata budget from this
   line's own pre-registered constants, and the historical helper is not
   present in the line at all.
6. `inclusion_probability` was recorded for every lane without saying what
   it was a probability OF, and no estimand was declared — so a downstream
   weighted estimator could have treated a purposive case-control arm as a
   probability sample. The estimand is now declared and the field pinned
   per lane, with deterministic lanes carrying null rather than 1.0 and
   staged promotions carrying the cumulative product (§4.11). The B-0 gate
   gained a toy-universe frequency test against an independently written
   oracle, plus a resume-collision test.

Both reviews independently re-verified the anchor numbers, the corpus
manifest, the minimal-pair counts, the schema's required blocks and
selection fields, and the pass-cap arithmetic, and found no drift.

### 17.4 Wiring round (2026-08-26)

The three measurement families of §5.D, §5.E and §5.F had modules, had
tests, and had no path into a row. `cost_model`, `capability_probe` and
`representation_probe` were called by nothing outside `tests/`; the row
builder accepted a `cost` block and a `capability` block and the campaign
passed only the probe's own step-time summary; `representation` was not a
parameter of the row builder at all.

This is the line's recurring defect in its mirror image — **the measurement
was written and the bookkeeping was not** — and it fails the same way: a
tour would have run to completion, closed every event, passed every test,
and produced rows with a third of the recorded catalog missing.

**What changed.**

1. The three families are read inside the probe's dock window, in
   `probe_runner`, because after the restore there is no block left to look
   at. Their collaborators are REQUIRED constructor arguments, not optional
   ones: a default of `None` would not degrade a row, it would delete a
   third of what the probe exists to collect.
2. The analytic cost is assembled in `campaign` from an injected
   `analytic_cost(spec)`, so it lands on every row including the row of a
   candidate that never constructed — the only cost fact such a candidate
   has.
3. The row contract gained the three blocks as REQUIRED, each with a typed
   status of `measured` / `not_scheduled` / `not_measurable`, and it now
   refuses: a scheduled suite left unscheduled, a scheduled set missing from
   a measured suite, a set scored over zero pairs, a representation measured
   over an empty sample, a row without the analytic cost at any horizon, and
   — the load-bearing rule — **any family claiming `not_measurable` while
   its probe COMPLETED**. The row contract id is `scale1_line_row_v2`; no
   row was ever written under v1.
4. The capability schedule and set names moved INTO the row contract, which
   is what refuses a row that skipped a set, and `capability_probe` reads
   them rather than restating them. `cohort` likewise now reads the
   contract's `completed` status string instead of keeping its own copy.
5. The schedules are pre-registered (`preregistration.md` §9). A threshold
   outside the pre-registration can be relaxed after the data is seen, and
   relaxing one of these would look like a run that completed.

**A defect found while testing the above.** `campaign._run_rung` handed
`plan_promotion` the raw ranking, `previous.ranked`, where the callee's own
docstring says it receives the health-PASSED candidates. `rank_by_raw_drop`
sorts unmeasurable candidates last and the bottom stratum takes the tail of
that ordering — so every candidate that failed to construct was promoted to
N125, N400 and N1000, occupying bottom-stratum slots at every deep horizon.

The wasted probe is not the cost; an unbuildable block fails to dock in
microseconds. The cost is that the bottom stratum exists to teach a
predictor what a bad but REAL block looks like, and those rows carry no
series at all. With twelve unbuildable candidates in a pool of sixty — well
inside what the generator can produce — the entire eight-slot bottom quota
at N125 would have contained nothing measurable, while the event closed
clean and the suite stayed green. Fixed by passing `previous.healthy()`; a
construct failure is already fully recorded by its N50 row.

---

## 18. Raw-capture hardening (2026-08-26)

An external audit claimed that a large amount of collectable raw signal was
being destroyed before it reached a row. Every claim was re-verified against
source before it was allowed into this protocol; four did not survive and are
recorded as rejected rather than dropped in silence. The working document is
`PLAN_RAW_CAPTURE_HARDENING.md`, which carries the full evidence table and the
phase plan.

**Why this happens before the first tour, not after.** No tour has run, so the
schema is still free. After the first tour every gap becomes permanent: a
probe that was not recorded cannot be re-derived, because the candidate, the
optimizer state and the corpus window are all gone. Under H6 that makes this
the last cheap moment.

**What was found.** Fourteen places where a measurement was reduced or
discarded upstream of the recorder. Every one has the shape this line keeps
producing and which §17 already names: **the record was kept and the
measurement was skipped.** The field exists, the row validates, the suite is
green, and the number that carried the information is gone. Four of the
fourteen die inside the library and are covered by §2.5's named exception; the
other ten are this line's own and are covered by §6.1, §6.2, §9.5 and §9.6.

**What was rejected.** That the true learning rate needs an engine change — it
does not, `state_metrics()["current_lr"]` is a public accessor and the fix is
line-side. That weight and update dynamics need an engine change — they do
not, the callback already holds the island parameters. That `clip()`'s return
contract should be widened — it should not, the return value feeds a
control-flow decision, so the guard records its observation on itself instead.
And the claim that a row carries eleven raw per-step series, which is an
assertion rather than a count and is replaced by a number generated from the
schema.

**Decisions taken by the user on 2026-08-26.**

| # | Decision |
|---|---|
| D1 | The §2.5 engine exception is GRANTED, under its four standing conditions. |
| D2 | The §6.2 side-file store is adopted. |
| D3 | Per-candidate island weight and optimizer-state capture at horizon boundaries is adopted; the base is referenced by shared hash and never copied. |
| D4 | The §6.1 R5 sparse-capture schedule runs at EVERY horizon. Per-step series were never in question: they are recorded at every step of every probe, and the schedule governs only the expensive full pictures. |
| D5 | No tour runs until the §12 gate for this work passes. The whole argument for doing it now is that the schema is still free to change. |

---

## Appendix A — what the earlier work established, and what this line does with it

These are findings, not inherited behaviour. The line owns the
corresponding code (§9), so each one is a requirement on what it builds
rather than a property it receives.

- **Ladder semantics.** In the earlier recipe a rung tuple meant
  (keep-AFTER-rung, steps-AT-rung), and the first tuple's keep value also
  set the starting cohort — so the documented "50 then 10 then 3" ladder
  actually probed 50, then all survivors, then 10. This line states its
  probed counts directly (§4.3) and never encodes them as keep-after
  values.
- **Probe telemetry.** The earlier probe emitted seventeen keys, and
  `attached_loss_source`, the whole cost block, the per-layer gradient
  series, the optimizer-distance series and the gate series were absent.
  §6 is the list of what this line's own probe must emit instead.
- **Probe corpus.** Probing must not consume the training pass; the earlier
  work solved this with a separate corpus handle, and this line does the
  same, narrowed to a fixed region (§8.7).
- **Batch geometry.** A post-commit re-fit can hold tokens-per-step
  constant while changing the micro/accumulation split. This line pins the
  split instead (§8.6).
- **Checkpoint manifests.** A manifest that validates hash chain, path
  containment, file existence and payload hash on load makes checkpoints
  neither deletable nor movable while a run may still resume. This line's
  manifest keeps that property, which is why pruning happens only after a
  tour is sealed (§11).
- **Status files.** A periodically-written status file was observed stale
  mid-run while the round and event logs were correct. This line's
  monitoring reads the logs, and it writes no status file whose staleness
  could mislead.
- **The candidate band.** Leaving the band unset falls through to the
  reference scale's absolute numbers. This line derives it from the scale
  and recomputes it against the live model every event (§4.3.1).
- **Corpus and anchors.** The corpus is bilingual (English and Turkish),
  19.98B training tokens, vocabulary 26,112. The scale-1 anchor is
  8,896,146 measured parameters at dim 192.

## Appendix B — label semantics

- `raw_drops_per_rung[i]` = median(base - grown) over the trailing
  max(1, len//3) window at horizon i; POSITIVE means the candidate
  improved; None is unmeasurable and ranks last.
- Survival at a horizon = health-clean AND a measurable drop.
- Anchor delta = candidate loss - base loss on the fixed 8 batches;
  POSITIVE means worse than the base; worst delta is the single worst
  anchor; improved fraction is the share of anchors helped.
- Capability score = length-normalized log-probability preference over a
  minimal pair; each set reports its own chance baseline, and a flat line
  means "this test does not resolve at this scale yet", never "the model is
  not learning".
- Segment id advances on commit only and does not reset on rollback, so the
  segment-persistence label and the realized-gain join are durable.
