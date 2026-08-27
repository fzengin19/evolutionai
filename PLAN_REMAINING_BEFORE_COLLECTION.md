# What is left before the scale-1 line collects data

Written 2026-08-27, after the raw-capture hardening round
(`PLAN_RAW_CAPTURE_HARDENING.md`) closed and after an external review raised
two collection-time questions the round had not asked.

This file is the remaining-work list and nothing else. What was already done
is recorded in the other plan; repeating it here would turn this into a
progress report, and a progress report is the document nobody reads for what
is still missing.

---

## 0. Where the line stands

The **recording layer is complete.** Every gap the audit found (E1-E4 engine
window, L1-L12 line side) is closed: pinned in `protocol.md` before code,
implemented, and guarded by a test that was proved to fail when the behaviour
it guards was broken on purpose. 555 tests green. The engine has not been
touched since the A-2 window, and the library's failure set is unchanged.

The **wiring layer is deliberately unwritten.** `admission`, `round_loop`, the
composition root and the live readers the measurement families need do not
exist. That is not a gap in the plan — it is the next phase, and every
obligation it carries is written down (§2 and §3 below). A family whose reader
is missing today reports itself unmeasured **with a reason**, which is the
honest state and is enforced by the contract.

Concretely, one row at the deepest horizon carries **23 per-step raw series**
(one of them a per-layer vector), **205 raw scalar fields**, **12 derived
features**, and hash references into **6 kinds** of side-store artifact across
**6 streams**. One N1000 probe produces ~29,000 in-step numbers and ~1.18M
activation floats.

**No real tour has run.**

---

## 1. Collection-time findings — these must close before the long run

These three came out of a 2026-08-27 review. The review was written against
the OLD campaign's code, which this line shares nothing with (H10a), so each
point was checked against this line separately. Most did not apply. These did.

Their common property is why they are first in this file: **they cannot be
fixed after the data exists.** Everything in §2 and §3 can be written later
and the data is unaffected. These three change what is written down.

### 1.1 The anchor plan is not semantically stratified — OPEN

**What is already right.** The review's central point was that averaging a
validation loss over buckets destroys the strongest fit signal, and that the
breakdown cannot be recovered later. That defect does **not** exist here. The
anchor suite keeps the breakdown:

    anchor_observation.base_losses        per anchor
    anchor_observation.candidate_losses   per anchor
    anchor_observation.loss_deltas        per anchor
    anchor_observation.mean_loss_delta
    anchor_observation.worst_loss_delta
    anchor_observation.improved_anchor_fraction

So delta variance across anchors, worst-anchor delta and breadth of
improvement are all already derivable, at every one of the five horizons.

**What is wrong.** The anchors are the **first `ANCHOR_BATCH_COUNT` (8)
windows of the validation stream** — arbitrary consecutive windows, chosen for
being an exact interface match with the persisted stream definition, not for
covering anything in particular. The question the breakdown exists to answer
is *does this block improve everywhere, or does it trade one region against
another*, and that question needs the anchors to SPAN something. Eight
consecutive windows are a weak proxy for it.

**Why it is collection-time.** `AnchorPlan.fingerprint` hashes the plan, and
the base arm is cached against that fingerprint precisely so a changed plan
cannot reuse an old measurement. That is the right design and it is also why
this cannot be changed mid-collection: rows written under two plans are not
comparable, and the whole point of the fixed anchor suite is that it is fixed.

**What to do.**
1. Decide what the anchors should span, and pin it in the pre-registration
   with the reason — not in `retention_probe.py`. A plan composed in code can
   be recomposed after the data is seen.
2. Decide `ANCHOR_BATCH_COUNT`. It is 8. If the anchors are to be stratified,
   8 buckets is few; the cost is a forward pass per anchor per arm per
   scheduled horizon, so state the arithmetic before choosing (§6.3
   discipline).
3. Keep `plan_id` / `version` moving with the change, so a row collected under
   the old plan is mechanically distinguishable rather than distinguishable by
   memory.

**Do NOT** treat this as "add more anchors". Adding arbitrary windows makes
the same weak proxy larger.

### 1.2 The label's noise floor has never been measured — OPEN

**The finding.** Nothing in this line probes the same candidate twice under a
different common-random-number seed. Without that number, the ceiling on any
predictor is unknown, and a fitted R² of 0.04 cannot be told apart from a
fitted R² that has hit the ceiling. The distinction decides whether the next
move is "better features" or "a different target", and getting it wrong costs
a whole analysis round.

**Why it belongs to THIS phase.** It is a measurement, not a modelling
decision. This phase's entire job is measurement, and §5 of the protocol
already refuses to commit to a prediction target precisely so the choice can
be made from measured evidence. The noise floor is that evidence.

**It does not conflict with H8.** H8 forbids identical-data replicate runs:
repeating a tour on the same corpus region measures the response to one
dataset. This is the opposite — the SAME candidate on DIFFERENT data, which is
exactly what isolates the label's own variability from the candidate's.

**What to do.**
1. Pin the design in the pre-registration before any code: how many
   candidates, drawn from which lane, re-probed how many times, at which
   horizons, with which seeds. It is a lane, so it needs an inclusion
   probability and a `probability_origin` like every other lane (§4.11), and
   it is **not** population-representative, so it may never be pooled with
   `outcome_blind_random` (H5).
2. Report the retest spread per horizon. The interesting number is not one
   scalar: the noise floor at N50 and at N1000 are different quantities and
   the ratio between them is itself a finding about how much a short probe
   can possibly say.
3. State the cost. A repeat lane spends probe time that buys no new
   candidates, and that trade should be visible in the plan rather than
   discovered in the budget.

### 1.3 The grouping key for cross-validation is not pinned — OPEN (small)

§12 phase F requires "grouped folds and permutation nulls" and §8.3 derives a
`fold_assignment` seed, but **what the groups ARE is written nowhere.** One
candidate contributes rows at up to five horizons; splitting rows at random
puts the same candidate in train and test and makes any model look better than
it is.

The key is probably the candidate, but a candidate's genome is drawn from a
generator that can produce near-duplicates, and near-duplicates leak the same
way. Pin the key AND state what makes two rows "the same group" — the
`diversity_signature` already on every row is the obvious candidate for that
and it is already collected.

This is an analysis-time rule, so it does not block collection. It is here
because it is one sentence and it will be forgotten otherwise.

---

## 2. The composition root's definition of done — 10 recorded obligations

Items **2 through 11** are the obligations; item 1 is listed for context and
is already discharged. They are written out in full in
`PLAN_RAW_CAPTURE_HARDENING.md` and summarised here so the remaining-work view
is complete, and they share one shape
worth naming: **each is a collaborator the runner asks for politely and does
without quietly.** That is correct design — a probe must not die because a
collaborator is missing — and it is exactly why the root needs a test that
each one is present, rather than a reviewer noticing later.

| # | obligation | what breaks silently without it |
|---|---|---|
| 1 | Store what the engine reports (E1-E4) | *(context — already done: the runner consumes it)* |
| 2 | Attach `pre_projection_observer` to the train loop | E4's gate series is empty and looks complete |
| 3 | Dock handle exposes `optimizer_metrics` | the LR series silently falls back to a confident `0.0` on the schedule-free path |
| 4 | Inject a `SideStore` **and** a chunk-manifest path | the biggest per-pair family is dropped; chunk recovery degrades to walking the whole store |
| 5 | Draw probe batches through `ProbeRegion`, write `DrawnBatch.as_row_value()` and `data_identity_block(...)` | L6's window identity has a producer and no consumer |
| 6 | Draw the fixed diagnostic batch once per tour, hand the SAME object to every candidate | a full capture series where every number is incomparable to every other candidate's |
| 7 | The activation sampler runs under `no_grad`, in eval, restoring the training flag | the instrument changes the run it observes |
| 8 | The memory reader resets the peak at probe start, once per probe | every candidate after the biggest one reports the biggest one's peak |
| 9 | Inject `read_allocated_bytes` | the per-step memory series is a column of non-finite values |
| 10 | `admission` written, injected, emitting its own observation | the trigger's input window is unrecorded; the event says a rule name and a constant |
| 11 | `round_loop` writes one §6.6 record per round | the rounds stream is empty and both serial labels are unmeasurable |

Items 7, 8 and 11 carry their own acceptance evidence and cannot be discharged
by inspection:

- **7** is proved the way the engine window was: a fixed-seed segment on the
  real device whose loss curve is **bit-identical** with capture on and off.
- **8** cannot be checked by the runner at all; only the root's own test can.
- **11** is proved by the §6.6 reconstruction invariant — the segment
  trajectories rebuilt from the rounds stream must match the `SegmentHistory`
  the decider recorded independently at event open, compared over finite
  entries on both sides.

---

## 3. Modules that do not exist

From §9.4's list, still unwritten:

- **`admission`** — the stall&grow trigger. Its rule's semantics are now
  written out in `protocol.md` §6.5, read off the earlier tournament's
  documented trigger as EVIDENCE under H10a: this line writes its own module
  and proves the match by test, never by import or copy. It is injected as a
  `SaturationDetector` subclass into `GrowthControllerImpl(detector=...)`,
  which is a real ABC injection point, so the engine stays closed.
- **`round_loop`** — rounds, validation, and one §6.6 record per round.
- **`checkpoints`** — write and manifest.
- **`launcher`** — the composition root; fresh-tour and resume entrypoints.
- **`analysis_adapter`** — the schema-7 bridge, with the §9.3 parity oracle.
- **The live readers the root must inject** — the capability scorer, the
  activation sampler, the memory reader, the dock handle.

---

## 4. Gates, in order

| gate | what it certifies | state |
|---|---|---|
| A-1 / A-2 | the engine window; bit-identical curves across six configurations | **passed** |
| B-0 | one row through the real controller on the real GPU; context freshness | **passed** |
| B | the §9.4 modules and the §6 measurements, with the parity oracle | in progress — the measurement half is done, the module half is §3 |
| **B-1** | the growth moment reports itself: no `growth_moment_*_unobserved` flag on a live event | blocked on `admission` |
| **B-2** | the movement gate certifies one REAL event's rows, and the disconnection proof re-runs against that same cohort | blocked on the live readers |
| C | dry run at tiny horizons; all six stream kinds; pinned batch validated at the deepest chain point | after B |
| D | soak; two natural growth fires; per-candidate-step cost at two chain depths | after C |

**B-2 carries a trap worth restating.** The movement gate exists and proves
itself by disconnecting each family in turn. What it cannot do yet is run on
real rows, because the live readers are the root's to supply. Running it on
stub rows would prove that the stub moves, which is the question it exists to
avoid answering — `certify` refuses a cohort too small to have come from a
real event, and that refusal is the guard against exactly this shortcut.

---

## 5. Analysis-time notes — recorded, not blocking

These came from the same review and are real, but none of them is a collection
gap: the raw data they need is already stored. They are written down so they
are not rediscovered from scratch when the analysis phase opens.

- **Curvature, not tail slope.** `late_slope` is a least-squares fit over the
  last third of a probe, which is a noisy estimator of curvature. The full
  per-step loss series is stored, so the whole curve shape can be fitted
  instead. Caveat that matters: the ladder's rungs are **separate fresh
  probes** with different CRN seeds, not points on one candidate's single
  curve, so a fit across rungs is a cross-probe fit and must be treated as one.
- **Gate trajectory, not gate median.** Whether the gate opens monotonically
  or opens and retreats is the informative thing, and the median hides it.
  `gate_value_series` and `gate_pre_projection_series` are per-step, so both
  are derivable.
- **The continuous form of `dead_layer_count`.** The "new block's share of
  total gradient" the review asks for does not exist in this architecture —
  the base is FROZEN and has no gradient, which is the point of the efficient
  frozen-base growth. The equivalent signals are stored:
  `island_layer_grad_rms_series` (per layer, per step), `island_update_norm`,
  `update_to_weight_ratio` and `grad_to_weight_ratio`.
- **Effective dimension is far below the feature count.** Features derived
  from 23 series are algebraically dependent. This is not a problem in itself;
  it is a reason the grouped folds of §1.3 matter more than they look.
- **The 12 features in `features.py` are not a target.** They are what is
  implemented. The design defers feature choice to analysis precisely so the
  catalog can grow from the stored series without re-collecting anything.

---

## 6. Deliberately not doing

Recorded so they are not proposed again.

- **No growth-versus-no-growth control arm** (H7, Q7). The axiom answers it.
- **No identical-data replicate tours** (H8). §1.2's retest lane is a
  different thing and the difference is stated there.
- **No hand-tuned selection rule.** The predictor decides later, from this
  data.
- **No prediction target chosen now** (Q14). Choosing one before the noise
  floor of §1.2 is measured is choosing it blind.
- **No new campaign or A/B.** One line, one goal.

---

## 7. Housekeeping

- **`README.md` of the line is stale.** It says 334 tests, 11 per-step series
  and 92 scalar fields, and lists as unwired three families that are wired.
  The current numbers are 555 / 23 / 205. The front door of the line should
  not misdescribe it.
- **20 commits sit on `raw-capture-hardening`, unmerged.** The merge decision
  is the user's.
- **`scripts/setup_evoenv_gpu.sh`** was swept into commit `67e5dd2` by a
  `git add -A` and has been restored to untracked. Whether it belongs in the
  repository is an open decision about the user's own file.
