# PLAN — Raw-Capture Hardening for the Scale-1 Data Factory

> Status: 2026-08-27. **Phase 0 frozen into the protocol (A-1). Phase 1 —
> the engine window (A-2) — implemented, bit-identity gate green. Phase 2
> under way: item 0, L1, L3 and L7 are done.** Two items remain before A-2
> can be SIGNED OFF; they are named in §6.1 rather than left implied.
> Of those, the docked-island gate configuration is now CLOSED; what remains
> is entirely composition-root work that cannot be discharged until the root
> exists.
> Written after an external audit of the line claimed that a large amount of
> collectable raw signal is being destroyed before it reaches a row. Every
> claim in that audit was re-verified against the source before it was
> allowed into this document; the claims that did not survive verification
> are listed in §2 so nobody re-litigates them later.
>
> **Scope:** the line at `experiments/data_factory/2026-08-24-scale1-line/`.
> This plan does not open a new campaign, does not add an A/B arm, and does
> not touch the selection rule. It only changes WHAT IS RECORDED.
>
> **Why now:** no tour has run. The schema can still be fixed for free.
> After the first real tour, every gap here becomes a permanent hole in the
> dataset, because a probe that was not recorded cannot be re-derived — the
> candidate, the optimizer state and the corpus window are all gone.

---

## 0. The principle this plan applies

> **Maximum data is not maximum file size. It is the maximum of information
> that cannot be reproduced later, stored without perturbing the experiment.**

Two consequences, and both cut:

- A high-dimensional measurement crushed to a scalar at collection time is
  gone forever. A small activation sample kept verbatim lets every future
  spectral, sparsity, moment and outlier feature be derived offline.
- A full snapshot at every step is not "more data", it is a slower probe and
  a different experiment. Full pictures go on a sparse, PRE-REGISTERED
  schedule; cheap summaries and sketches go on every step.

This plan is a direct application of H6 (*collect the maximum*) and of the
recurring defect the line keeps producing, named in `CLAUDE.md`:

> **The record was kept; the measurement was skipped.**

Every gap in §1 has exactly that shape. The field exists, the row validates,
the test is green — and the number that would have carried the information
was reduced or discarded upstream of the recorder.

---

## 1. Verified gaps

Each row was confirmed by reading the cited source on 2026-08-26. Nothing
here is inherited from the audit on trust.

### 1.1 Engine-side losses (information dies before any callback runs)

| # | Gap | Evidence | Why it matters |
|---|---|---|---|
| E1 | `TrainLoop._effective_step` returns bare `0.0` on **four distinct** abort paths — no batch, zero tokens, non-finite window loss, non-finite gradient — and `run_segment` maps any non-finite step loss to `0.0` as well. The progress hook receives only that float. | abort paths `evolutionai/training/loop.py:447,459,466,504`; substitution `loop.py:677-678`; hook `loop.py:701-710` | A discarded step is indistinguishable from a genuine zero loss. A candidate that poisons every window can therefore present as the best candidate in the pool. This is the single most dangerous item in this plan. |
| E2 | The pre-clip gradient norm is computed, returned into `clip_return`, and used **only** for the `< 0.0` sentinel test, then dropped. | `evolutionai/training/loop.py:483,499` | Step violence — how hard the optimizer was pulling before the leash — is a first-order mechanism signal and is currently unobservable. |
| E3 | Worse than E2: `NaNGuardImpl.clip` returns `max_norm_f` (**not** the true norm) whenever it actually clips. | `evolutionai/training/grad_guard.py:110-116` | Forwarding the return value is not sufficient. On every clipped step the true magnitude has already been destroyed inside the guard. The guard, not just the plumbing, has to record it. |
| E4 | `project_learnable_gates_` runs after `optimizer.step()` and **before** the progress hook fires. | `evolutionai/training/loop.py:511` | The line can only ever observe the post-projection gate. Boundary pressure — the optimizer pushing a gate past `[0,1]` and being pulled back every step — is invisible, and it is exactly the signature of a block fighting its own admission. |

### 1.2 Line-side losses (the signal reaches the line and the line discards it)

| # | Gap | Evidence | What is lost |
|---|---|---|---|
| L1 | Applied learning rate is read from `snapshot.lr`, which is `0.0` for the whole segment when `schedule is None` (the schedule-free path). | `loop.py:648-655,688,708`; `step_series.py:144` | The `lr_series` is not merely missing on the sf path — it is **wrong**, recording 0.0 while a non-zero eta is applied. See §2.1: this is fixable without the engine. |
| L2 | Island weight norm, distance from init, realized update norm, update/weight and grad/weight ratios are promised by the protocol and exist nowhere in the code. | promised at `protocol.md:722` §5.E; absent from `features.py:187-209` and from `StepSeries` | No series carries weight state, so these cannot be derived offline either. Pure bookkeeping-without-measurement. |
| L3 | `step_seconds` is measured from the START of callback *N-1* to the START of callback *N*, so it includes the previous callback's own reduction and host-sync cost. | `step_series.py:139-141` | Observer cost is charged to the candidate. A deeper candidate emits more per-layer reductions and therefore looks slower than it is — a systematic bias correlated with the very structure being ranked. |
| L4 | Per-pair capability results (both sentence log-probs, margin, token counts, drop reason) are computed and collapsed into a correct/scored counter. | `capability_probe.py:139-146` | The cheapest high-value addition on this list. Margin distribution, per-pair movement and calibration are all derivable from what is already computed. |
| L5 | The representation probe reduces two activation matrices to five scalars and discards the matrices. | `representation_probe.py:143-152` | Spectrum, token-level effect, sparsity, moments, outliers and every future representation metric are unrecoverable. |
| L6 | `ProbeRegion.batch` draws window starts and passes them straight into `batch_from_starts`; the starts themselves are never returned or recorded. | `probe_region.py:126-131` | Data identity rests on a seed alone. Any change to the RNG path or the region arithmetic silently re-defines what "the same batch" means, with no stored evidence to detect it. |
| L7 | `identity_preserved` is a boolean. | `probe_runner.py:72` | A candidate at the tolerance edge and a candidate at exactly zero deviation are recorded identically. The magnitude is the measurement; the boolean is the verdict. |
| L8 | `ChainContext` carries scalars only — last validation loss and counters. | `chain_context.py:26-44` | "What learning regime was this candidate tried in?" has no answer in the row. The pre-growth train/validation history, the trigger's own input window, and optimizer saturation at the growth moment are all absent. |
| L9 | `late_labels` derives two outcome scalars and is not wired. | `late_labels.py:20-33` | Without the raw per-round stream after the commit, no alternative future horizon can be defined later. The label set is frozen at the moment of collection instead of at the moment of analysis. |
| L10 | Cost is analytic plus a wall clock; memory is not decomposed. | `cost_model.py:79-85`; `step_series.py:190-218` | Parameter bytes / optimizer-state bytes / activation bytes and before-dock / after-dock / peak / after-restore allocator snapshots are all recoverable at collection time and only at collection time. |
| L11 | `_validate_probe` accepts `probe is None`, and returns valid early when `crn_grown_loss_series` is `None`. Only the layer-gradient series is length-checked. | `row_contract.py:521,536-548` | The contract cannot currently refuse a hollow row in a context where it should. Given the line's own failure history (a bottom-stratum defect on 2026-08-26 promoted every construction failure to all four horizons), this is the guard that should have caught it. Three further holes of the same shape were found while closing L4, L5, L8 and L10 and belong to this item: the capture-point geometry is unvalidated (the pre-registration pins 256 x block width and a sampler returning 64 rows produces rows that validate — the schedule guard moved to sample rows); `representation.captures` goes entirely unchecked when the family reports `not_measurable`, so a writer that omitted the key would pass; and `growth_moment` accepts a section marked `measured` that carries no digest, which is the hollow-row hole closed for capture points reopened one section over. |
| L12 | A row is written once, at the end of the probe. | `probe_runner.py` (`ProbeResult.as_probe_block`) | A process death during an N1000 or N3000 probe destroys every measurement taken up to that point. |

---

## 2. Claims that did NOT survive verification

Recorded so they are not re-raised.

### 2.1 The true learning rate does not need an engine change

`sf_normuon.state_metrics()` already returns `current_lr`, documented as *"the
effective eta ACTUALLY applied this step (`eta * min(1, t/warmup)`)"*
(`evolutionai/training/optimizer/sf_normuon.py:230-235`). It is a public API,
explicitly the sanctioned read (*"Callers read ONLY this API — no hand-digging
into `optimizer.state`"*).

Precisely how far the line has gone, since the distinction matters: the
collector is **designed** to call it once per step — `StepSeriesCollector`
takes an injected `optimizer_distance` callable, and `probe_runner.py:303`
reads it off the probe handle as `getattr(handle, "optimizer_distance", None)`.
Whether that handle actually exposes `state_metrics()` is decided by the
composition root, which is on the README's *"Not yet written"* list. So the
per-step call is a designed path, not a demonstrated one. The substance is
unaffected: it is a public API and the fix is line-side (L1). The wiring must
be confirmed, not assumed, when the root is written.

One caveat to carry into implementation: the same docstring warns that
`state_metrics()` costs a host sync and is intended for a ~100-step telemetry
cadence. The line intends to call it per step. That is defensible here — the
probe optimizer holds island parameters only — but the cost must be
**measured** on the real device during Phase 2 and recorded, not assumed. The
protocol already carries this as a known bounded cost (`protocol.md:812`).

### 2.2 Weight and update dynamics do not need an engine change

The step callback already receives the live island parameters. Weight norm is a
direct read; update norm needs the callback to hold its own copy of the
previous step's island weights. The island is small by construction. Line-side
(L2).

### 2.3 Changing `clip()`'s return contract is the wrong fix

The audit proposed returning a richer value from `NaNGuardImpl.clip`. Rejected:
the return value feeds a control-flow decision in `_effective_step`, and other
callers may read it. The correct shape is a pure observation — see §3.2.

### 2.4 "11 raw per-step series" is unverified, in both directions

`StepSeries` holds seven step-aligned lists (`step_series.py:39-46`), plus the
base-loss series assembled in `ProbeResult`. The README claims 11
(`README.md:70`). The discrepancy is not itself a defect, but the number is
currently an assertion rather than a measurement. Phase 0 replaces it with a
count generated from the frozen schema.

---

## 3. Engine decision

**Verdict: the engine must be touched, in three places, additively, for
observation only.** E1, E2/E3 and E4 cannot be recovered from outside
`TrainLoop` — the information is destroyed inside `_effective_step` before any
callback can see it. Every other gap in this plan is line-side.

Protocol `§2` currently declares `evolutionai/**` do-not-touch
(`protocol.md:116`). This plan requests a **narrow, named exception**, which
Phase 0 writes into the protocol explicitly rather than leaving as an informal
allowance.

### 3.1 The transport already exists and is empty

`ProgressSnapshot` carries `extras: dict[str, float]`
(`evolutionai/core/types/progress.py:27`). `TrainLoop` currently constructs it
as `extras={}` (`loop.py:709`). The only existing consumer forwards it
unchanged (`periodic_checkpoint.py:208`).

Populating it therefore requires:

- no new interface and no new type,
- no subclassing and no monkey-patching (§3.9 of the master plan holds),
- no copy of the step loop (H10 holds),
- no import of `experiments/` from `evolutionai/` (the dependency edge is
  unchanged and still one-way),

and it breaks no existing consumer, because today every consumer receives an
empty dict.

If a non-float value proves necessary (an abort reason as a string), the
annotation on `extras` widens; the alternative — encoding a reason as a float
code — is rejected, because a magic number in a dataset is exactly the kind of
undocumented constant this project has already been burned by.

### 3.2 The three changes

**E1 — step outcome.** `_effective_step` reports, per step: whether the
optimizer actually stepped, the window's token count, the finite flag, and the
abort reason when it aborted. The returned float is unchanged; the loop stops
laundering a discarded step into `0.0` at the recorder's boundary. `run_segment`
likewise records the pre-substitution value alongside its `0.0` fallback.

**E2/E3 — clip observation.** `NaNGuardImpl` records its own last measurement
on itself: true pre-clip norm, whether it clipped, whether the gradient was
finite. `clip()`'s signature, return contract and control flow are untouched.
`TrainLoop` reads those attributes into `extras`.

*Staleness is the trap here, and it is the recurring defect in miniature.*
Three paths would otherwise leave the previous step's numbers standing and
have them read as this step's measurement:

- `NaNGuardImpl.clip` early-returns `0.0` when no parameter carries a
  gradient (`grad_guard.py:72-73`) without measuring anything;
- `_effective_step` falls back to `torch.nn.utils.clip_grad_norm_` when
  `grad_guard.clip` is absent (`loop.py:482,490`);
- the same fallback runs when `clip` raises a guard-contract error
  (`loop.py:485-489`).

Therefore: the guard **clears** its observation attributes at the top of every
`clip()` call, so a path that measures nothing leaves nothing behind; and the
loop writes `null` plus a reason into `extras` on both fallback paths. A stale
number presented as a fresh measurement is worse than a missing one, and the
Phase-0 presence semantics forbid it.

**E4 — pre-projection gate.** The gate scalar is read immediately before
`project_learnable_gates_` and carried in `extras` next to the post-projection
value the callback already observes.

*This is the only change that adds a host sync,* and the loop declares a sync
budget it must not break: `_effective_step` documents *"THE single host sync
of the window"* and *"no per-micro `.item()`"* (`loop.py:405-406,455-457`).
Materializing a gate scalar every step would violate that invariant for every
training run, not just for probes. Therefore the read is **conditional on an
attached observer**: probes always attach one and pay the cost knowingly;
production segments attach none and pay nothing. The §3.3 acceptance gate
measures the cost on the real device rather than accepting the argument.

### 3.3 Acceptance gate for the engine window

Non-negotiable, and it runs on real hardware with real components:

- A fixed-seed segment produces a **bit-identical loss curve** before and
  after the change. Not "close" — identical. If it is not, the change is
  reverted, not explained.
- Step-time overhead on the real device is measured and recorded. All three
  reads are host-side scalars or already-materialized values; a measurable
  regression means the implementation is wrong.
- `import-linter`, `scripts/check_naming.py` and
  `tests/architecture/test_layering.py` stay green.
- The line still imports nothing but `evolutionai/**`, and
  `tests/test_line_isolation.py` stays green.

---

## 4. Phases

Each phase ends at a user-approved gate (H12). No phase begins before the
previous one is approved.

### Phase 0 — Freeze the raw-record contract (no code, no engine)

Amend `protocol.md` and `preregistration.md` — and `PLAN_SCALE1_DATA_FACTORY.md`
byte-identically with the protocol — to pin the items below.

The byte-identity requirement is live, not aspirational: both files hash to
`b12186ce55093a7b5a47dac528e8c323` as of 2026-08-26, so every amendment is
applied to both and the hashes are re-compared before the phase closes.

1. **Field roles.** Every field in the row declares one of `raw`, `derived`,
   `label`, `audit`. Only `raw` is a collection obligation; `derived` is
   regenerable offline and therefore never a reason to re-run a probe.
2. **Presence semantics — extend what exists, do not invent a parallel.**
   `MeasurementStatus` is already defined (`row_contract.py:69-81`) with
   exactly the three states this needs — `MEASURED`, `NOT_SCHEDULED`,
   `NOT_MEASURABLE` — and `preregistration.md:295` §9.4 already pins which
   one wins. Today it applies at **measurement-family** granularity. Phase 0
   extends the same enum down to **field and step** granularity: every
   measurement is `MEASURED`, or one of the two absent states carrying a
   reason. No bare `NaN`, no substituted `0.0`, anywhere. This is what makes
   E1 a schema rule rather than an implementation detail — and it is an
   extension of the line's existing vocabulary, not a second one beside it.
3. **Alignment.** Every step-aligned series has one entry per step, all series
   share one length, and that length reconciles with `steps_requested` and
   `probe_status`.
4. **Leakage.** `PREDICTOR_INELIGIBLE_PATHS` exists with twelve entries
   (`row_contract.py:234-247`) and covers identity, lane and seeds — but
   **not** commit outcome, winner status or any late label. Phase 0 extends
   it to cover those, and the exclusion becomes mechanically enforced rather
   than a convention. Lands in protocol §5.H, which already exists.
5. **Stage discipline — new fields, on existing machinery.**
   `measured_at_stage` and `eligible_from_stage` do **not** exist today; this
   plan introduces them. They build on what does exist: the `Horizon` enum and
   `stage_for_horizon` (`row_contract.py:250-264`), which is already
   deliberately strict about non-rung step counts. Once introduced they are
   validated, so a field measured at N1000 can never enter an N50 feature.
6. **Side-file store.** Content-addressed, compressed, each entry carrying
   hash, shape, dtype and schema id; the row references entries by hash. The
   base model is referenced by a shared checkpoint hash and is never copied
   per candidate. This is the mechanism that makes L5 and the weight/optimizer
   captures affordable.

   The store's contents are enumerated here in full, so that nothing gets a
   home by accident and nothing is dropped without a stated reason:

   | Entry | Cadence | Note |
   |---|---|---|
   | Initial and final island weights | per candidate per horizon | island only; base by shared hash |
   | Final optimizer `state_dict` | per candidate per horizon | island-only optimizer, so bounded |
   | Initial and final RNG states | per candidate per horizon | tiny, and it is the evidence that a replay is a replay |
   | Activation input/output samples (L5) | sparse schedule | with sample ids, shape and dtype |
   | Weight and gradient direction sketches | sparse schedule (`0,1,2,4,8,…,final`) | sketches, not full tensors |
   | Token-level diagnostics on a fixed diagnostic batch — target NLL, rank, entropy, top-k margin | sparse schedule | the batch is fixed and pre-registered, identical for every candidate |
   | Post-commit sparse weight/gate snapshots of committed blocks | per round after a commit | depends on the round loop; lands with Phase 2 item 6 |

   The last four were proposed in the audit and would otherwise have been
   dropped in silence — which is the same shape as the defect this plan
   exists to close.
7. **Sparse-capture schedule.** The steps at which full pictures are taken —
   `0, 1, 2, 4, 8, …, final` — are pre-registered, not chosen in code, and
   are identical for every candidate regardless of how it is performing.
   Telemetry that opens up only for winners manufactures outcome-dependent
   missingness. This lands as a new subsection of `preregistration.md` §9,
   *Measurement family schedules*, which already carries per-family
   per-horizon schedules (`preregistration.md:244`) — the same document, the
   same shape, one more family of captures.
8. **Named engine exception.** The `evolutionai/**` do-not-touch rule gains
   its §3.2 exception in writing, with the acceptance gate of §3.3.
9. **The series count** becomes a number generated from the schema (§2.4).

**Explicitly out of scope for the main line** (recorded so it is not
reintroduced): full vocabulary logits per step; full gradient, activation,
attention or SSM state per step; a synchronizing profiler or
`state_metrics()` sweep on every step of the full model; anything that reads
optimizer privates or patches the step loop; any intermediate evaluation that
does not restore model mode, RNG and sampler state.

**Gate:** user approves the frozen contract.

### Phase 1 — The engine window (requires the §3.2 permission)

E1, E2/E3, E4, test-first, plus the §3.3 acceptance gate. Nothing else in the
engine is touched in this phase, and the phase does not proceed to line code.

**Gate:** bit-identical loss curve demonstrated on the real device.

### Phase 2 — Line-side collectors (no engine)

**Item 0 comes first and is not optional: consume what Phase 1 emits.**
Phase 1 makes the engine tell the truth; on its own that changes no row. The
`StepSeriesCollector` must read the E1–E4 fields out of `ProgressSnapshot.extras`
and record them:

- the discarded-step outcome becomes `null` plus a reason in the loss series,
  replacing the laundered `0.0` — this is the whole point of E1;
- token count, finite flag and `optimizer_step_applied` become step-aligned
  series;
- pre-clip norm, clipped flag and gradient-finite flag become step-aligned
  series, honouring the §3.2 null-on-fallback rule;
- the gate series splits into pre-projection and post-projection values.

Stated explicitly because omitting it would invert the project's recurring
defect into a new form: the measurement taken and the record skipped. Phase 1
is not complete until Phase 2 item 0 stores its output.

Four implementation constraints, each of which would otherwise be discovered
by writing the wrong thing first:

- **L1 — one call, two readings.** `state_metrics()` costs a host sync, and
  the collector already calls it once per step for the relative distance. The
  learning rate must come out of that SAME call, not a second one, or the
  probe pays double for a number it was already fetching. And the row records
  `lr_source`: on the scheduled path `snapshot.lr` is correct, on the
  schedule-free path only the optimizer's reading is, and a reader must not
  mistake two different instruments for one series.
- **L2 — name the iterate.** On the schedule-free path the callback fires
  AFTER `train_point` restores `p.data`, so the weights being observed are the
  averaged iterate X, not the fast iterate Z. The update-norm series therefore
  measures X's motion. That is a fine thing to measure and a terrible thing to
  leave unlabelled, so the field documentation names the iterate.
- **L3 — do not overclaim the separation.** E4's gate read happens INSIDE the
  effective step, where the callback's own clock cannot see it. The
  observer-cost series can account for the callback and nothing else. Say so
  in the field documentation rather than implying a clean split.
- **L4 — decide where the pairs live BEFORE writing them.** The four small
  Turkish sets are small enough to sit in the row. `blimp` and `turblimp`
  (N400+) are thousands of pairs and belong in the section 6.2 store, which
  has no line for them yet. Add it when the decision is made; a family with no
  declared home is a family that quietly does not get collected.
  **DECIDED 2026-08-27** in `protocol.md` §6.2 and implemented: small sets in
  the row, large sets in the store.
- **D3 — decide before implementing, exactly as L4's home was.** The store
  serializes payloads as JSON, which is right for pair records and sketches
  and is what makes an entry readable without the library that wrote it. §6.2
  also lists initial and final island weights and the optimizer `state_dict`
  per candidate per horizon. A one-million-parameter island as JSON is roughly
  18 MB before compression, twice over, across a hundred candidates at N50 —
  gigabytes and real serialization minutes per event. When D3's weight capture
  lands, either MEASURE that cost on a real island and accept it, or add a
  binary payload path to the store. What must not happen is the store's
  current design quietly capping what D3 promised.

Then L1 through L10, ordered by value-per-risk:

1. L1 true LR, L3 observer-cost separation, L7 identity magnitude — small,
   independent, each closes a wrong-or-missing number in an existing series.
2. L2 weight and update dynamics — closes the protocol's §5.E promise.
3. L4 per-pair capability records — highest value for the least work.
4. L6 window starts, plus batch/micro-batch geometry and corpus/tokenizer
   hashes.
5. L5 activation samples and L10 cost/memory decomposition — the first
   consumers of the Phase-0 side-file store.
6. L8 chain-context history and L9 the raw post-commit round stream.

**Gate:** each family demonstrates a real measurement on the real device, not
a populated field.

### Phase 3 — Contract hardening and the chunk journal

Two obligations recorded here as they were discovered, so Phase 3 does not
have to rediscover them:

- **`_validate_capability` must learn the shape L4 introduced.** A completed
  probe at N400 or deeper must carry a digest REFERENCE for each scheduled
  large set in `large_set_pairs`, and in-row `pairs` for each small set. Today
  the stored case and the not-retained case are told apart only by which key
  is present (`digest` versus `status`), so a future edit that drops the
  routing still validates — and so does a large set that scored but arrived
  with empty records, which currently falls through with no reference at all.
- **The same for L6's data-identity fields** once they exist.

Then L11 and L12. `_validate_probe` gains the Phase-0 rules and starts refusing a
hollow row where today it accepts one. The chunk journal makes a probe's
measurements durable before the probe completes: append-only, hashed, sealed
into the row on completion. An incomplete probe still never enters ranking —
but its raw data survives.

**Gate:** a deliberately killed N1000 probe leaves recoverable, verifiable raw
data on disk, and a hollow row is refused with a specific reason.

### Phase 4 — A measurement gate, not a bookkeeping gate

Extend the B-0 gate with, per measurement family, a check that the family's
values actually **move** across candidates and across steps — not merely that
the field is populated. This is the mechanical guard against the line's
recurring defect, and it follows the rule the project already learned the hard
way: **a guard must test behaviour, not text.** A test that greps source for a
forbidden token does not enforce the rule; the clock guard missed
`perf_counter` and the language guard knew only Turkish letters.

**Gate:** the gate provably fails when a family is silently disconnected —
demonstrated by disconnecting one on purpose.

---

## 5. Decisions — answered 2026-08-26

| # | Decision | Answer |
|---|---|---|
| D1 | Grant the §3.2 engine exception? | **GRANTED**, under the four standing conditions, written into `protocol.md` §2.5 as a named exception that does not generalize. |
| D2 | Side-file store on or off? | **On.** `protocol.md` §6.2. |
| D3 | Per-candidate island weight and optimizer-state capture at horizon boundaries? | **On**, island only. The base is referenced by shared checkpoint hash and never copied. |
| D4 | Which horizons does the sparse-capture schedule cover? | **Every horizon.** The question as first posed was badly framed and caused a real misunderstanding worth recording: per-step series were never in scope for it. They are recorded at EVERY step of EVERY probe at EVERY horizon. The schedule governs only the expensive full pictures, whose per-step capture would slow the probe and charge the candidate for its own instruments. Pinned in `preregistration.md` §9.6. |
| D5 | Does this plan block the first tour? | **Yes, by construction**, and this is now in `protocol.md` §18 rather than in a working document. |

### 5.1 Where these phases live in the protocol

This document's phases are mapped onto the protocol's own §12 ladder, so the
line has one gate list and not two:

| here | protocol §12 | state |
|---|---|---|
| Phase 0 | extends phase A, recorded as **A-1** | **done** |
| Phase 1 | **A-2**, the engine window | **implemented; two items open (§6)** |
| Phase 2 | phase B — §6 now contains the new items, so B covers them | pending |
| Phase 3 | phase B — §9.5 validator obligations and §9.6 chunk journal | pending |
| Phase 4 | phase B's acceptance, the measure-don't-just-record gate | pending |

---

## 6. Verification record

| Round | Date | What it changed |
|---|---|---|
| Source verification of the external audit | 2026-08-26 | Every claim re-read against source. Four claims did not survive and are recorded in §2 rather than silently dropped. |
| Advisor review | 2026-08-26 | Five amendments: Phase 2 gained item 0 (nothing consumed the engine's new output — the recurring defect, inverted); E2 gained staleness semantics for the three paths that measure nothing; E4 gained the conditional-read rule against the loop's stated single-sync budget; four side-file families that had been dropped in silence were given a home in §Phase 0.6; §2.1 was softened from "already calls" to "is designed to call". |
| Phase 0 execution | 2026-08-26 | Amendments landed: `protocol.md` §2.5 (named engine exception), §5.H (outcome leakage), §6 table (the LR row was CORRECTED — it claimed the progress hook carries the learning rate, which is false on the schedule-free path), §6.1 (raw-record contract), §6.2 (side-file store), §9.5 (validator obligations), §9.6 (chunk journal), §12 (phases A-1/A-2 and the measurement gate), §18 (decision record); `preregistration.md` §9.5-§9.6. `PLAN_SCALE1_DATA_FACTORY.md` re-mirrored and hash-verified. Line suite: 334 passed. |
| L6, data identity | 2026-08-27 | `ProbeRegion.batch` now returns the window starts with the tokens instead of dropping them, and the return type changed rather than gaining a parallel method — the line is fresh, so breakage is loud, while a second method would have left the old one silently in use. Starts are recorded once per `(horizon, seed)`, not per arm: both arms draw with the same seed, so one stored list makes the common-random-number claim CHECKABLE instead of asserting it. Alongside it a data-identity module: full corpus sha256 once per tour with an mtime/length cache key that decides whether to LOOK and never what the answer is, tokenizer and pair-set digests, and batch geometry. A length-only fingerprint was rejected and the rejection is tested — a corpus regenerated to the same size is exactly what it cannot see. Pre-registration §9.7 pins all of it, cost stated, so nobody softens the 40 GB read quietly. Line suite 378 passed. |
| The movement gate | 2026-08-27 | §12 phase B asks each family to prove it MEASURES rather than merely records, and requires the check to prove itself by disconnecting a family on purpose. The gate is built and the disconnection proof runs once per family. Two design questions it surfaced by failing its own control row, both answered rather than papered over. First: it must not require a variance THRESHOLD — a floor would be a constant living in code, and all four recorded defects produced identical values, not near-identical ones, so the question is "are these all the same" and needs no threshold. Second, and larger: several series are constant on a HEALTHY run — a "did this step abort" flag that never moves is a clean probe, not a dead instrument, and requiring it to move would be requiring the probe to fail. Those are separated as STATUS FLAGS with the principle stated and each entry naming where its aliveness IS proved: the engine tests, which make the condition occur and watch the flag change. A cohort cannot prove a flag works without a cohort that broke. The gate refuses a cohort too small to have come from a real event, because a gate run over a handful of stub rows proves the stub moves. Applying it to real rows is phase B-2: the live readers the families need are the composition root's to supply. Line suite 555 passed. |
| L12 chunk journal | 2026-08-27 | §9.6 stated the rule and the arithmetic; §6.7 pins what it left open. Chunk size 50, pre-registered, because it is the SHORTEST horizon this line probes — no probe is cut into pieces smaller than the smallest thing the line measures, N50 is one chunk and N3000 is sixty. The "journal" of §9.6's text is a MANIFEST: one append-only ledger line per flush carrying identity, chunk index, step range and digest, with the bytes in the §6.2 store, which is where "hashed" comes from for free. Without the manifest, recovering the chunks of a probe whose row was never written means walking the entire store; with it, one file. Every chunk carries its own identity inside the payload, because an orphan chunk is the evidence of a probe whose row does not exist and one that cannot say whose it is cannot be recovered at all. The tail is flushed in the runner's `finally`, which is what makes the worst-case claim true: a clean death writes its tail and loses nothing, and only a hard kill loses the ≤49 steps not yet flushed. Verification splits across two layers because the validator cannot reach the store — the contract checks the seal's ranges cover the probe contiguously with no gap and no overlap, and byte equality belongs to the integrity pass and the §12 gate. Three mutations: drop a chunk (seal red), remove the tail flush (the died-probe recovery test red), move the flush after the release (the billing guard red — and that guard had to be WRITTEN, because the first mutation run survived: the L3/L5 billing tests never attached a journal, so the most expensive thing the observer does was the one thing nothing checked it was billed for). Line suite 525 passed. |
| L11 contract hardening | 2026-08-27 | Implemented against `protocol.md` §9.5's list rather than re-derived. Three refusals the validator did not make: `probe is None` returned VALID, so a row about a probe that left no trace passed at any horizon; a null `crn_grown_loss_series` returned valid EARLY, before any other series was looked at, so the one row shape most likely to be hollow was the one shape that skipped every check; and only the layer-gradient series was length-checked, leaving twenty-two others free to be any length or absent. §9.5 says every step-aligned series is checked against every other AND against `steps_requested`, and a completed probe now carries every step it was asked for or is refused as a truncated run wearing a completed label. The contract's series list and `StepSeries` are two independent statements of one fact, and a test asserts they agree — a series added to the collector and forgotten in the contract would otherwise escape the alignment check silently, which is how a new measurement becomes a measurement nobody validates. Three holes found while closing L4/L5/L8/L10 are closed with it: the pre-registered 256-row sample geometry is checked on `sample_size` AND on every capture ref's shape (a 128-row sample reports a bound as though it were a measurement — a schedule that may not shrink is worth nothing if the sample may); `representation.captures` is checked on the `not_measurable` branch too, which is the branch a broken capture path actually takes; and a `growth_moment` section marked measured must reference stored bytes, which is the capture-point rule closed in §6.3 and reopened one section over. The geometry constant has ONE definition, in `capture_schedule` beside the schedule it belongs to, re-exported by `preregistration` — the first attempt put it in `preregistration` and produced a circular import, which was the module graph saying where it belongs. Fixture ripple was the point: every stub that claimed a completed probe had to start carrying all twenty-three series, and the campaign stub had to stop claiming 1000 steps requested against 12 recorded. Line suite 510 passed. |
| L9 rounds stream | 2026-08-27 | `late_labels` already DERIVED both serial labels; what it derived them from did not exist. It reads three fields out of its round rows — `segment_index`, `round_index`, `val_loss` — and that is the smaller half of the gap. The larger half is that a producer written against its only consumer would have carried exactly those three fields, and the label set would then be frozen at collection time rather than at analysis time, which is the one thing §5.G exists to avoid. Pinned in `protocol.md` §6.6: ONE continuous stream tagged with segment index, not a stream per commit — the chain is serial, so a block committed at segment K has its post-commit life in the rounds beyond K's, and one stream serves every block at once while §6.5's boundary stays where it was. The record carries the round's own admission evaluation as §6.5's `TriggerObservation` verbatim (the rule is evaluated every round; two shapes for one reading is two schemas to keep in step forever) and the per-block gate of every committed block — a block whose gate decays toward zero after its commit has been rejected by the chain in a way no validation-loss label can see. This is a SIXTH stream; §9.7's table and phase C's "all five stream kinds" both now say six. A real bug fell out of reading the censoring rule: it was read off an inverted `tour_sealed` flag, so the LAST committed block of a finished tour came back `censored = False` — reported as having survived N rounds when its segment was cut off at N by the tour ending, which is the opposite finding and the opposite of what §5.G says. Censoring is now read off the stream: a segment beyond the following one exists if and only if the following segment ended with a commit. Mutation-tested in both directions. `Ledger` grew a `keyed` flag, defaulting to strict, because a round belongs to a SEGMENT and giving it an event index and a candidate id to satisfy the candidate key would be inventing two values to record one. Line suite 449 passed. |
| L8 growth moment | 2026-08-27 | The event row carried `{"rule": "stall_and_grow", "windows": 3}` — a rule's name and a constant copied out of the pre-registration, byte-identical on every event of every tour, containing no measurement. Pinned in `protocol.md` §6.5 before code: the trigger records what it CONSUMED and COMPUTED, the segment trajectories are kept verbatim (the shape of the approach to a plateau is exactly what a summary destroys), and the optimizer is stored as per-layer moments rather than an invented "saturation" scalar — that quantity is undefined in this line and minting one here would be a threshold decided before anyone had seen the moments. All three are per-EVENT, stored once and referenced by hash from every row, the economy the base already gets from its checkpoint hash. A gap check on the way in found the real defect: §8.1 cited six constants — K=3, ratio 0.10, floor ratio 0.01 — and never said what they are ratios OF. Constants without semantics are not a pre-registration; they are a rule that can still be chosen after the data is seen. The semantics are now written out, read off the earlier tournament's documented trigger as evidence under H10a. `admission` itself stays on the line's unwritten list, so the honest event says `not_measurable` with a reason rather than carrying a name that looks like a reading. Also found: the opening event row was written and never read back, so a missing observation would have been invisible — `validate_event` now takes it. The line's own isolation guard caught a private-attribute reach in the test I wrote for this, and the fix made the test stronger: it now reads the event log's FILE, which proves the value was written down rather than merely held. Line suite 432 passed. |
| L10 memory trace | 2026-08-27 | The parameter/optimizer/activation split already existed; what was missing was WHEN. Four moments pinned in `protocol.md` §6.4 before code — `before_dock` (after the snapshot, so the candidate is not billed for the instrument that made it safe to probe), `after_dock` (the cost of holding it), `peak` (the cost of running it), `after_restore`. The fourth is the reason the family exists: `leak_bytes = after_restore − before_dock` is the only measurement in the line that can notice a probe which does not give the memory back, and a leaking probe corrupts every event after it invisibly — the next candidate starts higher and looks more expensive than it is. Flagged in the row and the integrity report, never a halt: halts are pre-registered and a threshold invented here would be a constant living in code. A missing end reading yields `None`, never `0`, because zero is the answer that means "no leak". The contract reads the SEQUENCE rather than counting entries, since `before_dock` taken after the dock inverts the meaning of a difference while every row still validates — mutation-tested by moving the read and watching it fire. One per-step series joins the other twenty: currently allocated bytes, a counter read with no host sync. Per-step PEAK deliberately absent — it would need a reset every step, mutating allocator state inside the segment being measured, the class of bug the library's own evaluator documents for the global RNG. A latent version of the same bug is now a root obligation: the peak must be reset by the reader at probe start, or every candidate after the biggest one reports the biggest one's peak. Line suite 414 passed. |
| L5 activation samples | 2026-08-27 | Implemented the pre-registered R5 schedule rather than amending the pre-registration down to what the code already did — the end-of-probe reading loses the adaptation curve, which is precisely the early-step signal the predictor is being built on, and relaxing a frozen schedule because the implementation is behind is the tamper-shaped move the pre-registration exists to prevent. Four unpinned choices were pinned in `protocol.md` §6.3 BEFORE coding, the way L4's home was: the sample is read on the fixed diagnostic batch (a sample on drifting text moves for two reasons at once), step 0 is post-dock and pre-first-update and comes from the runner because a per-step callback fires only after a step, geometry is 256 positions × block width so effective rank is not capped by the row count, and the encoding is packed float32 in base64 — measured at 196 KB against 443 KB as nested lists on a random-normal sample of the real shape. The measurement's limit is recorded with it: on a degenerate matrix the text wins, because zlib finds repetition in digits it cannot find in float bytes. Upper bound ≈ 5.6 GB/tour, stated rather than discovered; content-addressing will collapse the identical inputs, which is a property to verify in the data and not to assume. The contract checks the visited step indices against the schedule, so a capture path that quietly stopped firing cannot produce rows that validate. The headline scalars are now read off the final capture's own matrices, which makes the row's cosine recomputable from the bytes the row references. Line suite 400 passed. |
| L4 and the side store | 2026-08-27 | The §6.2 store landed first because L4's large half needs it and so do L5 and L10 — building it here unblocks three families instead of deferring one. Content-addressed, self-describing (shape, dtype, schema id beside the payload), append-only, and it refuses an entry whose bytes no longer hash to its name: a reference that quietly resolves to different bytes would produce analysis that is wrong in a way nothing downstream could detect. L4 itself keeps both log-probabilities, the margin and the drop reason for every pair; where they live is decided by set size in `protocol.md` §6.2 — small Turkish sets in the row, `blimp`/`turblimp` in the store — and enforced rather than described. A pair that could not be scored is recorded as unanswerable, never as a wrong answer. Line suite 366 passed. |
| L2 and the docked-island gate | 2026-08-27 | L2 landed: island weight norm, distance from init, realized update norm, update-to-weight and grad-to-weight, with the observed iterate NAMED (on the schedule-free path the callback fires after `train_point`, so these describe the averaged iterate X, not the fast iterate Z). Two traps are tested rather than reasoned about: snapshots are copies, because references would report every update as exactly 0.0 — a clean, plausible, wrong series — and a changed parameter count yields no number at all rather than a distance over mismatched tensors. Open item 1 of §6.1 closed with it. Line suite 355 passed. |
| Phase 2, first tranche | 2026-08-27 | Item 0 (collector consumes the engine's observations, probe runner forwards the pre-projection hook), L1 (applied learning rate from the optimizer's own reading, with `lr_source` naming the instrument, and the accessor asked exactly ONCE per step — asserted by counting, since the cheap wrong version costs a second host sync and breaks nothing visibly), L3 (the step clock now runs from the END of the previous callback, so the observer's cost stops landing on the candidate; the split is documented as partial because E4's read happens inside the step where this clock cannot reach), L7 (identity deviation as a magnitude, with a measured zero kept distinct from nobody having looked). Line suite 350 passed. One self-inflicted defect fixed first: `test_the_observer_is_not_called_when_none_is_attached` asserted a default by grepping `inspect.getsource` for `"= None"` — the project's own named anti-pattern, a guard reading text instead of behaviour — replaced by running a segment and observing that nothing fires. |
| Phase 1 execution (A-2) | 2026-08-27 | Engine changed in exactly the three permitted files. Determinism was MEASURED before anything was written — all four configurations reproduced their curves exactly, which is what makes an equality gate legitimate rather than flaky — and the pre-change baseline was frozen to `tests/frozen_expectations/engine_loss_curves.json` from a tree that predated the change. After the change: every curve bit-identical, library failure set byte-identical to the pre-change set (proved by stashing, not asserted), `test_concrete_only_in_wiring` green, line suite 344 passed. One violation was introduced and fixed en route: constructing `ClipObservation` inside `grad_guard` broke the concrete-instantiation rule, so the type moved to `core/types/progress.py` and construction moved behind value-object factories. Phase 2 item 0 landed with it: the collector consumes the new observations and the probe runner forwards the pre-projection hook. |
| Pre-implementation existence check | 2026-08-26 | Three plan-text errors, all from assuming a mechanism was new or existing when the opposite was true: `MeasurementStatus` already exists and is extended rather than introduced; `measured_at_stage`/`eligible_from_stage` do **not** exist and are introduced, on the existing `Horizon`/`stage_for_horizon` machinery; `PREDICTOR_INELIGIBLE_PATHS` exists with twelve entries and genuinely lacks the outcome paths. Protocol/plan byte-identity confirmed by hash. |

---

## 6.1 Open before A-2 is signed off

Named rather than left to be discovered, because a phase that is "basically
done" is how an unmeasured field reaches a row.

These two are SCHEDULED, not deferred: item 1 is the first deliverable of
whichever Phase 2 task first builds a dock fixture (in the order above, L2's
real-device test), and item 2 joins the composition root's definition of done
today, so neither has to be rediscovered later.

1. ~~**The docked-island configuration of the bit-identity matrix.**~~
   **CLOSED 2026-08-27.** The diagnosis was right and slightly worse than
   stated: `MindNetwork` does wrap its blocks in `MaskedBlock`, but with
   `learnable_gate=False`, and `project_learnable_gate_` returns immediately
   in that case — so the first four configurations were firing E4's hook into
   a room where the projection provably did nothing. Two configurations now
   dock a trainable gate rebuilt from the SAME base and new branches, so they
   differ from the others in one property only: whether the clamp has work to
   do. Their baseline was produced in a worktree at `5a42f32`, the commit
   before the engine window, and the four already-frozen curves came back
   byte-identical from that worktree — which is what licenses trusting the two
   new ones. All six are bit-identical after the change.
2. **The composition root actually attaches the observer.** The probe runner
   forwards `pre_projection_observer` to the injected `run_steps`, and a test
   asserts that forwarding. Nothing yet proves the root binds it to the train
   loop's attribute, because the root is not written. Until it is, E4's series
   would be silently empty in a real run. `probe_runner`'s docstring states
   the obligation; only the root's own test can discharge it.
3. **The dock handle exposes `optimizer_metrics`.** Same class of hole, found
   while writing L1: `probe_runner` reads it with `getattr(handle,
   "optimizer_metrics", None)`, so a handle that does not offer it produces no
   error and no gap — the learning-rate series silently falls back to the
   progress hook. On the scheduled path that is correct. On the schedule-free
   path it is a labelled but still confident `0.0`, which is the exact failure
   L1 exists to remove. `lr_source` makes it detectable after the fact; only
   the root's own test makes it impossible.

4. **The root injects a `SideStore` AND a chunk manifest into the probe
   runner.** Third of the same kind. Without a store, `as_row_block` records
   that the large capability sets' per-pair records were not retained — which
   validates, reads as a deliberate configuration, and loses the biggest
   per-pair family in the line on every candidate at N400 and deeper. The
   manifest is the same shape of hole one level down: without its ledger path
   the §6.7 chunks still reach the store, the seal still says measured, and
   the row still validates — but recovering the chunks of a probe whose row
   was never written goes back to walking the entire store, which is the one
   thing the manifest exists to prevent. The two are named together because
   they are one wiring decision.

5. **The root draws probe batches through `ProbeRegion` and records what it
   drew.** L6 made the window starts and the data digests available; nothing
   in production reads them yet, because the batch-drawing path and the
   per-tour identity computation both live in the root. Until it does, L6 is
   a family with a producer and no consumer — the same defect as an engine
   reporting truth into a recorder that drops it, which is why this is written
   down here rather than left to be noticed. Concretely: draw through
   `ProbeRegion`, write `DrawnBatch.as_row_value()` to the EVENTS stream once
   per `(horizon, crn_seed)` per pre-registration §9.7, and build
   `data_identity_block(...)` once per tour with a shared `IdentityCache`.

6. **The root draws the fixed diagnostic batch once per tour and hands the
   SAME object to every candidate.** Pre-registration §9.6 pins the seed as
   `base_seed + 900000000 + chain_index`. A batch drawn per candidate would
   still produce a complete capture series at every scheduled step, every row
   would validate, and every number in it would be incomparable to every other
   candidate's — the activation series would be measuring the text as much as
   the block. `ProbeRunner` requires `diagnostic_batch` rather than defaulting
   it, so the root cannot forget to pass one; only the root can prove the one
   it passes is the pre-registered draw.

7. **The activation sampler does not perturb the run it observes.** It runs a
   forward pass per capture point, so it must run under `no_grad`, in eval
   mode, and restore the network's training flag — the library's own
   `EvalDriver` is the precedent for exactly this. The sampler does not exist
   yet, which is why L5 shipped without this gate; the gate itself is
   specified now so the deferral is a recorded obligation rather than an
   omission. Its form is A-2's: a fixed-seed segment on the real device whose
   loss curve is **bit-identical** with capture ON and OFF. Not close.

8. **The memory reader resets the peak at probe start, once per probe.** A
   `max_memory_allocated` read with no reset is monotonic over the whole
   PROCESS, so after the event's biggest candidate every later one reports
   that candidate's peak: the field is filled, the number is wrong, and the
   row validates — this line's recurring defect with a complete ledger. The
   reset belongs at the probe boundary and nowhere else; a per-step peak
   would need a reset every step, which mutates allocator state inside the
   segment being measured. The runner calls the reader at four moments and
   cannot check what it does between them; only the root's test can.

9. **The root injects `read_allocated_bytes`.** Optional, unlike the others,
   and for a reason: its absence is VISIBLE — a series of non-finite values
   any reader of the row can see, rather than a family that quietly reports
   nothing. It is still an obligation, because a probe with no memory series
   is a probe whose cost curve cannot be located in time.

10. **`admission` is written, injected, and emits its own observation.** The
    module is on the line's own "not yet written" list, so L8 could only
    build the contract it must satisfy. The rule's semantics are now written
    out in `protocol.md` §6.5 — read off the earlier tournament's documented
    trigger under H10a, as evidence, and to be matched by test rather than by
    import. Two conditions on the wiring: it is injected into
    `GrowthControllerImpl(detector=...)`, which is a real ABC injection point,
    so the engine stays closed (§3.9 by subclass-and-inject); and the
    observation is emitted BY the detector, never assembled beside it. A
    reconstruction can drift from the decision path, and then the row records
    a decision that did not happen — worse than recording nothing, because
    the reader cannot tell. Phase B-1 is the gate.

11. **`round_loop` writes one §6.6 record per round.** The record, the
    stream and the derivation exist and are tested; the loop that appends one
    record per round does not, because `round_loop` is on the line's own
    unwritten list. Until it runs, the rounds stream is empty and both serial
    labels are unmeasurable — which is honest, and is also the state in which
    §5.G's labels have never been produced from real data. Gate: beside B-1,
    a live tour lands a rounds stream whose segment trajectories match the
    `SegmentHistory` §6.5 recorded independently at each event open. Two
    paths, checkable against each other; without both, neither is ever
    checked.

Items 2 through 11 go on the composition root's definition of done TODAY, so
none is rediscovered when the root is written. They share one shape worth
naming: each is a collaborator the runner asks for politely and does without
quietly. That is the correct design — a probe must not die because a
collaborator is missing — and it is exactly why the root needs a test that
each one is actually present, rather than a reviewer noticing later.

---

## 7. What this plan does not change

- The selection rule, the cohort structure, the horizons and the quotas.
- The hard rules H1–H13, all of which this plan operates under.
- The one-way dependency `experiments/` → `evolutionai/`.
- The clean-line rule: this line still imports nothing from any other
  experiment and copies nothing from one.
