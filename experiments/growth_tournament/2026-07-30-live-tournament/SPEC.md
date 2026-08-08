# SPEC — Live tournament selector for the growth engine (REVISION 2)

Plan: `docs/plans/2026-07-30-turnuva-buyume-plani.md` · Anchor: `ODAK.md`
Inventory: scout `20260730-184155-984989-82f442` (PASS)
Revised after spec-critic `20260730-202200-1664918-c6a06a` (FAIL, 4 CRITICAL).
Every critic claim was re-verified against source before revising; the
verification notes are inline so the implementer inherits them.

## Goal

At every growth event the engine must pick the next Lego by running a **live
tournament** on the in-memory network instead of taking the next entry from a
fixed rotation.

## The seam — DO NOT MODIFY THE ENGINE

`GrowthControllerImpl.__init__` accepts `recipe=`
(`evolutionai/growth/growth_controller.py:187,245`) and calls
`spec = self._recipe.next()` at exactly one place (line 445). Deliver an object
with `.next() -> LegoSpec`.

No file under `evolutionai/` may be edited except the one permitted change
below. Monkey-patching any `evolutionai/` symbol is forbidden.

## Where the code lives

`experiments/growth_tournament/2026-07-30-live-tournament/code/`

The tournament needs the candidate generator and health gate, which live under
`experiments/growth_surrogate/2026-07-06-probe-discrimination/code/`.
`experiments/` may import `evolutionai/`; `evolutionai/` may **never** import
`experiments/`. So the recipe lives in the experiments lane and is INJECTED.
Promotion to `evolutionai/` is a separate decision, not this task.

## Reuse — verified signatures (the previous revision got two of these wrong)

| piece | location | VERIFIED signature / return |
|---|---|---|
| Candidate generator | `random_legos.py:175` | `generate(cfg, *, base_spec, count_fn) -> dict` — **returns a plain `dict`, NOT a `LegoSpec`** |
| Health gate | `metrics.py:242` | `objective_broken(tel: dict, thr: RuleThresholds) -> (bool, dict, str)` |
| In-memory capture/restore | `snapshot.py::StateStoreImpl.capture/restore` | net + optim + scaler + **CPU RNG only** |
| Preset → spec | `spec.py:24` | `build_lego_spec(preset: LegoPreset) -> LegoSpec` — takes a **PRESET**, not a spec |

> Correction to spec-critic: it claimed "generator already yields `LegoSpec`".
> It does not — `generate()` returns a `dict` (`random_legos.py:175,204`). A
> dict→`LegoSpec` conversion IS required. `build_lego_spec` cannot do it (it
> consumes a `LegoPreset`), so construct `LegoSpec(...)` directly, as the
> campaign scripts already do (e.g. `accept_gdn_lego.py:52`,
> `continuation_runner.py:66`). The critic was right that the reuse table was
> mislabelled; it was wrong about the reason.

## Build this

### 1. `TournamentLegoRecipe.next() -> LegoSpec`

1. Sample `n_candidates` from the generator; convert each dict → `LegoSpec`.
2. Successive halving; rung sizes from config, never hardcoded. Default
   `50 x 50 steps → 10 x 125 → 3 x 400`.
3. Per candidate per rung: capture state → dock onto the **live** net → train
   `K` steps on the **shared** TrainLoop/corpus/optimizer → record telemetry →
   restore state.
4. Health gate; any hard verdict removes the candidate before ranking.
5. Rank survivors by **RAW DROP** (`loss_drop_vs_base_last_window`).
6. Return the winner's `LegoSpec`.

### 2. Live probe runner

`probe.py:186-195` builds a **fresh** `MemmapCorpus`, `SFNorMuon` and
`TrainLoopImpl` per candidate — correct offline, impossible live. The live
runner **receives** the wired corpus, optimizer and TrainLoop and drives them.
`TrainLoop` owns the step loop; do not reimplement it.

**Optimizer island discipline (CRITICAL — biases ranking if wrong).** Each
candidate's params are registered into the shared optimizer before its probe
and fully deregistered (params **and** state entries) after, so candidate *n+1*
never inherits candidate *n*'s moments. The `NEW_BLOCK_WARMUP_STEPS` ramp
(`probe.py:184-189`) must be applied **identically** to every candidate at a
given rung, or disabled for all of them — never mixed. Record which.

### 3. `tel` telemetry contract (CRITICAL — was missing)

The probe runner emits, per candidate, the dict the health gate and ranker
consume (`metrics.py:242-291`):

- `construct_error: str | None`
- `identity_pass: bool`
- `gate_delta: float`
- `crn_base_loss_series: list[float]` — the **frozen-base** loss on the same
  CRN batches, so drop is measured against a like-for-like baseline
- `crn_grown_loss_series: list[float]`
- `island_grad_alive_ratio`, `max_loss_spike`, island param count, steps run

`loss_drop_vs_base_last_window` is computed from the two CRN series over the
configured trailing window. Any field the gate reads must be present; a missing
field is a construction failure, not a silent pass.

### 4. Raw-drop ranker

Ranks by `loss_drop_vs_base_last_window`, descending. Does not exist today.
`composite_scores()` lives at `autonomous_data_loop.py:111` and
`analyze_dataset.py:321` — **not** in `metrics.py`. Cost-normalising is
explicitly rejected by project rule; it appears in this SPEC only as the
contrast case in test #3.

### 5. State restore — the gap is real, close it explicitly (CRITICAL)

`StateStoreImpl.capture` covers net + optimizer + scaler + **CPU RNG only**.
Its own docstring (`snapshot.py:119-121`) says CUDA RNG "is split per-device
and not included; callers that need CUDA-RNG rollback must capture and restore
per-device state separately." Scheduler and sampler cursor are not captured
either.

So the tournament must wrap `StateStoreImpl` with a `ProbeStateGuard` that
additionally captures/restores: **per-device CUDA RNG**
(`torch.cuda.get_rng_state_all()` / `set_rng_state_all()`), the **scheduler**
state if one is wired, and the **sampler/corpus cursor**. The acceptance hash
covers exactly this union and nothing else — no field may be hashed that is not
captured.

### 6. Shared CRN source

Within one rung every candidate sees the **same batches in the same order** from
the same seed. Across rungs they may differ. The frozen-base CRN series (§3) is
computed once per rung and reused, not recomputed per candidate.

### 7. Per-event time budget — granularity fixed (CRITICAL)

Previous revision said "finish the current rung", which contradicts a tiny
budget still returning a spec. Correct rule:

- The budget is checked **after each candidate**, not each rung.
- On expiry: stop probing, rank whatever survivors exist, return the best.
- **Zero survivors** (budget expired before any candidate finished, or all
  failed the gate): fall back to the fixed-rotation preset for this event —
  deterministic, recorded as `fallback: rotation`, never a hang and never a
  random pick.
- Degradation is always recorded: rungs planned vs run, candidates probed.

### 8. Generator under-supply

If the generator yields fewer unique candidates than rung 0 requires, run with
what exists and record the shortfall. Do not pad by duplication.

## Record everything — losers included

One JSONL per growth event under `results/`: every candidate's spec, per-rung
raw drop, full `tel`, health verdicts, survival; the winner; rungs planned vs
run; fallback flag; wall-clock and peak VRAM.

## Permitted production change (only this)

Add a `LegoRecipe` ABC under `evolutionai/core/interfaces/` and widen the
`recipe` annotation at `growth_controller.py:187` to it;
`AlternatingLegoRecipe` implements it. **No behaviour change.** Expected
footprint: one new interface file + the annotation + the `implements` line —
if anything else must change, stop and report.

## Acceptance test (CUDA — no CPU fallback)

`~/.venvs/evolutionai-mamba/bin/python -m pytest experiments/growth_tournament/2026-07-30-live-tournament/code/test_tournament.py -q`

1. `.next()` returns a `LegoSpec` the engine can dock.
2. **Restore is exact over the captured union** (§5): hash of net + optimizer +
   scaler + CPU RNG + per-device CUDA RNG + scheduler + sampler cursor is
   identical before and after a full tournament.
3. **Ranking is raw drop:** with injected synthetic `tel`, the winner is the
   max-raw-drop survivor, in a case constructed so `composite_scores()`
   (imported from `autonomous_data_loop.py`) would pick a **different**
   candidate.
4. **Health gate bites:** a candidate forced to fail a hard verdict never wins
   even with the largest raw drop.
5. **CRN holds:** two candidates in the same rung receive identical batches.
6. **Optimizer island is clean:** after candidate *n*'s probe, no optimizer
   state entry for its params survives into candidate *n+1*.
7. **Budget degrades, never hangs:** with a budget too small for any candidate,
   `.next()` returns the rotation fallback and records `fallback: rotation`.
8. **Losers are recorded:** one JSONL row per candidate, not just the winner.
9. Engine untouched: `git diff --stat evolutionai/` shows only the permitted
   `LegoRecipe` ABC change.

If CUDA determinism is unavailable for any hashed component, the test must
FAIL loudly rather than skip — do not assume determinism silently.

## Out of scope — do not do these

- Do not change any Lego preset (`mamba`-vs-`mamba2` is PARKED).
- Do not touch `micro_batch`, `min_tokens_before_freeze`, `target_tokens`.
- Do not write the product entrypoint or the run config.
- Do not promote anything into `evolutionai/` beyond the permitted ABC.
- Do not start, stop or restart any training process.

---

## REVISION 2 — MANDATORY TESTS (test-auditor rounds 1 & 2 gaps)

The implementation is complete and its 36 tests pass on CUDA (verified
independently: `36 passed in 40.65s`). The engine footprint was also verified
by hand and is exactly the permitted three lines + the new ABC. **Do not
rewrite the implementation.** This revision closes TEST coverage only.

Two auditor claims are already settled and must NOT be re-litigated:
- *"pytest never ran / temp dir"* — was a full `/tmp` on the host, since
  cleared. Collection and the full suite both run.
- *"engine-untouched"* — verified manually for this build; the diff is
  `+core/interfaces/lego_recipe.py`, the `recipe:` annotation widening, and
  `class AlternatingLegoRecipe(LegoRecipe)`. Nothing else.

### T1 (P0) — Optimizer-island leak across two LIVE candidates

The single most consequential untested claim: if candidate *n*'s optimizer
moments survive into candidate *n+1*, the tournament silently ranks wrong and
nothing downstream reveals it.

Required, with a REAL optimizer (not a stub):
1. Probe candidate A long enough that its island params accumulate **non-zero**
   optimizer state; assert that state exists (guards against a vacuous test).
2. Probe candidate B.
3. Assert no optimizer state entry keyed to A's params survives, and that
   `param_groups` contains none of A's params.
4. Assert B's moments start from zero.
5. **Order invariance:** B's measured `loss_drop_vs_base_last_window` is
   identical (bitwise) whether B is probed first or second.

### T2 (P0) — Engine-untouched test must not be vacuous

Compare against the **pre-build baseline commit**, not `HEAD`. Assert the
`evolutionai/` diff is exactly the permitted footprint at CONTENT level, and
that nothing else under `evolutionai/` is changed in committed, staged, or
untracked form.

### T3 — Generator substitution must be detectable

Assert the candidate specs genuinely come from the generator and are unique.
Swapping the generator for the fixed rotation, or emitting duplicates, must
make this test FAIL.

### T4 — Restore must force CUDA RNG consumption

The probe path must actually draw CUDA randomness, so that restoring CPU RNG
alone cannot pass. Use real scheduler and scaler objects, not stand-ins. The
hash must cover the union declared in §5 and be taken at more than the final
event boundary.

### T5 — Composite contrast must use the real implementation

Import `composite_scores` from `autonomous_data_loop.py` (it is NOT in
`metrics.py`). In the real-probe path, assert the two rankings actually
DISAGREE in the constructed case — a test where they happen to agree proves
nothing.

### T6 — JSONL content, not field presence

Assert exact per-loser telemetry values, and that measured wall-clock and peak
VRAM are present and non-zero.

### T7 — Order independence

No test may depend on result files written by another test. Use per-test
temporary output paths; do not share tracked files under `results/`.

### Acceptance

The full suite (existing 36 + T1-T7) passes with:

`~/.venvs/evolutionai-mamba/bin/python -m pytest experiments/growth_tournament/2026-07-30-live-tournament/code/test_tournament.py -q`

A test that cannot be made to fail by breaking what it claims to check is not
a test. For T1, T3 and T5 specifically, demonstrate the failure mode: state in
the dossier what you broke and that the test caught it.
