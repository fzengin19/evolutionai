# Plan: §10.a QA-Fix-Forward (2026-06-29)

This plan fixes the load-bearing bugs in the Phase 10.a production
dynamic re-probe wiring landed in `dbdbc41`.

Current shape is mostly correct:

- `scripts/grow.py` passes a `batch_plan_fn` closure into
  `build_graph(...)`.
- `GrowthControllerImpl` calls the closure after a committed growth
  (`_commits += 1`).
- The closure calls `scripts._reprobe.reprobe_max_batch(...)`.
- On success, the closure calls `apply_batch_plan(...)`, preserving
  the existing 4-consumer lock-step contract:
  `train_loop`, `train_corpus`, `val_corpus`, and
  `growth_controller`.

But the behavioural contract is not production-safe yet. This is a
single QA-fix-forward phase delivered as **three atomic commits**.

## Review Verdict Incorporated

This revision incorporates the external 5-persona review:

1. Production must actually permit shrinkage; `args.batch_size` must
   not remain the runtime floor.
2. Resume-over-seed is a non-negotiable invariant and must have a real
   test.
3. CUDA probe factoring is mandatory, not "if convenient".
4. `"ok"` / `"oom"` string dispatch violates the value-object rule and
   must become a typed probe verdict.
5. P0-3 must be isolated enough to revert independently.
6. The phase remains one QA-fix-forward, but the work is split into
   three commits to satisfy AGENTS.md §5.

## Problems To Fix

### P0-1: Re-probe cannot shrink

`scripts/_reprobe.py` currently computes:

```python
low = max(int(micro_batch_low), int(current_plan.micro_batch))
```

That makes the search widen-only. If the grown model no longer fits the
old micro-batch, the helper starts at that old value, probes only larger
values, returns `None`, and keeps exactly the plan that no longer fits.
The next training step can then OOM.

Phase 10.a exists specifically to do the opposite when necessary:
**shrink micro-batch and increase accumulation while preserving the
target token budget.**

### P0-2: First post-commit target can collapse to `1 * seq_len`

`_current_batch_plan_or_default(...)` falls back to a plan with
`micro_batch=1` when `growth_controller._active_batch_plan` is unset.
The first successful post-commit re-probe then preserves
`target_tokens_per_step = 1 * seq_len` forever, instead of the intended
campaign budget `args.batch_size * seq_len`.

The initial campaign `BatchPlan` must be seeded before the first growth
commit can fire.

### P0-3: CUDA probe must be realistic, observational, and tested

The current `_default_cuda_probe(...)` undercounts memory because it
runs forward + backward and checks `max_memory_allocated`. It does not
include optimizer-state allocation, and it ignores caching allocator
reservation.

However, the fix must **not** mutate live training state. A probe that
uses the live optimizer or changes model parameters silently trains on
synthetic all-zero data before the real step.

The probe must approximate the real training peak while remaining
observational:

- no live optimizer object is stepped;
- live model parameters remain unchanged;
- live optimizer state remains unchanged;
- gradients are cleared after the probe;
- the network's train/eval mode is restored;
- CUDA cleanup is best-effort and must not crash the run.

### P0-4: Probe result uses string dispatch

The current planner protocol returns `"ok"` / `"oom"` strings and the
helper dispatches on string values. AGENTS.md §1.3 says value-object >
string dispatch; this path should carry typed information because it is
now load-bearing production logic.

### P1-1: English-only code comments/docstrings

`OOM-temkinli` appears in code/test docstrings. The codebase rule is
English-only for code, comments, and docstrings. Replace it with
`OOM-safe`.

### P1-2: Master plan status is stale

`PLAN_EVOLUTIONAI_REBUILD.md` still marks 10.a as waiting even though
`dbdbc41` implemented the wiring. This phase should update that row to
show 10.a as implemented plus QA-fix-forward.

### P2-1: `growth_ckpts/` handling

`growth_ckpts/` is already ignored in `.gitignore`. Verify only; do not
touch `.gitignore` unless the rule is missing in the live tree.

## Non-Negotiable Invariants

1. `apply_batch_plan(...)` remains the only production side-effect path
   for applying a new `BatchPlan`.
2. `reprobe_max_batch(...)` remains pure with respect to training
   objects. It returns `BatchPlan | None`; it does not mutate corpora,
   loops, optimizers, controllers, model parameters, or optimizer
   state.
3. The growth controller still does not know CUDA probing details. It
   only owns the post-commit hook call.
4. If every candidate fails, the closure returns `None`, emits a
   warning, and does not call `apply_batch_plan(...)`.
5. A successful shrink preserves the previous
   `target_tokens_per_step`; only `micro_batch`, `accum_steps`, and
   `effective_tokens` are recomputed.
6. Resume wins over initial seeding: a checkpoint with
   `RunStateCheckpoint.batch_plan` must restore that plan after the
   fresh process builds its initial graph. This must be tested.
7. The CUDA probe is observational: no live parameter update, no live
   optimizer-state mutation, no leftover probe gradients, and
   `net.training` is restored.
8. Default script behaviour remains CPU-safe.
9. Planner outcomes are typed value objects, not `"ok"` / `"oom"`
   strings.
10. `growth_ckpts/run_state.pkl` is never staged.

## Commit Decomposition

This is one phase with three commits. Do not squash them.

### Commit 1: shrink semantics + target seed

Message:

`fix(growth): §10.a QA-fix-forward -- shrink semantics + target seed`

Files:

- `scripts/_reprobe.py`
- `scripts/grow.py`
- `tests/integration/growth/test_reprobe.py`
- `tests/integration/growth/test_reprobe_growth_closure.py`

Content:

- typed probe verdict value object;
- shrink-friendly search;
- production `min_micro_batch=1`;
- initial `_active_batch_plan` seed helper;
- mandatory resume-over-seed tests.

### Commit 2: observational CUDA probe

Message:

`fix(growth): §10.a QA-fix-forward -- observational CUDA probe`

Files:

- `scripts/grow.py`
- `tests/integration/growth/test_reprobe_growth_closure.py`
  or a small dedicated probe test file if cleaner.

Content:

- factor `_default_cuda_probe` into a testable helper;
- use typed probe verdict;
- use `max_memory_reserved`;
- allocate optimizer-like state with a temporary optimizer;
- prove no live mutation.

### Commit 3: plan sync + English cleanup

Message:

`docs(plan): §10.a QA-fix-forward status + English cleanup`

Files:

- `PLAN_EVOLUTIONAI_REBUILD.md`
- code/test files touched only for docstring/comment text cleanup;
- `.gitignore` only if `growth_ckpts/` is unexpectedly missing.

Content:

- master plan status sync;
- `OOM-temkinli` -> `OOM-safe`;
- final no-Turkish-text check on modified code/test files.

Each commit gets:

`Co-authored-by: Sisyphus <Sisyphus@ohmyopencode.dev>`

## Implementation Plan

### Step 1: Replace string planner results with a value object

Preferred location: `scripts/_reprobe.py`, because this verdict is
script-level probe policy data, not a cross-project public contract.
If the implementation needs broader reuse later, it can be promoted to
`evolutionai/core/types/records.py` in a separate phase.

Define:

```python
class ProbeVerdictKind(StrEnum):
    FITS = "fits"
    OOM = "oom"


@dataclass(frozen=True)
class ProbeVerdict:
    kind: ProbeVerdictKind
    peak_reserved_gb: float | None = None
    reason: str = ""

    @property
    def fits(self) -> bool:
        return self.kind is ProbeVerdictKind.FITS
```

Rules:

- `ProbePlanner.__call__` returns `ProbeVerdict`.
- Tests' fake planners return `ProbeVerdict(...)`, not strings.
- `_binary_search_largest_fit(...)` checks `verdict.fits`, not a
  string literal.
- Warnings may include `verdict.reason`, but no control flow branches
  on free-form strings.

### Step 2: Fix the helper API and search semantics

File: `scripts/_reprobe.py`

Replace the ambiguous `micro_batch_low` semantics with a clear floor:

```python
def reprobe_max_batch(
    *,
    net: _Net,
    current_plan: BatchPlan,
    planner: ProbePlanner,
    micro_batch_high: int,
    seq_len: int,
    min_micro_batch: int = 1,
) -> BatchPlan | None:
    ...
```

Rules:

- `min_micro_batch` defaults to `1`. This is the Phase 10.a production
  path and permits shrinkage.
- Search range is `[max(1, min_micro_batch), micro_batch_high]`.
- If `micro_batch_high < max(1, min_micro_batch)`, raise
  `ValueError`; this is caller configuration error.
- Do not use `current_plan.micro_batch` as an implicit lower bound.
- Preserve `target = current_plan.target_tokens_per_step`.
- Pick the largest candidate whose `ProbeVerdict.fits` is true.
- If no candidate fits, return `None` and warn.
- Build the result with `BatchPlan.build(...)` and explicit
  `accum_steps = max(1, ceil(target / (best * seq_len)))`.

Exception handling:

- The default CUDA probe catches expected CUDA OOM internally and
  returns `ProbeVerdict(ProbeVerdictKind.OOM, reason="cuda_oom")`.
- `_binary_search_largest_fit(...)` may treat planner exceptions as a
  failed candidate only for exceptions raised by the planner boundary,
  and must emit a warning with the exception type.
- Do not catch broad exceptions inside the CUDA forward path unless the
  exception is CUDA OOM. Shape/type/programming errors must propagate
  during tests.

Compatibility choice:

- Update all current callers/tests to `min_micro_batch=...`.
- Do not keep a deprecated `micro_batch_low` alias unless a test proves
  there is an external caller. This is script-level helper code, not a
  stable public API.

### Step 3: Seed the initial campaign `BatchPlan`

File: `scripts/grow.py`

Add a tiny helper so seed behaviour is directly testable:

```python
def _seed_initial_batch_plan(
    *,
    session: Any,
    batch_size: int,
    seq_len: int,
) -> BatchPlan:
    plan = build_batch_plan(
        target_tokens=batch_size * seq_len,
        micro_batch=batch_size,
        seq_len=seq_len,
    )
    session.growth_controller._active_batch_plan = plan
    return plan
```

Placement in `main(...)`:

1. Build `session = build_graph(...)`.
2. Set `_closure_session_ref["session"] = session`.
3. Re-point `train_loop.net` and `train_loop.optimizer` to the live
   `session.net` / `session.optimizer`.
4. Seed `_active_batch_plan` with `args.batch_size * train_cfg.seq_len`.
5. If `--resume` is supplied, `_restore_run_state_checkpoint(...)`
   runs afterward and overrides the initial plan when the checkpoint
   contains `batch_plan`.

Do not call `apply_batch_plan(...)` for the initial seed. The initial
loop/corpus configuration already came from CLI `--batch-size`; the
seed only prevents the first post-commit hook from falling back to
`micro_batch=1`.

Private-attribute note:

- This phase may keep `_active_batch_plan` writes because the current
  controller already uses this private field and the fix must stay
  narrow.
- A public `bind_active_batch_plan(plan)` method is a good follow-up,
  but it is out of scope unless implementation becomes tangled.

### Step 4: Wire production shrink semantics

File: `scripts/grow.py`

Update `_make_reprobe_closure(...)` and the `build_graph(...)` call
site so production shrink is actually enabled:

```python
new_plan = reprobe_max_batch(
    net=net,
    current_plan=current,
    planner=active_planner,
    min_micro_batch=1,
    micro_batch_high=int(micro_batch_high),
    seq_len=int(seq_len),
)
```

Required:

- remove `micro_batch_low` from `_make_reprobe_closure(...)`, or rename
  it to `min_micro_batch` with default `1`;
- do **not** pass `args.batch_size` as the production floor;
- keep `micro_batch_high=max(args.batch_size * 4, 256)` for this phase;
- add a test proving the production closure shrinks from an active plan
  of `32` down to `8`.

Optional floor support is still useful for tests and future widen-only
policies, but it must be opt-in, not production default.

### Step 5: Factor and harden the probe helper

File: `scripts/grow.py`

Mandatory refactor:

```python
def _probe_candidate_vram(
    *,
    net: Any,
    micro_batch: int,
    seq_len: int,
    device: str,
    target_vram_gb: float,
) -> ProbeVerdict:
    ...
```

CPU path:

- if `device == "cpu"` or CUDA is unavailable, return
  `ProbeVerdict(ProbeVerdictKind.FITS, reason="cpu")`.

CUDA path:

1. Import `gc` at module level or inside the helper.
2. Save `was_training = net.training`.
3. Snapshot model parameters for tests where practical; production
   code does not need to clone all parameters.
4. Clear old grads with `net.zero_grad(set_to_none=True)`.
5. Best-effort `torch.cuda.empty_cache()` before probing.
6. `torch.cuda.reset_peak_memory_stats(device)`.
7. Allocate `x` and `y` on the target device.
8. Run forward + loss + backward.
9. Allocate optimizer-like state with a **temporary probe optimizer**,
   never `session.optimizer`.
10. Use `torch.optim.AdamW(net.parameters(), lr=0.0, weight_decay=0.0)`
    so `step()` allocates Adam state while parameter values remain
    unchanged.
11. Use `torch.cuda.max_memory_reserved(device)` as the budget signal.
12. Return a `ProbeVerdict` carrying `peak_reserved_gb`.

Why AdamW is acceptable here:

- The production default optimizer is not necessarily AdamW.
- AdamW state is deliberately conservative because it allocates two
  first-order state buffers (`exp_avg`, `exp_avg_sq`).
- This can under-select micro-batch for optimizers with smaller state,
  but it should not over-select and crash the real step.
- Exact optimizer-specific probing is out of scope for 10.a and belongs
  to a later performance-validation phase.

Cleanup:

- Use a `finally` block.
- `net.zero_grad(set_to_none=True)`.
- Restore `net.train(was_training)`.
- Delete temporary tensors/optimizer refs if they exist.
- `gc.collect()`.
- Wrap final `torch.cuda.empty_cache()` in best-effort
  `try/except Exception: pass`; corrupted CUDA contexts should not
  cause cleanup itself to crash the run.

OOM/error handling:

- Catch `torch.cuda.OutOfMemoryError`, clean up, and return
  `ProbeVerdict(ProbeVerdictKind.OOM, reason="cuda_oom")`.
- Do not swallow shape mismatch, dtype mismatch, missing attribute, or
  other programming errors as OOM. Those should fail tests loudly.

### Step 6: English cleanup

Files:

- `scripts/_reprobe.py`
- `scripts/grow.py`
- `tests/integration/growth/test_reprobe.py`
- `tests/integration/growth/test_reprobe_growth_closure.py`

Replace `OOM-temkinli` with `OOM-safe`.

Run an `rg` check for Turkish characters and obvious Turkish words in
modified code/test files. Plan files may contain Turkish; code/test
comments/docstrings may not.

### Step 7: Master plan sync

File: `PLAN_EVOLUTIONAI_REBUILD.md`

Update the 10.a row to show:

- `dbdbc41`: initial production wiring;
- this fix-forward series: shrink + target seed + observational probe
  + English cleanup.

Suggested status:

`✅ Bitti + QA-fix-forward (dbdbc41 -> TBA series)`

Do not rewrite unrelated master-plan sections.

### Step 8: `.gitignore` verification

Check `.gitignore` for `growth_ckpts/`.

- If present, no change.
- If missing, add it under checkpoint/log artefacts.
- Never stage `growth_ckpts/run_state.pkl`.

## Tests To Add Or Update

### Helper tests

File: `tests/integration/growth/test_reprobe.py`

Add/update:

1. `test_reprobe_shrinks_when_planner_rejects_current_micro`
   - current plan: `micro_batch=32`;
   - `target_tokens_per_step = 32 * seq_len`;
   - fake planner fits up to `8` and rejects above;
   - call with `min_micro_batch=1`, `micro_batch_high=64`;
   - assert `new_plan.micro_batch == 8`;
   - assert `new_plan.target_tokens_per_step == original_target`;
   - assert `new_plan.accum_steps == ceil(target / (8 * seq_len))`;
   - assert `new_plan.effective_tokens >= original_target`.

2. `test_reprobe_respects_explicit_min_micro_batch_floor`
   - explicit `min_micro_batch=16`;
   - fake planner may fit below 16;
   - assert returned micro is never below 16.

3. `test_reprobe_rejects_min_above_high`
   - `min_micro_batch=16`, `micro_batch_high=8`;
   - assert `ValueError`.

4. `test_reprobe_single_candidate_range`
   - `min_micro_batch=1`, `micro_batch_high=1`;
   - assert candidate `1` is handled correctly for both fit and fail.

5. `test_reprobe_uses_probe_verdict_value_object`
   - fake planner returns `ProbeVerdict`;
   - no string `"ok"` / `"oom"` appears in fake planner control flow.

6. Update existing tests from `micro_batch_low=` to
   `min_micro_batch=`.

7. Remove or rewrite any test that asserts "never shrink below current".
   That assertion encodes the bug.

### Closure and seed tests

File: `tests/integration/growth/test_reprobe_growth_closure.py`

Add/update:

1. `test_closure_applies_shrunk_plan_to_all_four_consumers`
   - active plan starts at `micro_batch=32`;
   - fake planner fits up to `8`;
   - closure returns a plan with `micro_batch=8`;
   - `train_loop.accum_steps`, both corpora batch sizes, and
     `growth_controller._active_batch_plan` all match the new plan;
   - `growth_controller.bind_token_batch_fn(...)` was called.

2. `test_closure_planner_exception_no_consumer_mutation`
   - fake planner raises at every candidate;
   - closure returns `None`;
   - `train_loop`, corpora, and `_active_batch_plan` are unchanged;
   - warning includes exception type.

3. `test_seed_initial_batch_plan_uses_campaign_target`
   - call `_seed_initial_batch_plan(...)` directly;
   - assert target is `batch_size * seq_len`;
   - assert micro is `batch_size`;
   - assert accum is `1`;
   - assert controller `_active_batch_plan` is set;
   - assert train loop/corpus values are not mutated by seed.

4. `test_current_batch_plan_prefers_controller_plan`
   - controller has `_active_batch_plan`;
   - `_current_batch_plan_or_default(...)` returns it.

5. `test_resume_batch_plan_overrides_initial_seed`
   - mandatory, not optional;
   - seed an initial plan;
   - restore a checkpoint or minimal `RunStateCheckpoint` carrying a
     different `batch_plan`;
   - assert restored plan wins and all four consumers match it.

6. `test_resume_none_batch_plan_keeps_initial_seed`
   - checkpoint has `batch_plan=None`;
   - assert initial seed remains active and no accidental
     `micro_batch=1` fallback occurs.

### Probe safety tests

The probe helper must be factored so these tests can target it directly
without running the whole growth script.

Add tests where practical without requiring CUDA hardware:

1. `test_default_probe_cpu_path_is_fit`
   - `device="cpu"`;
   - returns `ProbeVerdictKind.FITS`;
   - no CUDA calls required.

2. `test_probe_is_observational_on_tiny_model`
   - tiny CPU or monkeypatched CUDA-capable model;
   - snapshot parameters before probe;
   - assert parameters unchanged after probe;
   - assert `net.training` is restored;
   - assert gradients are cleared.

3. `test_probe_does_not_touch_live_optimizer_state`
   - create a fake live optimizer/state next to the model;
   - run probe;
   - assert fake live optimizer state is unchanged and not referenced.

4. `test_probe_uses_reserved_memory_signal`
   - monkeypatch CUDA functions if feasible;
   - assert `max_memory_reserved` is called;
   - assert `max_memory_allocated` is not the budget source.

5. `test_probe_cleanup_is_best_effort`
   - monkeypatch final `empty_cache()` to raise;
   - assert cleanup warning/no crash behaviour as designed.

If CUDA monkeypatching is too brittle, split the helper into small
internal functions so reserved-memory selection and cleanup behaviour
can be tested without a real GPU. Do not add a flaky CUDA-only CI test.

### Property tests if time permits

If this phase has room, add property tests under `tests/properties/`:

- monotonic planner: best fit is the largest accepted candidate;
- shrink preserves target;
- all-OOM returns `None` and no mutation at closure level.

These are not required to close 10.a, but they are ideal follow-up
coverage because this code is mostly pure search math.

### Script-level regression tests

Run existing:

- `tests/integration/test_grow_script.py`
- `tests/integration/test_grow_single_model_invariant.py`

These must still pass. They protect the production script shape but do
not replace the direct probe safety tests.

## Expected File Scope

Required:

- `scripts/_reprobe.py`
- `scripts/grow.py`
- `tests/integration/growth/test_reprobe.py`
- `tests/integration/growth/test_reprobe_growth_closure.py`
- `PLAN_EVOLUTIONAI_REBUILD.md`

Conditional:

- `tests/properties/...` only if property tests are added.
- `.gitignore` only if `growth_ckpts/` is missing.
- A small additional probe test file only if it is cleaner than adding
  probe tests to `test_reprobe_growth_closure.py`.

Forbidden:

- No changes to `_archive/`.
- No changes to unrelated optimizer implementations.
- No broad refactor of `GrowthControllerImpl`.
- No new CLI knob for this phase.
- No replacement of `_closure_session_ref` in this phase unless the
  implementation is already touching the hook signature for another
  required reason.

Deferred architecture cleanup:

- `bind_active_batch_plan(plan)` public method on
  `GrowthControllerImpl`;
- replacing `_closure_session_ref` with a richer callback context;
- promoting `ProbeVerdict` to `evolutionai/core/types/records.py`.

These are valid follow-ups, but they are not required to close the
production correctness hole in 10.a.

## Verification Before Done

Run after the relevant commit(s):

1. `pytest -q tests/integration/growth/test_reprobe.py`
2. `pytest -q tests/integration/growth/test_reprobe_growth_closure.py`
3. `pytest -q tests/integration/test_grow_script.py tests/integration/test_grow_single_model_invariant.py`
4. `pytest -q tests/architecture`
5. `pytest -q tests/integration/training/test_train_loop.py tests/integration/training/test_train_loop_equivalence.py tests/unit/training/test_apply_batch_plan.py tests/unit/training/test_grad_guard.py`
6. `pytest -q tests/properties` if property tests are added.
7. `python scripts/check_naming.py`
8. `import-linter lint` when the binary is available in the
   environment.
9. `rg -n "OOM-temkinli|[çğıİöşüÇĞÖŞÜ]" scripts/_reprobe.py scripts/grow.py tests/integration/growth/test_reprobe.py tests/integration/growth/test_reprobe_growth_closure.py`
10. `rg -n "== 'ok'|== 'oom'|== \"ok\"|== \"oom\"|return 'ok'|return 'oom'|return \"ok\"|return \"oom\"" scripts/_reprobe.py scripts/grow.py tests/integration/growth`
11. `git status --short`

Acceptance:

- All targeted tests pass.
- Resume-over-seed is tested and passing.
- Probe no-mutation is tested and passing.
- Architecture gate passes, with only known environment skips allowed
  when a binary is unavailable.
- Naming check reports zero violations.
- No Turkish text remains in modified code/test comments or docstrings.
- No probe control flow remains string-dispatched.
- `growth_ckpts/run_state.pkl` is not staged.
- `PLAN_EVOLUTIONAI_REBUILD.md` reflects the real 10.a status.

If any gate fails, fix-forward before asking to proceed. Per
AGENTS.md §8.5, if a comprehensive QA pass finds a bug after the fix,
run one more QA pass after the next fix and only close when the final
pass finds zero bugs.

## Out Of Scope

- Exact optimizer-specific VRAM probes for every optimizer type.
- Changing `--target-vram-gb` default.
- Stable-batch-vs-variable-batch A/B.
- Optimizer A/B / lr-fusion experiments.
- Replacing `_closure_session_ref` with a multi-session registry.
- Adding a public `bind_active_batch_plan(plan)` method unless needed
  by the implementation.
- Any Phase 10.b work.

## Next Step After This Fix

After this plan is implemented and verified, ask the user whether to:

1. run a full QA/review pass on 10.a, or
2. move to 10.b toy growth stable-batch validation.
