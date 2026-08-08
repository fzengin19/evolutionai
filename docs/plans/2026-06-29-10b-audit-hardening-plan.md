# Plan: Phase 10.b Audit Hardening (2026-06-29)

Phase 10.a made post-commit dynamic re-probe work in production:

- `GrowthControllerImpl` invokes a post-commit hook after a successful
  growth commit.
- `scripts/grow.py` wires a CUDA-aware closure into that hook.
- `scripts._reprobe.reprobe_max_batch(...)` derives a fresh
  `BatchPlan`.
- `apply_batch_plan(...)` propagates the plan to the train loop, both
  corpora, and the growth controller in lock-step.

The three audit rounds under `docs/audits/2026-06-29-*` show that the
current shape is correct for short integration runs, but it is not yet
safe enough for unattended long-horizon growth campaigns. This phase is
the fix-forward between Phase 10.a and the next master-plan phase.

This plan has been verified against the live code (not against the
audit prose alone). The codebase-verified facts that shape the design
are recorded in place under each commit as **VERIFIED** notes so the
implementer does not re-derive them.

## Source Evidence

> NOTE (2026-06-29): the three `docs/audits/2026-06-29-round*` directories
> listed below were transient Turkish QA artifacts. Their validated
> findings were incorporated into this plan and the §10.b commits; the
> raw directories were then DELETED (user decision) -- the paths below are
> historical references, not live files.

This plan incorporates the validated parts of:

- `docs/audits/2026-06-29-round1-qa/SYNTHESIS.md`
- `docs/audits/2026-06-29-round1-qa/03-test-coverage.md`
- `docs/audits/2026-06-29-round1-qa/04-production-failure-modes.md`
- `docs/audits/2026-06-29-round2-vram-perf/01-probe-measurement-accuracy.md`
- `docs/audits/2026-06-29-round2-vram-perf/02-search-algorithm-efficiency.md`
- `docs/audits/2026-06-29-round2-vram-perf/03-end-to-end-runtime-cost.md`
- `docs/audits/2026-06-29-round2-vram-perf/04-cuda-memory-fragmentation.md`
- `docs/audits/2026-06-29-round2-vram-perf/05-memory-budget-edges.md`
- `docs/audits/2026-06-29-round3-training-stability/01-numerical-stability.md`
- `docs/audits/2026-06-29-round3-training-stability/02-rng-determinism.md`
- `docs/audits/2026-06-29-round3-training-stability/03-probe-optimizer-pollution.md`
- `docs/audits/2026-06-29-round3-training-stability/04-commit-probe-sequencing.md`
- `docs/audits/2026-06-29-round3-training-stability/05-long-horizon-drift.md`

Findings were not accepted blindly. The following audit claims are
treated as lower-priority or rejected for this phase:

- Probe optimizer state pollution is mostly rejected: the temporary
  AdamW optimizer owns an independent state dict, `lr=0.0` avoids
  parameter updates, and gradients are cleared in the cleanup block.
- BatchNorm running-stat drift is not material today because the model
  stack uses RMSNorm and no production BatchNorm modules were found.
- Gradient accumulation is not a VRAM multiplier; it is primarily a
  runtime multiplier because micro-batches execute sequentially.
- `_closure_session_ref` is a design debt, not a current race on the
  single-threaded production path.
- Cross-round probe-result caching and warm-started search are useful
  optimizations, but they are not correctness gates.

## Goal

Make the Phase 10.a post-commit re-probe path safe enough for
single-process, single-GPU, long-horizon growth campaigns by closing
the high-confidence correctness and resume risks first, then making
the probe more faithful to production memory behavior.

## Non-Goals

- Do not redesign the growth controller callback API in this phase.
  (Extracting a shared forward/loss helper out of `TrainLoopImpl` in
  Commit 4 is NOT a redesign of the callback API and is allowed.)
- Do not implement a full optimizer-specific probe allocator for every
  optimizer unless it is needed to block a dangerous path.
- Do not change the core growth algorithm or saturation detector.
- Do not add distributed or multi-GPU probe support.
- Do not introduce variable sequence-length probing.
- Do not change the experiment-lane rules or promote audit artifacts
  into production tests by copying their prose.

## Decisive Codebase Finding (drives Commit 1)

**VERIFIED -- `evolutionai/growth/growth_controller.py:491-499`:** the
post-commit hook call

```python
if self._batch_plan_fn is not None:
    self._batch_plan_fn(self._net)
except Exception:                       # <-- the round's try/except
    self._state_store.restore(self._net, optim, snap, ...)
    self._rollbacks += 1
    self._on_rollback()
```

is executed INSIDE the growth round's `try/except Exception`. Any
exception that escapes the closure is therefore SILENTLY SWALLOWED and,
worse, triggers a **false rollback of the just-committed growth** plus a
`_rollbacks += 1`. The closure's return value is intentionally ignored.

Consequence: a raised error CANNOT be the "loud" mechanism. Raising out
of the closure would (a) not crash, (b) not log, and (c) corrupt growth
state by undoing a valid commit. Therefore:

> **The closure OWNS the loud behavior. The closure must NEVER let an
> exception escape into the controller. On any planner error it emits a
> loud error log + a telemetry event, keeps the previous plan, and
> returns `None`.**

This also settles the halt-vs-continue question without a coin-flip:
the probe is observational (no training-state corruption is possible
from a probe failure), and a propagated crash in an UNATTENDED campaign
would die with no closing checkpoint (the closing `RunStateCheckpoint`
is only written AFTER `session.run()` returns -- `scripts/grow.py:1047`).
So the correct policy is **loud-log + keep the previous (safe, smaller)
plan + continue**, never hard-crash from the re-probe path.

## Severity Ordering

### P0: Must Fix Before Long Campaign

1. Non-OOM planner failures are currently misclassified as OOM
   (`scripts/_reprobe.py:156` catches `except Exception` and converts
   it to an OOM verdict).
2. `RunStateCheckpoint.load(...)` does not validate run-state fields
   (`run_state.py:116-130` only checks `isinstance`).
3. Script restore bypasses `EngineSM.resume(...)`
   (`grow.py:695` assigns `_warm_steps_done` directly).
4. `sf_normuon` can be unsafe with the current AdamW-based probe.

### P1: Should Fix Before Long Campaign

1. Probe does not snapshot RNG / grad-mode state.
2. Probe does not match production `amp_dtype` and `perf_fast` loss path
   (`grow.py:462-469` runs an fp32, full-logits, no-checkpoint forward;
   production runs bf16 autocast + optional fused-CE + activation
   checkpointing).
3. Probe verdict telemetry is too thin for diagnosing fragmentation.
4. The resume-over-seed invariant is fragile and should be encoded
   directly.

### P2: Opportunistic Hardening

1. Allocator configuration should be made explicit at script startup.
2. Probe timeout / watchdog integration should prevent a stuck probe
   from blocking an unattended run indefinitely.
3. Cleanup can delete `logits` and `loss` earlier and use cheaper GC.
4. Comments should document monotonic search and probe placement
   invariants.

## Non-Negotiable Invariants

1. `reprobe_max_batch(...)` remains pure. It returns a `BatchPlan | None`
   or RAISES `PlannerError`; it does not mutate live training objects.
   `scripts/_reprobe.py` must NOT import `torch` -- CUDA classification
   stays in the planner (`_probe_candidate_vram`).
2. `apply_batch_plan(...)` remains the only production side-effect path
   for applying a successful plan.
3. OOM is signaled by a returned `ProbeVerdict(kind=OOM)` (shrink path).
   A non-OOM planner failure is signaled by a raised `PlannerError`,
   which the closure catches and turns into a loud-log + previous-plan.
   No silent OOM-disguise; no exception ever escapes the closure.
4. A loaded checkpoint must be rejected at the load boundary if its
   structure is invalid.
5. Resume must preserve the state-machine phase, warm-step count,
   recipe call count, evaluator call count, detector history, and
   batch plan.
6. CPU-only runs remain valid and do not require CUDA.
7. The growth controller does not import CUDA details.
8. Code, comments, docstrings, and new docs added in this phase remain
   English-only.
9. No `_archive/` import or parity test against old code is introduced.

## Commit Decomposition

This is one phase split into five atomic commits. Do not squash them.

Every commit should include:

`Co-authored-by: Sisyphus <Sisyphus@ohmyopencode.dev>`

### Commit 1: planner-error semantics

Message:

`fix(growth): §10.b hardening -- planner error semantics`

Files:

- `scripts/_reprobe.py`
- `scripts/grow.py`
- `tests/integration/growth/test_reprobe.py`
- `tests/integration/growth/test_reprobe_growth_closure.py`

Required changes:

- In `scripts/_reprobe.py`, add a `PlannerError(RuntimeError)` exception
  type. Keep `ProbeVerdictKind` with `FITS` and `OOM` only -- a NEW
  verdict kind is NOT needed because OOM already has a verdict and
  non-OOM is now an exception, not a verdict.
- Change `_binary_search_largest_fit` so the planner-call boundary is:
  ```python
  try:
      verdict = planner(net, mid)
  except (KeyboardInterrupt, SystemExit):
      raise
  except Exception as exc:
      raise PlannerError(
          f"reprobe planner raised at micro_batch={mid}: "
          f"{type(exc).__name__}: {exc}"
      ) from exc
  ```
  Stop converting arbitrary exceptions into an OOM verdict. OOM must
  arrive as `ProbeVerdict(kind=OOM)` from the planner, never as a raise.
- `reprobe_max_batch(...)` lets `PlannerError` propagate (no catch).
  The all-OOM path is UNCHANGED: every candidate returning an OOM
  verdict still yields `best=None` -> `reprobe_max_batch` returns `None`
  + warns; the closure keeps the previous plan.
- **VERIFIED, also fix here (free, same file):** `_reprobe.py` annotates
  `Optional[...]` (lines 74, 142) but only imports `Protocol` from
  `typing`. It is currently safe ONLY because `from __future__ import
  annotations` makes annotations lazy strings. Replace `Optional[X]`
  with `X | None` (or import `Optional`) so the module is not a latent
  `get_type_hints` footgun.
- In `scripts/grow.py` `_probe_candidate_vram`, WIDEN the OOM catch so a
  real OOM is never mistaken for a programming bug:
  ```python
  except torch.cuda.OutOfMemoryError:
      return ProbeVerdict(kind=ProbeVerdictKind.OOM, reason="cuda_oom")
  except RuntimeError as exc:
      if "out of memory" in str(exc).lower():
          return ProbeVerdict(kind=ProbeVerdictKind.OOM, reason="cuda_oom_str")
      raise
  ```
  (Mirrors the existing `scripts/find_max_batch.py:96-102` idiom.) Any
  OTHER exception propagates out of the planner -> becomes `PlannerError`
  in `_reprobe`.
- In `scripts/grow.py` `_closure` (the post-commit closure), wrap the
  re-probe in a guard so NOTHING escapes into the controller's
  swallowing `except` (which would false-rollback the growth, per the
  Decisive Codebase Finding):
  ```python
  def _closure(net):
      try:
          current = _current_batch_plan_or_default(net=net, seq_len=seq_len)
          new_plan = reprobe_max_batch(...)
      except PlannerError as exc:
          _emit_progress({
              "event": "probe_planner_error",
              "error": f"{type(exc).__name__}: {exc}",
          })
          warnings.warn(f"re-probe planner error; keeping previous plan: {exc}",
                        RuntimeWarning, stacklevel=2)
          return None          # keep previous plan; do NOT re-raise
      if new_plan is None:
          return None
      ... # apply_batch_plan as today
  ```

Required tests:

- Planner that RAISES `RuntimeError` -> `reprobe_max_batch` raises
  `PlannerError` (not an OOM verdict, not a `None` return).
- `_closure` with a raising planner -> returns `None`, mutates NO
  consumer, emits the `probe_planner_error` telemetry event, does NOT
  re-raise. (Updates the existing
  `test_closure_planner_exception_no_consumer_mutation`, which today
  asserts a `None` return + a "RuntimeError" warning; it must now assert
  the no-escape + telemetry contract.)
- All-OOM (every candidate returns an OOM verdict) still returns `None`
  and keeps the previous plan (UNCHANGED behavior; keep the existing
  test green).
- `_probe_candidate_vram` returns an OOM verdict for a `RuntimeError`
  whose message contains "out of memory", and re-raises any other
  `RuntimeError`.
- `KeyboardInterrupt` / `SystemExit` from the planner are not swallowed.
- Existing shrink and effective-token-preservation tests remain green.

**VERIFIED test-fix note:** `tests/integration/growth/test_reprobe.py`'s
`FakePlanner` has a `raise_at: set[int]` field and
`test_reprobe_growth_closure.py`'s `_FakePlanner(raise_all=True)` raise
`RuntimeError` to simulate "OOM". Under the new semantics a RAISE is a
`PlannerError`, NOT an OOM. These fakes must be split: keep a
RETURNS-OOM fake (`max_ok`) for the shrink/all-OOM tests, and use the
RAISING fake only for the new `PlannerError` tests.

Acceptance:

- No non-OOM exception path can silently shrink, widen, or roll back the
  live growth. A planner programming bug is loud (telemetry + warning)
  and the campaign continues on the previous safe plan.

### Commit 2: checkpoint validation and resume boundary

Message:

`fix(orchestration): §10.b hardening -- validate run-state resume`

Files:

- `evolutionai/orchestration/run_state.py`
- `scripts/grow.py`
- `tests/unit/test_run_state_batch_plan.py`
- `tests/integration/orchestration/test_resume_byte_exact.py`
- `tests/integration/growth/test_reprobe_growth_closure.py`

**Framing (honest):** the *correctness fix* in this commit is the
load-boundary validation. The `resume()`-vs-direct-assignment change is
a *consistency refactor* -- **VERIFIED** that the current direct
assignment of `_warm_steps_done` is already behaviorally equivalent for
both the mid-warm and mid-grow cases (a freshly built session starts in
`WARM`; `EngineSM.run()` transitions `WARM -> GROW` once
`warm_steps_done >= warm_steps_target`; `EngineSM.resume()`'s
`state_after_warm` lookup defaults to `STATE_GROW`). We still unify on
`resume()` so there is ONE resume contract, but we do not claim it fixes
a live divergence.

Required changes:

- Add a `validate(self)` method to `RunStateCheckpoint` and call it at
  the end of `load(...)` (after the `isinstance` check). On failure
  raise `ValueError` with a precise field message.
- Validate numeric counters:
  - `round >= 0`
  - `recipe_call_count >= 0`
  - `warm_steps_done >= 0`
  - `evaluator_call_count >= 0`
- Validate `detector_history` is a list-like sequence of finite floats.
  **VERIFIED open question:** confirm whether `SlopeSaturationDetector`
  tolerates non-finite history values before deciding to reject them; if
  it does, allow them and document it in the validator docstring rather
  than rejecting.
- Validate `batch_plan`:
  - type is `BatchPlan | None`
  - `micro_batch >= 1`
  - `accum_steps >= 1`
  - `seq_len >= 1`
  - `target_tokens_per_step >= 1`
  - `effective_tokens >= 1`
  - `effective_tokens == micro_batch * accum_steps * seq_len`
- **VERIFIED + CORRECTED (Gap B):** the second-agent draft said to write
  `state_after_warm = session.state_machine.state` into `growth_report`.
  Implementation proved this is HARMFUL and it was REJECTED: a checkpoint
  is saved only after `session.run()` returns, so the live state is the
  terminal `DONE`. Persisting `DONE` makes `EngineSM.resume` re-enter
  `DONE` and SKIP the remaining growth rounds (the `test_resume_byte_exact`
  net diverged with fewer blocks). The correct post-warm working phase is
  always `GROW`, and `EngineSM.resume` already defaults to `STATE_GROW`
  via `growth_report.get("state_after_warm", STATE_GROW)`. So
  `state_after_warm` is deliberately NOT persisted; the GROW default is
  the byte-exact resume target. `_save_run_state_checkpoint` keeps
  `{"rounds", "growth_commits"}`.
- Refactor `_restore_run_state_checkpoint(...)` (`grow.py:695`) to call
  `session.state_machine.resume(loaded)` instead of assigning
  `session.state_machine._warm_steps_done` directly. Keep the rest of
  the run-level restore (recipe / detector / evaluator / batch_plan)
  unchanged.

**VERIFIED test-fix notes (Gap C + Gap D), both REQUIRED:**

- **Gap C** -- `test_reprobe_growth_closure.py`: the `_FakeSession`'s
  `state_machine` is `SimpleNamespace(_warm_steps_done=0)` (line 80-82)
  with NO `resume()` method, and the two resume tests
  (`test_resume_batch_plan_overrides_initial_seed` line 304,
  `test_resume_none_batch_plan_keeps_initial_seed` line 337) build a
  `loaded` `SimpleNamespace` WITHOUT `growth_report`. Once
  `_restore_run_state_checkpoint` calls `state_machine.resume(loaded)`,
  these break with `AttributeError`. Update the fake `state_machine` to
  carry a `resume(loaded)` that mimics `EngineSM.resume`, and add
  `growth_report={}` (and `round=0`) to the `loaded` namespaces.
- **Gap D** -- `test_resume_byte_exact.py`: its hand-rolled
  `_restore_session` (line 165-206) assigns `_warm_steps_done` directly
  (line 204) and `_capture_checkpoint` (line 147-153) omits
  `state_after_warm`. Refactor `_restore_session` to call
  `session.state_machine.resume(checkpoint)` and add `state_after_warm`
  to its captured `growth_report_dict`, so the byte-exact test exercises
  the SAME single resume contract as production. (These sessions are
  real `EngineSM` instances, so `resume()` exists.)

Required tests:

- Corrupt `batch_plan.micro_batch=0` rejected by `load(...)`.
- Corrupt `effective_tokens` mismatch rejected at load.
- Resume with `batch_plan=None` keeps the initial seed safely.
- Resume with `batch_plan` applies all four batch-plan consumers.
- Mid-warm resume continues from the correct warm-step count.
- Mid-grow resume does not re-run warm.
- `test_resume_byte_exact` still passes through `resume()` (Gap D).

Acceptance:

- A malformed checkpoint fails loudly at load time before touching live
  train-loop or corpus state.
- The script restore path and `EngineSM.resume(...)` share one resume
  contract, verified by both the closure test and the byte-exact test.

### Commit 3: optimizer-path guard and probe state hygiene

Message:

`fix(growth): §10.b hardening -- probe optimizer guard and state hygiene`

Files:

- `scripts/grow.py`
- `tests/integration/growth/test_reprobe_growth_closure.py`
- possibly `tests/integration/test_grow_script.py`

Required changes:

- Guard `--optimizer sf_normuon` when dynamic re-probe is enabled. The
  minimal path: in `main(...)` (after arg parse, near the other
  validations at `grow.py:730-755`) print a clear error and `return 2`
  explaining that the AdamW-based probe under-counts SFNorMuon's
  schedule-free state, so the probe would over-select a micro-batch.
  Do NOT silently downgrade.
- Add a CPU-safe RNG + grad-mode snapshot/restore context manager and
  wrap the body of `_probe_candidate_vram`:
  ```python
  @contextlib.contextmanager
  def _restore_rng_and_grad_state(net, device):
      cpu_rng = torch.get_rng_state()
      use_cuda = torch.cuda.is_available() and "cuda" in str(device)
      cuda_rng = torch.cuda.get_rng_state(device) if use_cuda else None
      was_grad = torch.is_grad_enabled()
      was_training = bool(getattr(net, "training", True))
      try:
          yield
      finally:
          torch.set_rng_state(cpu_rng)
          if cuda_rng is not None:
              torch.cuda.set_rng_state(cuda_rng, device)
          torch.set_grad_enabled(was_grad)
          if hasattr(net, "train"):
              net.train(was_training)
  ```
  This SUBSUMES the existing `was_training` save/restore already in
  `_probe_candidate_vram`'s `finally` -- collapse them into one bracket;
  do not keep two competing restore paths.
- Explicitly `del logits` / `del loss` (or the new fused `out`) before
  the cleanup block when they were created.

Required tests:

- Probe restores `torch.is_grad_enabled()` after running inside a
  simulated disabled-grad context (`with torch.no_grad():`).
- CPU RNG is restored by the probe helper (draw, probe, draw -> identical
  sequence).
- CUDA RNG restore test is conditional (`skipif not torch.cuda...`).
- `sf_normuon` + dynamic re-probe is rejected with exit code 2.
- The existing `test_probe_is_observational_and_uses_reserved_memory`
  still proves no parameter mutation and no leftover gradients.

Acceptance:

- The probe is observational for parameters, optimizer state, RNG
  streams, and grad-mode/training-mode.
- The dangerous `sf_normuon` + AdamW-probe mismatch is blocked before a
  campaign can start.

### Commit 4: production-memory probe parity

Message:

`fix(growth): §10.b hardening -- production-parity memory probe`

Files:

- `scripts/grow.py`
- `evolutionai/training/loop.py` (extract a shared forward/loss helper)
- `evolutionai/training/losses.py` only if a public helper is needed
- `tests/integration/growth/test_reprobe_growth_closure.py`
- `tests/unit/training/test_loss_probe_parity.py` (new)

**VERIFIED production path (`evolutionai/training/loop.py`):**
`_compute_loss` runs the forward UNDER autocast and computes the loss
OUTSIDE autocast, and `_net_forward_for_loss` is:
```python
if self.perf_fast:
    hidden = self.net(x, return_hidden=True, checkpoint_blocks=True)
    weight = getattr(getattr(self.net, "lm_head", None), "weight", None)
    return hidden, weight
return self.net(x), None
```
The loss is then `self.loss_fn(...)` where the no-`lm_head_weight` path
takes pre-computed logits and the `lm_head_weight=` path takes hidden.
`MindNetwork.forward` accepts `return_hidden` and `checkpoint_blocks`
(`network.py:405-450`), and `CrossEntropyLoss.forward` returns a
`LossOutput` whose `.scalar_tensor` feeds `backward()`
(`losses.py:62-120`).

**The second-agent draft for this commit had three bugs** that the
implementer must NOT reproduce: (1) it wrapped the LOSS inside autocast
(production keeps loss outside autocast -- the fused Liger lm_head matmul
runs un-autocast); (2) it called `out.backward()` but `out` is a
`LossOutput`, so it must be `out.scalar_tensor.backward()`; (3) it did
not reshape `hidden`/flatten `y` the way `_compute_loss` does.

Required changes:

- **Eliminate drift structurally: extract the production forward+loss
  into a shared helper** and have BOTH `TrainLoopImpl._compute_loss` and
  the probe call it. Suggested signature (module-level in
  `evolutionai/training/loop.py`, or a small new
  `evolutionai/training/forward.py`):
  ```python
  def forward_and_loss(net, x, y, *, perf_fast, loss_fn, autocast_dtype, device):
      "Return a LossOutput; identical path to the production train step."
  ```
  `TrainLoopImpl._compute_loss` delegates to it (the existing loop tests
  guard that refactor). This is the durable parity guarantee -- "same
  code path", not "a CUDA test comparing two memory numbers".
- Rewrite `_probe_candidate_vram` to call `forward_and_loss(...)` with
  `perf_fast` and `autocast_dtype` threaded in, then
  `out.scalar_tensor.backward()`.
- Thread `amp_dtype` and `perf_fast` from the `scripts/grow.py` wiring
  (`grow.py:944-950` -> `_make_reprobe_closure` -> `_probe_candidate_vram`).
  `amp_dtype="bf16"` is already the hard-coded value passed to
  `build_train_loop` at `grow.py:872`; use the SAME source.
- Add `peak_allocated_gb` to `ProbeVerdict` (in addition to
  `peak_reserved_gb`). The **fit DECISION must still use reserved**;
  `allocated` is telemetry only.

**VERIFIED test-blocker (must be relaxed in this commit):**
`test_probe_is_observational_and_uses_reserved_memory`
(`test_reprobe_growth_closure.py:408-417`) monkeypatches
`torch.cuda.max_memory_allocated` to RAISE
`AssertionError("probe must use max_memory_reserved")`. The moment the
probe reads `max_memory_allocated` for the new telemetry field, that
test fails. Relax the guard so it allows `max_memory_allocated` to be
read for telemetry while still asserting the FIT decision is driven by
`max_memory_reserved` (e.g. assert reserved was read and the verdict
matches the reserved threshold).

Required tests:

- Probe receives `perf_fast=True` and `amp_dtype="bf16"` from the
  `scripts/grow.py` wiring.
- A monkey-patched net records `return_hidden=True` + `checkpoint_blocks=True`
  on the perf-fast probe path.
- `tests/unit/training/test_loss_probe_parity.py`: the shared helper,
  called the train-loop way and the probe way on the same inputs,
  returns an equal scalar (CPU, fp32) -- proving the probe and the loop
  share the path.
- `ProbeVerdict` carries both reserved and allocated peaks.
- CPU path remains `FITS` and does not require CUDA.

Acceptance:

- The probe no longer relies on accidental fp32/no-checkpoint
  conservatism for the default production path; it runs the SAME
  forward/loss code as the train step.
- If exact parity cannot be implemented safely, the plan prefers a loud
  gate over a misleading measurement (block `perf_fast` re-probe rather
  than ship a divergent probe).

### Commit 5: long-run telemetry and operational guardrails

Message:

`fix(runtime): §10.b hardening -- long-run probe guardrails`

Files:

- `scripts/grow.py`
- `scripts/train.py` if the determinism helper is added there too
- `evolutionai/runtime/determinism.py` (new)
- `evolutionai/runtime/memory.py` only if allocator helper semantics
  change
- `tests/unit/runtime/`
- `tests/integration/growth/`

Required changes:

- Add `evolutionai/runtime/determinism.py` with a single
  `set_best_effort_determinism(seed: int)` helper:
  - `torch.manual_seed(seed)`
  - `torch.cuda.manual_seed_all(seed)` when CUDA exists
  - `torch.use_deterministic_algorithms(True, warn_only=True)`
  - `torch.backends.cudnn.deterministic = True`
  - `torch.backends.cudnn.benchmark = False`
- **Gate it behind an opt-in flag in the growth path, OFF by default.**
  The user is intensely fill-VRAM / throughput-sensitive; unconditionally
  setting `cudnn.benchmark=False` + `use_deterministic_algorithms` in a
  production grow run is a perf regression. Wire it as a `--deterministic`
  flag (default `False`) and document that the CRN/A-B harness is the
  place determinism is mandatory, not the long campaign.
- Make allocator configuration explicit before first CUDA use if
  `configure_allocator(...)` (`evolutionai/runtime/memory.py`) is intended
  to affect growth runs -- call it once at `main()` startup, before the
  model is moved to device. (memory.py already exists; only WIRE it.)
- Add a wall-clock watchdog around each candidate probe inside
  `_binary_search_largest_fit` (or the planner). A stuck/slow probe is
  converted into a controlled OOM verdict (not a `PlannerError`, since a
  timeout is a resource symptom, not a programming bug) with a logged
  warning. The first version may use a coarse wall-clock check; it must
  not deadlock the run. **VERIFIED constraint:** `_reprobe.py` must stay
  torch-free, so a `signal.alarm`-based watchdog belongs in the planner
  (`grow.py`) wrapper, not inside `_reprobe.py`; alternatively pass a
  timeout-aware planner. Prefer the planner-side timeout.
- Emit one structured `probe_telemetry` JSON line per candidate via the
  existing `_emit_progress`:
  ```json
  {"event": "probe_telemetry", "micro_batch": 8, "verdict": "fits",
   "peak_reserved_gb": 4.5, "peak_allocated_gb": 3.8,
   "elapsed_ms": 120.5, "reason": ""}
  ```
- Document (comment) that the first live step after a probe may see a
  cache-refill cost because the probe's `finally` calls `empty_cache()`.

Required tests:

- `set_best_effort_determinism` is idempotent and CPU-safe (no CUDA
  required; CUDA-specific calls guarded).
- Probe timeout converts a stuck/slow candidate into a controlled OOM
  verdict, not a `PlannerError`.
- Probe telemetry line includes verdict, micro-batch, reserved,
  allocated, and elapsed fields.
- `scripts/check_naming.py` remains green.

Acceptance:

- A long campaign has enough telemetry to explain probe decisions and
  enough guardrails to avoid silent stalls, without imposing a default
  determinism perf tax.

## Implementation Order

1. Commit 1 first. Error semantics + the no-escape closure are the
   sharpest correctness issue (a raised error today causes a false
   rollback).
2. Commit 2 second. Invalid resume state must be rejected before any
   live object mutation.
3. Commit 3 third. It closes the dangerous optimizer mismatch and cheap
   state-hygiene gaps.
4. Commit 4 fourth. It improves VRAM/perf fidelity by making the probe
   run the production forward/loss path.
5. Commit 5 last. It improves long-run operation and diagnostics after
   the semantic risks are closed.

Do not start Commit 4 before Commit 1 lands. A more faithful probe with
bad error semantics would only make failures harder to diagnose.

## Verification Gates

Run at minimum:

```bash
pytest -q tests/integration/growth/test_reprobe.py \
  tests/integration/growth/test_reprobe_growth_closure.py
pytest -q tests/unit/test_run_state_batch_plan.py
pytest -q tests/integration/orchestration/test_resume_byte_exact.py
pytest -q tests/integration/test_grow_script.py
pytest -q tests/architecture
python scripts/check_naming.py
```

If available in the environment, also run:

```bash
import-linter lint
```

CUDA-only checks should be written with `pytest.importorskip` or
`pytest.mark.skipif(not torch.cuda.is_available(), ...)` so CPU-only CI
remains useful.

## Phase Closure Rule

Because this phase is driven by comprehensive QA findings, AGENTS.md
§8.5 applies:

1. Apply the fix-forward commits.
2. Run the focused test suite and architecture gates.
3. Run one more comprehensive QA pass.
4. If that QA pass finds bugs, fix forward and run another QA pass.
5. Close Phase 10.b only after a closing QA pass reports zero blocking
   bugs.

## Expected Impact

### Stability

- A non-OOM probe fault becomes a loud telemetry event + warning and the
  campaign continues on the previous safe plan, instead of being
  disguised as OOM OR silently rolling back a valid growth commit.
- Corrupt or incompatible checkpoints fail at the load boundary.
- Resume semantics become explicit, single-contract, and test-covered.
- Probe state no longer perturbs RNG / grad-mode / training-mode.

### VRAM Efficiency

- `sf_normuon` no longer risks over-selecting a micro-batch with an
  under-counted optimizer state.
- `perf_fast` and BF16 campaigns stop relying on accidental probe
  conservatism; the probe runs the production forward/loss path.
- Telemetry can distinguish reserved-vs-allocated peaks and
  fragmentation symptoms.

### Operational Safety

- Long-running growth campaigns get clearer probe diagnostics.
- A slow or stuck probe is detected instead of silently blocking the run.
- The user can inspect why a batch plan changed after a growth commit.

## Deferred Follow-Ups

These are valuable but intentionally not blocking Phase 10.b:

- Replace `_closure_session_ref` with a richer callback context that
  passes `RunSession` or `(net, optimizer, train_loop)` explicitly.
- Add cross-round probe-result caching / warm-started search.
- Implement optimizer-specific probe allocators for every optimizer
  instead of guarding dangerous combinations.
- Add variable sequence-length probing.
- Make the slowness-watchdog baseline aware of the first post-probe step.
- Call `freeze_controller.step()` from the growth loop as part of the
  separate freeze/consolidation design follow-up.
- Reconcile the dead `growth_report["rounds"]`/`["growth_commits"]`
  metadata keys (currently `rounds` is set to `warm_steps_done`, which
  is semantically wrong but only `state_after_warm` is read on resume).

## Approval Boundary

This file is only the plan. Do not implement Phase 10.b until the user
approves the plan and explicitly asks to start the fix-forward work.
