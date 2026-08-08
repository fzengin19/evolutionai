# Phase 10.b Closure QA — Round 4 (Audit-Hardening)

- **Date:** 2026-06-29
- **Scope:** §10.b `reprobe_max_batch` + `apply_batch_plan` + `_probe_candidate_vram` + `RunStateCheckpoint` + `EngineSM.resume`
- **Review dimensions:** A (correctness), B (exception safety), C (resume / checkpoint), D (probe parity), E (CPU-only safety), F (invariants), G (test adequacy)
- **Reviewers:** 8 parallel `explore` sub-agents, results aggregated + verified by Sisyphus
- **Phase 10.b acceptance status:** ❌ **NOT CLOSED** — 2 BLOCKER + 6 HIGH findings must be addressed before closure.

---

## 0. Summary

| Severity | Count | Notable |
|---|---|---|
| **BLOCKER** | 2 | B-1 (closure leak → false rollback), D-2 (probe vs production optimizer mismatch) |
| **HIGH** | 6 | A-H1, A-H4, B-2, B-3/B-4, C-1, C-2, C-3 |
| **MEDIUM** | 11 | A-M1..M5, B-5..B-8, C-4..C-8, G.1.b..G.4.c, etc. |
| **LOW** | 12+ | documentation, micro-cleanliness, defense-in-depth |
| **VERIFIED CORRECT** | 12+ | see per-dimension sections |

**Tests:** `pytest -q` on the 6 Phase-10.b test files → **51 passed, 1 warning** (6.93s).
**Naming lint:** `scripts/check_naming.py` → **341 files, 0 violations**.

---

## 1. Cross-Cutting BLOCKERs

### BLOCKER B-1 + A-B1 — `apply_batch_plan` + `_active_batch_plan` write OUTSIDE `try/except PlannerError`

**Files:** `scripts/grow.py:736-786`, `evolutionai/training/batch_policy.py:131-165`, `evolutionai/growth/growth_controller.py:491-499`.

**What is wrong:**

The `_closure` function declared at `scripts/grow.py:736-788` has the docstring contract:

> Nothing may escape into the controller.

But the `try/except PlannerError` block at lines 745-770 ends BEFORE the lines that mutate consumer state:

```python
745:         try:
746:             current = _current_batch_plan_or_default(...)
750:             new_plan = reprobe_max_batch(...)
758:         except PlannerError as exc:
770:             return None
771:         if new_plan is None:
772:             return None
773:
774:         session = _closure_session_ref.get("session")
775:         if session is None:
776:             return None
777:
778:         apply_batch_plan(            # ← OUTSIDE try/except
779:             plan=new_plan,
780:             train_loop=session.train_loop,
781:             train_corpus=session.train_corpus,
782:             val_corpus=session.val_corpus,
783:             growth_controller=session.growth_controller,
784:         )
785:         session.growth_controller._active_batch_plan = new_plan  # ← OUTSIDE
```

`apply_batch_plan` (batch_policy.py:131-163) is documented to propagate any uncaught exception after partial rollback. The controller's commit-flow at `growth_controller.py:491-499` has:

```python
if self._batch_plan_fn is not None:
    self._batch_plan_fn(self._net)
except Exception:
    self._state_store.restore(...)
    self._rollbacks += 1
    self._on_rollback()
```

If `apply_batch_plan` raises ANY exception, it propagates through `_closure` (no catch), into the controller's `except Exception`, and **forces a `state_store.restore()` on a just-committed valid growth** — the exact failure mode the closure exists to prevent.

**Concrete failure scenarios:**

1. A future validator added to `set_accum_steps` (e.g., `>= 1`) raising `ValueError` — silently rolls back a successful growth.
2. A corpus rebuild racing a re-probe and raising `RuntimeError` — silently rolls back.
3. Any non-`PlannerError` exception from the apply path (e.g., a `TypeError` from `bind_token_batch_fn`) — silently rolls back.

**Fix:**

Wrap lines 778-785 in a second try/except that catches `Exception`, emits `_emit_progress({"event": "apply_batch_plan_error", ...})`, returns `None`. The previous plan is preserved (since `_active_batch_plan` is never overwritten on the failure path):

```python
session = _closure_session_ref.get("session")
if session is None:
    return None
try:
    apply_batch_plan(
        plan=new_plan,
        train_loop=session.train_loop,
        train_corpus=session.train_corpus,
        val_corpus=session.val_corpus,
        growth_controller=session.growth_controller,
    )
    session.growth_controller._active_batch_plan = new_plan  # noqa: SLF001
except Exception as exc:
    _emit_progress({
        "event": "apply_batch_plan_error",
        "error": f"{type(exc).__name__}: {exc}",
    })
    warnings.warn(
        f"apply_batch_plan raised; keeping previous plan: {exc}",
        RuntimeWarning,
        stacklevel=2,
    )
    return None
return new_plan
```

**Severity:** BLOCKER. **Why:** violates the closure's own documented contract; failure mode is a silent rollback of valid growth, which is the precise failure §10.b was meant to prevent.

---

### BLOCKER D-2 — Probe uses AdamW; production may use Normuon / SFNormuon (state-shape mismatch)

**Files:** `scripts/grow.py:602-606`, `evolutionai/training/optimizer/normuon.py:127-141`.

**What is wrong:**

The probe body (grow.py:602-606) creates `torch.optim.AdamW(net.parameters(), lr=0.0, weight_decay=0.0)` purely to materialize optimizer state for FITS/OOM measurement. Production uses `Normuon` (or `SFNormuon`), which stores:

- `momentum_buffer = torch.zeros_like(p)` — same shape as param (normuon.py:128).
- For `ndim != 2` params: `exp_avg_sq = torch.zeros_like(p)` (normuon.py:139).

For a 2-D matrix parameter (the embedding/lm_head), production has **1** optimizer buffer of `param.shape`; AdamW has **2** buffers (`exp_avg` + `exp_avg_sq`) of `param.shape`. The probe **over-counts optimizer state for 2-D params by ~2×**.

For a transformer with V=26112 embed/lm_head as 2-D, this is `~2 * sum(p.numel() for 2-D params)` of extra state that production never allocates. For a candidate that sits right at the VRAM edge, this turns a real borderline-OOM into a spurious FITS verdict → real OOM on the next live step.

This is precisely the failure mode the `sf_normuon` guard in `_reprobe.py` exists to prevent; the current probe re-introduces the drift.

**Fix (minimum viable):**

Replace `torch.optim.AdamW(...)` with an optimizer-state budget computed analytically from the wiring's optimizer family, OR thread an `optimizer_state_kind` parameter into `_probe_candidate_vram` (defaulting to the wiring's optimizer factory) and allocate equivalent state buffers. Until then, the FITS/OOM verdict for a Normuon-trained candidate on the same GPU may over-promise by ~`sum(2D_param_bytes)` of VRAM headroom.

**Severity:** BLOCKER. **Why:** the probe's headline purpose ("does this candidate fit?") is wrong by a measurable margin in production — and the fix is one parameter.

---

## 2. HIGH-severity findings (must-fix before closure)

### HIGH A-H1 — `_probe_candidate_vram.backward()` missing `token_count` weighting

**Files:** `scripts/grow.py:601` vs `evolutionai/training/loop.py:212-220`.

**What:** probe does `out.scalar_tensor.backward()`; production does `weighted = scalar_tensor * float(token_count); weighted.backward()`. Both produce a 0-dim output grad tensor with identical shape and `.grad_fn` topology, so peak VRAM is unaffected. But the docstring claim "SAME path" is broken textually.

**Severity:** HIGH (docstring overstates). **Fix:** mirror the multiplier line in the probe for textual parity.

### HIGH A-H4 / C-8 — `growth_report["rounds"]` semantic mismatch + `RunStateCheckpoint.validate` skips growth_report

**Files:** `scripts/grow.py:861-866`, `evolutionai/orchestration/run_state.py:100, 105-191`.

**What:**

1. `_save_run_state_checkpoint` writes `growth_report["rounds"] = int(session.state_machine.warm_steps_done)` (grow.py:862). The key `rounds` is misleading — it holds warm-step count, not growth-round count. The `GrowthReport.commits` / `rollbacks` / `final_loss` are not persisted at all.
2. `RunStateCheckpoint.validate()` does not type-check `growth_report` dict contents. After pickle, `state_after_warm` could be any value; `EngineSM.resume` (state_machine.py:119-121) reads it via `.get("state_after_warm", STATE_GROW)` and assigns to `self._state` directly. A corrupted pickle with `state_after_warm=<arbitrary>` silently breaks `run()` (the `while self._state == STATE_WARM` and `if self._state == STATE_GROW` checks both miss).

**Severity:** HIGH. **Fix:** rename key to `warm_steps_done`; add type-checks in `validate()` for `state_after_warm`, `growth_commits`, `rounds`.

### HIGH B-2 — `apply_batch_plan` partial rollback misses `bind_token_batch_fn`

**File:** `evolutionai/training/batch_policy.py:131-163`.

**What:** rollback captures `prev_accum`, `prev_train_size`, `prev_val_size` but NOT `prev_token_batch_fn`. In current order (line 148 `bind_token_batch_fn` is LAST), the partial rollback is order-dependent — a future reorder silently leaks state.

**Severity:** HIGH. **Fix:** capture `prev_token_batch_fn = growth_controller._token_batch_fn` at top; restore in `except BaseException`.

### HIGH B-3 / B-4 — `_emit_progress` + `warnings.warn` not exception-guarded

**Files:** `scripts/grow.py:758-770` (PlannerError branch), `scripts/grow.py:720-731` (`_timed_planner`).

**What:** `_emit_progress` (grow.py:403-413) catches `TypeError`/`ValueError` only. An `OSError`/`BrokenPipeError` from a closed stdout pipe escapes the closure → false rollback (same failure mode as B-1, different trigger). The `_timed_planner` branch at line 720-731 has the same exposure — telemetry failure aborts the planner.

**Severity:** HIGH. **Fix:** wrap telemetry calls in `try/except Exception: pass`; telemetry must never abort training.

### HIGH C-1 — `_round` written into checkpoint but never restored

**Files:** `scripts/grow.py:870` (save) vs `scripts/grow.py:884-931` (restore).

**What:** save writes `round=int(session.growth_controller._round)` into `RunStateCheckpoint.round`. Restore does NOT read it back. After resume, `growth_controller._round == 0` regardless of pre-pause progress.

**Severity:** HIGH. **Fix:** add `session.growth_controller._round = int(loaded.round)` (plus `_commits`, `_rollbacks`, `_final_loss` — see C-2) in `_restore_run_state_checkpoint`.

### HIGH C-2 — `_commits`, `_rollbacks`, `_final_loss` written but never restored

**File:** `scripts/grow.py:861-866` (save) vs `scripts/grow.py:884-931` (restore).

**What:** save writes `_commits` into `growth_report["growth_commits"]`. `EngineSM.resume` touches its OWN `_growth_report` dict only; the LIVE controller's `_commits`, `_rollbacks`, `_final_loss` stay at 0/0/NaN. Mid-run telemetry reports stale counts.

**Severity:** HIGH. **Fix:** persist `_rollbacks` + `_final_loss` in save; restore all three in `_restore_run_state_checkpoint`.

### HIGH C-3 — Production `--resume` does NOT reduce `max_rounds`

**Files:** `scripts/grow.py:1136-1166` (config build) vs `scripts/grow.py:1262-1268` (resume call).

**What:** `growth_config.max_rounds = int(args.rounds)` is baked at `build_graph` time and never adjusted on `--resume`. Combined with C-1 (`_round` reset to 0), the resumed campaign runs **N** additional rounds (not N-k). The byte-exact test compensates (`test_resume_byte_exact.py:253` passes `n_total - n_pause`), but production does not.

**Severity:** HIGH. **Fix:** in `main()`, when `--resume is not None` and a checkpoint loads, set `config["growth"]["max_rounds"] = max(0, args.rounds - int(loaded.round))` BEFORE `build_graph`.

---

## 3. MEDIUM-severity findings

### A-M1 — `_restore_rng_and_grad_state` restore path unguarded

`scripts/grow.py:505-530`. `set_rng_state` raising leaves RNG desynced. **Fix:** wrap in `try/except Exception`; re-raise after the snapshot is consumed.

### A-M2 — `_run_probe_with_timeout` does not handle `signal.signal` raising

`scripts/grow.py:461-472`. If `_alarm_usable()` returns True but `signal.signal` raises (rare), the alarm is left bound. **Fix:** defensively wrap `signal.signal` in try/except and disarm timer on failure.

### A-M3 — `net.train()` / `torch.enable_grad()` interaction — VERIFIED-CORRECT

Confirmed via mutual undo in `_restore_rng_and_grad_state`. No fix.

### A-M5 / D-3 — Probe uses `torch.zeros` rather than real batches — VRAM unaffected, docstring overstates

Probe uses zeros for repeatability (line 580-589). VRAM identical to real batches; docstring could be clearer. No fix needed for VRAM.

### B-5 — `_token_batch_fn` is deferred — VERIFIED-CORRECT today, fragile

`batch_policy.py:142-146`. The closure does not eagerly call `random_batch`. Verified-safe; recommend a one-line invariant test to prevent future eager-binding regressions.

### B-6 — `_current_batch_plan_or_default` does no input validation

`scripts/grow.py:809-835`. Relies on upstream `seq_len > 0` invariant. **Fix:** pre-validate or widen closure's top try to `(PlannerError, ValueError, TypeError)`.

### B-7 — Silent `None` from missing session — operator cannot diagnose

`scripts/grow.py:774-776`. **Fix:** one-shot `_emit_progress({"event": "reprobe_session_missing"})` on first observation.

### B-8 — Top `try` catches only `PlannerError`; `ValueError`/`TypeError` escape

`scripts/grow.py:745-770`. Widen to `(PlannerError, ValueError, TypeError)`.

### C-4 — Mid-warm resume path is untested end-to-end

`test_resume_byte_exact.py` uses `warm_steps=0` → mid-warm branch dead. **Fix:** add `test_resume_mid_warm_byte_exact` with `warm_steps=4`, mid-snapshot at `warm_steps_done=2`.

### C-5 — `_active_batch_plan` not initialized in `GrowthControllerImpl.__init__`

`growth_controller.py:151-264`. Latent `AttributeError` on a session that skips `_seed_initial_batch_plan`. **Fix:** `self._active_batch_plan: BatchPlan | None = None`.

### C-6 — `validate()` does not type-check `growth_report` dict

`run_state.py:105-191`. See HIGH A-H4 for fix.

### C-7 — `apply_batch_plan` rollback order-dependent

Same family as B-2; see HIGH for fix.

### Invariant #2 PARTIAL — `_active_batch_plan` bookkeeping mutated outside `apply_batch_plan`

Three direct assignments at `scripts/grow.py:785, 805, 931` — `apply_batch_plan` does not manage the bookkeeping field. **Fix (recommended):** move `growth_controller._active_batch_plan = plan` INTO `apply_batch_plan`; remove the three direct assignments.

---

## 4. Test Adequacy (Dimension G) — HIGH findings

### G.1.a — `test_reprobe_raises_planner_error_on_non_oom_exception` over-mocked

`tests/integration/growth/test_reprobe.py:147`. Asserts only exception TYPE (`pytest.raises(PlannerError)`), not the loud-message contract. **Fix:** `pytest.raises(PlannerError, match=r"micro_batch=.*RuntimeError")`.

### G.2.a — Telemetry test only checks first probe line

`tests/integration/growth/test_reprobe_growth_closure.py:356-395`. Docstring claims "every probed candidate emits" but only asserts on `lines[0]`. **Fix:** assert `len(lines) >= 2` and key-presence on every line.

### G.4.a — Byte-exact test does NOT exercise production save/restore path

`tests/integration/orchestration/test_resume_byte_exact.py:124-167, 170-213`. Defines OWN `_capture_checkpoint` and `_restore_session` instead of using production helpers. **Fix:** factor `_save_run_state_checkpoint` / `_restore_run_state_checkpoint` into `evolutionai/orchestration/run_state.py` (`RunStateCheckpoint.save_via_session` / `restore_to_session`) and call from both script + test.

### G.4.b — Byte-exact test does NOT exercise `batch_plan` field

Same file. `_capture_checkpoint` does not capture `batch_plan`. **Fix:** capture + restore via the factored helpers (see G.4.a).

---

## 5. Verified-Correct (no fix)

| Item | Status | Note |
|---|---|---|
| `forward_and_loss` identical between probe and live callers | OK | `loop.py:179-187` + `grow.py:592-600` |
| `_run_probe_with_timeout` `finally` clears SIGALRM + restores prior handler on all paths | OK | grows.py:461-472 |
| `_binary_search_largest_fit` handles `low == high` edge | OK | `scripts/_reprobe.py:195-203` |
| `_restore_rng_and_grad_state` captures all four slots | OK | grows.py:505-530 |
| `build_graph → closure_session_ref` ordering correct | OK | grow.py:1184, 1205, 1234 |
| `apply_batch_plan` `try/except BaseException` catches `KeyboardInterrupt` | OK | batch_policy.py:149 |
| `EngineSM.resume(checkpoint)` is the single resume entry | OK | state_machine.py:103-123, grow.py:915, test_resume_byte_exact.py:212 |
| `state_after_warm` deliberately NOT persisted, defaults to `STATE_GROW` | OK | state_machine.py:119-121 |
| `RunStateCheckpoint.validate()` covers integer + bool + BatchPlan + history | OK | run_state.py:105-191; tests cover 4 reject cases |
| `LogitsForGuard` == `fwd` returned by `forward_and_loss` | OK | names bind to same tuple element |
| `LossOutput.scalar_tensor` always a torch.Tensor | OK | frozen dataclass, default path or Liger fast path |
| Invariant #6 (CPU-only safety) | OK | every CUDA call gated by `torch.cuda.is_available()` or `device == "cpu"` |
| Invariant #7 (growth controller does not import CUDA details) | OK | grep returns zero `torch.cuda` matches in `growth_controller.py` |
| Invariant #8 (English-only code; no TR chars) | OK | `check_naming.py` → 341 files, 0 violations |
| Invariant #9 (no `_archive/` imports; no parity tests against old code) | OK | grep returns zero matches |

---

## 6. Per-Dimension Verdict

| Dim | Verdict | Notes |
|---|---|---|
| A (correctness) | ❌ 2 BLOCKER + 4 HIGH | see §1, §2 |
| B (exception safety) | ❌ 1 BLOCKER + 3 HIGH | see §1, §2 |
| C (resume / checkpoint) | ❌ 0 BLOCKER + 3 HIGH | see §2 (C-1, C-2, C-3) |
| D (probe parity) | ❌ 1 BLOCKER + 2 MEDIUM | see §1 (D-2) |
| E (CPU-only safety) | ✅ PASS | all CUDA calls correctly guarded |
| F (invariants) | ⚠️ PARTIAL | Invariant #2 partial (3 bookkeeping writes outside `apply_batch_plan`); Invariant #5 partial (counters not restored); Invariant #6 PASS; Invariant #7-9 PASS |
| G (test adequacy) | ❌ 0 BLOCKER + 4 HIGH | see §4 |

---

## 7. Recommended Closure Sequence

Per AGENTS.md §8.5 (QA closure discipline):

1. **Fix BLOCKERs (B-1 + D-2)** — required for any acceptance.
2. **Fix HIGHs (A-H1, A-H4, B-2, B-3, B-4, C-1, C-2, C-3)** — closure-quality.
3. **Run a closing QA round** — re-launch the parallel review on the patched code.
4. **Closing round passes with 0 BLOCKER + 0 HIGH** → ask user for Phase 10.c approval.
5. **Closing round surfaces new bugs** → fix-forward + re-run QA.

Per the user-confirmed §8.5 rule: if a comprehensive QA round surfaces a bug, then after applying the fix a further QA round MUST be opened.

---

## 8. Appendices

### 8.1 Files reviewed

- `scripts/grow.py` (1349 lines; 12 sites flagged)
- `scripts/_reprobe.py` (helper, 7 sites flagged)
- `evolutionai/growth/growth_controller.py` (618 lines; 1 site: __init__ missing field)
- `evolutionai/growth/snapshot.py` (verified-correct)
- `evolutionai/training/batch_policy.py` (179 lines; 2 sites: rollback order)
- `evolutionai/training/loop.py` (verified-correct)
- `evolutionai/training/losses.py` (verified-correct)
- `evolutionai/core/types/records.py` (LossOutput/BatchPlan verified-correct)
- `evolutionai/orchestration/state_machine.py` (resume verified-correct)
- `evolutionai/orchestration/run_state.py` (validate partial gap)
- `evolutionai/orchestration/wiring.py` (verified-correct)
- `evolutionai/runtime/determinism.py` (verified-correct)
- `evolutionai/runtime/memory.py` (verified-correct)
- `evolutionai/training/optimizer/normuon.py` (state shape inspected)

### 8.2 Test files reviewed

- `tests/integration/growth/test_reprobe.py` (13 tests, all CPU)
- `tests/integration/growth/test_reprobe_growth_closure.py` (18 tests)
- `tests/unit/test_run_state_batch_plan.py` (9 tests)
- `tests/integration/orchestration/test_resume_byte_exact.py` (1 test, 4-round flat history)
- `tests/unit/training/test_loss_probe_parity.py` (3 tests)
- `tests/unit/runtime/test_determinism.py` (2 tests)
- `tests/integration/test_grow_script.py` (1 test, function-preserving dock only)

### 8.3 Tooling results

- `pytest -q` on the 6 Phase-10.b test files → **51 passed, 1 warning** in 6.93s
- `scripts/check_naming.py` → **341 files scanned, 0 violations**

---

*End of audit. Closure decision: NOT CLOSED — apply BLOCKER + HIGH fixes, then re-run QA.*