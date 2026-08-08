# Phase 10.b Closure QA -- Round 5 (Audit-Hardening)

- Date: 2026-06-29
- Scope: verify the five round-4 fix-forward commits (range `2f445ff..6bb7c06`, five commits) on top of round-4's 2 BLOCKER + 6 HIGH findings.
- Trigger: AGENTS.md §8.5 -- "if a comprehensive QA round surfaces a bug, fix and run one more QA round before closure".
- Reviewers: 5 parallel `explore` sub-agents (firewall / resume-math / probe-direction / invariants + def-guards / tests + naming), results aggregated and verified by Sisyphus.
- Phase 10.b acceptance status: READY TO CLOSE -- 0 BLOCKER + 0 HIGH + 0 MEDIUM + 0 LOW.

---

## 0. Headline

| Severity | Count |
|---|---|
| BLOCKER | 0 |
| HIGH | 0 |
| MEDIUM | 0 |
| LOW | 0 |
| VERIFIED CORRECT | 5 round-4 fix axes + 1 round-4 REJECT rationale |

All five round-4 fix commits are byte-correct on the actual source. The single round-4 REJECT (D-2) is confirmed against the buffer-count math: AdamW **over-counts** vs Normuon, the probe peak VRAM is therefore **higher** than production, and the FITS/OOM verdict is **safe** (conservative by construction). The only under-count vector, `sf_normuon`, is blocked at startup with exit code 2.

Tests: 10 Phase-10.b test files, **65 passed, 2 warnings** in 112.21s (up from round-4's 51 passed).
Naming lint: `scripts/check_naming.py` -- **342 files scanned, 0 violations**, exit 0.

---

## 1. Confirmed Correct (round-4 fixes, verified line-by-line)

| # | Round-4 fix | Confirmation | Cite |
|---|---|---|---|
| FIX-1 | Closure firewall: `_closure` whole body wrapped in outer `except Exception`, `_emit_progress` swallows every exception incl. `BrokenPipeError`, `_reprobe_closure_error` telemetry kept | PASS | `scripts/grow.py:764-835` outer `try` (778) + outer `except Exception as exc:` (823) wraps the inner `PlannerError` handler (792), the `_current_batch_plan_or_default` + `reprobe_max_batch` block (780-791), the session-missing check (808-811), the `apply_batch_plan` call (813-819), and the happy-path `return new_plan` (822). `_emit_progress` (403-422) has outer + inner `try/except Exception`; docstring at 410-414 says "every failure mode -- serialization AND the print/flush I/O itself -- is swallowed". Controller swallow site `growth_controller.py:498-507` untouched and now fully protected. |
| FIX-2 | Resume counters: restore `_round`/`_commits`/`_rollbacks`/`_final_loss`; save `_rollbacks` + `_final_loss`; init `_active_batch_plan=None` | PASS | Save at `scripts/grow.py:911-919` (`growth_commits`, `growth_rollbacks`, `final_loss` all persisted). Restore at `scripts/grow.py:977-982` (all four fields restored with correct `int`/`float` coercion). Field init at `growth_controller.py:263` (`self._active_batch_plan = None`). |
| FIX-3 | Defensive guards: per-slot RNG/grad restore, SIGALRM fallback, `prev_token_batch_fn` capture+restore | PASS | `_restore_rng_and_grad_state` at `scripts/grow.py:541-558` uses a tuple of zero-arg lambdas iterated under a per-slot `try/except Exception`. Each lambda executes at call time so closures bind by value, not late-binding-loop. `_run_probe_with_timeout` at `scripts/grow.py:468-489` wraps the `signal.signal(SIGALRM, _handler)` + `setitimer` block in `try/except (ValueError, OSError)` and falls back to an untimed `planner(net, micro_batch), False`. `apply_batch_plan` at `evolutionai/training/batch_policy.py:144` captures `prev_token_batch_fn` via `getattr(..., _MISSING)` and restores in `except BaseException` (167-171), making rollback order-independent. |
| FIX-4 | Invariant #2 move: `apply_batch_plan` owns the `_active_batch_plan` write; all direct post-apply assignments removed except justified seed init | PASS | `evolutionai/training/batch_policy.py:165` writes `growth_controller._active_batch_plan = plan` after the four bind steps and before `except BaseException`. Live grep across the repo finds exactly one direct assignment: `scripts/grow.py:854` in `_seed_initial_batch_plan` (called from `main():1302` before any closure has run -- justified). Previous sites 785/805/931 are replaced with comments ("`apply_batch_plan` owns the write"). `_active_batch_plan` has no rollback branch because the failure path simply never executes the success-path assignment -- cleaner invariant than rollback-and-restore. |
| FIX-5 | Test fidelity: `test_resume_byte_exact.py` calls production save/restore helpers | PASS | `tests/integration/orchestration/test_resume_byte_exact.py:154, 168` call `grow._save_run_state_checkpoint` and `grow._restore_run_state_checkpoint` directly (no test-local `_capture_checkpoint`/`_restore_session`). `max_rounds=n_total` at line 163 (NOT pre-decremented). Docstring 156-160 explicitly states the math: production restore re-injects `_round=n_pause`, `while self._round < max_rounds` then drives exactly `n_total - n_pause` rounds with the SAME CRN seeds. Live test: `tests/integration/orchestration/test_resume_byte_exact.py . [100%]`. |

## 2. D-2 Direction Refute (round-4 REJECT rationale, confirmed)

### Buffer math (cited)

| Param kind | AdamW (probe, `grow.py:630-634`) | Normuon (production default) | Direction |
|---|---|---|---|
| 2-D (embed, lm_head, Linear/Conv) | 2 buffers (`exp_avg` + `exp_avg_sq`, both `param.shape`) | 1 buffer (`momentum_buffer`, `param.shape`) -- `exp_avg_sq` is NOT allocated on the 2-D branch | AdamW **+100% over** production |
| non-2-D (biases, norms) | 2 buffers | 2 buffers (`momentum_buffer` + `exp_avg_sq`) | AdamW **=** production |
| 1-D via `EmbeddingAwareNormuonFactory` AdamW-arm | 2 buffers | 2 buffers (the AdamW-like 1-D arm) | AdamW **=** production |

`2-D` case is the dominant contributor (embed + lm_head = V x dim x 4 bytes x 2 buffers in the probe vs x 1 buffer in production). Therefore:

**probe optimizer state >= production optimizer state**  =>  **probe peak VRAM >= production peak VRAM**.

The probe **over-counts** relative to Normuon production; the FITS/OOM verdict is **conservative by construction**; a candidate the probe declares FITS is, by the inequality above, guaranteed to fit with extra state already accounted for in production. A spurious FITS requires Normuon to use **more** state than AdamW per param; the normative source proves the opposite.

### Wiring safety check

`evolutionai/orchestration/wiring.py:82` imports `AdamWFactory`; the build-graph factory default at line 346 is `NormuonFactory()` when the caller passes `None`. `AdamWFactory` is opt-in only (`scripts/grow.py:362-400` builds it only for `args.optimizer == "adamw"`). There is no accidental AdamW-in-production path.

### Remaining under-count vector: `sf_normuon`

The `sf_normuon` selector carries an additional per-param running-average tensor that the vanilla AdamW probe does not represent. This is the **only** direction of bias that would produce a false FITS, and it is **blocked at startup** with exit code 2 at `scripts/grow.py:1041-1057`. After the block, production never reaches `SFNorMuonFactory` while the AdamW probe is enabled.

(Round-4 report cited the guard's location as `scripts/_reprobe.py`; the actual location is `scripts/grow.py:1041-1057`. This is a documentation pin, not a code defect.)

### Verdict

**D2_IS_SAFE.** Round-4 REJECT rationale stands on the buffer-count math. The round-4 risk statement ("spurious FITS -> real OOM") inverts the direction -- the actual math says OVER-count -> SAFE.

Wasted-headroom cost: ~1x 2-D param-shape worth of optimizer state per layer, possibly a few hundred MB on a typical model. This is throughput, not correctness. A non-blocker follow-up could swap the `torch.optim.AdamW` instantiation for a thin `NormuonStateAllocator` mirroring `_NormuonImpl.step`'s branch logic on `p.ndim`; not required for closure.

## 3. Round-4 Decision Refutes -- Re-Confirmed

| Round-4 decision | Round-5 verdict | Reason |
|---|---|---|
| REJECT D-2 as a blocker | CONFIRMED | AdamW >= Normuon buffer count on every param kind; over-count is conservative by construction. |
| REJECT the "also reduce max_rounds" companion suggestion for C-1/C-2/C-5 | CONFIRMED | Restoring `_round=k` with `max_rounds=N` and the loop `while self._round < max_rounds` (`growth_controller.py:328`) already drives exactly `N-k` rounds (`grow.py:1215` sets `max_rounds = int(args.rounds)`; resume branch `1330-1336` does NOT decrement). Decrementing again would be a double-subtract and over-shorten the resumed campaign. |
| REJECT the `Inline` / full-campaign warm-up sanity tests | N/A this round (not touched) | |

## 4. Per-Dimension Verdict

| Dim | Verdict | Evidence |
|---|---|---|
| A (correctness) | PASS | probe-direction OVER-count math proven; resume math byte-exact; counter restore complete |
| B (exception safety) | PASS | closure firewall wraps whole body; `_emit_progress` swallows every exception; per-slot restore; SIGALRM fallback; `prev_token_batch_fn` capture+restore |
| C (resume / checkpoint) | PASS | all four counters restored; `max_rounds` left alone; production helpers exercised by test |
| D (probe parity) | PASS | direction is over-count, not under-count; verdict safe |
| E (CPU-only safety) | PASS (carried from round-4) | every CUDA call gated by `torch.cuda.is_available()` or `device == "cpu"` |
| F (invariants) | PASS | #2 owned by `apply_batch_plan`; #3-#9 carried from round-4 (CPU, growth-no-CUDA, English-only, no-archive) |
| G (test adequacy) | PASS | fidelity fix (`test_resume_byte_exact.py` calls production helpers + `max_rounds=n_total`); 65 tests pass; 0 naming violations |

## 5. Test + Tooling Evidence

- `pytest -q` on 10 Phase-10.b test files:
  ```
  tests/integration/growth/test_reprobe.py
  tests/integration/growth/test_reprobe_growth_closure.py
  tests/integration/orchestration/test_resume_byte_exact.py
  tests/integration/growth/test_growth_cycle.py
  tests/integration/growth/test_growth_real_optimizer_identity.py
  tests/integration/growth/test_val_loss_signal.py
  tests/unit/training/test_loss_probe_parity.py
  tests/unit/test_run_state_batch_plan.py
  tests/unit/runtime/test_determinism.py
  tests/integration/test_grow_script.py
  ```
  Result: **65 passed, 2 warnings** in 112.21s. Two expected warnings (`all candidates OOM'd`, `re-probe closure error; keeping previous plan`) are the closures' documented behavior in the corresponding test scenarios; no new warnings introduced.
- `scripts/check_naming.py` -> **342 files scanned, 0 violations**, exit 0.
- `tests/integration/orchestration/test_resume_byte_exact.py . [100%]` standalone re-run: 1 passed in 10.11s. Confirms the byte-exact-net contract is alive and exercised through the production helpers.
- Direct grep across the repo for `growth_controller._active_batch_plan = ` confirms exactly one direct assignment site (`scripts/grow.py:854` in `_seed_initial_batch_plan`) plus the one inside `evolutionai/training/batch_policy.py::apply_batch_plan` (the new owner). No leakage.

---

## 6. Files Reviewed

- `scripts/grow.py` (1407+ lines; firewall 764-835; resume save 887-934 + restore 937-1000; `max_rounds` config 1215; resume branch 1330-1336; `_emit_progress` 403-422; `_restore_rng_and_grad_state` 541-558; `_run_probe_with_timeout` 468-489; `_seed_initial_batch_plan` 854; `sf_normuon` guard 1041-1057)
- `evolutionai/growth/growth_controller.py` (618 lines; field init 263; run loop 328; CRN seed formula 336; swallow site 491-507)
- `evolutionai/training/batch_policy.py` (179+ lines; `apply_batch_plan` 138-171; `_active_batch_plan` write 165; rollback block 166-171)
- `evolutionai/training/optimizer/normuon.py` (buffer-allocation branches 114-144; 2-D path 127-135; non-2-D path 136-143)
- `evolutionai/orchestration/wiring.py` (AdamWFactory import 82; default factory at 346; no accidental AdamW production path)
- `evolutionai/orchestration/run_state.py` (validator consistency for growth_report)
- `tests/integration/orchestration/test_resume_byte_exact.py` (production helpers at 53, 154, 168; `max_rounds=n_total` at 163)
- `tests/integration/growth/test_reprobe_growth_closure.py` (`test_closure_firewall_swallows_apply_batch_plan_fault` at 401-439)

## 7. Recommended Closure Sequence

Per AGENTS.md §8.5, this round is the **closing QA round**:

1. **Round-5 passes with 0 BLOCKER + 0 HIGH** -> DONE. Ready for user confirmation to close Phase 10.b.
2. Surface the optional non-blocker D-2 follow-up (replace `torch.optim.AdamW` with a `NormuonStateAllocator` mirroring `_NormuonImpl.step`'s `p.ndim` branch logic) as a Phase-10.c backlog item, NOT a closure blocker.

---

*End of audit. Closure decision: READY TO CLOSE -- 0 BLOCKER + 0 HIGH; all round-4 fixes verified against actual source; D-2 direction confirmed SAFE by buffer math.*

---

## ADDENDUM (2026-06-29, post-closure) -- D-2 rationale superseded by measurement

The round-4/round-5 conclusion "the AdamW throwaway OVER-counts state ->
the probe is conservative -> safe" assumed the throwaway optimizer's
state ENTERS the reserved peak. A direct GPU measurement
(`experiments/optimizer_probe/2026-06-29-phase0-measurement/`) overturns
that premise:

- `step1_peak == act_peak` EXACTLY at every batch >= 8. The throwaway
  state is allocated AFTER backward and is absorbed into already-reserved
  (cached) activation blocks, so `max_memory_reserved` does NOT grow. The
  optimizer state -- of ANY family -- never entered the verdict.
- So the old probe UNDER-measured every optimizer by its full state
  (~0.15 GB embedding_aware, ~0.5 GB sf_normuon), NOT over-counted. It
  was incidentally harmless only because the conservative 13.5 GB target
  (vs the 16 GB card) absorbed the gap.

This does not change the round-5 closure verdict (the §10.b commits are
still correct), but the "over-count = safe" RATIONALE is wrong. The fix
(`docs/plans/2026-06-29-optimizer-aware-probe-plan.md`): the probe now
builds the REAL optimizer (full-net, lr=0) and measures a RESIDENT
two-step peak, so optimizer state is reflected for every family.
sf_normuon is unblocked accordingly.
