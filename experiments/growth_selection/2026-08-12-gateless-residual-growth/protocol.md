# Protocol: arm C -- gateless additive-residual growth (does removing the gate concept avoid the stuck/declining trajectory entirely?)

## 0. Background

- **Arm A** (coupled gradient, multiplicative gate): gate rose to
  0.357 (round 36, step 1850), then declined smoothly to 0.296 over
  150 rounds. Stopped for lack of intermediate checkpoints.
- **Arm B** (decoupled gradient, same multiplicative gate mechanism):
  gate passed arm A's peak (0.359 at step ~1900), plateaued, then
  began a slow decline (0.351 at step 3100, where the run was
  stopped). Intermediate checkpoints exist for this arm (the
  infrastructure gap from arm A was fixed before this run).

Both arms share the same underlying mechanism: a learnable scalar `m`
that both blends the block's output into the network AND (arm A only)
throttles gradient into the block's own parameters. Arm B decoupled
the gradient role but kept the scalar gate and its output-blending
role. Both arms show a rise-then-decline shape, just at different
timescales/magnitudes.

## 1. Hypothesis under test

Maybe the rise-then-decline shape is not (only) about gradient
starvation (arm B's fix) or about the true achievable marginal
contribution declining (the "landscape" framing) -- maybe it is a
structural property of HAVING a scalar gate at all: a gate that can
move in `[0,1]` has a well-defined notion of "closing back down,"
whereas an additive residual with no such scalar has no analogous
degree of freedom to retreat along. Arm C removes the gate entirely
(`y = x + P(new_out)`, `P` zero-init) to test whether the phenomenon
this whole session has investigated is specific to the gated-blend
family of designs, or persists in any case.

**This is a genuinely different question from arms A/B**, not a
tuning variant of the same one -- there is no `m` to plateau or
decline in arm C. The comparable signal is the val-loss `drop`/
`current_drop` trajectory (still logged, gate-independent) and,
retrospectively, the norm of `residual_proj`'s output relative to
`base_out` (computed offline from checkpoints, per this experiment's
SPEC §2's deferred-telemetry decision).

## 2. Design

See `SPEC_gateless_residual_growth_block.md` for the full, code-
verified technical design. Summary:
- `GatelessResidualMaskedBlock` (subclass of `MaskedBlock`,
  `code/gateless_residual_block.py`): `output = base_out +
  residual_proj(new_out)`, `residual_proj` a zero-initialized
  `nn.Linear(dim, dim, bias=False)` owned by the wrapper (LegoBlockImpl
  itself is untouched).
- Admission: `RelativeSlowdownDetector` used directly (val-loss
  plateau based), NOT wrapped in `GateAwareNaturalTrigger` (which
  would permanently deadlock growth for a block with no learnable
  gate -- verified this session, not a hypothetical concern).
- No per-Lego optimizer instance (verified unnecessary --
  `GrowthControllerImpl._refresh_optimizer` already prunes a frozen
  Lego's optimizer state on every commit, using the existing shared
  optimizer).
- Rollback: unchanged (val-loss regression gate, independent of
  gate/blend mechanism -- to be directly re-confirmed at
  implementation time per the SPEC's own instruction).

## 3. Runs

- **Arm C**: `code/run_kosu_a_gateless_debug.py` (to be written after
  the SPEC above lands). Same `SCALE1_DEBUG_SPEC` base as arms A/B
  (same scale, same rollback thresholds, `growth_events=2`,
  `debug_ckpt_round_interval=10` for intermediate checkpoints from
  the start).

## 4. Comparison protocol

Primary: does arm C's val-loss `drop`/`current_drop` trajectory (and
the model's actual validation loss) improve at a comparable or better
rate than arms A/B, without needing any gate-state interpretation at
all? A gateless design that trains at least as well, with a strictly
simpler mechanism (no gate to admit/confirm/tune), would be a
meaningful result on its own even before any "did it avoid decline"
framing -- there is no decline to avoid if there's nothing to decline.

Secondary (retrospective, from the now-working intermediate
checkpoints): per-round `‖residual_proj(new_out)‖ / ‖base_out‖`,
computed offline by loading adjacent checkpoints and running a forward
pass -- the closest analogue to arms A/B's `raw_value` trajectory,
without needing new live telemetry (deferred per SPEC §2).

## 5. Non-goals

- Not claiming this is a superior PRODUCTION design over the gated
  approach -- it is one more data point in an ongoing investigation.
- Not re-litigating arms A/B's own results; those stand as recorded.
- Promotion of any of arms A/B/C into `evolutionai/` production code
  is a separate, deliberate decision made after all three results are
  in hand and compared, not before.

## 6. Status

- [x] Design converged: 60-round ai-team council
      (`20260811-232228-council-231`) + 3 personal code verifications
      (mask-inertness, single-caller admission, optimizer-state
      pruning already exists).
- [ ] `SPEC_gateless_residual_growth_block.md` merged (ai-team build
      `20260812-000300-build-e3e22b`, in progress).
- [ ] `run_kosu_a_gateless_debug.py` written and run to a comparable
      stopping point as arms A/B.
- [ ] Three-way comparison written up in `findings.md` (not yet
      created; belongs at the top level once all three arms have
      data, not duplicated per-arm).
