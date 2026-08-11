# Protocol: decoupled gate-gradient A/B (does gradient starvation explain the stuck gate?)

## 0. Background

The scale_1 gate-debug run (baseline / "arm A", `experiments/
growth_tournament/2026-07-30-live-tournament/`) reproduced the
production stuck-gate phenomenon: a docked Lego's learnable gate
(`MaskWrapper.mask`) rose from `gate_init=1e-4` to a peak of `0.35677`
at round 36 (step 1850), then declined smoothly and monotonically for
144 more rounds down to `0.2960` by round 180 (step 9050), where the
run was stopped. Two root-cause councils converged on a "declining
marginal contribution" family of hypotheses (C4/C16: the gate's
marginal value curve peaks around 0.35 and declines from there; C10:
a soft gate naturally settles where `d(loss)/d(mask) == 0`, and
`bar=1.0` is the wrong admission criterion).

## 1. Hypothesis under test

`MaskedBlock.blend()` computes `output = (1-m)*base_out + m*new_out`.
By the chain rule, `d(loss)/d(new_params) == m * d(loss)/d(new_out) *
d(new_out)/d(new_params)` -- the SAME scalar `m` that legitimately
throttles the docked block's influence on the loss ALSO throttles the
gradient reaching the block's own parameters. A small `m` can starve
the block's own learning, keeping its achievable marginal contribution
artificially low -- which keeps `m` from growing -- a bootstrapping
coupling. This is a documented failure mode in gated-residual/highway
architectures, distinct from (though not necessarily exclusive of) the
"true landscape" framing the councils' C4/C16/C10 family assumed.

**Prediction if the hypothesis is TRUE:** decoupling the block's own
gradient from the live gate value (full/`grad_scale=1.0` gradient
regardless of `m`) should slow, halt, or reverse the observed decline,
or let the gate settle at a materially higher plateau than the
coupled baseline.

**Prediction if the hypothesis is FALSE (C10/C_drift dominate
instead):** the decline should be materially UNCHANGED under the
decoupled arm -- the gate is finding a genuine landscape equilibrium
(or tracking an external drift source) independent of how much
gradient the block itself receives.

## 2. Design

`DecoupledGradientMaskedBlock` (`code/decoupled_masked_block.py`)
subclasses the production `MaskedBlock` and overrides `blend()` with a
straight-through-style rescaling:

```
new_out_eff = g*new_out + (m - g)*new_out.detach()
output = (1-m)*base_out + new_out_eff
```

Proven (module docstring + `code/test_decoupled_masked_block.py`,
real torch/autograd, 4 passing checks):
- Forward VALUE is identical to the parent `MaskedBlock.blend()`.
- `d(output)/d(new_out params) == g` (constant `grad_scale`,
  independent of `m`) -- fixes the coupling.
- `d(output)/d(mask)` is numerically UNCHANGED versus the parent --
  the gate's own admission signal is untouched; only the Lego's own
  learning path changes.

Injection: via `masked_block_factory`, a new constructor-injectable
seam threaded through `GrowthControllerImpl` → `build_growth_
controller` → `build_graph` → `KosuADriver`
(`SPEC_growth_controller_masked_block_factory_seam.md`, this folder --
production default `None` resolves to the real `MaskedBlock`, so
every other run's behavior is byte-identical unless this seam is
explicitly used).

## 3. Runs

- **Arm A (coupled, baseline).** Already run and stopped:
  `experiments/growth_tournament/2026-07-30-live-tournament/code/
  run_kosu_a_scale1_debug.py`. Data: `runs/kosu_a_scale1_debug/
  round_log.jsonl` (202 rows, rounds 0-201). No intermediate model
  checkpoints exist for this arm (a gap the SPEC above fixes going
  forward, too late for arm A's own weights).
- **Arm B (decoupled, `grad_scale=1.0`).** `code/
  run_kosu_a_decoupled_gradient_debug.py`. Same `SCALE1_DEBUG_SPEC`
  shape as arm A (same scale, same real `GateAwareNaturalTrigger`,
  same real rollback thresholds, `growth_events=2`), plus
  `debug_ckpt_round_interval=10` (intermediate checkpoints ON from the
  start -- the newly-merged infra) and the `masked_block_factory`
  injection.
- **Arm C (optional follow-up, not run initially): intermediate
  `grad_scale`.** If arm B's binary result is not conclusive (e.g. the
  decline slows but does not reverse), sweep `grad_scale` between the
  coupled extreme (effectively `grad_scale == m`, arm A) and 1.0 (arm
  B) via `--grad-scale`. Deferred until arm A vs B's comparison is in
  hand -- do not run speculatively.

## 4. Comparison protocol

Both arms are read via the SAME already-existing tooling
(`round_log.jsonl`'s `gate_diagnostics` field, landed by
`SPEC_faz6_gate_diagnostic_telemetry.md`) -- no new analysis script
needed for the primary read: plot/tabulate `raw_value` (gate) and
`step`/`m_norm`/`v_norm`/`x_norm`/`z_norm` (optimizer state) per round,
for both arms on the same round/step axis.

Primary comparison: does arm B's `raw_value` trajectory diverge from
arm A's (higher plateau, slower decline, or reversal) beyond what
run-to-run noise alone would produce? Arm A is a single run (n=1) --
this comparison is a first-look signal, not a statistically powered
test; a clean divergence is suggestive, not proof, and a null result
(no visible difference) does not rule out a smaller effect a single
run can't resolve.

Secondary (once arm B's intermediate checkpoints exist, per the
now-merged checkpoint SPEC): per-layer weight-delta between adjacent
checkpoints for the Lego's own internal parameters (not just the
gate) -- confirms whether the Lego's own weights are actually moving
more under the decoupled arm, which is the DIRECT mechanism the
hypothesis claims (higher gate `raw_value` alone is a proxy, not
direct evidence, for the block having learned more).

## 5. Non-goals

- This protocol does not touch `evolutionai/growth/growth_controller.
  py`'s admission logic, `GateAwareNaturalTrigger`, or the regression-
  rollback gate -- only which wrapper class the docked block uses.
- No claim of statistical significance from a single run per arm; if
  the first-look comparison is promising, a follow-up with N>1 seeds
  per arm is the next step, not a conclusion drawn from n=1 vs n=1.
- Promotion of `DecoupledGradientMaskedBlock` (or a variant) into
  `evolutionai/` production code is explicitly NOT decided by this
  protocol -- that is a separate, deliberate decision after results
  are in hand, per this project's promotion convention.

## 6. Status

- [x] `DecoupledGradientMaskedBlock` written, math-verified with real
      autograd (`code/test_decoupled_masked_block.py`, 4/4 passing).
- [ ] `SPEC_growth_controller_masked_block_factory_seam.md` merged
      (ai-team build `20260811-153050-build-fcc076`, in progress).
- [ ] Arm B run to a comparable stopping point as arm A (round ~180 /
      step ~9050, or until the gate trajectory's shape is clearly
      resolved one way or the other).
- [ ] Comparison written up in `findings.md` (not yet created).
