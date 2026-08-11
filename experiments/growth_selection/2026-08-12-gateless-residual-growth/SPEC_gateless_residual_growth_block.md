# SPEC: arm C -- gateless additive-residual growth block (zero-init projection, no scalar gate)

## 0. Why this SPEC exists

Two prior arms of this A/B (`experiments/growth_tournament/.../run_kosu_a_scale1_debug.py`
"arm A", and `experiments/growth_selection/2026-08-11-decoupled-gate-gradient/`
"arm B") both use `MaskedBlock`'s multiplicative blend,
`output = (1-m)*base_out + m*new_out`, with a LEARNABLE scalar gate `m`.
Arm A (coupled gradient) showed the gate rise to 0.357 then decline
smoothly to 0.296 over 150 rounds. Arm B (gate value still controls
output blend, but gradient into the Lego's own params decoupled from
`m`) showed the gate pass arm A's peak (reaching 0.359 at step ~1900)
before itself beginning a slow decline (0.351 at step 3100, where the
run was stopped).

A separately-consulted design (validated in principle by a 60-round
ai-team council, `20260811-232228-council-231`, PLUS three follow-up
code verifications performed directly against this repo -- see §1)
proposes removing the scalar gate entirely: `y = x + P(new_out)`,
where `P` is a wrapper-owned zero-initialized linear projection. At
dock time `P(new_out) = 0` exactly (not gate_init=1e-4's
approximation), so `y = x` is byte-exact identity. There is no scalar
gate to saturate, throttle gradient, or get "stuck" -- the entire
class of question this session has spent hours investigating (arms A
and B) does not apply to this design by construction. This SPEC is
arm C: does removing the gate concept entirely, rather than tuning
what flows through it, sidestep the phenomenon altogether?

## 1. Verified facts (council-flagged + personally verified against
   real code this session -- cite, do not re-derive)

**C1b (council-flagged, RESOLVED): the mask is provably inert when
`learnable_gate=False`.** `MaskWrapper.__init__`
(`evolutionai/model/wrappers/base.py:66-101`) only allocates
`self.mask` as an `nn.Parameter` when `learnable_gate=True`; the
`else` branch (`base.py:~101-103`) does `self.register_buffer("mask",
torch.zeros(...))` instead. Buffers are STRUCTURALLY excluded from
`nn.Module.parameters()` (standard PyTorch behavior, not a
codebase-specific filter). `evolutionai/mutation/integration/
_helpers.py`'s `extract_new_params`/`register_new_params`
(lines 28-84, the canonical "hand new params to the optimizer" path)
iterate `.parameters()` exclusively. **A `learnable_gate=False` mask
can never reach any optimizer, in any code path, by construction --**
zero VRAM/compute cost, not something this SPEC needs to defend
against with an added runtime check.

**C26 (council-flagged, RESOLVED): `_append_lego` has exactly one
production call site.** Grep-confirmed
(`evolutionai/growth/growth_controller.py:557`, inside
`GrowthControllerImpl`'s own single-threaded round loop). Every other
reference across the repo is experiment-lane code driving it directly
for offline dataset-building (`experiments/growth_surrogate/...`,
`experiments/lego_docking/...`) -- none of these run concurrently
with a live Kosu A round loop. No double-dock / admission-race
concern for arm C to solve.

**C7 (council-flagged, RESOLVED -- and changes the design): no
separate per-Lego optimizer instance is needed.**
`GrowthControllerImpl._refresh_optimizer` (`growth_controller.py:
1040-1081`) ALREADY rebuilds the live optimizer's param-groups to
island-only on every commit AND prunes `optim.state` entries for
every parameter no longer in any group:
```python
kept_ids = {id(p) for group in fresh.param_groups for p in group["params"]}
stale = [p for p in list(optim.state.keys()) if id(p) not in kept_ids]
for p in stale:
    del optim.state[p]
```
This already frees a frozen Lego's optimizer state (SF-NorMuon's m/v/
x/z tensors) on every commit, using the SAME optimizer instance --
no separate `Optimizer` object per Lego is needed to get the VRAM
benefit. **Do not implement a per-Lego optimizer instance for this
SPEC** -- it would be new complexity (rollback/checkpoint ownership
across multiple optimizer objects, a real concern the council raised
as an OBJECTION) purchasing a benefit the codebase already has for
free.

**Correction to CLAUDE.md's prose (found while verifying C7, not a
blocker, noted for the record):** `GrowthControllerImpl.
_freeze_base_params` (`growth_controller.py:1083-1121`) is DEFINED
but has ZERO call sites anywhere in the repo (grep-confirmed). The
actual frozen-base-backward mechanism CLAUDE.md describes as
"FULLY WIRED" is real and IS wired, just through a different pair of
methods than the name it cites: `_refresh_optimizer` (above) +
`TrainLoop.set_island_start_idx` (called at `growth_controller.py:
705-707`, inside the same commit block, right after
`_refresh_optimizer`). `_freeze_base_params` appears to be superseded/
dead code from an earlier design iteration. Not in scope to fix or
delete here -- flagged only so the next reader doesn't chase the
wrong method name.

**Sequential (not isolated-parallel) block topology, confirmed:**
`MindNetwork.forward` (`evolutionai/model/network.py:508-522`)
reassigns `x` after every block in a `for` loop -- each docked block
(including arm C's) receives the accumulated sequential output of
every prior block, not a raw/isolated input. This was already
confirmed earlier this session and is restated here only because
arm C's design (like arms A/B) depends on it: `y = x + P(new_out)`'s
`x` is this same accumulated representation.

**Admission trigger: `GateAwareNaturalTrigger` is INCOMPATIBLE with a
gateless block and must not be used for arm C.**
`run_kosu_a.py:2411-2433` constructs `RelativeSlowdownDetector` first
(`natural_detector`), THEN wraps it in `GateAwareNaturalTrigger`
(`gate_open_fn=self._newest_lego_gates_open`, ...). Grep-confirmed:
`_newest_lego_gates_open`/`_newest_lego_gate_snapshot`
(`run_kosu_a.py:1928-1995` era, now via the snapshot helper) has an
explicit branch returning `False`/`reason="not_learnable_gate"` when
`not module._learnable_gate` -- exactly arm C's block
(`learnable_gate=False` always). If arm C's driver used
`GateAwareNaturalTrigger` as-is, the gate would NEVER be reported
open, and after the first commit (`note_growth_event()` sets
`_gate_required=True`), every subsequent growth round would be
permanently blocked -- a deadlock, not a null result. **Arm C's
driver must construct `RelativeSlowdownDetector` directly and pass it
as `detector=` WITHOUT the `GateAwareNaturalTrigger` wrapper** --
**Correction for precision (spec-critic finding):** `RelativeSlowdownDetector`
DOES carry gate-NAMED fields/methods (`gate_ready`,
`record_gate_blocked`/`record_gate_ready`,
`relative_slowdown_detector.py:212-285`) -- the earlier "zero gate/mask
references" phrasing was imprecise. What actually matters: those
methods are called ONLY by `GateAwareNaturalTrigger`'s wrapping logic,
never by `RelativeSlowdownDetector.should_grow()` itself. Used
directly (un-wrapped, as arm C does), `RelativeSlowdownDetector`'s OWN
admission decision never reads or requires a gate value -- the
gate-named fields simply sit at their harmless, never-populated
defaults (`gate_ready` stays whatever `should_grow()`'s own,
gate-independent logic sets it to; verify this precisely by reading
`should_grow()`'s body before writing test item 5, do not assume the
field is unused-vs-defaulted without checking). `SlopeSaturationDetector`
(`evolutionai/growth/saturation_detector.py`) is a separate, simpler
detector with no such fields at all. This is a clean,
already-precedented swap either way: `experiments/growth_tournament/.../run_kosu_a_control.py`
already establishes the pattern of swapping the `detector=` kwarg for
a different concrete detector for an experiment's own purposes
(`NeverGrowSaturationDetector`, `run_kosu_a_control.py:105`) --
arm C follows the identical shape with a different concrete choice.

**Rollback is unaffected (verify at implementation time, cited here
as the expected finding, not yet independently re-confirmed this
session):** `regression_margin`/`val_regression_eps`
(`growth_controller.py`'s post-integration rollback gate) compare
val-loss before/after integration; nothing in that comparison reads
`self.mask` or any gate value. The implementer must confirm this by
reading the actual rollback code path before writing the "unchanged"
claim into a test, not assume it from this SPEC's say-so.

**`masked_block_factory` seam already exists and is sufficient.**
Landed this session (`SPEC_growth_controller_masked_block_factory_seam.md`,
sibling experiment folder): `GrowthControllerImpl` ->
`build_growth_controller` -> `build_graph` -> `KosuADriver` all accept
an injectable `masked_block_factory: Callable[..., MaskedBlock] | None`.
Arm C's wrapper subclasses `MaskedBlock` (satisfying the type hint and
every `isinstance(blk, MaskedBlock)` check in `network.py`) and is
injected through this EXACT same seam -- no new plumbing needed.

## 2. Out of scope for THIS SPEC (explicitly deferred)

- **Live residual-ratio telemetry** (an analogue to arm A/B's
  `gate_diagnostics`, e.g. `‖P(new_out)‖ / ‖base_out‖` logged per
  round). Arm C's driver does not use `GateAwareNaturalTrigger`
  (per §1), which is the ONLY existing call site that populates
  `round_log.jsonl`'s `gate_diagnostics` field via
  `RelativeSlowdownDetector.record_gate_blocked/record_gate_ready`.
  Wiring an equivalent live signal would mean extending
  `RelativeSlowdownDetector` itself (used directly, un-wrapped, by
  arm C) with a new optional diagnostics hook -- a real, non-trivial
  change to shared detector code that deserves its own SPEC, not a
  rushed addition here. For THIS run, `val_loss`/`drop`/
  `current_drop` (already logged, gate-independent) plus the now-
  working intermediate checkpoints (§3.1's `debug_ckpt_round_interval`,
  reused unchanged) are sufficient to evaluate the run
  RETROSPECTIVELY by diffing checkpoint weights -- exactly the
  protocol the second root-cause council recommended for arms A/B.
- **Per-Lego optimizer instance.** Resolved as unnecessary in §1
  (C7) -- do not implement.
- **Any change to `evolutionai/growth/growth_controller.py`,
  `evolutionai/orchestration/wiring.py`, or the `masked_block_factory`
  seam itself.** All already landed and sufficient; this SPEC is
  pure experiment-lane addition (new wrapper class + new driver
  script), touching zero files inside `evolutionai/`.
- **Deleting or fixing `_freeze_base_params`'s dead-code status**
  (§1's correction). Out of scope, noted for a future cleanup pass.
- **A dense m=0/intermediate/m=1-style response curve** (this
  question doesn't apply -- there is no `m` to sweep in arm C).

## 3. Design

### 3.1 New file: `code/gateless_residual_block.py`

**CRITICAL, spec-critic-caught bug in the original draft, fixed here:**
overriding `blend()` alone is NOT sufficient. `MaskedBlock.forward()`
(`evolutionai/model/wrappers/masked_block.py:111-139`) has its OWN
fast-path logic that bypasses `blend()` entirely:
```python
if not self._learnable_gate:
    if self._mask_val == 0.0:
        return self.base(x)                       # blend() never called
    if self._mask_val == 1.0:
        return _call_new(self.new, x, base_taps)   # blend() never called
base_out = self.base(x); new_out = _call_new(...)
return self.blend(base_out, new_out)
```
`_mask_val` defaults to `0.0` (`base.py:104`) and arm C's design (per
§0 above) has NOTHING that ever moves it -- there is no ramp, no
gate, `residual_proj` is the entire mechanism. With only `blend()`
overridden, EVERY forward call would take the `_mask_val == 0.0`
branch and return `self.base(x)` directly: `residual_proj` and the
entire `new` (Lego) branch would NEVER run, NEVER receive a forward
pass, NEVER receive a gradient -- a permanently-inert Lego, silently,
forever. **`GatelessResidualMaskedBlock` MUST also override
`forward()`** to unconditionally compute both branches and call
`blend()`, bypassing the parent's `_mask_val` fast-paths entirely:

```python
"""Gateless additive-residual growth block (2026-08-12 experiment, arm C).

Removes MaskedBlock's scalar gate entirely. output = base_out +
residual_proj(new_out), where residual_proj is a wrapper-owned,
zero-initialized nn.Linear(dim, dim, bias=False). At dock time
residual_proj(new_out) == 0 exactly (not gate_init=1e-4's
approximation) -- byte-exact identity, proven in §4's function-
preservation test.

Why the projection lives on the WRAPPER, not inside LegoBlockImpl:
LegoBlockImpl is spec-driven, multi-layer, and reused by every growth
mechanism in this codebase (arms A/B, production Kosu A, other growth
experiments). Zero-initializing LegoBlockImpl's OWN last layer would
mean editing a shared production class for one experiment's
semantics; a separate, wrapper-owned zero-init projection achieves
the same dock-time identity guarantee without touching LegoBlockImpl
at all -- that reuse benefit is real and is the actual reason for this
placement.

**Correction (a genuine mistake in an earlier draft, caught by the
implementer stage and matching the design council's own stated
consensus -- "internal Lego gradients are exactly zero on step one",
`20260811-232228-council-231`, GPT-R14/Claude-R14 -- do not repeat
this error):** placing the projection on the wrapper does NOT give
LegoBlockImpl's internal layers a nonzero gradient at step 0. Standard
backprop through `y = base_out + W @ new_out` with `W` exactly zero
gives `d(loss)/d(new_out) = d(loss)/dy @ W^T = 0` -- new_out (and
therefore every LegoBlockImpl parameter that only reaches the loss
through new_out) receives EXACTLY ZERO gradient at step 0, same as
zero-initializing LegoBlockImpl's own last layer would. Only
`residual_proj`'s OWN weight gets a nonzero gradient at step 0 (its
gradient depends on `new_out`, the projection's INPUT, which is
nonzero -- not on `W` itself). This is expected, well-understood
behavior for this whole design family (the same "first step only
unlocks the zero-init gate itself" property Fixup-init/ReZero-style
designs have), not a defect: once `residual_proj`'s weight moves off
zero (step 1's optimizer update), gradient begins flowing into
LegoBlockImpl's internal layers from step 2 onward, scaled by the
now-nonzero (if still small) `W`. §4's test plan tests internal-layer
gradient AFTER one optimizer step, not at literal step 0 -- testing
it at step 0 is not just unnecessary, it is mathematically guaranteed
to fail for ANY correct implementation of this design.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from evolutionai.model.wrappers.masked_block import MaskedBlock, _call_new

__all__ = ["GatelessResidualMaskedBlock"]


class GatelessResidualMaskedBlock(MaskedBlock):
    """MaskedBlock variant with no scalar gate: output = base_out + P(new_out).

    Always constructs the parent with ``learnable_gate=False``
    regardless of what the caller passes -- ``_append_lego``
    (`growth_controller.py:895-899`) always calls
    ``masked_block_factory(..., learnable_gate=True)`` (matching
    every OTHER call site's kwarg shape, per the DI seam's contract of
    forwarding identical kwargs), but arm C's whole point is that this
    block never has a learnable gate. Silently overriding, rather than
    raising on the mismatched kwarg, keeps the factory a drop-in
    substitute at the exact call shape the seam already guarantees --
    do not change `_append_lego`'s call site for this experiment.
    """

    def __init__(self, base: nn.Module, new: nn.Module, **kwargs: object) -> None:
        kwargs.pop("learnable_gate", None)
        kwargs.pop("gate_init", None)
        super().__init__(base, new, learnable_gate=False)
        dim = self._infer_dim(new)
        self.residual_proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.residual_proj.weight.zero_()

    @staticmethod
    def _infer_dim(new: nn.Module) -> int:
        """Resolve the block's hidden dim from the new (Lego) branch.

        LegoBlockImpl exposes ``dim`` as a plain attribute (constructed
        with ``dim=int(self._net.dim)`` at every call site -- confirmed
        `growth_controller.py:895-899`'s `_append_lego` construction).
        Fail loudly (AttributeError) rather than guess a wrong
        dimension silently if this attribute is ever renamed.
        """
        return int(new.dim)

    def forward(self, x: Tensor, base_taps: Sequence[Tensor] = ()) -> Tensor:
        """Always runs BOTH branches and calls ``blend()`` -- deliberately
        does NOT reuse ``MaskedBlock.forward()``, whose ``_mask_val ==
        0.0 / 1.0`` fast-paths (masked_block.py:132-136) bypass
        ``blend()`` entirely. This design has no scalar mask/ramp state
        to fast-path on at all: ``residual_proj`` IS the mechanism, and
        it must see ``new_out`` on every single forward call from the
        first one, or its own gradient is permanently zero (a
        permanently-inert Lego, silently -- the exact bug this override
        exists to prevent; see this file's module docstring).
        """
        base_out = self.base(x)
        new_out = _call_new(self.new, x, base_taps)
        return self.blend(base_out, new_out)

    def blend(self, base_out: torch.Tensor, new_out: torch.Tensor) -> torch.Tensor:
        return base_out + self.residual_proj(new_out)
```

Note: `_call_new` is a private (leading-underscore) module-level
helper in `masked_block.py` -- importing it directly across module
boundaries is unusual for this codebase's own convention. If the
implementer finds this import awkward (e.g. a linter flags private-
symbol cross-module import), the acceptable alternative is duplicating
`_call_new`'s ~6-line dispatch logic (`isinstance(new, LegoBlock):
return new(x, base_taps); return new(x)`) locally rather than
reaching into the parent module's private namespace -- confirm which
the implementer's own linting setup prefers before choosing.

### 3.2 New file: `code/run_kosu_a_gateless_debug.py`

Mirrors `run_kosu_a_scale1_debug.py`'s / `run_kosu_a_decoupled_gradient_debug.py`'s
existing shape (reuse `SCALE1_DEBUG_SPEC` from the growth_tournament
sibling folder via the SAME `sys.path` insertion pattern already
established in `run_kosu_a_decoupled_gradient_debug.py`, fixed this
session -- `Path(__file__).resolve().parents[3]`, NOT `parents[2]`,
confirm this exact index before reusing verbatim). Differences from
the two prior debug scripts:

```python
from evolutionai.growth.saturation_detector import SlopeSaturationDetector
```

Construct `KosuADriver` with:
- `masked_block_factory=lambda **kw: GatelessResidualMaskedBlock(**kw)`
- **Confirmed (not merely suspected): `KosuADriver` has no existing
  seam for this, and one must be added.** Grep-confirmed:
  `KosuADriver.__init__`'s full parameter list (`observed_predicate`,
  `device`, `seed`, `base_runner`, `restore_base`, `corpus_factory`,
  `probe_corpus_factory`, `batch_plan_apply_fn`, `masked_block_factory`)
  has nothing detector-related; `_build_growth_session`
  (`run_kosu_a.py:2408-2440`) hard-builds `natural_detector =
  RelativeSlowdownDetector(grad_cv_fn=..., grad_live_fn=...)` then
  unconditionally wraps it in `GateAwareNaturalTrigger` (the
  `base_scale is None` branch wraps in `NaturalOrBackstopTrigger`
  instead -- an isolated CPU test seam, irrelevant to arm C's real
  GPU run).

  **Add one new `KosuADriver.__init__` parameter, same shape as
  `masked_block_factory`:**
  ```python
  wrap_natural_detector: Callable[[RelativeSlowdownDetector], Any] | None = None,
  ```
  stored as `self._wrap_natural_detector`. In `_build_growth_session`
  (`run_kosu_a.py:2422-2439`), change the `else` branch (the
  production, non-TINY path) from the unconditional
  `GateAwareNaturalTrigger(...)` construction to:
  ```python
  else:
      if self._wrap_natural_detector is not None:
          trigger_detector = self._wrap_natural_detector(natural_detector)
      else:
          trigger_detector = GateAwareNaturalTrigger(
              natural_detector,
              gate_open_fn=self._newest_lego_gates_open,
              clock=time.perf_counter,
              gate_confirmation_windows=3,
              gate_diagnostics_fn=self._newest_lego_gate_diagnostics,
          )
  ```
  `None` (every existing caller, including arms A and B) preserves
  today's `GateAwareNaturalTrigger` construction byte-for-byte -- the
  `natural_detector` itself (with its live `grad_cv_fn`/`grad_live_fn`
  closures already correctly bound to `self._session`) is unchanged
  and still built exactly as today; only what WRAPS it becomes
  optional. Arm C's driver passes
  `wrap_natural_detector=lambda natural: natural` (identity -- use the
  real, correctly-wired `RelativeSlowdownDetector` directly, no gate
  wrapper, per §1's deadlock finding).

`DECOUPLED_DEBUG_SPEC`-equivalent: same `SCALE1_DEBUG_SPEC` base,
`debug_ckpt_round_interval=10` (reuse, intermediate checkpoints from
the start, same reasoning as arm B).

## 4. Test plan

### (a) Purpose

Prove the wrapper is byte-exact identity at dock time (§3.1's core
claim); that `residual_proj` itself receives a live, nonzero gradient
from step 0 while LegoBlockImpl's internal layers correctly receive
EXACTLY ZERO gradient at step 0 (both are REQUIRED, mathematically
inherent properties of this design, per §3.1's corrected docstring --
not a pass/fail choice); that LegoBlockImpl's internal layers DO
receive nonzero gradient starting from step 1 (after `residual_proj`'s
own first update moves it off exact zero); that the class survives the
exact `masked_block_factory` call shape `_append_lego` uses; that the
detector swap actually avoids the deadlock §1 identified (not just in
theory); and that the `wrap_natural_detector` seam added by this SPEC
defaults to today's exact behavior.

### (b) Named mutations this plan must catch

- **The `forward()` fast-path bug this SPEC's own revision fixed**
  (spec-critic CRITICAL finding): reverting to inheriting
  `MaskedBlock.forward()` unchanged (i.e. NOT overriding `forward()`,
  relying on `blend()` alone) must fail item 1's gradient assertions
  (items 2/3) at `_mask_val`'s default of `0.0` -- see item 1b below,
  the explicit regression test for this exact bug.
- Applying `residual_proj` to `base_out` instead of `new_out`, or
  adding it to `new_out` instead of `base_out` -- item 1 catches this
  (identity would break, or the sign/target of the residual would be
  wrong).
- Initializing `residual_proj` with anything other than exact zeros
  (e.g. a small random init "for safety") -- item 1's `torch.equal`
  (not `allclose`) catches this.
- Any implementation where LegoBlockImpl's internal layers show a
  NONZERO gradient already at step 0 (a mathematical impossibility for
  a correct implementation of `y = base_out + W@new_out` with `W`
  exactly zero -- would indicate `residual_proj` is NOT actually zero,
  or is not actually gating that path, i.e. the identity claim in
  item 1 is probably also silently broken). Item 3a is this check.
- Internal Lego layers that STAY at zero gradient past step 1 (i.e.
  never unlock) -- would indicate `residual_proj`'s own weight isn't
  actually updating, or the optimizer isn't stepping it. Item 3b
  catches this.
- Dropping the `wrap_natural_detector` default-preservation -- item 7
  catches a caller that omits it getting anything other than today's
  exact `GateAwareNaturalTrigger` construction.

### (c) Explicit out of audit scope

- Any change to `evolutionai/growth/growth_controller.py`,
  `evolutionai/orchestration/wiring.py`, or the `masked_block_factory`
  seam's own implementation -- all already landed and unmodified by
  this SPEC (§2).
- Live residual-ratio telemetry, per-Lego optimizer instances -- both
  explicitly deferred/rejected in §2, not test targets here.
- `LegoBlockImpl`'s own internals -- this SPEC does not modify that
  class; item 3 only OBSERVES its gradient, does not test its
  correctness as a module.

### Test items

1. **Function-preservation, real modules, not mocks (council's
   explicit finding -- GPT/Claude R14).** Build a REAL `IdentityBlock`
   (base) and a REAL `LegoBlockImpl` (new, non-trivial spec, e.g. the
   same minimal real `LegoSpec` pattern `tests/unit/growth/
   test_batch_plan_fn.py:122-130` already uses) wrapped in
   `GatelessResidualMaskedBlock`; run a real forward pass on random
   input; assert `torch.equal(output, base_out)` (exact, not
   `allclose` -- `residual_proj`'s zero weights make this a true
   `torch.equal` claim, unlike gate_init=1e-4's inherent tolerance).
   Must fail if the projection is initialized with anything other
   than exact zeros, or if the projection is applied to `base_out`
   instead of `new_out`. This test's PASS is meaningful only because
   of item 1b below -- confirm 1b fails on the parent's unoverridden
   `forward()` before trusting 1's pass on the real class.
1b. **Regression test for the `forward()` fast-path bug (spec-critic
   CRITICAL finding, this SPEC's own revision).** Construct the SAME
   wrapper; assert `self._mask_val == 0.0` (the parent's default,
   confirming the precondition the bug depended on is genuinely live,
   not sidestepped by some other default); run a forward + backward
   pass; assert `residual_proj.weight.grad` is NOT None (i.e. item 2's
   assertion). As a literal regression pin, this test's docstring
   must state: "if `GatelessResidualMaskedBlock` ever stops overriding
   `forward()` and relies on `MaskedBlock.forward()`'s inherited
   `_mask_val == 0.0` fast-path, this test goes from pass to fail --
   that IS the bug this test exists to catch."
2. **Non-dead gradient into `residual_proj` at step 0.** After the
   forward pass in item 1, backward from a real loss; assert
   `residual_proj.weight.grad` is non-None and has at least one
   nonzero element -- proves it is a live, learning parameter despite
   starting at zero (not a permanently-inert projection).
3a. **LegoBlockImpl's internal layers have EXACTLY ZERO gradient at
   step 0 (corrected, spec-critic/implementer CRITICAL finding --
   this is a REQUIRED assertion, not an error to avoid; §3.1's
   corrected docstring has the proof).** Same forward/backward as
   items 1/2; assert every one of `new.parameters()` (LegoBlockImpl's
   own weights) has EITHER `grad is None` OR `grad` is all-zero. A
   nonzero gradient here at step 0 means the implementation is WRONG
   (see (b)'s mutation list) -- this is the opposite of item 3 in an
   earlier SPEC draft, corrected after the implementer stage
   mathematically proved the earlier assertion was impossible to
   satisfy for any correct implementation.
3b. **LegoBlockImpl's internal layers receive NONZERO gradient from
   step 1 onward, once `residual_proj` has taken one optimizer step.**
   Continuing from 3a's setup: apply one real optimizer step to
   `residual_proj.weight` alone (a plain SGD/Adam step is sufficient,
   does not need to be SF-NorMuon specifically -- confirm
   `residual_proj.weight` is measurably off exact zero after this
   step); run a SECOND forward + backward pass through the SAME
   `GatelessResidualMaskedBlock`; assert every one of `new.parameters()`
   now has a non-None, non-all-zero gradient. This is the test that
   proves the design's "gradient unlocks after the projection's own
   first move" property (§3.1) actually holds in the real
   implementation, not just in the algebra.
4. **`isinstance(blk, MaskedBlock)` compatibility.** Construct via the
   `masked_block_factory` seam exactly as `_append_lego` would call
   it (`learnable_gate=True` in the kwargs, silently dropped per
   §3.1); assert `isinstance(result, MaskedBlock)` is True and that
   `self.mask` is the inert buffer (`learnable_gate=False`'s branch),
   not a Parameter -- reuses §1's C1b proof at the integration level.
5. **Detector swap does not deadlock growth.** Build (or reuse an
   existing minimal fixture for) a `GrowthControllerImpl`/driver setup
   with `detector=RelativeSlowdownDetector(...)` (NOT wrapped in
   `GateAwareNaturalTrigger`); drive at least two successful growth
   rounds; assert the SECOND commit is reachable (proves §1's deadlock
   finding is actually avoided by this specific wiring, not just
   theoretically).
6. **Rollback path unchanged (verify §1's "unaffected" claim for
   real, per this SPEC's own instruction not to assume it).** Locate
   the actual `regression_margin`/`val_regression_eps` comparison code
   and confirm by direct read whether it references `self.mask` or
   any gate-derived value; write the test that would catch a
   regression if it ever did.
7. **`wrap_natural_detector` default is byte-identical (hard
   regression gate).** Construct `KosuADriver` with the new parameter
   omitted; drive `_build_growth_session` (or whatever the cheapest
   existing test already does to exercise trigger construction, per
   this repo's own established test for `_newest_lego_gates_open`/
   trigger wiring); assert the resulting `self._trigger` is a
   `GateAwareNaturalTrigger` instance, unchanged from today. A
   companion case with `wrap_natural_detector=lambda n: n` asserts
   `self._trigger is natural_detector` (the identity wrap, proving
   arm C's exact injection actually bypasses the gate wrapper).

### Sandbox/environment note (verification discipline, matching this
    session's established practice for every prior SPEC in this
    experiment family)

This build's automated sandbox has no `torch` install and an
occasionally-unreliable worktree `.git` pointer -- both are known,
pre-existing environment limitations, not SPEC defects. Mirror the
guarded-stub pattern already used in `experiments/growth_tournament/
.../code/test_run_kosu_a_scale1_debug.py` and this experiment's own
`code/test_decoupled_masked_block.py` (`try: import torch as
_real_torch ... except ImportError: <install CPU stubs>` -- real
torch is used unmodified whenever available, stubs only fill in
where it is genuinely absent) so the implementer can self-verify
whatever is mechanically checkable (construction, kwarg-forwarding,
`isinstance` checks) without a real torch install. Items 1-3b need
REAL torch/autograd (gradients on stub tensors are meaningless) and
are NOT expected to run in this sandbox -- write them, self-report
that they could not be executed here, and note it in the HANDOFF.
**The requester (not this sandbox) runs the full suite manually in
`~/.evoenv` (real GPU) before merge** -- the same acceptance-gate
discipline already used for every prior SPEC in `experiments/
growth_tournament/2026-07-30-live-tournament/` and this sibling
folder this session. A `git status` failure inside the worktree is a
sandbox artifact to report via HANDOFF, not something to work around
by skipping otherwise-completable work.

## 5. Explicit reuse audit

| Existing component | File:line | Reused how | New code needed |
|---|---|---|---|
| `MaskedBlock` | masked_block.py:67 | subclassed | 1 new class |
| `masked_block_factory` DI seam | growth_controller.py (this session) | injected exactly as designed | none, seam already generic |
| `RelativeSlowdownDetector` | relative_slowdown_detector.py | used directly, un-wrapped, via the new seam | none to this file itself |
| `KosuADriver.__init__` / `_build_growth_session` | run_kosu_a.py:1721-1748ish, 2422-2439 | 1 new constructor param (`wrap_natural_detector`), 1 conditional branch replacing an unconditional construction | ~10 lines, `None` default preserves arms A/B byte-for-byte |
| `_refresh_optimizer` | growth_controller.py:1040-1081 | unchanged, already gives the VRAM benefit arm C wanted | none |
| `debug_ckpt_round_interval` intermediate checkpoints | run_kosu_a.py (this session) | reused unchanged | none |
| `SCALE1_DEBUG_SPEC` | run_kosu_a_scale1_debug.py | reused as the base spec | none |

If any implementer's diff does not fit in this table, the SPEC has
been violated -- stop and ask.
