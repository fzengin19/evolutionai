"""Minimal GrowthController implementation (Phase 10a, plan section A.1 + A.3).

Vertical slice: the smallest end-to-end cycle that proves the
mechanical plumbing of the long-horizon growth controller
(``TrainLoop`` -> ``SaturationDetector`` -> ``dock`` -> ``integrate``
-> ``next cycle``) works against the real MindNetwork and the
real trainer stack.

The 10a controller is intentionally MINIMAL -- it proves the
plumbing, not the policy. The real plateau detector, the
periodic-thaw vs freeze-forever policy, the consolidation
sampler, the LR-free optimizer, and the A/B campaign land in
10b/10c/10d and a separate campaign.

Dock contract (Phase 9a invariant preserved):
  1. ``MaskedBlock(IdentityBlock(dim), LegoBlockImpl(spec))`` wraps
     the freshly-built Lego and the IdentityBlock base guarantees
     ``mask=0`` byte-exact passthrough (function-preserving at
     dock time -- the function-preserving contract IS the test
     surface for the ramp's first step).
  2. ``MaskedCross`` companion keeps the cross_connections /
     ``_per_block_kinds`` / ``_per_cross_kinds`` arrays aligned.
  3. The dock APPENDS the new block at the END of the stack
     ("stack-on-top" / "deepen" growth -- the user-approved
     position). The previous top block stays in place.
  4. ``net._resync_cached_topology()`` is called immediately
     after the structural mutation -- this is REQUIRED for the
     Phase 9.5 audit fix (cache staleness breaks #6 round-trip
     when ``record.capture`` reads ``len(blocks)`` live and
     ``_per_block_lego_specs`` cached). The controller would
     silently produce self-contradictory records without this
     call.

Rollback contract (Phase 8 structural-delete):
  After a failed growth (the function-preserving identity at
  ``mask=0`` failed OR the integrate report's ``closing_loss``
  exceeds ``baseline * (1 + eps)``), ``StateStoreImpl.restore``
  rebuilds the live network from the pre-grow snapshot. The
  live net MUST end up byte-exact equal to its pre-grow state
  (no zombie blocks, no stale caches).

10c rollback-on-regression (additive to the identity-check-fail
  rollback above):
  After a successful integrate, the controller re-measures the
  val-loss via ``evaluator.evaluate(net)`` and compares it
  against the pre-grow val-loss. If the post-integrate val-loss
  regressed (post > pre * val_regression_eps + regression_margin,
  where ``regression_margin`` defaults to 0.05 and
  ``val_regression_eps`` defaults to 1.0), the controller rolls
  back via ``StateStoreImpl.restore`` and counts the round as a
  rollback. The rollback is BYTE-EXACT (same code path as the
  identity-check-fail rollback; both share the
  ``StateStoreImpl.restore`` -> ``rollbacks += 1`` contract).

  evaluator=None fallback: when ``evaluator=None`` is supplied
  (the 10a backwards-compat path), the rollback-on-regression
  check is DISABLED -- we cannot measure val-loss without an
  evaluator. The identity-check-fail rollback remains live; the
  regression-check is silently skipped. The 10c controller
  test surface uses the real ``EvalDriver`` and exercises the
  regression path end-to-end.

Island-seam contract (Phase 10-prep):
  The new Lego's ``trainable_island`` is the optimiser's ONLY
  param-group (the rest of the network is frozen by the
  optimiser's absence). The controller does not call any
  optimiser here -- the integrate step (``MaskRampIntegration``)
  rebuilds the optimiser via ``AdamWFactory(island_params=...)``
  if the freshly-inserted block carries new parameters; the
  rest of the cycle reuses that island-only optimiser.

Phase 10c freeze-controller wiring:
  The controller optionally takes a ``FreezeController`` via
  ``freeze_controller=...``. After every rollback (whether
  identity-check-fail OR regression), the controller calls
  ``freeze_controller.refresh_frozen()`` so the freeze set
  re-reads the live ``id(p)`` values (the stale-PID fix). The
  freeze controller is OPTIONAL for backwards-compat; the
  10a/10b controller tests do not inject one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from evolutionai.config.growth import resolve_lego_preset
from evolutionai.core.errors import WiringError
from evolutionai.core.interfaces.growth import (
    FreezeController,
    GrowthController,
    SaturationDetector,
)
from evolutionai.core.interfaces.integration import IntegrationStrategy
from evolutionai.core.interfaces.optimizer import OptimizerFactory
from evolutionai.core.interfaces.snapshot import StateStore
from evolutionai.core.interfaces.evaluator import Evaluator
from evolutionai.core.interfaces.lego_recipe import LegoRecipe
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.records_growth import GrowthReport, GrowthRunConfig
from evolutionai.growth.lego_recipe import AlternatingLegoRecipe
from evolutionai.growth.saturation_detector import (
    SlopeSaturationDetector,
)
from evolutionai.growth.regression_check import is_val_regression
from evolutionai.growth.trainable_window import apply_trainable_window
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.lego.spec import build_lego_spec
from evolutionai.model.network import MindNetwork
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.model.wrappers.masked_cross import MaskedCross

# Rows used by the function-preserving identity probe. Byte-exact passthrough is
# per-element deterministic, so a few sequences prove it for any batch; capping
# here keeps the probe from scaling with (and OOMing at) the training batch.
_IDENTITY_PROBE_ROWS = 4


class RoundEndHookError(RuntimeError):
    """A failure inside the ``on_round_end`` persistence hook (F11-1).

    Wrapped in a dedicated type so the round loop's rollback
    ``except Exception`` can re-raise it instead of treating a
    checkpoint-save failure as a failed grow round (which would
    silently continue an UNPERSISTED multi-hour run).
    """


class CatalogDriftError(RuntimeError):
    """The live lego/axis catalog no longer matches the hash captured
    at base build (SPEC T5).

    Wrapped in a dedicated type so the round loop's rollback
    ``except Exception`` re-raises it instead of counting the drift as
    a failed grow round -- continuing would grow against an
    incompatible catalog.
    """


class GrowthControllerImpl(GrowthController):
    """The 10a/10b/10c vertical-slice controller.

    For each round:
      1. ``TrainLoop.run_segment(steps=train_steps_per_round)`` ->
         ``SegmentResult``; the ``closing_loss`` is appended to a
         running history.
      2. ``SaturationDetector.should_grow(history=...)`` decides
         whether to grow this round.
      3. If yes, ``StateStoreImpl.capture(net, optim)`` (pre-grow
         snapshot) + ``evaluator.evaluate(net)`` for the pre-grow
         val-loss (10c rollback-on-regression). Then ``recipe.next()``
         -> ``LegoSpec``; build ``LegoBlockImpl``; APPEND a
         ``MaskedBlock(IdentityBlock, LegoBlockImpl)`` and companion
         ``MaskedCross`` at the END of the stack.
         ``net._resync_cached_topology()``.
      4. ``IntegrationStrategy.integrate(...)`` with a rebuilt
         ``AdamW(island_params=...)`` optimiser. If the
         integrate report's ``closing_loss`` is non-finite or the
         ramp fails the function-preserving identity (which the
         integrate strategy does NOT itself assert -- we check
         via a fresh forward at ``mask=0`` here), ``StateStoreImpl.restore``
         rollbacks. Otherwise the dock is committed.
      5. (10c) Re-measure val-loss via ``evaluator.evaluate(net)``.
         If ``post_val > pre_val * val_regression_eps +
         regression_margin`` AND an evaluator is available, the
         controller rolls back via ``StateStoreImpl.restore``
         (same code path as the identity-check-fail rollback).
      6. ``freeze_controller.refresh_frozen()`` (if supplied) on
         every rollback -- the stale-PID fix.
      7. ``stop_flag()`` -> break.

    The controller DOES NOT own the per-step training logic
    (plan section 3.7 ownership rule).
    """

    def __init__(
        self,
        *,
        net: MindNetwork,
        train_loop: TrainLoop,
        optimizer_factory: OptimizerFactory,
        state_store: StateStore,
        integration: IntegrationStrategy,
        token_batch_fn: Callable[[int], torch.Tensor],
        recipe: LegoRecipe | None = None,
        detector: SaturationDetector | None = None,
        config: GrowthRunConfig | None = None,
        evaluator: Evaluator | None = None,
        val_steps: int = 1,
        freeze_controller: FreezeController | None = None,
        optimizer: Any | None = None,
        batch_plan_fn: Callable[[Any], Any] | None = None,
        on_round_end: Callable[[int], None] | None = None,
        masked_block_factory: Callable[..., MaskedBlock] | None = None,
    ) -> None:
        self._net = net
        self._train_loop = train_loop
        self._optimizer_factory = optimizer_factory
        # C1 fix: the LIVE optimizer the training step actually steps
        # (``train_loop.optimizer``). The controller MUST register the
        # grown block's params + refresh island-only groups on THIS
        # object, not a private clone -- otherwise the integrate/refresh
        # touch one optimizer while ``run_segment`` steps another, so the
        # base keeps training and the grown block never updates. The
        # composition root (``build_graph``) injects the same instance it
        # assigns to ``train_loop.optimizer``. ``None`` is the legacy
        # path (builds a private optim via the factory) kept only so
        # stub-loop unit tests that never step a real optimizer still
        # construct; production always injects.
        self._optimizer = optimizer
        self._state_store = state_store
        self._integration = integration
        # The detector is REQUIRED. ``wiring.build_growth_controller``
        # injects the default ``SlopeSaturationDetector``; the
        # controller itself does NOT instantiate a concrete
        # detector (composition-root contract: layer-2 modules
        # must NOT instantiate concrete layer-2 primitives
        # directly; the factory is the single instantiation site).
        if detector is None:
            raise ValueError(
                "GrowthControllerImpl requires a non-None "
                "SaturationDetector (use "
                "wiring.build_growth_controller's default or pass "
                "your own)."
            )
        # 10b footgun-closure: a val-loss-plateau detector
        # (``SlopeSaturationDetector``) MUST be fed val-loss;
        # ``evaluator=None`` would silently fall back to the train
        # ``seg.closing_loss`` -- the classic "plato == LR
        # artefact" trap. The trivial step-budget detector
        # (``StepBudgetSaturationDetector``) is fine with the
        # train fallback because it does not look at the loss
        # value itself (it counts entries), so the train-vs-val
        # distinction is moot. The contract: val-loss detector
        # REQUIRES an ``evaluator``; trivial detector does not.
        if isinstance(detector, SlopeSaturationDetector) and evaluator is None:
            raise ValueError(
                "SlopeSaturationDetector requires a val-loss "
                "Evaluator (got None). Train-loss fallback is the "
                "plato=LR-artefact trap. Pass an Evaluator (e.g. "
                "EvalDriver(seed=...)) via the wiring factory."
            )
        self._detector = detector
        self._recipe = recipe or AlternatingLegoRecipe()
        self._token_batch_fn = token_batch_fn
        self._config = config or GrowthRunConfig()
        # Plan §C: post-commit batch-plan hook. The closure receives
        # the live ``MindNetwork`` and may return a ``BatchPlan`` to
        # propagate via ``apply_batch_plan``; ``None`` keeps the loop
        # unchanged (no re-probe this round). Composition root wires
        # the actual probe (``wiring.autofit_batch_plan``).
        self._batch_plan_fn = batch_plan_fn
        # F11-1 (faz11-12 plan §1): round-boundary persistence hook.
        # Called with the just-completed round index after EVERY round
        # (no-grow, rollback, and commit paths alike) so the composition
        # root can save a resumable RunStateCheckpoint. Deliberately
        # OUTSIDE the round's try/except: a persistence failure must
        # crash the run loudly, never be swallowed into a rollback.
        self._on_round_end = on_round_end
        # DI seam for the docked block's wrapper class -- production
        # always passes ``None``, which resolves to the real
        # ``MaskedBlock`` (this line's fallback IS the production
        # behaviour, not a stub). Experiments that need to vary the
        # wrapper's gradient / blend semantics -- e.g. testing the
        # stuck-gate hypothesis by decoupling the gate's output-blend
        # role from its gradient-scaling role on the ``new`` branch --
        # inject a ``MaskedBlock`` subclass here. Never by
        # monkey-patching ``evolutionai.model.wrappers.base.MaskedBlock``
        # itself: the seam keeps the experiment code in
        # ``experiments/`` per §3.9-A without touching the production
        # class. The factory's return value must be an instance of the
        # CONCRETE ``MaskedBlock`` class specifically, not merely its
        # ``MaskWrapper`` base -- production code checks
        # ``isinstance(blk, MaskedBlock)`` in several places
        # (``network.py``'s ``set_mask``/``step_mask``/axis-tagging
        # sweeps, ``record.py``'s axis reader), which a
        # ``MaskWrapper``-only sibling would silently fail. A subclass
        # of ``MaskedBlock`` satisfies every one of these via normal
        # ``isinstance`` subclass semantics. The ``Callable[...,
        # MaskedBlock]`` type hint is the only static protection --
        # do not weaken it.
        self._masked_block_factory = masked_block_factory or MaskedBlock
        # 10b signal-source fix: the controller feeds the
        # detector's ``history`` from ``Evaluator.evaluate(...)``,
        # NOT from the trainer's ``run_segment.closing_loss``
        # (which is the TRAIN loss -- a plateau there is the
        # classic LR artefact, not genuine saturation). The
        # ``evaluator`` is the CRN-deterministic val-batch loop
        # (see ``evolutionai.training.evaluator.EvalDriver``);
        # ``val_steps`` is the per-round val-batches count. The
        # 10a test surface passed ``evaluator=None`` (the loop
        # falls back to ``seg.closing_loss`` for backwards
        # compatibility with the 10a controller tests); the 10b
        # ``build_growth_controller`` factory and the new
        # ``test_val_loss_feeds_detector_history`` test inject
        # the evaluator.
        self._evaluator: Evaluator | None = evaluator
        self._val_steps: int = int(val_steps)
        # Run-level counters + history live on the instance
        # (not as ``run()``-local variables) so the resume
        # path can inject a checkpoint-restored snapshot.
        # ``run()`` is idempotent w.r.t. these fields -- a
        # fresh run starts with the values set in
        # ``__init__``; a resumed run starts with whatever
        # the caller wrote here.
        self._history: list[float] = []
        self._round: int = 0
        self._commits: int = 0
        self._rollbacks: int = 0
        self._final_loss: float = float("nan")
        # §10.b round-4 QA (C-5): the latest applied ``BatchPlan`` (plan
        # §B1). Initialised to ``None`` so the post-commit re-probe path
        # (or a resume that reads it) never hits a latent ``AttributeError``
        # on a session that skips ``_seed_initial_batch_plan``. No type
        # annotation here: this module evaluates annotations at runtime and
        # does not import ``BatchPlan``.
        self._active_batch_plan = None
        # 10c freeze-controller wiring (optional; the 10b e2e
        # did not inject one). When supplied, the controller
        # calls ``refresh_frozen()`` after every rollback so the
        # freeze set stays in sync with the live ``id(p)`` values
        # (stale-PID fix).
        self._freeze_controller: FreezeController | None = freeze_controller
        # Phase A1 (SPEC v2): the active-trainable window size N.
        # ``0`` is the explicit "window inactive" sentinel -- the
        # controller NEVER freezes before the first growth commit
        # regardless of the configured N (the from-scratch base
        # pretraining phase trains every block). After every
        # successful commit, the prefix ``[0 : len(blocks) - N]``
        # is frozen (requires_grad=False, dropped from optim
        # state + param_groups) and the live TrainLoop's split-
        # forward ``island_start_idx`` is set to ``len(blocks) - N``.
        cfg_trainable_window = int(
            getattr(config, "trainable_window_blocks", 2) if config is not None else 2
        )
        if cfg_trainable_window < 1:
            raise ValueError(
                f"GrowthRunConfig.trainable_window_blocks must be >= 1; got {cfg_trainable_window}"
            )
        self._trainable_window_blocks: int = cfg_trainable_window
        self._trainable_top_level: bool = bool(
            getattr(config, "trainable_top_level", True)
            if config is not None else True
        )
        # Phase A1 (SPEC v2): the catalog hash captured at base
        # build time. Asserted equal at every growth commit; an
        # empty / missing value at commit time is a hard error
        # (no silent adoption -- SPEC T5).
        cfg_catalog_hash = str(getattr(config, "catalog_hash", "") if config is not None else "")
        self._catalog_hash: str = cfg_catalog_hash

    def bind_token_batch_fn(self, token_batch_fn: Callable[[int], torch.Tensor]) -> None:
        """Replace the live ``_token_batch_fn`` after construction.

        Used by ``evolutionai.training.batch_policy.apply_batch_plan`` when
        a new ``BatchPlan`` (plan §B1) changes the per-round micro-batch.
        The controller must accept a fresh closure without rebuilding the
        whole graph: the detector / recipe / state-store are unaffected,
        only the per-round token source changes.
        """

        self._token_batch_fn = token_batch_fn

    @property
    def config(self) -> GrowthRunConfig:
        return self._config

    def run(
        self,
        *,
        stop_flag: Callable[[], bool],
    ) -> GrowthReport:
        # Run-level counters live on the instance (not as
        # ``run()``-local variables) so the resume path can
        # inject a checkpoint-restored snapshot. ``run()``
        # is idempotent w.r.t. ``self._round`` /
        # ``self._commits`` / ``self._rollbacks`` /
        # ``self._final_loss`` -- a fresh run starts with
        # the values set in ``__init__``; a resumed run
        # starts with whatever the caller wrote here.
        commits = int(self._commits)
        rollbacks = int(self._rollbacks)
        history = self._history
        final_loss = float(self._final_loss)
        torch.manual_seed(int(self._config.seed))

        # The optimiser lives at island-only scope (Phase 10-prep
        # island-seam contract). For the 10a vertical slice the
        # controller starts with NO dock applied, so the
        # ``island_params`` set is empty and the optimiser is
        # built from the full parameter list (the empty-set
        # corner case the ``AdamWFactory`` already handles).
        # C1: train on the LIVE optimizer the loop steps (injected by the
        # composition root). The legacy ``None`` path builds a private
        # optim -- kept ONLY for stub-loop tests that never step a real
        # optimizer; production injects so integrate/refresh and
        # ``run_segment.step()`` share one object.
        if self._optimizer is not None:
            optim = self._optimizer
        else:
            optim = self._optimizer_factory.build(
                self._net,
                lr=float(self._config.lr),
                new_params=None,
            )
            # Keep the legacy private optimizer visible to rollback helpers
            # too. This path is used by controller fixtures without an
            # injected TrainLoop optimizer, but it still must restore the
            # same trainable partition after a failed growth.
            self._optimizer = optim

        while not stop_flag() and self._round < int(self._config.max_rounds):
            # M3: reseed the global RNG once per round so each round's
            # stochastic ops are reproducible yet DISTINCT. ``self._round``
            # advances every iteration; the previous code passed a
            # loop-invariant ``rounds`` snapshot, so every round reseeded to
            # the same state -> identical per-round stochasticity. The
            # returned batch is unused here -- only the reseed side-effect
            # matters (run_segment samples its own batches).
            self._token_batch_fn(int(self._config.seed) + self._round)
            # `[HOTFIX 2026-08-03]` Strict pre-detector segment contract:
            # the production growth controller's direct
            # ``TrainLoop.run_segment(steps=train_steps_per_round)`` call
            # MUST return ``steps_used == requested_steps``. A partial
            # segment (most commonly ``steps_used=0`` after a caught
            # ``RuntimeError`` / CUDA OOM) is an invalid run, not a no-grow
            # round: the per-round detector would otherwise see a stale
            # history and silently advance the run on zero real training
            # steps. ``evolutionai.training.periodic_checkpoint`` is
            # explicitly out of scope (its partial-slice contract stays).
            requested_steps = int(self._config.train_steps_per_round)
            try:
                seg: SegmentResult = self._train_loop.run_segment(
                    steps=requested_steps,
                )
            except RuntimeError as exc:
                # Wrap runtime / OOM exceptions as a typed
                # ``InsufficientTrainingStepsError`` so the run-abort path
                # can act on a specific exception type. ``actual_steps=0``
                # is the safe zero-progress reading on a thrown segment;
                # the original exception is preserved as ``__cause__``.
                from evolutionai.core.errors import (
                    InsufficientTrainingStepsError,
                )

                raise InsufficientTrainingStepsError(
                    f"GrowthControllerImpl: requested "
                    f"{requested_steps} steps from TrainLoop.run_segment "
                    f"but the call raised ({exc!r}); zero real training "
                    "steps completed and the run is invalid.",
                    requested_steps=requested_steps,
                    actual_steps=0,
                ) from exc
            if int(seg.steps_used) != requested_steps:
                from evolutionai.core.errors import (
                    InsufficientTrainingStepsError,
                )

                raise InsufficientTrainingStepsError(
                    f"GrowthControllerImpl: requested {requested_steps} "
                    f"training steps but got steps_used={seg.steps_used}; "
                    "the run cannot continue on a partial segment.",
                    requested_steps=requested_steps,
                    actual_steps=int(seg.steps_used),
                )
            final_loss = float(seg.closing_loss)
            self._final_loss = final_loss
            # 10b signal-source fix: the detector's ``history`` must
            # be fed the VAL-LOSS (the LR-artefact-free saturation
            # imza), NOT the train closing_loss. When the
            # ``evaluator`` is supplied (10b wiring or a test
            # fixture), we feed ``Evaluator.evaluate(net, ...)``
            # into the history; when it is ``None`` (10a
            # backwards-compat), we fall back to the train
            # ``seg.closing_loss``. The fallback path is the
            # 10a-style "trivial step-budget" trigger's data
            # source; the 10b ``SlopeSaturationDetector`` is
            # only meaningful with the val-loss source.
            if self._evaluator is not None:
                # The ``Evaluator.evaluate`` signature is
                # ``(self, net, corpus=None, *, steps=1) -> float``.
                # The default ``EvalDriver`` in the 10b wiring uses
                # ``corpus=None`` (it samples its own batches via the
                # CRN RNG). A test fixture may inject a real
                # ``corpus`` for the test's deterministic val-shape.
                val_loss = float(
                    self._evaluator.evaluate(
                        self._net,
                        steps=int(self._val_steps),
                    )
                )
                history.append(val_loss)
            else:
                history.append(final_loss)

            if not self._detector.should_grow(history=history):
                self._end_round()
                continue

            # --- dock ---
            snap = self._state_store.capture(self._net, optim)
            regression_rollback_enabled = bool(self._config.regression_rollback_enabled)
            # 10c rollback-on-regression: capture the pre-grow
            # val-loss so we can compare against the post-integrate
            # val-loss so we can compare against the post-integrate
            # val-loss. Disabled when the config flag is off or when
            # ``self._evaluator is None`` (10a backwards-compat).
            # Identity-check and integrate-failure rollbacks remain live.
            pre_val: float | None = None
            if regression_rollback_enabled and self._evaluator is not None:
                pre_val = float(
                    self._evaluator.evaluate(
                        self._net,
                        steps=int(self._val_steps),
                    )
                )
            try:
                spec = self._recipe.next()
                # Phase A1 (SPEC T5): when the wiring sets a baseline
                # catalog hash (production), assert the live catalog
                # hash matches the captured one. A mismatch means the
                # engine's lego / axis registry has drifted since the
                # run was started -- the in-flight campaign would be
                # growing against an incompatible catalog, so we
                # raise loudly instead of silently adopting the new
                # state. Tests that drive the controller without a
                # baseline hash (i.e. ``catalog_hash=""``) skip the
                # check -- the persistence-time "missing hash in
                # run-state = hard error" rule lives in
                # ``RunStateCheckpoint.validate`` so a checkpoint
                # without a hash fails at LOAD time, not commit
                # time.
                if self._catalog_hash:
                    from evolutionai.model.catalog import compute_catalog_hash

                    live_catalog_hash = compute_catalog_hash()
                    if live_catalog_hash != self._catalog_hash:
                        raise CatalogDriftError(
                            f"GrowthController: catalog hash mismatch at "
                            f"commit (saved={self._catalog_hash!r}, "
                            f"live={live_catalog_hash!r}); the engine's "
                            "lego / axis registry has drifted since the "
                            "run was started. SPEC v2 T5 forbids silent "
                            "adoption -- start a fresh campaign with the "
                            "new catalog."
                        )
                # The drift check runs BEFORE the append on purpose:
                # CatalogDriftError escapes the round loop without a
                # restore, so raising past this point would leak the
                # freshly appended block into the live net for any
                # caller that catches the error and keeps the object.
                self._append_lego(spec)
                # Frozen-base campaigns must enter the integration ramp with
                # the exact island-only optimizer already active. Applying
                # the window only after integrate would let the first ramp
                # step update the inherited base/embed/head before the
                # post-commit cleanup runs.
                if not bool(getattr(self, "_trainable_top_level", True)):
                    apply_trainable_window(
                        self._net,
                        optim,
                        int(self._trainable_window_blocks),
                        include_top_level=False,
                    )
                # The new island is the optimiser's ONLY param-group
                # for the integrate step (Phase 10-prep island-seam
                # contract: the live net freezes its base). The
                # ``MaskRampIntegration`` integration strategy
                # rebuilds the optimiser via ``AdamWFactory.build``
                # with the island's params as ``new_params`` -- the
                # integration strategy owns the optimiser rebuild
                # for the inserted block's params. The full
                # cycle-2 onwards reuses the same island-only
                # optimiser (no re-build needed; the freshly
                # inserted block's params are the only ``new_params``
                # the integration registered).
                handle = self._build_handle()
                island_params = self._island_params()
                # Function-preserving identity check: the freshly
                # docked Lego at ``mask=0`` MUST produce a byte-exact
                # passthrough on the IdentityBlock base. We test
                # this BEFORE handing the integrate over to the
                # ``MaskRampIntegration`` strategy; if it fails, we
                # rollback and count a round.
                if not self._identity_check(handle):
                    self._state_store.restore(
                        self._net,
                        optim,
                        snap,
                        optim_factory=self._optimizer_factory,
                    )
                    self._rollbacks += 1
                    self._on_rollback()
                    self._end_round()
                    continue

                integration_report: IntegrationReport = self._integration.integrate(
                    net=self._net,
                    handle=handle,
                    optimizer=optim,
                    trainer=self._train_loop,
                    baseline_loss=final_loss,
                    max_steps=int(self._config.integrate_max_steps),
                )
                # If the integrate report is non-finite (NaN ramp
                # outcome) or the ramp did not converge, treat as a
                # failure and rollback. ``IntegrationReport`` does
                # not carry a baseline loss; we compare against the
                # controller's recorded ``final_loss`` (the
                # pre-integrate train_loss).
                if (integration_report.final_loss != integration_report.final_loss) or (
                    not getattr(integration_report, "converged", True)
                ):
                    self._state_store.restore(
                        self._net,
                        optim,
                        snap,
                        optim_factory=self._optimizer_factory,
                    )
                    self._rollbacks += 1
                    self._on_rollback()
                    self._end_round()
                    continue

                # 10c rollback-on-regression: re-measure val-loss
                # post-integrate. If it regressed against the
                # pre-grow baseline (post > pre * eps + margin),
                # roll back. Disabled when ``pre_val is None``
                # (config flag off or no evaluator). ``self._on_rollback``
                # is called BOTH in the regression branch and in the
                # identity / integrate branches above (additive contract).
                if pre_val is not None:
                    post_val = float(
                        self._evaluator.evaluate(
                            self._net,
                            steps=int(self._val_steps),
                        )
                    )
                    threshold = float(pre_val) * float(self._config.val_regression_eps) + float(
                        self._config.regression_margin
                    )
                    if is_val_regression(post_val, threshold):
                        self._state_store.restore(
                            self._net,
                            optim,
                            snap,
                            optim_factory=self._optimizer_factory,
                        )
                        self._rollbacks += 1
                        self._on_rollback()
                        self._end_round()
                        continue

                # After integrate, rebuild the optimiser with the
                # configured trainable island (last N blocks + their
                # gates + their cross connections, plus the top-level
                # tail only when the policy enables it; SPEC v2 T3+T4). The freshly
                # docked block's params were already registered
                # during the integrate step by the integration
                # strategy (``MaskRampIntegration`` calls
                # ``register_new_params`` internally; a future
                # ``LayerScaleDockIntegration`` variant must do the
                # same -- the controller-side path here is the
                # single owner of post-commit optim layout).
                self._refresh_optimizer(optim, island_params)
                # Phase A1 (SPEC T4): the window is now ACTIVE. We:
                #   1. Re-derive the window: freeze the prefix
                #      ``[0 : len(blocks) - N]`` -- requires_grad=
                #      False + REMOVED from ``optim.state`` AND
                #      ``optim.param_groups`` (a later unfreeze is
                #      unsupported; documented). Embed + final_norm
                #      + lm_head stay trainable only when the configured
                #      top-level policy enables them.
                #   2. Activate the efficient frozen-base backward
                #      via ``TrainLoop.set_island_start_idx(
                #      len(blocks) - N)`` so the next forward
                #      splits under ``no_grad`` at the prefix.
                n = int(self._trainable_window_blocks)
                frozen_count = apply_trainable_window(
                    self._net,
                    optim,
                    n,
                    include_top_level=bool(
                        getattr(self, "_trainable_top_level", True)
                    ),
                )
                # §2.5: ACTIVATE the efficient frozen-base backward
                # for the subsequent grow rounds. The newest N blocks
                # (``len(blocks) - N .. len(blocks) - 1``) are the
                # trainable island; the base + (now-frozen) blocks
                # run under ``no_grad`` inside ``run_segment`` via
                # ``forward_split_for_backward``. Before this call
                # the loop ran plain full-autograd forward
                # (``island_start_idx=-1``) so the warm phase +
                # pre-first-dock rounds were unaffected. The split
                # is an OPTIONAL loop capability (the ``TrainLoop``
                # ABC default is a no-op); a duck-typed stub loop
                # that does not run a real forward simply does not
                # implement it.
                set_island = getattr(self._train_loop, "set_island_start_idx", None)
                if callable(set_island):
                    set_island(int(frozen_count))
                self._commits += 1
                # Plan §C: post-commit re-probe hook. The closure may
                # return a ``BatchPlan`` to propagate; we do NOT
                # apply it here (composition root owns the wiring)
                # -- we just expose it via ``_batch_plan_fn`` for
                # the resume path + ``scripts/grow.py`` integration.
                if self._batch_plan_fn is not None:
                    self._batch_plan_fn(self._net)
            except (RoundEndHookError, CatalogDriftError):
                # F11-1: a persistence-hook failure raised by a
                # ``_end_round()`` call on one of the rollback paths
                # above must NOT be converted into "another rollback";
                # crash the run loudly instead. Catalog drift (SPEC
                # T5) is equally unrecoverable inside the round loop.
                raise
            except WiringError:
                # `[HOTFIX 2026-08-03]` A required post-commit batch-plan
                # re-fit is the experiment-lane ``_refit_batch_plan``;
                # the production contract is "no feasible plan, any
                # CUDA/autofit error, or an atomic apply failure raises
                # ``WiringError`` and aborts the run". The controller's
                # generic rollback handler must NOT swallow it -- a
                # rolled-back grown block would leave the run on a stale
                # plan and continue. Re-raise unchanged so the run-abort
                # path (``KosuADriver.run``) catches the typed error.
                raise
            except Exception:
                self._state_store.restore(
                    self._net,
                    optim,
                    snap,
                    optim_factory=self._optimizer_factory,
                )
                self._rollbacks += 1
                self._on_rollback()
            self._end_round()

        self._final_loss = float(final_loss)
        return GrowthReport(
            rounds=int(self._round),
            final_block_count=len(self._net.blocks),
            commits=int(self._commits),
            rollbacks=int(self._rollbacks),
            final_loss=float(self._final_loss),
        )

    def _end_round(self) -> None:
        """Advance the round counter, then fire the F11-1 hook.

        Every round path (no-grow, identity/integrate/regression
        rollback, commit, swallowed-exception rollback) ends here, so
        the composition root's ``on_round_end`` sees EVERY round
        boundary and can persist a resumable ``RunStateCheckpoint``.
        A hook failure is wrapped in :class:`RoundEndHookError` so the
        rollback ``except Exception`` above re-raises it instead of
        counting it as a failed grow round.
        """
        self._round += 1
        if self._on_round_end is None:
            return
        try:
            self._on_round_end(int(self._round))
        except Exception as exc:
            raise RoundEndHookError(
                f"on_round_end hook failed after round {self._round}: {exc!r}"
            ) from exc

    def _on_rollback(self) -> None:
        """10c stale-PID fix: after every rollback (identity-check
        fail, integrate fail, OR regression), refresh the
        freeze controller's frozen set so it sees the live
        ``id(p)`` values. No-op when ``freeze_controller`` is
        ``None`` (10a/10b backwards-compat).
        """
        if self._freeze_controller is not None:
            self._freeze_controller.refresh_frozen()
        # StateStoreImpl.restore re-loads a CPU snapshot into the live
        # net -- top-level children (embed, lm_head) were NOT part of
        # the captured snapshot's param layout, so they stay on the run
        # device while the freshly-restored blocks go to CPU. That
        # leaves ``self._net`` with a mixed-device param list, and the
        # next ``run_segment`` raises ``cuda + cpu`` in the very first
        # forward. Re-migrate the whole net + the live optimiser's
        # state tensors to the run device we cached at the first
        # ``_append_lego`` (set by ``scripts/grow.py``'s
        # ``session.net.to(device)`` call). Also migrate the
        # optimiser's state tensors, which ``_transfer_optim_state``
        # leaves on CPU by construction (snapshot.py comment at line
        # 332 documents the exact failure mode).
        target = getattr(self, "_live_device", None)
        if target is None:
            try:
                target = next(self._net.parameters()).device
            except StopIteration:
                target = torch.device("cpu")
        self._net.to(target)
        optim = getattr(self, "_optimizer", None)
        if optim is not None and hasattr(optim, "state"):
            for entry in optim.state.values():
                if isinstance(entry, dict):
                    for k, v in list(entry.items()):
                        if (
                            isinstance(v, torch.Tensor)
                            and hasattr(v, "device")
                            and v.device != target
                        ):
                            entry[k] = v.to(target)
        # Phase A1 (SPEC T4): rollback must NEVER unfreeze previously
        # frozen blocks. ``StateStoreImpl.restore`` re-loads the live
        # optim via ``optim_factory.build(net, ...)`` -- the fresh
        # factory-built optim includes EVERY param in its
        # ``param_groups`` and a fresh-empty ``state`` (then
        # ``_transfer_optim_state`` patches in the snap's entries).
        # Without the post-restore re-apply, the frozen prefix would
        # silently re-enter ``param_groups`` and a subsequent
        # ``optimizer.step()`` would move them -- a rollback would
        # therefore MUTATE previously-frozen weights. Re-applying
        # the window here keeps the freeze contract bit-exact across
        # rollback. The pre-first-commit case is handled separately below
        # so a base topology with more than N blocks is not accidentally
        # frozen before the first successful growth. Later calls are
        # idempotent.
        optim_ref = optim if optim is not None else getattr(self, "_optimizer", None)
        if int(getattr(self, "_commits", 0)) <= 0:
            # A failed first growth must return to the from-scratch phase:
            # every base parameter is trainable and split-forward is
            # disabled. StateStore.restore rebuilt the pre-growth optimizer
            # from its snapshot; do not apply the post-commit window merely
            # because the base topology happens to be larger than N.
            for p in self._net.parameters():
                p.requires_grad_(True)
                p.grad = None
            set_island = getattr(self._train_loop, "set_island_start_idx", None)
            if callable(set_island):
                set_island(-1)
            return
        n_blocks = len(self._net.blocks)
        n = int(self._trainable_window_blocks)
        if optim_ref is not None and n_blocks > n:
            apply_trainable_window(
                self._net,
                optim_ref,
                n,
                include_top_level=bool(
                    getattr(self, "_trainable_top_level", True)
                ),
            )
            set_island = getattr(self._train_loop, "set_island_start_idx", None)
            if callable(set_island):
                set_island(int(n_blocks - n))

    def _island_params(self) -> list:
        """The post-commit trainable set -- single source of truth for
        BOTH the optimiser refresh and the spec T4 ``register_new_params``
        call. The generic A1 default includes the top-level
        embedding/tail; frozen-base campaigns set
        ``trainable_top_level=False`` so the island is only the newly
        grown Lego and its gate/cross parameters.

        Composition:
          - The last ``trainable_window_blocks`` blocks' ``trainable_island``
            collections (the active learnable params, NOT the entire
            block -- the inherited parameters live in the wrapped ``new``).
          - Each of those blocks' learnable LayerScale gate Parameter
            (§C.2 -- the gate lives on the WRAPPER, not on
            ``new.trainable_island``; leaving it out would freeze it).
          - The matching last-N ``cross_connections`` parameters (the
            cross's gate is deliberately NOT learnable, but the
            ``proj`` weights are part of the always-trainable set).
          - ``embed`` + ``final_norm`` + ``lm_head`` only when the
            configured top-level policy keeps them trainable.
        """
        from evolutionai.growth.trainable_window import trainable_param_ids

        ids = trainable_param_ids(
            self._net,
            int(self._trainable_window_blocks),
            include_top_level=bool(
                getattr(self, "_trainable_top_level", True)
            ),
        )
        params: list = []
        for p in self._net.parameters():
            if id(p) in ids:
                params.append(p)
        return params

    def _append_lego(self, spec) -> None:
        """Append a fresh ``MaskedBlock(IdentityBlock, LegoBlockImpl)``
        at the end of the stack, with a companion ``MaskedCross``
        whose ``base`` is the no-op cross. Calls
        ``net._resync_cached_topology()`` (Phase 9.5 audit fix).
        """
        new_block = LegoBlockImpl(
            spec,
            dim=int(self._net.dim),
            n_heads=int(self._net.n_heads),
            head_dim=int(self._net.head_dim),
        )
        # Phase 10 §C.2 -- the docked block carries a LEARNABLE LayerScale
        # gate (init 1e-4): the model decides how far to open the new
        # block during normal training, instead of a forced mask ramp to
        # 1.0. The gate is committed at 1e-4 (function-preserving by
        # tolerance, not byte-exact) and trains in the island. The
        # companion cross keeps the plain mask=1.0 buffer. Its base is
        # always the no-op ``none`` cross; its new branch is config-driven
        # and identity-safe at init for the shipped trainable cross kinds.
        wrapped = self._masked_block_factory(
            base=IdentityBlock(dim=int(self._net.dim)),
            new=new_block,
            learnable_gate=True,
        )
        self._net.blocks.append(wrapped)
        registry = self._net._registry
        dock_cross_kind = str(getattr(self._config, "dock_cross_kind", "none"))
        new_cross = MaskedCross(
            base=registry.build_cross("none", dim=int(self._net.dim)),
            new=registry.build_cross(dock_cross_kind, dim=int(self._net.dim)),
        )
        new_cross.set_mask(1.0)
        self._net.cross_connections.append(new_cross)
        active_cross = getattr(self._net, "_per_cross_kinds", ())
        base_cross = getattr(self._net, "_per_cross_base_kinds", active_cross)
        new_cross_kinds = getattr(self._net, "_per_cross_new_kinds", active_cross)
        self._net._per_cross_kinds = tuple(active_cross) + (dock_cross_kind,)
        self._net._per_cross_base_kinds = tuple(base_cross) + ("none",)
        self._net._per_cross_new_kinds = tuple(new_cross_kinds) + (dock_cross_kind,)
        # Parent net was migrated to GPU by scripts/grow.py before this
        # method ran; freshly-appended submodules do not auto-inherit
        # the parent's device, so move them explicitly to keep one
        # device across base + island params before optimizer rebuild.
        live_device = next(self._net.parameters()).device
        wrapped.to(live_device)
        new_cross.to(live_device)
        self._net._resync_cached_topology()
        # Stash the run device so ``_on_rollback`` can re-migrate the
        # net (and its live optimizer state) AFTER a state-store
        # restore re-loads a CPU snapshot into ``self._net``. Without
        # this, the next ``run_segment`` sees ``embed`` + ``lm_head``
        # still on the run device while the freshly-restored blocks
        # sit on CPU, which raises ``cuda + cpu`` in the next forward.
        self._live_device = live_device

    def _build_handle(self):
        """A ``MutationHandle`` for the just-appended block.

        We construct a no-op descriptor because the integrate
        path uses ``extract_new_params(handle)`` to detect which
        params are fresh; we drive the extraction directly via
        ``trainable_island`` instead -- the handle's ``op`` kind
        does not matter for ``MaskRampIntegration.integrate``
        (it only reads ``wrapped`` + ``target_idx``).
        """
        from evolutionai.core.types.descriptors import (
            MutationDescriptor,
            MutationKind,
            TransitionRewire,
        )
        from evolutionai.core.types.descriptors import MutationHandle

        target_idx = len(self._net.blocks) - 1
        handle = MutationHandle(
            wrapped=self._net.blocks[-1],
            target_idx=target_idx,
            op=MutationKind.DEPTH_ADD,
            transition_rewire=TransitionRewire(),
        )
        return handle

    def _identity_check(self, handle) -> bool:
        """Verify the freshly-docked Lego at ``mask=0`` is byte-exact
        passthrough on the IdentityBlock base. Returns ``True`` if
        the contract holds; ``False`` otherwise (or on exception).
        """
        wrapped = handle.wrapped
        # Force the ramp mask to zero and run a forward; the
        # output must equal the input (IdentityBlock).
        original_mask = wrapped._mask_val
        try:
            wrapped.set_mask(0.0)
            tokens = self._token_batch_fn(int(self._config.seed))
            # The initial wiring factory returns a torch tensor, while the
            # batch-plan closure is deliberately backed by the corpus API,
            # whose file-backed implementations return NumPy arrays. Keep
            # the identity probe tolerant at this boundary; the probe only
            # needs integer token ids on the live device, and rejecting the
            # array would turn every otherwise-valid post-plan dock into a
            # silent rollback.
            if not isinstance(tokens, torch.Tensor):
                tokens = torch.as_tensor(tokens)
            # ``token_batch_fn`` is wired in ``wiring.bind_token_batch_fn``
            # and produces CPU tensors (the corpus sampler lives on
            # CPU). The live net is on the run device (GPU in the
            # campaign), so move the batch onto the embed weight's
            # device before calling ``self._net.embed``. Without this,
            # ``nn.Embedding`` raises a CPU/CUDA device-mismatch at
            # identity-check time even though the post-append forward
            # is byte-exact.
            # Read the device from the first embed parameter rather than
            # ``.weight``: a FactorizedEmbedding (factorized base) has no
            # ``.weight`` attribute (its params are factor/proj/head_weight).
            embed_device = next(self._net.embed.parameters()).device
            if tokens.device != embed_device:
                tokens = tokens.to(embed_device)
            # Byte-exact passthrough is per-ELEMENT deterministic, so a few
            # sequences prove it for the whole batch. Cap the probe to a small
            # fixed number of rows and run under ``no_grad`` so this check never
            # scales with (or OOMs at) the autofit-sized TRAINING batch. Run at
            # the full batch, the probe forward silently threw ``OutOfMemory``
            # here, was swallowed by the ``except`` below, reported as a failed
            # identity check, and rolled back every otherwise-valid dock --
            # ``commits`` stayed 0 and the run re-docked forever.
            if tokens.dim() >= 1 and tokens.shape[0] > _IDENTITY_PROBE_ROWS:
                tokens = tokens[:_IDENTITY_PROBE_ROWS]
            with torch.no_grad():
                x = self._net.embed(tokens)
                spec = getattr(getattr(wrapped, "new", None), "spec", None)
                hyper_ports = tuple(getattr(spec, "hyper_ports", ()))
                # Learnable-gate docks deliberately run both branches even
                # at mask=0 so the gate path stays differentiable during
                # normal training. A hyper-coupled Lego therefore still
                # expects correctly-shaped base taps in this local identity
                # probe, even though the mask-zero blend discards the new
                # branch numerically.
                base_taps = tuple(x for _ in hyper_ports)
                y = wrapped(x, base_taps)
                return bool(torch.equal(x, y))
        except Exception:
            return False
        finally:
            wrapped.set_mask(original_mask)

    def _refresh_optimizer(
        self,
        optim: Any,
        island_params: list,
    ) -> None:
        """Rebuild the optimiser with the current island as its
        ONLY param-group. The AdamW factory's ``island_only`` branch
        (``new_params`` set) keeps the existing groups but marks
        the new ones; we go a step further: replace the optimiser
        outright so the OLD param-group (which used to cover the
        full network) no longer exists.

        The integration strategy (``MaskRampIntegration``) already
        wired the freshly-inserted block's params as ``new_params``
        during ``integrate`` -- but the OLD group still covers the
        base. To honour the island-seam contract end-to-end, we
        rebuild here with ``new_params=island_params`` so the
        optimiser's param-groups is a single island group.
        """
        fresh = self._optimizer_factory.build(
            self._net,
            lr=float(self._config.lr),
            new_params=set(id(p) for p in island_params) or None,
            weight_decay=float(self._config.weight_decay),
        )
        # Replace the live optimiser's groups in place so the
        # TrainLoop-side references stay valid.
        optim.param_groups = fresh.param_groups
        optim.defaults = fresh.defaults
        # PRESERVE live optimiser state for params carried into the new grouping.
        # The old code did ``optim.state = fresh.state`` -- but ``fresh`` is a freshly
        # built optimiser whose state is EMPTY, so that wiped the island params'
        # momentum / variance / schedule-free accumulators (SFNorMuon m,v,z,x,y,s,step;
        # AdamW exp_avg,exp_avg_sq) on EVERY commit, cold-restarting the island's
        # optimiser each round. Instead keep ``optim.state`` and prune only entries
        # for params no longer in any group (params dropped from the optimiser), so
        # existing island params keep their live state and genuinely-new params get
        # the optimiser's normal lazy init on their first step.
        kept_ids = {id(p) for group in fresh.param_groups for p in group["params"]}
        stale = [p for p in list(optim.state.keys()) if id(p) not in kept_ids]
        for p in stale:
            del optim.state[p]

    def _freeze_base_params(self, net: Any) -> None:
        """Phase 10 §2.5 efficient-frozen-base-backward contract.

        Flip ``requires_grad`` to ``False`` on every base parameter
        (i.e. every parameter that is NOT in
        ``net.blocks[-1].new.trainable_island``). The next split
        forward builds no graph through the frozen base, and the
        optimizer is rebuilt with island-only param groups.

        There is no ``lm_head`` exception here. In the split path,
        ``final_norm`` and ``lm_head`` are called after the island
        loop. The hidden input to ``lm_head`` carries the island
        graph, so a frozen head still produces logits with a
        ``grad_fn`` and backward reaches the island parameters while
        the head/embed shared weight stays frozen.

        Idempotent: a second call on the same net is a no-op
        (``requires_grad`` is already False). The controller calls
        it once per successful integrate so the runtime overhead is
        bounded; the island-side forward path
        (``MindNetwork.forward_split_for_backward``) carries the
        matching contract at the autograd level.

        Net effect:
          - ``optimizer.step()`` sees only the island param-group.
          - Peak VRAM drops roughly with the depth of the frozen
            stack (the base activations no longer allocate a
            graph allocation).
        """
        # Use the SAME island source as the optimiser refresh so the
        # learnable gate (§C.2) is kept trainable (NOT frozen here) and
        # stays in the optimiser's param-group -- otherwise the gate is
        # wired but inert.
        island_params = self._island_params()
        island_ids = {id(p) for p in island_params}
        for p in net.parameters():
            if id(p) in island_ids:
                continue
            p.requires_grad_(False)
