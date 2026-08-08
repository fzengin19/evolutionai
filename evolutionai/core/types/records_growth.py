"""Growth layer value-objects (Phase 10a, plan section A.1).

Houses the dataclasses used by the ``GrowthController`` so the
controller module itself stays concrete-instantiation-clean
(mimari §3.9: layer-2 modules must NOT instantiate value-objects
defined at the same layer; they may USE them but the *class* must
live in a value-object layer -- either ``core`` or ``config``).

``core`` is the natural home for these -- the value objects are
generic value-of-state records that any future controller
implementation can re-use -- so we put them in ``core.types.records``
alongside the existing ``Snapshot`` / ``SegmentResult`` etc.
``growth_controller.py`` imports from there.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GrowthReport:
    """Outcome of a ``GrowthController.run`` invocation.

    Attributes:
        rounds: number of train / detect / grow cycles the controller
            completed before ``stop_flag`` returned True.
        final_block_count: ``len(net.blocks)`` at run termination.
        commits: number of successful growths (dock + integrate +
            trainable_island frozen; the post-grow val_loss
            satisfied the detector).
        rollbacks: number of growths that were rolled back (e.g. the
            function-preserving identity at mask=0 failed -- the
            structural-delete contract requires the live network
            return to its pre-grow state byte-exactly).
        final_loss: last ``val_loss`` the controller observed
            (``float('nan')`` if the loop never ran a step).
    """

    rounds: int
    final_block_count: int
    commits: int
    rollbacks: int
    final_loss: float


@dataclass
class GrowthRunConfig:
    """10a controller run knobs.

    The 10a defaults are tiny on purpose: the test surface
    proves the plumbing, not the policy. A production campaign
    would set ``max_rounds`` to thousands of steps and a
    non-trivial step budget between growths.

    10c rollback-on-regression knobs (Phase 10c, plan A.1):
      ``regression_rollback_enabled`` gates the post-integrate
      validation-loss rollback. When enabled, ``regression_margin``
      (default 0.05) and ``val_regression_eps`` (default 1.0) define
      the check. The controller compares ``post_val`` against
      ``pre_val * val_regression_eps`` and rolls back if
      ``post_val > pre_val * val_regression_eps + regression_margin``.
      Defaults preserve the existing production mechanic. Experiment
      campaigns that need an unbiased A/B verdict can disable this
      rollback explicitly while keeping identity/integration failure
      rollbacks live.
    """

    max_rounds: int = 2
    train_steps_per_round: int = 1
    integrate_max_steps: int = 1
    lr: float = 1e-3
    # H1: weight decay threaded from the preset (the optimizer factory applies
    # it to its param groups). Default 0.0 keeps the test surface unchanged;
    # the campaign passes the preset's value (e.g. 0.1).
    weight_decay: float = 0.0
    seed: int = 0
    # 10c rollback-on-regression knobs. Default 5% absolute margin
    # + 1.0x ratio (i.e. ``post > pre + 5%`` is the regression rule).
    # These are CONFIG knobs, not magic numbers baked into the
    # controller -- the campaign operator tightens both for
    # production.
    regression_rollback_enabled: bool = True
    regression_margin: float = 0.05
    val_regression_eps: float = 1.0
    recipe_cycle: tuple[str, ...] | None = None
    dock_cross_kind: str = "none"
    # Phase A1 (SPEC v2): the active-trainable window size N. After every
    # growth commit the controller freezes the prefix
    # ``[0 .. len(blocks) - N)`` and sets ``TrainLoop.set_island_start_idx``
    # to ``len(blocks) - N`` so ``forward_split_for_backward`` skips the
    # frozen base under ``no_grad``. Before the first growth commit the
    # window is INACTIVE (no freeze applied, full forward). The wiring
    # threads this from ``BaseRunSpec.trainable_window_blocks``; the
    # controller does NOT instantiate or read ``BaseRunSpec`` itself.
    trainable_window_blocks: int = 2
    # When false, a post-commit island contains only the newly grown Lego
    # (and its gate/cross parameters). This is the frozen-base regime used by
    # the scale-1/5 growth measurements; the generic A1 default keeps the
    # top-level embedding/head tail trainable for backwards compatibility.
    trainable_top_level: bool = True
    # Phase A1 (SPEC v2): the engine's catalog hash, computed at base
    # build time and asserted equal at every growth commit. A run-state
    # without this field is a hard error (no silent adoption). The wiring
    # computes the hash via ``evolutionai.model.catalog.compute_catalog_hash``
    # and threads it through ``build_growth_controller`` -> ``run``.
    catalog_hash: str = ""
