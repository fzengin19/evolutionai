"""COMPOSITION ROOT: sole place where concrete classes are instantiated (plan §3.8).

Phase 0 stub: the full object graph is not yet wired. In Phase 11
this module reads ``config/*`` and instantiates every concrete
component, then injects them into each other following the DI
table in plan section 3.8.

Phase 10a ships the minimal ``build_growth_controller`` factory:
the 10a vertical-slice controller needs an explicit construction
site so future audit scripts can see all the live concrete
instantiations in one place (LAYER2_COMPOSITION_PRIMITIVES
allowlist). No full graph wiring yet.

Phase 10c extends ``build_growth_controller`` so that:
  - When ``consolidation_sampler=...`` is supplied AND
    ``freeze_controller`` is ``None``, the factory auto-
    instantiates a ``PeriodicUnfreezeController`` with a
    ``consolidate_fn`` closure that calls
    ``sampler.sample(candidates=())`` once per thaw event.
  - The auto-instantiated ``PeriodicUnfreezeController`` also
    receives a ``param_resolver`` closure over the live ``net``
    (frozen set = base block-0 params + embed + lm_head) so
    the stale-PID fix is live end-to-end.
  - The caller MAY pass a pre-built ``freeze_controller`` for
    full control (e.g. a custom ``thaw_steps`` cadence); the
    factory passes it through unchanged.

This makes the 10c chain (rollback-on-regression -> freeze
refresh -> consolidation sampler) reachable from a single
``build_growth_controller(...)`` call without ad-hoc wiring.

Phase 11a extends this with ``build_graph(config) -> RunSession``
which constructs the FULL long-horizon object graph (warm-up
state machine + growth controller + state store + run state
checkpoint helpers + freeze / consolidation chain). It is
the ONLY composition-root entry point for a 11a e2e run; the
test surface drives it via a config dict.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from evolutionai.config.base_run import BaseRunSpec

from evolutionai.core.interfaces.lego_recipe import LegoRecipe
from evolutionai.core.interfaces.growth import (
    ConsolidationSampler,
    FreezeController,
    GrowthController,
    SaturationDetector,
)
from evolutionai.core.interfaces.integration import IntegrationStrategy
from evolutionai.core.interfaces.optimizer import OptimizerFactory
from evolutionai.core.interfaces.snapshot import StateStore
from evolutionai.core.interfaces.evaluator import Evaluator
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.records import BatchPlan, EngineReport
from evolutionai.growth.consolidation_sampler import (
    RoundHistoryConsolidationSampler,
)
from evolutionai.growth.freeze_controller import (
    PeriodicUnfreezeController,
)
from evolutionai.growth.growth_controller import (
    GrowthControllerImpl,
    GrowthRunConfig,
)
from evolutionai.growth.lego_recipe import AlternatingLegoRecipe
from evolutionai.growth.saturation_detector import (
    SlopeSaturationDetector,
)
from evolutionai.growth.snapshot import StateStoreImpl
from evolutionai.model.network import MindNetwork
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.mutation.integration.layerscale_dock import (
    LayerScaleDockIntegration,
)
from evolutionai.orchestration.state_machine import EngineSM
from evolutionai.runtime.watchdog import SlownessWatchdog
from evolutionai.telemetry.profiler import Profiler
from evolutionai.training.evaluator import EvalDriver
from evolutionai.training.loop import TrainLoopImpl
from evolutionai.training.optimizer.adamw import AdamWFactory
from evolutionai.training.optimizer.normuon import NormuonFactory


def _build_default_freeze_controller(
    net: MindNetwork,
    sampler: ConsolidationSampler | None,
) -> PeriodicUnfreezeController:
    """Auto-instantiate the 10c ``PeriodicUnfreezeController``.

    DEFERRED / NOT-YET-WIRED (audit H5, 2026-06-28): the controller is built and
    its ``refresh_frozen()`` is called on rollback, but its ``step()`` -- the
    only method that advances the round counter and fires the periodic
    thaw + ``consolidate_fn`` -- is NEVER called from the growth round loop, and
    ``is_frozen()`` is never consulted by the optimizer/loop. So the periodic
    unfreeze + consolidation regime has NO runtime effect today. Wiring it in is
    a deliberate behaviour change (own real-flow test + design pass) parked for a
    later phase; this controller is currently effectively decorative. Do NOT read
    its presence as "periodic unfreeze is active".

    The frozen set is initialised from ``net.blocks[0]`` + embed
    + lm_head (the base / non-Lego parameters that the
    island-seam contract keeps frozen during a grow). The
    ``param_resolver`` re-reads the same set on every
    ``refresh_frozen()`` call -- after a
    ``StateStoreImpl.restore`` the underlying ``Parameter``
    Python objects may be re-allocated; the resolver returns
    the FRESH ``id(p)`` values.

    The ``consolidate_fn`` (when a sampler is supplied) draws a
    mixed batch from the sampler every thaw event. With
    ``sampler=None`` the controller still thaws on cadence
    but skips consolidation (the campaign operator can wire
    a real sampler later).
    """
    base_pids = _base_param_ids(net)
    param_resolver = lambda: _base_param_ids(net)  # noqa: E731
    if sampler is not None:
        def consolidate_fn() -> None:
            sampler.sample(candidates=())
        return PeriodicUnfreezeController(
            frozen=base_pids,
            thaw_steps=2,
            consolidate_fn=consolidate_fn,
            param_resolver=param_resolver,
        )
    return PeriodicUnfreezeController(
        frozen=base_pids,
        thaw_steps=2,
        consolidate_fn=None,
        param_resolver=param_resolver,
    )


def _base_param_ids(net: MindNetwork) -> set[int]:
    """Return ``id(p)`` for the live base + embed + lm_head
    parameters. Used as the initial frozen set and as the
    ``param_resolver`` return value -- both must read from the
    LIVE ``net`` (not from a snapshot) so a
    ``StateStoreImpl.restore`` re-allocation is reflected.
    """
    pids: set[int] = set()
    # Iterate ``embed`` / ``lm_head`` parameters rather than reading
    # ``.weight`` directly: a FactorizedEmbedding (factorized_emb_rank > 0)
    # has no ``.weight`` -- its params are ``factor`` / ``proj.weight`` /
    # ``head_weight`` -- so ``net.embed.weight`` would AttributeError. The
    # ``parameters()`` walk covers both the plain-tied and factorized bases.
    for p in net.embed.parameters():
        pids.add(id(p))
    for p in net.lm_head.parameters():
        pids.add(id(p))
    # block-0 holds the base (non-Lego) parameters; the
    # island-seam contract freezes block-0 across the grow.
    for p in net.blocks[0].parameters():
        pids.add(id(p))
    return pids


@dataclass
class RunSession:
    """11a composition-root output: the wired object graph.

    Holds EVERY primitive the state machine + growth controller
    + resume path need at runtime. The ``build_graph``
    factory is the SOLE construction site; tests instantiate
    a ``RunSession`` directly via the factory.

    Attributes:
        net: the live ``MindNetwork``.
        train_loop: the ``TrainLoop`` for the WARM phase +
            per-segment growth rounds.
        optimizer_factory: ``AdamWFactory`` for the
            island-only optimiser.
        state_store: ``StateStoreImpl`` for byte-exact
            capture / restore.
        integration: ``MaskRampIntegration`` for the
            ramp-up step.
        token_batch_fn: factory producing the per-round
            token batch.
        detector: ``SlopeSaturationDetector`` (the
            val-loss-plateau trigger).
        evaluator: ``EvalDriver`` (CRN-deterministic val
            batches).
        recipe: ``AlternatingLegoRecipe`` (cold <-> warm).
        consolidation_sampler: ``RoundHistoryConsolidationSampler``
            for the periodic mix (the freeze controller's
            ``consolidate_fn`` calls this).
        freeze_controller: ``PeriodicUnfreezeController``
            (auto-wired by ``build_growth_controller``).
        growth_controller: ``GrowthControllerImpl``.
        growth_config: ``GrowthRunConfig`` (the controller's
            own knobs).
        state_machine: ``EngineSM`` for warm -> grow -> done.
    """

    net: MindNetwork
    train_loop: TrainLoop
    optimizer_factory: OptimizerFactory
    state_store: StateStore
    integration: IntegrationStrategy
    token_batch_fn: Callable[[int], torch.Tensor]
    detector: SaturationDetector
    evaluator: Evaluator
    recipe: AlternatingLegoRecipe
    consolidation_sampler: ConsolidationSampler
    freeze_controller: FreezeController | None
    growth_controller: GrowthController
    growth_config: GrowthRunConfig
    state_machine: EngineSM
    # The live optimiser (mutable; the state machine + the
    # growth controller share this reference; ``StateStoreImpl``
    # restores byte-exact after a rollback).
    optimizer: Any = None
    # Live data handles. ``None`` when the test surface drives
    # the session with a synthetic corpus / explicit train_loop.
    # The production ``scripts/grow.py`` path passes real
    # ``MemmapCorpus`` instances and reads them back here during
    # resume + post-commit batch-plan application.
    train_corpus: Any | None = None
    val_corpus: Any | None = None
    # The ``train_loop`` is captured here so the resume path
    # can find it; redundant with ``state_machine._train_loop``
    # but convenient for the test surface.
    warm_steps: int = 0
    # Free-form metadata for the test / runner -- the campaign
    # operator may pass ``metadata={"run_id": "abc"}``.
    metadata: dict[str, Any] = field(default_factory=dict)

    def run(
        self,
        *,
        stop_flag: Callable[[], bool] | None = None,
    ) -> EngineReport:
        """Convenience runner: drive the state machine and
        wrap the raw ``dict`` outcome into an
        ``EngineReport``. The orchestration module returns
        plain dicts (plan §3.8 / §3.9-A: ``EngineReport``
        instantiation lives only in the composition root);
        this method is the composition-root wrapper.
        """
        raw = self.state_machine.run(stop_flag=stop_flag)
        return EngineReport(
            state=raw["state"],
            warm_steps=int(raw["warm_steps"]),
            growth_report=dict(raw["growth_report"]),
        )


def build_graph(
    config: dict,
    *,
    train_loop: TrainLoop | None = None,
    corpus: Any | None = None,
    val_corpus: Any | None = None,
    metadata: dict[str, Any] | None = None,
    optimizer_factory: OptimizerFactory | None = None,
    embed_aware_factory_kwargs: dict[str, Any] | None = None,
    batch_plan_fn: Callable[[Any], Any] | None = None,
    detector: SaturationDetector | None = None,
    on_round_end: Callable[[int], None] | None = None,
    recipe: LegoRecipe | None = None,
    net: MindNetwork | None = None,
    evaluator: Evaluator | None = None,
    masked_block_factory: Callable[..., MaskedBlock] | None = None,
) -> RunSession:
    """11a composition root: wire the full object graph.

    ``masked_block_factory``: DI seam for the docked block's wrapper
    class. ``None`` (the default) resolves, inside
    ``GrowthControllerImpl``, to the real ``MaskedBlock`` -- behaviour-
    preserving, same shape as the ``detector``/``recipe`` seams above.
    Injected verbatim into ``build_growth_controller`` so an experiment
    harness can swap the docked block's gradient/blend semantics
    IN-PROCESS without polluting the engine with experiment-control
    logic (same doctrine as the ``detector`` seam documented above).

    ``evaluator``: optional validation-loss source. ``None`` (the
    default) builds the historical ``EvalDriver`` over ``val_corpus``,
    which draws a FRESH RANDOM 4-window batch on every call. Three
    consumers read that signal -- the rollback gate, the saturation
    detector, and any driver-side observed predicate -- so a caller
    that needs a deterministic ruler (the same windows at every
    evaluation, as the base phase's ``FixedValStream`` provides) must
    inject it here. Same shape as the ``recipe`` / ``net`` seams: the
    default is behaviour-preserving.

    ``net``: optional pre-built ``MindNetwork``. When supplied, the
    wiring uses it verbatim and ``config["model"]`` is NOT consulted
    for construction -- the caller owns the architecture. This seam
    exists because ``config["model"]`` cannot express a hybrid base:
    it carries only dim / vocab_size / max_seq_len / n_blocks /
    n_heads / head_dim, so ``ffn_mult``, ``factorized_emb_rank``,
    ``qk_norm`` and the per-block cross-connection specs are lost.
    Any caller that trains a base and then grows it MUST pass the
    trained network here, or the growth phase silently operates on a
    differently-shaped model. When ``net`` is ``None`` the wiring
    builds ``MindNetwork(...)`` from ``config["model"]`` exactly as
    before (behaviour-preserving default, guarded by R15).

    ``optimizer_factory``: Phase 10d override. ``None`` (the
    default) selects ``NormuonFactory`` (the post-10d
    default). Pass ``AdamWFactory()`` to fall back to the
    10a/10b/10c baseline; AdamW is preserved as a callable
    selection, NOT removed.

    ``detector``: Phase 10 §C.3 override. ``None`` (the default)
    builds the config-driven ``SlopeSaturationDetector`` (the
    production saturation policy). A supplied detector is injected
    verbatim into ``build_growth_controller`` so an experiment
    harness can swap the stop policy (e.g. a stop-after-N-grows
    subclass) IN-PROCESS without polluting the engine with
    experiment-control logic.

    ``embed_aware_factory_kwargs``: Phase 11d Stage 2 ARM B
    hook. When the supplied ``optimizer_factory`` is an
    ``EmbeddingAwareNormuonFactory`` (or any future
    factory that takes the embed routing kwargs), this
    dict is forwarded as ``**embed_aware_factory_kwargs``
    when the wiring rebuilds the factory at resume. The
    wiring's ``_base_param_ids`` is used as the
    default ``embed_params`` set (embed + lm_head +
    block-0); tests that pass an explicit
    ``embed_params`` here override the wiring's
    discovery. When ``None`` the wiring does NOT
    auto-discover the embed (the embed-aware factory's
    ``embed_params`` is left empty unless the test
    surface injects it).

    ``config`` is a plain ``dict`` with the following
    schema (the test surface passes a dict with the same
    shape; the campaign operator passes a config loaded
    from ``config/*`` modules):

      {
        "model": {
          "dim": int, "vocab_size": int, "max_seq_len": int,
          "n_blocks": int, "n_heads": int, "head_dim": int,
        },
        "growth": {
          "max_rounds": int, "train_steps_per_round": int,
          "integrate_max_steps": int, "lr": float, "seed": int,
          "regression_margin": float, "val_regression_eps": float,
        },
        "freeze": {"thaw_steps": int},
        "consolidation": {"ratio": float, "min_samples": int,
                           "seed": int},
        "warm_steps": int,
      }

    Args:
        config: the wired-graph config dict.
        train_loop: OPTIONAL pre-built ``TrainLoop`` (test
            surface uses this to inject a deterministic stub).
            When ``None``, ``build_graph`` raises -- a real
            ``TrainLoopImpl`` requires a corpus; we refuse
            to instantiate one without an explicit corpus
            (the 11a vertical slice does NOT pick a default
            corpus because that would silently couple the
            test surface to the production data path).
        corpus: OPTIONAL corpus for ``TrainLoopImpl``. Only
            consulted when ``train_loop is None``; unused
            otherwise. Production builds pass this from
            ``config["data"]``.
        metadata: free-form ``dict`` stashed on the
            ``RunSession`` (the campaign operator may use
            it for ``run_id`` / ``created_at`` / etc.).
    """
    model_cfg = config.get("model", {})
    growth_cfg = config.get("growth", {})
    freeze_cfg = config.get("freeze", {})
    cons_cfg = config.get("consolidation", {})
    warm_steps = int(config.get("warm_steps", 0))

    # ---- model ----
    # ``net=`` injection seam: a caller that owns its architecture (a
    # trained hybrid base, which ``config["model"]`` cannot express)
    # passes it in and the wiring uses it verbatim. ``net=None`` keeps
    # the original construction path byte-identical (R15).
    # M9: homogeneous cold blocks come from the per-axis kind args; no
    # hand-copied block_specs/cross_specs tuples (byte-identical to the old
    # literal -- guarded by the builder default==cold test).
    net = net if net is not None else MindNetwork(
        dim=int(model_cfg.get("dim", 32)),
        vocab_size=int(model_cfg.get("vocab_size", 64)),
        max_seq_len=int(model_cfg.get("max_seq_len", 8)),
        n_blocks=int(model_cfg.get("n_blocks", 2)),
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        n_heads=int(model_cfg.get("n_heads", 4)),
        head_dim=int(model_cfg.get("head_dim", 8)),
    )

    # ---- primitives (the test surface passes pre-built
    # ``train_loop``; the production build instantiates
    # ``TrainLoopImpl`` here). ----
    if train_loop is None:
        raise ValueError(
            "build_graph: train_loop is required (11a refuses "
            "to pick a default corpus / TrainLoopImpl because "
            "the vertical slice must not couple the test "
            "surface to a production data path; pass an "
            "explicit train_loop via the factory kwargs)."
        )
    optim_factory: OptimizerFactory = (
        optimizer_factory if optimizer_factory is not None
        else NormuonFactory()
    )
    # Phase 11d Stage 2 ARM B: when the chosen factory
    # is embed-aware, attach the routing kwargs so
    # resume rebuilds the factory with the same embed
    # routing. The wiring otherwise does NOT auto-
    # discover the embed (the embed-aware factory's
    # ``embed_params`` stays empty when the test surface
    # does not inject it).
    if embed_aware_factory_kwargs is not None:
        try:
            optim_factory = type(optim_factory)(
                **embed_aware_factory_kwargs,
            )
        except TypeError:
            # The factory is not embed-aware; ignore
            # the kwargs (the test surface can still
            # pre-configure the factory by passing
            # ``optimizer_factory=...``).
            pass
    # The state_store's rebuild-from-record path (Path B, an
    # architecture-changed restore) must reconstruct docked blocks
    # with the SAME wrapper the live net was grown with, or the
    # rebuilt shell's state_dict keys disagree with the captured
    # snapshot's (see StateStoreImpl's masked_block_factory docstring).
    state_store: StateStore = StateStoreImpl(
        step=0, masked_block_factory=masked_block_factory,
    )
    # Phase 10 §C.2: the production growth method is the LEARNABLE-GATE
    # dock (no forced mask ramp; the gate trains in the island and the
    # model decides how far to open the new block). ``MaskRampIntegration``
    # remains importable for the legacy fixed-ramp behaviour but is no
    # longer the default.
    integration: IntegrationStrategy = LayerScaleDockIntegration()

    # ---- detector / evaluator / recipe ----
    # ``detector`` follows the same override shape as ``optimizer_factory``
    # / ``batch_plan_fn``: ``None`` builds the config-driven
    # ``SlopeSaturationDetector`` (the production default); a supplied
    # detector is injected verbatim so an experiment harness can drive the
    # engine's OWN stop hook (e.g. a stop-after-N-grows subclass) without
    # adding any experiment-control logic to the engine.
    if detector is None:
        detector = SlopeSaturationDetector(
            min_history=int(growth_cfg.get("min_history", 2)),
            window=int(growth_cfg.get("window", 2)),
            slope_threshold=float(growth_cfg.get("slope_threshold", 1.0)),
        )
    # Pass the REAL dev corpus so saturation / rollback decisions read the
    # actual validation loss; without it EvalDriver falls back to a synthetic
    # random corpus and growth decides on noise.
    #
    # ``evaluator=`` injection seam: a REAL dev corpus is necessary but
    # NOT sufficient. ``EvalDriver.evaluate`` draws 4 windows per call
    # and advances its RNG every call, so consecutive evaluations score
    # DIFFERENT text. Measured on the scale_5 checkpoint against the
    # real dev corpus: sigma = 0.2321 per evaluation, while the paired
    # per-window spread of a real change is 0.0083 -- scoring the same
    # windows is worth ~62x. The base phase already solves this with
    # ``FixedValStream``; a caller that wants the same deterministic
    # ruler for the growth phase injects it here. ``None`` keeps the
    # original ``EvalDriver`` construction (behaviour-preserving).
    evaluator = evaluator if evaluator is not None else EvalDriver(
        seed=int(growth_cfg.get("seed", 0)), corpus=val_corpus
    )
    # ---- consolidation sampler + freeze controller ----
    consolidation_sampler: ConsolidationSampler = (
        RoundHistoryConsolidationSampler(
            history=[],
            ratio=float(cons_cfg.get("ratio", 0.01)),
            min_samples=int(cons_cfg.get("min_samples", 2)),
            seed=int(cons_cfg.get("seed", 0)),
        )
    )
    freeze_controller = PeriodicUnfreezeController(
        frozen=_base_param_ids(net),
        thaw_steps=int(freeze_cfg.get("thaw_steps", 2)),
        param_resolver=lambda: _base_param_ids(net),
    )
    # Wire consolidate_fn to the sampler (10c + 11a wiring).
    sampler_ref = consolidation_sampler
    def _consolidate_fn() -> None:
        sampler_ref.sample(candidates=())
    freeze_controller._consolidate_fn = _consolidate_fn  # noqa: SLF001

    # ---- token batch factory ----
    vocab_size = int(model_cfg.get("vocab_size", 64))
    seq_len = int(model_cfg.get("max_seq_len", 8))
    batch_size = int(model_cfg.get("batch_size", 2))
    def token_batch_fn(seed: int) -> torch.Tensor:
        torch.manual_seed(int(seed))
        return torch.randint(0, vocab_size, (batch_size, seq_len))

    # ---- growth config + growth controller ----
    # Phase A1 (SPEC v2 T5): the catalog hash captured at base build
    # time is threaded into ``GrowthRunConfig.catalog_hash`` and asserted
    # equal at every growth commit. The wiring computes the hash HERE
    # (composition-root responsibility) -- it does not let the controller
    # compute it lazily so the assertion is the SAME hash the wiring
    # captured at base build.
    from evolutionai.model.catalog import compute_catalog_hash

    catalog_hash = compute_catalog_hash()
    growth_config = GrowthRunConfig(
        max_rounds=int(growth_cfg.get("max_rounds", 2)),
        train_steps_per_round=int(growth_cfg.get("train_steps_per_round", 1)),
        integrate_max_steps=int(growth_cfg.get("integrate_max_steps", 1)),
        lr=float(growth_cfg.get("lr", 1e-3)),
        weight_decay=float(growth_cfg.get("weight_decay", 0.0)),
        seed=int(growth_cfg.get("seed", 0)),
        regression_rollback_enabled=bool(
            growth_cfg.get("regression_rollback_enabled", True)
        ),
        regression_margin=float(growth_cfg.get("regression_margin", 0.05)),
        val_regression_eps=float(growth_cfg.get("val_regression_eps", 1.0)),
        recipe_cycle=(
            tuple(str(x) for x in growth_cfg["recipe_cycle"])
            if "recipe_cycle" in growth_cfg else None
        ),
        dock_cross_kind=str(growth_cfg.get("dock_cross_kind", "none")),
        trainable_window_blocks=int(
            growth_cfg.get("trainable_window_blocks", 2)
        ),
        trainable_top_level=bool(growth_cfg.get("trainable_top_level", True)),
        catalog_hash=catalog_hash,
    )
    recipe = recipe or AlternatingLegoRecipe(cycle=growth_config.recipe_cycle)
    # The live optimiser -- built BEFORE the controller so the SAME
    # instance is injected into the controller AND assigned to
    # ``train_loop.optimizer`` (C1: integrate/refresh and
    # run_segment.step() must share ONE object, else grown blocks never
    # step and the base never freezes).
    optim = optim_factory.build(
        net, lr=growth_config.lr, new_params=None,
        weight_decay=growth_config.weight_decay,
    )

    growth_controller = build_growth_controller(
        net=net,
        train_loop=train_loop,
        optimizer_factory=optim_factory,
        optimizer=optim,
        state_store=state_store,
        integration=integration,
        token_batch_fn=token_batch_fn,
        detector=detector,
        # Pass the SAME recipe instance that ``RunSession``
        # holds so the resume path can read the live
        # ``recipe._call_count`` after the controller has
        # advanced it. A factory-internal default would
        # create a NEW ``AlternatingLegoRecipe`` whose
        # counter is permanently 0 -- the resume
        # checkpoint's ``recipe_call_count`` would then be
        # applied to the wrong object.
        recipe=recipe,
        config=growth_config,
        evaluator=evaluator,
        val_steps=1,
        freeze_controller=freeze_controller,
        consolidation_sampler=consolidation_sampler,
        batch_plan_fn=batch_plan_fn,
        on_round_end=on_round_end,
        masked_block_factory=masked_block_factory,
    )

    # ---- state machine ----
    state_machine = EngineSM(
        train_loop=train_loop,
        growth_controller=growth_controller,
        warm_steps=warm_steps,
        max_growth_rounds=growth_config.max_rounds,
    )

    return RunSession(
        net=net,
        train_loop=train_loop,
        optimizer_factory=optim_factory,
        state_store=state_store,
        integration=integration,
        token_batch_fn=token_batch_fn,
        detector=detector,
        evaluator=evaluator,
        recipe=recipe,
        consolidation_sampler=consolidation_sampler,
        freeze_controller=freeze_controller,
        growth_controller=growth_controller,
        growth_config=growth_config,
        state_machine=state_machine,
        optimizer=optim,
        warm_steps=warm_steps,
        # Phase 11a: ``build_graph`` already accepts ``corpus`` and
        # ``val_corpus``; stash both on the session so the script-side
        # resume path (``scripts/grow.py:_reprobe_closure``) and the
        # post-commit batch-plan application can find the live data
        # handles without reaching back into the closure. ``None`` is
        # the test-surface default (vertical slice passes an explicit
        # ``train_loop`` and a synthetic corpus).
        train_corpus=corpus,
        val_corpus=val_corpus,
        metadata=dict(metadata) if metadata else {},
    )


def build_growth_controller(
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
    consolidation_sampler: ConsolidationSampler | None = None,
    auto_wire_freeze_controller: bool = True,
    optimizer: Any | None = None,
    batch_plan_fn: Callable[[Any], Any] | None = None,
    on_round_end: Callable[[int], None] | None = None,
    masked_block_factory: Callable[..., MaskedBlock] | None = None,
) -> GrowthController:
    """Build the 10a/10b/10c vertical-slice ``GrowthController``.

    Wires:
      - ``AlternatingLegoRecipe`` (cold <-> warm by default; the
        post-Phase-9b preset names)
      - ``SlopeSaturationDetector`` (the 10b real val-loss-plateau
        detector; the 10a trivial step-budget trigger is opt-in
        via ``detector=StepBudgetSaturationDetector(...)``)
      - ``Evaluator`` (10b signal-source fix: the detector's
        ``history`` is fed from ``Evaluator.evaluate(net)`` so the
        plateau detection is on the LR-artefact-free val-loss,
        not the train closing_loss).
      - ``FreezeController`` (10c stale-PID fix). Wiring rules:
        (i) ``freeze_controller is not None`` -- the caller's
        pre-built controller is used as-is (caller owns the
        ``param_resolver`` + ``consolidate_fn``); (ii)
        ``freeze_controller is None`` AND
        ``auto_wire_freeze_controller`` is ``True`` AND
        ``consolidation_sampler is not None`` -- the factory
        auto-instantiates a default
        ``PeriodicUnfreezeController`` with the sampler wired
        in; (iii) ``freeze_controller is None`` AND
        ``auto_wire_freeze_controller`` is ``True`` AND
        ``consolidation_sampler is None`` -- auto-instantiate
        the default controller WITHOUT consolidate_fn (a
        freeze-only path); (iv) ``freeze_controller is None``
        AND ``auto_wire_freeze_controller`` is ``False`` -- no
        controller (10a/10b backwards-compat).
      - ``ConsolidationSampler`` (10c real sampler; OPTIONAL).
        When supplied AND no pre-built ``freeze_controller``
        was passed, the factory wires it into the auto-built
        controller's ``consolidate_fn``. The sampler is NOT
        stored on the ``GrowthControllerImpl`` directly (the
        controller's contract is "fire a freeze controller
        callback"; the wiring owns the closure).

    Caller passes the pre-built ``TrainLoop`` / ``StateStore`` /
    ``IntegrationStrategy`` / ``Evaluator`` (composition-root
    responsibility in Phase 11). The 10a/10b/10c wiring does NOT
    instantiate these -- the e2e test wires them explicitly.
    The 10a e2e test path passed ``evaluator=None`` (the loop
    falls back to ``seg.closing_loss``); the 10b e2e path
    injects the real ``Evaluator``; the 10c e2e path additionally
    injects the rollback-trigger stub evaluator.
    """
    if detector is None:
        detector = SlopeSaturationDetector()
    if evaluator is None and isinstance(
        detector, SlopeSaturationDetector,
    ):
        # 10b footgun-closure: a val-loss-plateau detector MUST
        # be fed val-loss; a missing ``evaluator`` would silently
        # fall back to the train ``seg.closing_loss`` (the
        # plato=LR-artefact trap). The controller's guard in
        # ``__init__`` raises if the detector is a
        # ``SlopeSaturationDetector`` AND ``evaluator`` is None --
        # so we must inject a production-grade CRN-deterministic
        # ``EvalDriver`` here. (The 10a e2e test path passes
        # ``detector=StepBudgetSaturationDetector(...)`` to opt out
        # of this auto-injection; the trivial detector does not
        # look at the loss value itself.)
        evaluator = EvalDriver(seed=0)
    # 10c freeze-controller wiring: auto-instantiate when the
    # caller did not pass one. We do NOT auto-instantiate when
    # ``auto_wire_freeze_controller=False`` -- the 10a/10b
    # e2e paths that exercise the freeze-less controller
    # (and the test_freeze_controller unit tests) opt out
    # explicitly.
    if (
        freeze_controller is None
        and auto_wire_freeze_controller
    ):
        freeze_controller = _build_default_freeze_controller(
            net=net, sampler=consolidation_sampler,
        )
    return GrowthControllerImpl(
        net=net,
        train_loop=train_loop,
        optimizer_factory=optimizer_factory,
        optimizer=optimizer,
        state_store=state_store,
        integration=integration,
        detector=detector,
        recipe=recipe or AlternatingLegoRecipe(
            cycle=(config.recipe_cycle if config is not None else None)
        ),
        token_batch_fn=token_batch_fn,
        config=config or GrowthRunConfig(),
        evaluator=evaluator,
        val_steps=val_steps,
        freeze_controller=freeze_controller,
        batch_plan_fn=batch_plan_fn,
        on_round_end=on_round_end,
        masked_block_factory=masked_block_factory,
    )


def build_train_loop(
    *,
    net: torch.nn.Module,
    corpus: Any,
    optimizer: Any,
    schedule: Any,
    loss_fn: Any,
    grad_guard: Any,
    checkpoint_store: Any = None,
    device: Any = None,
    eval_every: int = 0,
    evaluator: Any = None,
    val_corpus: Any = None,
    max_norm: float = 1.0,
    precision_ctx: Any = None,
    amp_dtype: str | None = None,
    profiler: Profiler | None = None,
    slowness_watchdog: SlownessWatchdog | None = None,
    telemetry_sink: Any | None = None,
    profiler_warmup_steps: int = 3,
    watchdog_window: int = 10,
    watchdog_elapsed_ratio: float = 0.5,
    watchdog_vram_ratio: float = 0.3,
    perf_fast: bool = False,
    profile_sample_every: int = 50,
    accum_steps: int = 1,
    island_start_idx: int = -1,
    checkpoint_blocks: bool = True,
) -> TrainLoopImpl:
    """Composition-root factory for :class:`TrainLoopImpl`.

    This factory is the SINGLE production-side construction site for
    ``TrainLoopImpl`` (the test surface instantiates the impl
    directly via :func:`tests.integration.training`); here we
    guarantee that the profiler + watchdog dependencies are
    instantiated in EXACTLY one place, satisfying plan §3.8.

    Parameters
    ----------
    profiler, slowness_watchdog, telemetry_sink:
        Pre-built collaborators. When ``None``, the factory
        auto-instantiates the defaults (``Profiler`` with
        ``warmup_steps=profiler_warmup_steps``; ``SlownessWatchdog``
        with the configured window + ratios; no telemetry sink). The
        caller is responsible for providing a sink when the watchdog
        warnings should be observable downstream.
        ``profile_sample_every`` defaults to 50 ON PURPOSE: the
        auto-created ``Profiler`` calls ``torch.cuda.synchronize()``
        on every sampled step, and a cadence of 1 silently taxed
        EVERY training step with a full device sync (measured on the
        base run). One sync per 50 steps keeps the slowness watchdog
        fed at negligible cost; per-step sampling stays available for
        the explicit profile script by passing the argument.
    profiler_warmup_steps, watchdog_window, watchdog_elapsed_ratio, watchdog_vram_ratio:
        Defaults for the auto-instantiated collaborators. Ignored
        when a pre-built ``profiler`` / ``slowness_watchdog`` is
        supplied.
    device:
        Optional device override. When ``None``, the value of
        :func:`evolutionai.runtime.device.default_device` is used
        (resolved through the global device resolver so no module
        outside the composition root carries a ``torch.device("cuda")``
        literal).

    Returns
    -------
    TrainLoopImpl
        The wired loop, with collaborators ready for the campaign
        operator to invoke :meth:`run_segment`.
    """
    if device is None:
        from evolutionai.runtime.device import default_device

        device = str(default_device())
    # Production AMP wiring: config carries amp_dtype="bf16" but the loop only
    # autocasts when a PrecisionContext is supplied. Wiring is the sole site
    # allowed to construct one, so build it here from the requested dtype
    # (Blackwell bf16 -> no GradScaler). An explicit precision_ctx wins; the
    # default (amp_dtype=None) stays fp32 so existing test callers are unchanged.
    if precision_ctx is None and amp_dtype is not None and amp_dtype != "fp32":
        from evolutionai.core.types.records import (
            PrecisionContext,
            PrecisionKind,
        )

        precision_ctx = PrecisionContext(
            kind=PrecisionKind(amp_dtype),
            scaler_enabled=(amp_dtype == "fp16"),
            scaler=None,
        )
    if profiler is None:
        profiler = Profiler(warmup_steps=profiler_warmup_steps)
    if slowness_watchdog is None:
        slowness_watchdog = SlownessWatchdog(
            window=watchdog_window,
            elapsed_ratio=watchdog_elapsed_ratio,
            vram_ratio=watchdog_vram_ratio,
        )
    return TrainLoopImpl(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=loss_fn,
        grad_guard=grad_guard,
        checkpoint_store=checkpoint_store,
        device=device,
        eval_every=eval_every,
        evaluator=evaluator,
        val_corpus=val_corpus,
        max_norm=max_norm,
        precision_ctx=precision_ctx,
        profiler=profiler,
        slowness_watchdog=slowness_watchdog,
        telemetry_sink=telemetry_sink,
        perf_fast=perf_fast,
        profile_sample_every=profile_sample_every,
        accum_steps=accum_steps,
        island_start_idx=island_start_idx,
        checkpoint_blocks=checkpoint_blocks,
    )


def build_base_network(spec: "BaseRunSpec") -> MindNetwork:
    """Build the frozen-spec hybrid base network (base plan F0-8).

    The SINGLE construction site for a fresh base: the runner
    (``scripts/train_base.py``) and ``scripts/grow.py``'s hybrid path
    both build through here, so the architecture cannot drift between
    the long run and the growth engine. Applies the F0-2 fresh-build
    init policy (GPT-2 N(0, 0.02) + residual-writer downscale) -- this
    is the fresh-build path; record-rebuild / snapshot-restore / dock
    paths never call this function.

    Phase A1 delta (SPEC v2 — product-line phase A1): the per-layer
    block list comes from ``spec.base_blocks`` (NOT from
    ``genesis_hybrid_block_specs(spec.n_layers)``). The default spec
    ships ``spec.base_blocks = genesis_hybrid_block_specs(16)`` so a
    caller that does not override the field still gets the canonical
    Genesis hybrid. The byte-level identity is locked by the golden
    manifest fixture (``tests/growth/fixtures/base_default_manifest.json``).
    """
    from evolutionai.core.types.kuark import KuarkConfig
    from evolutionai.model.builder import ModelBuilder
    from evolutionai.model.init_policy import apply_base_init

    n_layers = int(len(spec.base_blocks))
    config = KuarkConfig(
        n_layers=n_layers,
        dim=int(spec.dim),
        n_heads=int(spec.n_heads),
        head_dim=int(spec.head_dim),
        vocab_size=int(spec.vocab_size),
        max_seq_len=int(spec.seq_len),
        qk_norm=bool(spec.qk_norm),
        ffn_mult=int(spec.ffn_mult),
        factorized_emb_rank=int(spec.factorized_emb_rank),
    )
    lego_specs = getattr(spec, "base_lego_specs", None)
    net = ModelBuilder().build(
        config,
        block_specs=tuple(spec.base_blocks),
        lego_specs=None if lego_specs is None else tuple(lego_specs),
    )
    # `[2026-08-03]` The residual downscale is 1/sqrt(2*depth), and the
    # DEPTH that matters is the number of residual-writing layers, not
    # the number of blocks. A plain block holds one layer, so for the
    # all-plain base (every base until now) this is exactly `n_layers`
    # and the init is byte-identical. A Lego block holds `len(layers)`
    # inner layers, so a base COMPOSED OF Legos is deeper than its block
    # count: 2 Legos of 4 inner layers is depth 8, not 2. Passing the
    # block count there would over-scale every residual writer by
    # sqrt(4) = 2x and hand the run a badly-conditioned start that no
    # test would flag -- the model would simply train worse.
    init_depth = _residual_init_depth(spec.base_blocks, lego_specs)
    apply_base_init(net, init_depth)
    return net


def _residual_init_depth(
    base_blocks: "Sequence[dict]",
    lego_specs: "Sequence[dict | None] | None",
) -> int:
    """Total residual-writing layers across the base's blocks.

    One per plain block; ``len(spec["layers"])`` per Lego block. Returns
    exactly ``len(base_blocks)`` when ``lego_specs`` is ``None``, which
    is what every pre-2026-08-03 caller gets.
    """
    n_blocks = len(tuple(base_blocks))
    if lego_specs is None:
        return n_blocks
    depth = 0
    for entry in lego_specs:
        if entry is None:
            depth += 1
            continue
        layers = (entry.get("spec") or {}).get("layers") or ()
        depth += max(1, len(tuple(layers)))
    return max(1, depth)


def autofit_batch_plan(
    net: torch.nn.Module,
    *,
    optimizer_factory: OptimizerFactory,
    seq_len: int,
    perf_fast: bool,
    device: str,
    target_vram_gb: float | None = None,
    target_tokens: int | None = None,
    new_params: set | None = None,
    micro_batch_high: int | None = None,
    checkpoint_blocks: bool = True,
) -> BatchPlan:
    """THE central VRAM-autofit engine (autofit plan FA-1).

    Every training path that needs a batch plan sized against real VRAM
    gets it FROM HERE -- no entrypoint hand-assembles its own probe. The
    engine composes the probe's loss step from the SAME ``forward_and_loss``
    + bf16-autocast policy the live run uses, then calls the runtime
    kernel (``runtime.autofit.fit_batch_plan``: binary search with the
    run's REAL optimizer state resident during the measured peak).

    Policy is the CALLER's (autofit plan FA-3): the base launcher probes
    once and pins the plan into checkpoints; the A/B helper probes every
    arm and shares ONE plan; grow.py re-fits after each commit. The engine
    itself is policy-free.

    ``target_vram_gb`` / ``micro_batch_high``: ``None`` reads the runtime
    safe defaults (``TARGET_VRAM_GB`` / ``MICRO_BATCH_HIGH``); a serious
    run passes its own frozen-spec values (FA-2 -- no mirror, no CLI).
    ``target_tokens=None`` means pure fill (accum 1). ``new_params``
    narrows the probed optimizer footprint to the island for §2.5
    frozen-base growth. ``checkpoint_blocks`` must match the live
    ``TrainLoopImpl`` policy: activation checkpointing changes the peak
    materially, so probing one policy and training with the other makes
    the returned plan false evidence.

    PROBE PURITY: the probe is observationally invisible -- network
    weights, torch CPU+CUDA RNG streams and any LIVE optimizer's state
    are untouched (the probe builds its own throwaway lr=0 optimizer
    through ``optimizer_factory``). Locked by
    ``tests/integration/test_autofit_engine.py``.

    Raises ``RuntimeError`` when not even ``micro_batch=1`` fits: an
    unfittable configuration is an INVALID run (FA-4), never a silent
    shrink.
    """
    from evolutionai.runtime import autofit
    from evolutionai.runtime.precision import amp_dtype_for_name
    from evolutionai.training.loop import forward_and_loss
    from evolutionai.training.losses import CrossEntropyLoss

    probe_loss_fn = CrossEntropyLoss()
    autocast_dtype = amp_dtype_for_name("bf16")

    def _loss_step(probe_net: Any, x: Any, y: Any) -> Any:
        out, _fwd = forward_and_loss(
            probe_net, x, y, perf_fast=bool(perf_fast),
            loss_fn=probe_loss_fn, autocast_dtype=autocast_dtype,
            device=str(device), checkpoint_blocks=bool(checkpoint_blocks),
        )
        return out.scalar_tensor

    plan = autofit.fit_batch_plan(
        net,
        target_vram_gb=float(
            autofit.TARGET_VRAM_GB if target_vram_gb is None else target_vram_gb
        ),
        seq_len=int(seq_len),
        device=str(device),
        loss_step_fn=_loss_step,
        optimizer_factory=optimizer_factory,
        new_params=new_params,
        micro_batch_high=int(
            autofit.MICRO_BATCH_HIGH if micro_batch_high is None else micro_batch_high
        ),
        target_tokens=target_tokens,
    )
    if plan is None:
        raise RuntimeError(
            "autofit_batch_plan: not even micro_batch=1 fits the VRAM "
            "target -- this configuration is an invalid run (autofit plan "
            "FA-4); change the spec deliberately instead of shrinking "
            "silently."
        )
    return plan
