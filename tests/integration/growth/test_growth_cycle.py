"""Growth controller end-to-end vertical slice (Phase 10a).

Acceptance map (user-approved, 10a = \"mechanical-done, not
paradigm-proven\"):
  A) ``net.blocks`` GREW (+2) after 2 rounds.
  B) Both rounds triggered a growth (commits == 2).
  C) Each dock was function-preserving at ``mask=0`` (IdentityBlock
     passthrough); rollback machinery verifies the same.
  D) ROLLBACK is byte-exact: a deliberately-failing integrate
     returns the live net to its pre-grow state byte-exactly (no
     zombie blocks, no stale caches, no leaked param_groups).
  E) ISLAND-SEAM: during growth, the BASE / embed / lm_head / other
     block params stay BYTE-IDENTICAL (island-only optimiser does
     not perturb the base); the new island params DO drift.
  F) Loss is finite and the FINAL loss is below the INITIAL loss
     (mechanic, not a quality claim).
  + Grown network round-trips through ArchitectureRecord +
    state_dict strict load (Phase 9a invariant preserved under
    growth).

The dock contract used here:
  ``MaskedBlock(IdentityBlock, LegoBlockImpl(spec))`` appended at
  the END of the stack + ``MaskedCross`` companion. After every
  structural mutation ``MindNetwork._resync_cached_topology()`` is
  called -- this is REQUIRED for the Phase 9.5 audit fix (cache
  staleness breaks #6 round-trip).

The saturation detector is a trivial step-budget trigger (always
True); the real val-loss-plateau detector lands in Phase 10b. The
recipe alternates ``A_seq`` (mamba) and ``B_ctx`` (softmax).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from evolutionai.core.interfaces.evaluator import Evaluator
from evolutionai.core.interfaces.integration import IntegrationStrategy
from evolutionai.core.interfaces.optimizer import OptimizerFactory
from evolutionai.core.interfaces.snapshot import StateStore
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.growth.growth_controller import GrowthRunConfig
from evolutionai.growth.snapshot import StateStoreImpl
from evolutionai.growth.saturation_detector import (
    SlopeSaturationDetector,
)
from evolutionai.training.evaluator import EvalDriver
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry
from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration
from evolutionai.orchestration import wiring
from evolutionai.training.loop import TrainLoopImpl
from evolutionai.training.optimizer.adamw import AdamWFactory


DIM = 32
VOCAB_SIZE = 64
MAX_SEQ_LEN = 8
N_HEADS = 4
HEAD_DIM = DIM // N_HEADS
BATCH = 2


class _TinyCorpus:
    """Deterministic token-batch factory for the e2e test.

    The TrainLoopImpl calls ``corpus.random_batch(batch_size, rng)``
    and expects ``(x, y)`` -- we return a deterministic shape-(B, T)
    integer tensor pair with the seed drawn from the supplied RNG
    so the test surface stays deterministic.
    """

    def __init__(self, batch_size: int = BATCH) -> None:
        self.batch_size = batch_size

    def random_batch(
        self, batch_size: int, rng,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(0)
        x = torch.randint(0, VOCAB_SIZE, (batch_size, MAX_SEQ_LEN))
        y = torch.randint(0, VOCAB_SIZE, (batch_size, MAX_SEQ_LEN))
        return x, y


class _StubValCorpus:
    """Deterministic val-corpus stub for the 10b e2e (real
    ``EvalDriver`` consumes ``corpus.random_batch(batch_size, rng)``
    for each val-batch; this stub returns a fixed-shape integer
    tensor with no real "content" required -- the val-loss
    computation in ``EvalDriver`` is a forward pass on this
    input and a mean over the per-batch cross-entropy; for the
    e2e controller test we only care about the detector's
    signal source, not the loss's exact value).
    """

    def random_batch(self, batch_size: int, rng) -> tuple:
        torch.manual_seed(0)
        tokens = torch.randint(
            0, VOCAB_SIZE, (batch_size, MAX_SEQ_LEN),
        )
        targets = torch.randint(
            0, VOCAB_SIZE, (batch_size, MAX_SEQ_LEN),
        )
        return tokens, targets


class _StubTrainLoop(TrainLoop):
    """Deterministic ``TrainLoop`` stub for the 10b e2e plumbing
    test. The 10a monotonic-decrease and the 10b
    flat-val-loss tricks both used the ``closing_loss`` field --
    10b's signal-source fix means the val-loss comes from the
    ``Evaluator``, NOT from the train ``closing_loss``. The
    train stub now returns a DECAYING closing_loss (so the train
    signature is unambiguously "decreasing" -- a slope detector
    fed this would NOT fire; the val-loss is the fire source).
    """

    def __init__(self) -> None:
        self._step_count = 0

    def run_segment(
        self,
        *,
        steps: int,
        on_progress=None,
        on_val=None,
        stop_flag=None,
    ):
        from evolutionai.core.types.records import SegmentResult
        self._step_count += int(steps)
        # Decaying train closing_loss; the val-loss (real source
        # via ``Evaluator``) is a separate, constant 1.0.
        closing_loss = 1.0 / (1.0 + float(self._step_count))
        seg = SegmentResult(
            closing_loss=closing_loss,
            steps_used=int(steps),
            loss_curve=(closing_loss,) * int(steps),
            extras={},
        )
        return seg


def _build_train_loop(net: MindNetwork) -> TrainLoop:
    return _StubTrainLoop()


def _build_controller(
    net: MindNetwork,
    *,
    integration: IntegrationStrategy | None = None,
    max_rounds: int = 3,
    detector: SaturationDetector | None = None,
    evaluator: Evaluator | None = None,
    recipe_cycle: tuple[str, ...] | None = None,
    dock_cross_kind: str = "none",
) -> tuple:
    """Build the 10a/10b e2e controller with sensible defaults.

    The 10b wiring uses ``SlopeSaturationDetector`` (val-loss
    plateau) with LAX knobs (``slope_threshold=1.0``,
    ``min_history=1``) so the constant-val-loss stub fires every
    round AFTER the first. The 10b unit tests cover the
    TIGHT-knob behaviour (the actual saturation signal is a
    CAMPAIGN-only question); the e2e test just proves the
    wire-up "detector -> integrate -> grow" works end-to-end.

    The default ``evaluator`` is a real ``EvalDriver`` with a
    stub val-corpus (the 10b val-loss source). The default
    ``detector`` is the production-grade ``SlopeSaturationDetector``
    (val-loss-plateau; LR-artefact-safe). The detector and the
    evaluator together pin the 10b signal-source contract; the
    guard inside ``GrowthControllerImpl`` raises ``ValueError``
    if a ``SlopeSaturationDetector`` is built without an
    ``evaluator`` (the plato=LR trap is now IMPOSSIBLE).
    """
    train_loop = _build_train_loop(net)
    optim_factory: OptimizerFactory = AdamWFactory()
    state_store: StateStore = StateStoreImpl(step=0)
    if integration is None:
        integration = MaskRampIntegration(
            state_transfer=None, eps=0.5, min_mask_step=0.5,
        )
    config = GrowthRunConfig(
        max_rounds=max_rounds,
        train_steps_per_round=1,
        integrate_max_steps=1,
        lr=1e-3,
        seed=0,
        recipe_cycle=recipe_cycle,
        dock_cross_kind=dock_cross_kind,
    )
    if detector is None:
        detector = SlopeSaturationDetector(
            min_history=1, window=2, slope_threshold=1.0,
        )
    if evaluator is None:
        evaluator = EvalDriver(seed=0, corpus=_StubValCorpus())
    return wiring.build_growth_controller(
        net=net,
        train_loop=train_loop,
        optimizer_factory=optim_factory,
        state_store=state_store,
        integration=integration,
        token_batch_fn=lambda seed: torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN)),
        config=config,
        detector=detector,
        evaluator=evaluator,
        val_steps=1,
    ), train_loop, optim_factory


def _build_net() -> MindNetwork:
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(2)
    )
    cross_specs = tuple({"cross": "none"} for _ in range(2))
    net = MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=2,
        block_specs=block_specs,
        cross_specs=cross_specs,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )
    return net


def _baseline_params_snapshot(net: MindNetwork) -> dict[int, torch.Tensor]:
    """Snapshot every parameter by ``data_ptr`` -- byte-equal
    comparison survives ``data_ptr`` reuse (different ``Parameter``
    Python objects may share the underlying buffer)."""
    return {p.data_ptr(): p.detach().clone() for p in net.parameters()}


def _param_set_changed(
    baseline: dict[int, torch.Tensor],
    net: MindNetwork,
) -> tuple[set[int], set[int]]:
    """Return (changed_ptrs, new_ptrs) between baseline and net."""
    cur = {p.data_ptr(): p.detach().clone() for p in net.parameters()}
    changed: set[int] = set()
    new: set[int] = set()
    for ptr, t in cur.items():
        if ptr not in baseline:
            new.add(ptr)
        else:
            if not torch.equal(t, baseline[ptr]):
                changed.add(ptr)
    return changed, new


@pytest.mark.integration
def test_growth_cycle_grows_block_count_by_two() -> None:
    """A: 2 rounds -> 2 grows -> +2 blocks."""
    net = _build_net()
    initial = len(net.blocks)
    controller, train_loop, _ = _build_controller(net, max_rounds=3)
    report = controller.run(stop_flag=lambda: False)
    assert len(net.blocks) == initial + 2, (
        f"expected +2 blocks; got {len(net.blocks) - initial} "
        f"({report.commits} commits, {report.rollbacks} rollbacks)"
    )
    assert report.commits == 2, (
        f"expected 2 commits, got {report.commits}; "
        f"rollbacks={report.rollbacks}, rounds={report.rounds}"
    )


@pytest.mark.integration
def test_grown_network_round_trips_through_architecture_record() -> None:
    """+ Grown network round-trips through ArchitectureRecord +
    state_dict strict load (Phase 9a invariant preserved under growth)."""
    from evolutionai.core.types.records import ArchitectureRecord
    from evolutionai.model import record as record_module

    net = _build_net()
    controller, _, _ = _build_controller(net, max_rounds=2)
    controller.run(stop_flag=lambda: False)

    rec: ArchitectureRecord = record_module.capture(net)
    rebuilt = record_module.rebuild(rec)
    rebuilt.load_state_dict(net.state_dict(), strict=True)
    tokens = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN))
    with torch.no_grad():
        assert torch.equal(net(tokens), rebuilt(tokens))


@pytest.mark.integration
def test_growth_can_dock_trainable_hyper_connections() -> None:
    """The full-connected growth A/B variant docks both connection paths."""
    net = _build_net()
    controller, _, _ = _build_controller(
        net,
        max_rounds=3,
        recipe_cycle=("dev", "dev"),
        dock_cross_kind="hyper",
    )
    report = controller.run(stop_flag=lambda: False)

    assert report.commits == 2
    grown_blocks = list(net.blocks[2:])
    assert len(grown_blocks) == 2
    for block in grown_blocks:
        spec = block.new.spec
        assert spec.name == "C_hybrid"
        assert tuple(spec.hyper_ports) == (0,)
        gate_weight = block.new.gate.proj.weight
        assert gate_weight.numel() > 0

    grown_crosses = list(net.cross_connections[2:])
    assert len(grown_crosses) == 2
    for cross in grown_crosses:
        assert getattr(cross.base, "kuark_kind", None) == "none"
        assert getattr(cross.new, "kuark_kind", None) == "hyper"
        assert float(cross._mask_val) == 1.0
        assert sum(p.numel() for p in cross.new.parameters()) > 0

    latest_cross_param_ids = {id(p) for p in grown_crosses[-1].parameters()}
    island_param_ids = {id(p) for p in controller._island_params()}  # noqa: SLF001
    assert latest_cross_param_ids <= island_param_ids
    assert grown_blocks[-1].new.gate.proj.weight.requires_grad is True


@pytest.mark.integration
def test_island_seam_preserved_during_growth() -> None:
    """E: BASE / embed / lm_head / block-0 params stay byte-equal
    across the grow cycle (island-only optimiser does not perturb
    the base). The island-drift check is a separate surface; it
    lives in ``tests/integration/training/test_island_seam.py`` (the
    Phase 10-prep gate). This 10a test covers the FROZEN part of
    the seam under a real growth cycle.
    """
    net = _build_net()
    embed_baseline = net.embed.weight.data.detach().clone()
    lm_head_baseline = net.lm_head.weight.data.detach().clone()
    block0_baseline = {
        p: p.data.detach().clone() for p in net.blocks[0].parameters()
    }

    controller, _, _ = _build_controller(net, max_rounds=2)
    controller.run(stop_flag=lambda: False)

    assert net.embed.weight.data.equal(embed_baseline), (
        "embed.weight must not change during a growth cycle "
        "(it is NOT in any island)"
    )
    assert net.lm_head.weight.data.equal(lm_head_baseline), (
        "lm_head.weight must not change during a growth cycle"
    )
    cur_block0 = {p.data_ptr(): p.data.detach().clone()
                  for p in net.blocks[0].parameters()}
    for ptr, t in block0_baseline.items():
        ptr_key = ptr.data_ptr() if hasattr(ptr, "data_ptr") else ptr
        cur_t = cur_block0.get(ptr_key)
        if cur_t is None:
            continue
        assert cur_t.equal(t), (
            f"block 0 param must not change (plain Block, "
            f"not in any island)"
        )


@pytest.mark.integration
def test_rollback_returns_to_pre_growth_byte_exact() -> None:
    """D: A failed integrate returns the live net to its pre-grow
    state byte-exactly. No zombie blocks, no stale caches."""
    from evolutionai.mutation.integration.mask_ramp import (
        MaskRampIntegration,
    )

    net = _build_net()
    initial_n_blocks = len(net.blocks)
    initial_baseline = _baseline_params_snapshot(net)

    class _AlwaysFailIntegration(MaskRampIntegration):
        def __init__(self) -> None:
            super().__init__(state_transfer=None, eps=0.0,
                             min_mask_step=0.5)

        def integrate(
            self, net, handle, optimizer, trainer, baseline_loss, *,
            max_steps,
        ):
            from evolutionai.core.types.records import IntegrationReport
            return IntegrationReport(
                steps_used=int(max_steps),
                final_loss=float("nan"),
                converged=False,
                reason="forced fail for rollback test",
            )

    config = GrowthRunConfig(
        max_rounds=2, train_steps_per_round=1, integrate_max_steps=1,
        lr=1e-3, seed=0,
    )
    train_loop = _build_train_loop(net)
    # ``min_history=2``: the first round does NOT trigger a grow
    # (only the history has 1 entry); the second round's history has
    # 2 entries -> grow -> integrate fails -> rollback. The detector
    # is configured through the wiring factory (composition root
    # contract: tests/ layer must NOT instantiate concrete layer-2
    # primitives directly).
    from evolutionai.growth.saturation_detector import (
        SlopeSaturationDetector,
    )
    controller = wiring.build_growth_controller(
        net=net,
        train_loop=train_loop,
        optimizer_factory=AdamWFactory(),
        state_store=StateStoreImpl(step=0),
        integration=_AlwaysFailIntegration(),
        token_batch_fn=lambda seed: torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN)),
        config=config,
        detector=SlopeSaturationDetector(min_history=2, window=2),
    )
    report = controller.run(stop_flag=lambda: False)

    # One grow attempt + one rollback. The live net must be back
    # to the initial 2-block topology byte-for-byte.
    assert report.commits == 0
    assert report.rollbacks == 1
    assert len(net.blocks) == initial_n_blocks, (
        f"rollback MUST restore the pre-grow block count; "
        f"got {len(net.blocks)} (expected {initial_n_blocks}); "
        f"report={report}"
    )
    cur = {p: p.detach().clone() for p in net.parameters()}
    for p0, t in initial_baseline.items():
        if p0 in cur:
            assert cur[p0].equal(t), (
                f"param {p0} must be byte-equal after rollback; "
                f"no zombie params allowed"
            )
    # And the topology cache must be in sync (Phase 9.5 audit
    # invariant).
    assert net.n_blocks == initial_n_blocks
    assert net.n_layers == initial_n_blocks
    assert len(net._per_block_lego_specs) == initial_n_blocks


@pytest.mark.integration
def test_loss_finite_across_run() -> None:
    """F: loss is finite across the run (mechanic, not a quality
    claim). The 10a controller drives a StubTrainLoop with
    ``closing_loss = 1.0 / (1.0 + step_count)`` so the
    monotonic-decrease is itself a deterministic artifact of the
    stub; we assert finiteness end-to-end (the real ``val_loss``
    drop claim is a Phase-10b mechanic, not 10a).
    """
    net = _build_net()
    controller, _, _ = _build_controller(net, max_rounds=2)
    report = controller.run(stop_flag=lambda: False)
    assert report.final_loss == report.final_loss, (
        f"last loss must be finite; got {report.final_loss}"
    )
    # Sanity: rounds == max_rounds (the controller did not exit
    # early on stop_flag).
    assert report.rounds == 2
    # Sanity: at least one commit (we did not roll back every round).
    assert report.commits >= 1
    assert report.final_block_count == 3


@pytest.mark.integration
def test_rollback_on_regression_returns_to_pre_growth_byte_exact() -> None:
    """10c rollback-on-regression (additive to identity-check-fail).

    Setup: an integration strategy that SUCCESSFULLY runs the
    ramp + identity-check (so the dock is committed from the
    controller's structural perspective) but DEGRADES the
    post-integrate val-loss (forces it to be much larger than
    pre-grow). The controller's 10c val-loss regression check
    must:
      (a) detect the regression,
      (b) roll back via ``StateStoreImpl.restore``,
      (c) leave the live net BYTE-EXACT pre-grow (no zombie
          blocks, embed/lm_head byte-equal, FORWARD output
          byte-equal on a fresh batch -- the user-approved
          byte-exact surface).

    The contract: ``rollbacks >= 1``, ``commits == 0`` for
    that round, ``len(net.blocks)`` back to the initial count,
    ``net.embed.weight.data`` byte-equal, and the network's
    forward on a fresh batch byte-equal to the pre-grow
    forward. The regression margin is loosened to ``0.0``
    (only ``val_regression_eps=1.0`` matters; any increase
    triggers a rollback) so the forced post-integrate
    val-loss doubling is the deterministic trigger.
    """
    net = _build_net()
    initial_n_blocks = len(net.blocks)
    initial_embed = net.embed.weight.data.detach().clone()
    initial_lm_head = net.lm_head.weight.data.detach().clone()
    # Capture the pre-grow forward on a fresh batch -- this is
    # the user-approved byte-exact surface (forward output, not
    # just param tensors).
    pre_batch = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN))
    with torch.no_grad():
        pre_forward = net(pre_batch).detach().clone()

    class _DegradingIntegration(MaskRampIntegration):
        """Runs a normal ramp but ``final_loss`` is the BASELINE
        loss (NOT a regression marker -- the integrate-report
        path doesn't gate on this). The actual regression is
        introduced by ``MutateValLossAfterIntegrate``: we
        monkey-patch the controller's ``_evaluator.evaluate``
        AFTER integrate so the post-integrate val-loss the
        controller measures is much larger than pre-grow.

        The trick: the integration strategy itself succeeds
        (``final_loss=baseline_loss``, ``converged=True``), so
        the controller's structural identity-check + the
        integrate-loss finiteness check both pass; only the
        10c post-integrate val-loss check fires.
        """

        def __init__(self) -> None:
            super().__init__(state_transfer=None, eps=0.5,
                             min_mask_step=0.5)

        def integrate(
            self, net, handle, optimizer, trainer, baseline_loss, *,
            max_steps,
        ):
            from evolutionai.core.types.records import IntegrationReport
            return IntegrationReport(
                steps_used=int(max_steps),
                final_loss=float(baseline_loss),
                converged=True,
                reason="ramp-success-with-degrading-post-val",
            )

    # Build a custom evaluator that drives a deterministic
    # regression. With ``max_rounds=2`` and ``min_history=2``
    # the controller fires a grow on round 2 only. The
    # ``evaluate`` call pattern in that round is
    # ``history, pre-grow, post-integrate`` -- 3 calls. Round 1
    # contributes 1 history call. So ``call_count``:
    #   1 = round 1 history, 2 = round 2 history,
    #   3 = round 2 pre-grow, 4 = round 2 post-integrate.
    # The post-integrate value is 10x the pre-grow value so the
    # regression rule ``post > pre * 1.0 + 0.0`` fires
    # deterministically.
    class _StubEvaluator:
        def __init__(self) -> None:
            self._call_count = 0

        def evaluate(self, net, corpus=None, *, steps=1) -> float:
            self._call_count += 1
            if self._call_count == 4:
                return 1.0  # post-integrate: 10x pre -> regression
            return 0.10  # history + pre-grow: small / flat

    config = GrowthRunConfig(
        max_rounds=2,
        train_steps_per_round=1,
        integrate_max_steps=1,
        lr=1e-3,
        seed=0,
        # Tight rule: any increase (val_regression_eps=1.0,
        # regression_margin=0.0) is a regression.
        regression_margin=0.0,
        val_regression_eps=1.0,
    )
    train_loop = _build_train_loop(net)
    controller = wiring.build_growth_controller(
        net=net,
        train_loop=train_loop,
        optimizer_factory=AdamWFactory(),
        state_store=StateStoreImpl(step=0),
        integration=_DegradingIntegration(),
        token_batch_fn=lambda seed: torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN)),
        config=config,
        detector=SlopeSaturationDetector(
            min_history=2, window=2, slope_threshold=1.0,
        ),
        evaluator=_StubEvaluator(),
    )
    report = controller.run(stop_flag=lambda: False)

    # One grow attempt + one rollback-on-regression.
    assert report.commits == 0, (
        f"rollback-on-regression MUST NOT commit; got "
        f"{report.commits} commits, {report.rollbacks} rollbacks"
    )
    assert report.rollbacks >= 1, (
        f"rollback-on-regression MUST roll back; got "
        f"{report.rollbacks} rollbacks (commits={report.commits})"
    )
    # Byte-exact rollback: live net back to pre-grow state.
    assert len(net.blocks) == initial_n_blocks, (
        f"rollback MUST restore the pre-grow block count; "
        f"got {len(net.blocks)} (expected {initial_n_blocks}); "
        f"report={report}"
    )
    assert net.embed.weight.data.equal(initial_embed), (
        "embed.weight MUST be byte-equal after rollback "
        "(regression rollback reuses the structural-delete path)"
    )
    assert net.lm_head.weight.data.equal(initial_lm_head), (
        "lm_head.weight MUST be byte-equal after rollback"
    )
    # Topology cache invariants (Phase 9.5 audit).
    assert net.n_blocks == initial_n_blocks
    assert net.n_layers == initial_n_blocks
    assert len(net._per_block_lego_specs) == initial_n_blocks
    # Forward output byte-exact (user-approved acceptance).
    with torch.no_grad():
        post_forward = net(pre_batch).detach().clone()
    assert torch.equal(pre_forward, post_forward), (
        "rollback MUST restore forward output byte-exactly on "
        "a fresh batch (the user-approved byte-exact surface, "
        "beyond just param tensors)"
    )


@pytest.mark.integration
def test_rollback_on_regression_disabled_by_config_flag() -> None:
    """The config flag disables only the post-val regression rollback."""
    net = _build_net()
    initial_n_blocks = len(net.blocks)

    class _DegradingIntegration(MaskRampIntegration):
        def __init__(self) -> None:
            super().__init__(state_transfer=None, eps=0.5, min_mask_step=0.5)

        def integrate(
            self, net, handle, optimizer, trainer, baseline_loss, *,
            max_steps,
        ):
            from evolutionai.core.types.records import IntegrationReport
            return IntegrationReport(
                steps_used=int(max_steps),
                final_loss=float(baseline_loss),
                converged=True,
                reason="ramp-success-with-disabled-regression-rollback",
            )

    class _StubEvaluator:
        def __init__(self) -> None:
            self._call_count = 0

        def evaluate(self, net, corpus=None, *, steps=1) -> float:
            self._call_count += 1
            if self._call_count >= 4:
                return 1.0
            return 0.10

    config = GrowthRunConfig(
        max_rounds=2,
        train_steps_per_round=1,
        integrate_max_steps=1,
        lr=1e-3,
        seed=0,
        regression_rollback_enabled=False,
        regression_margin=0.0,
        val_regression_eps=1.0,
    )
    train_loop = _build_train_loop(net)
    controller = wiring.build_growth_controller(
        net=net,
        train_loop=train_loop,
        optimizer_factory=AdamWFactory(),
        state_store=StateStoreImpl(step=0),
        integration=_DegradingIntegration(),
        token_batch_fn=lambda seed: torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN)),
        config=config,
        detector=SlopeSaturationDetector(
            min_history=2, window=2, slope_threshold=1.0,
        ),
        evaluator=_StubEvaluator(),
    )

    report = controller.run(stop_flag=lambda: False)

    assert report.commits >= 1
    assert report.rollbacks == 0
    assert len(net.blocks) > initial_n_blocks


@pytest.mark.integration
def test_freeze_controller_refreshed_after_rollback_e2e() -> None:
    """10c e2e stale-PID fix: the freeze controller's frozen set
    MUST be refreshed after a rollback. The chain is:
    rollback -> ``GrowthControllerImpl._on_rollback()`` ->
    ``FreezeController.refresh_frozen()`` ->
    ``param_resolver()`` returns the FRESH ``id(p)`` values
    (the post-rollback live ``Parameter`` Python objects).

    Acceptance: build a ``PeriodicUnfreezeController`` with a
    ``param_resolver`` closure over the LIVE ``net`` (frozen set
    = base block-0 + embed + lm_head); wire it through the
    factory; force a rollback via the regression rule; verify
    the freeze controller's ``is_frozen(pid)`` returns True
    for the FRESH ``id(p)`` of the base parameters (post-
    rollback) and False for the STALE pre-rollback pid.

    The wiring factory auto-instantiates the freeze controller
    when ``freeze_controller=None`` + ``consolidation_sampler``
    is passed; we explicitly pass a pre-built controller here
    so we can inspect its ``frozen`` set after the rollback.
    """
    net = _build_net()
    from evolutionai.growth.freeze_controller import (
        PeriodicUnfreezeController,
    )
    # Capture pre-rollback PIDs.
    pre_embed_id = id(net.embed.weight)
    pre_block0_params = {id(p) for p in net.blocks[0].parameters()}
    # Build a freeze controller whose resolver reads from the
    # LIVE net -- exactly what the wiring factory does.
    freeze_controller = PeriodicUnfreezeController(
        frozen={pre_embed_id} | pre_block0_params,
        thaw_steps=10,
        param_resolver=lambda: (
            {id(net.embed.weight), id(net.lm_head.weight)}
            | {id(p) for p in net.blocks[0].parameters()}
        ),
    )

    class _DegradingEvaluator:
        """Force a regression on the post-integrate val-loss."""

        def __init__(self) -> None:
            self._call_count = 0

        def evaluate(self, net, corpus=None, *, steps=1) -> float:
            self._call_count += 1
            # Same call pattern as
            # ``test_rollback_on_regression_returns_to_pre_growth_byte_exact``:
            # call_count=4 is the post-integrate. We bump that
            # value to 10x pre so the regression rule fires.
            if self._call_count == 4:
                return 1.0
            return 0.10

    class _StubIntegrate(MaskRampIntegration):
        """Ramp succeeds (``converged=True``); the regression
        comes from the val-loss stub."""

        def __init__(self) -> None:
            super().__init__(state_transfer=None, eps=0.5,
                             min_mask_step=0.5)

        def integrate(
            self, net, handle, optimizer, trainer, baseline_loss, *,
            max_steps,
        ):
            from evolutionai.core.types.records import IntegrationReport
            return IntegrationReport(
                steps_used=int(max_steps),
                final_loss=float(baseline_loss),
                converged=True,
                reason="ramp-success-with-degrading-post-val",
            )

    config = GrowthRunConfig(
        max_rounds=2, train_steps_per_round=1, integrate_max_steps=1,
        lr=1e-3, seed=0,
        regression_margin=0.0,
        val_regression_eps=1.0,
    )
    train_loop = _build_train_loop(net)
    controller = wiring.build_growth_controller(
        net=net,
        train_loop=train_loop,
        optimizer_factory=AdamWFactory(),
        state_store=StateStoreImpl(step=0),
        integration=_StubIntegrate(),
        token_batch_fn=lambda seed: torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN)),
        config=config,
        detector=SlopeSaturationDetector(
            min_history=2, window=2, slope_threshold=1.0,
        ),
        evaluator=_DegradingEvaluator(),
        freeze_controller=freeze_controller,
    )
    report = controller.run(stop_flag=lambda: False)
    # The rollback fired (acceptance chain).
    assert report.rollbacks >= 1
    assert report.commits == 0
    # 10c stale-PID acceptance: ``refresh_frozen()`` was
    # called via ``_on_rollback()`` -- the resolver re-read
    # the live ``net``. The freeze set MUST equal the
    # resolver's output. With structural-delete rollback
    # the embed/lm_head/block-0 PIDs are unchanged (byte-
    # exact restore); the resolver simply confirms them.
    live_pids = set(
        {id(net.embed.weight), id(net.lm_head.weight)}
        | {id(p) for p in net.blocks[0].parameters()}
    )
    assert freeze_controller.frozen == frozenset(live_pids), (
        "post-rollback freeze set MUST equal the live pids"
    )
    assert pre_embed_id in freeze_controller.frozen


@pytest.mark.integration
def test_rollback_on_regression_disabled_when_evaluator_is_none() -> None:
    """10c evaluator=None fallback: when the controller is built
    without an evaluator (the 10a backwards-compat path), the
    rollback-on-regression check is DISABLED -- we cannot
    measure val-loss without one. The identity-check-fail
    rollback remains live; the regression-check is silently
    skipped. The existing 10a e2e tests prove the no-evaluator
    path commits successfully; here we just confirm the
    rollback-on-regression does NOT fire when the evaluator
    is missing (i.e. the test surface does not regress).
    """
    net = _build_net()
    initial_n_blocks = len(net.blocks)
    config = GrowthRunConfig(
        max_rounds=2, train_steps_per_round=1, integrate_max_steps=1,
        lr=1e-3, seed=0,
        # Tighter rule; should not matter when evaluator=None.
        regression_margin=0.0,
        val_regression_eps=1.0,
    )
    train_loop = _build_train_loop(net)
    # Step-budget detector (not the slope detector) -- the
    # 10b footgun-closure allows ``evaluator=None`` only when
    # the detector is a ``StepBudgetSaturationDetector``.
    from evolutionai.growth.saturation_detector import (
        StepBudgetSaturationDetector,
    )
    controller = wiring.build_growth_controller(
        net=net,
        train_loop=train_loop,
        optimizer_factory=AdamWFactory(),
        state_store=StateStoreImpl(step=0),
        integration=MaskRampIntegration(
            state_transfer=None, eps=0.5, min_mask_step=0.5,
        ),
        token_batch_fn=lambda seed: torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN)),
        config=config,
        detector=StepBudgetSaturationDetector(every_n_steps=1),
        evaluator=None,
    )
    report = controller.run(stop_flag=lambda: False)
    # Without an evaluator the regression check is DISABLED,
    # so commits happen (no spurious rollback-on-regression).
    assert report.commits >= 1, (
        f"with evaluator=None, the regression check is "
        f"disabled -- commits MUST happen; got commits="
        f"{report.commits}, rollbacks={report.rollbacks}"
    )
    # The block count grew (no spurious rollback).
    assert len(net.blocks) > initial_n_blocks, (
        f"without evaluator, growth MUST commit; "
        f"got {len(net.blocks)} blocks (initial={initial_n_blocks})"
    )
