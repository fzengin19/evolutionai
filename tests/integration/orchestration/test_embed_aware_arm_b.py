"""Integration tests for the EmbeddingAwareNorMuon factory
in the lr_fusion Stage 2 ARM B harness.

Real-flow tests: the harness runs the embed-aware
factory end-to-end and asserts the mechanical
invariants (resume + #6 round-trip + A/B 3-policy
comparison). The wiring default is unchanged
(``NormuonFactory``); the embed-aware factory is
an opt-in selection via ``build_graph(optimizer_factory=
..., embed_aware_factory_kwargs=...)``.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.records import SegmentResult
from evolutionai.orchestration import wiring
from evolutionai.training.optimizer.embedding_aware_normuon import (
    EmbeddingAwareNormuonFactory,
)
from evolutionai.training.optimizer.normuon import NormuonFactory
from experiments.lr_fusion import run_lr_fusion_harness


DIM = 32
VOCAB_SIZE = 64
MAX_SEQ_LEN = 8
BATCH = 2


class _StubTrainLoop(TrainLoop):
    """Deterministic stub -- the same shape as the 11a
    harness test fixture."""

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
        self._step_count += int(steps)
        closing_loss = 0.5
        return SegmentResult(
            closing_loss=closing_loss,
            steps_used=int(steps),
            loss_curve=(closing_loss,) * int(steps),
            extras={},
        )


def _config(max_rounds: int) -> dict:
    return {
        "model": {
            "dim": DIM, "vocab_size": VOCAB_SIZE, "max_seq_len": MAX_SEQ_LEN,
            "n_blocks": 2, "n_heads": 4, "head_dim": 8,
        },
        "growth": {
            "max_rounds": max_rounds, "train_steps_per_round": 1,
            "integrate_max_steps": 1, "lr": 1e-2, "seed": 0,
            "min_history": 2, "window": 2, "slope_threshold": 1.0,
            "regression_margin": 0.05, "val_regression_eps": 1.0,
        },
        "freeze": {"thaw_steps": 2},
        "consolidation": {"ratio": 0.01, "min_samples": 2, "seed": 0},
        "warm_steps": 0,
    }


def _embed_id_of(session: wiring.RunSession) -> int:
    """Discover the ``embed.weight`` id from a session."""
    return id(session.net.embed.weight)


@pytest.mark.integration
def test_lr_fusion_harness_consumes_embed_aware_factory_orthogonalize() -> None:
    """Arm A (CONTROL): the embed-aware factory with
    ``"orthogonalize"`` policy runs end-to-end in the
    lr_fusion harness. The verdict carries a per-arm
    swept baseline + a paired-CR + a CI (the same
    mechanical surface the Stage 1 harness emits).
    """
    train_loop = _StubTrainLoop()
    # Arm A: the embed-blind baseline.
    factory_a = NormuonFactory()
    # Arm B: the embed-aware factory in CONTROL
    # mode (byte-identical to NorMuon for the same
    # grads; the embed routing is the embed_params set
    # only -- the routing is INERT in ``orthogonalize``).
    factory_b = EmbeddingAwareNormuonFactory(
        embed_policy="orthogonalize",
    )
    # Discover the embed id() from a sample session --
    # the test surface injects it into the factory.
    s_for_discovery = wiring.build_graph(
        _config(1), train_loop=train_loop,
    )
    embed_id = _embed_id_of(s_for_discovery)
    factory_b_with_embed = EmbeddingAwareNormuonFactory(
        embed_params={embed_id},
        embed_policy="orthogonalize",
    )
    verdict = run_lr_fusion_harness(
        factory_a=factory_a, arm_a_name="NorMuon",
        factory_b=factory_b_with_embed, arm_b_name="EmbedOrtho",
        lr_grid=(1e-3, 1e-2), n_steps=5, seed=0,
    )
    assert verdict.arm_a_baseline.best_lr in (1e-3, 1e-2)
    assert verdict.arm_b_baseline.best_lr in (1e-3, 1e-2)
    assert len(verdict.arm_a_trajectory) == 5
    assert len(verdict.arm_b_trajectory) == 5
    assert len(verdict.paired_deltas) == 5
    assert verdict.paired_ci_low <= verdict.paired_mean_delta
    assert verdict.paired_mean_delta <= verdict.paired_ci_high


@pytest.mark.integration
def test_lr_fusion_harness_consumes_embed_aware_factory_adam_route() -> None:
    """Arm B: the embed-aware factory with
    ``"adam_route"`` policy. The embed receives the
    1D-style AdamW path; the hidden matrices still
    go through the 2D NS path (handled inside the
    factory; the harness does not see the routing).
    """
    train_loop = _StubTrainLoop()
    s_for_discovery = wiring.build_graph(
        _config(1), train_loop=train_loop,
    )
    embed_id = _embed_id_of(s_for_discovery)
    factory_a = EmbeddingAwareNormuonFactory(
        embed_params={embed_id}, embed_policy="orthogonalize",
    )
    factory_b = EmbeddingAwareNormuonFactory(
        embed_params={embed_id}, embed_policy="adam_route",
    )
    verdict = run_lr_fusion_harness(
        factory_a=factory_a, arm_a_name="Ortho",
        factory_b=factory_b, arm_b_name="AdamRoute",
        lr_grid=(1e-3, 1e-2), n_steps=5, seed=0,
    )
    # The verdicts from the two arms are produced
    # end-to-end (no crash). The 5 paired loss deltas
    # are real numbers (no NaN, no Inf). The deltas
    # can be all-zero in a 5-step run (the embed is
    # only ONE of many params and the loss is the
    # cross-entropy over the whole network output
    # -- the embed's per-element step is dwarfed by
    # the hidden's NS step on the toy problem; the
    # mechanical acceptance is the harness did NOT
    # crash and the embed-aware routing did NOT
    # introduce a NaN/Inf).
    assert len(verdict.paired_deltas) == 5
    assert all(
        d == d and abs(d) != float("inf")
        for d in verdict.paired_deltas
    ), "non-finite loss delta -- the adam_route policy diverged"


@pytest.mark.integration
def test_lr_fusion_harness_consumes_embed_aware_factory_scaled() -> None:
    """Arm B: the embed-aware factory with
    ``"scaled"`` policy at ``embed_lr_mult=2.0``. The
    embed update magnitude scales with ``embed_lr_mult``
    (the underlying factory is real; the lr_fusion
    harness exercises the embed-aware factory end-to-end).
    """
    train_loop = _StubTrainLoop()
    s_for_discovery = wiring.build_graph(
        _config(1), train_loop=train_loop,
    )
    embed_id = _embed_id_of(s_for_discovery)
    factory_1x = EmbeddingAwareNormuonFactory(
        embed_params={embed_id}, embed_policy="scaled",
        embed_lr_mult=1.0,
    )
    factory_2x = EmbeddingAwareNormuonFactory(
        embed_params={embed_id}, embed_policy="scaled",
        embed_lr_mult=2.0,
    )
    verdict_1x = run_lr_fusion_harness(
        factory_a=factory_1x, arm_a_name="Scale1x",
        factory_b=NormuonFactory(), arm_b_name="NorMuon",
        lr_grid=(1e-2,), n_steps=5, seed=0,
    )
    verdict_2x = run_lr_fusion_harness(
        factory_a=factory_2x, arm_a_name="Scale2x",
        factory_b=NormuonFactory(), arm_b_name="NorMuon",
        lr_grid=(1e-2,), n_steps=5, seed=0,
    )
    # The two runs produce verdicts (no crash). The
    # baseline terminal losses differ (1x vs 2x):
    # the 2x scale drives the embed further per step
    # which changes the terminal-loss trajectory. The
    # loss values are floats; we just assert they
    # are finite + the verdicts carry the per-arm
    # trajectories + CI bounds.
    assert all(
        d == d and abs(d) != float("inf")
        for d in verdict_1x.paired_deltas + verdict_2x.paired_deltas
    ), "non-finite loss delta -- scaled policy diverged"
    assert len(verdict_1x.arm_a_trajectory) == 5
    assert len(verdict_2x.arm_a_trajectory) == 5


@pytest.mark.integration
def test_embed_aware_resume_byte_exact_and_architecture_round_trip() -> None:
    """11a invariants STAY GREEN with the
    embed-aware factory: the 11a resume pattern
    (paused + fresh build_graph + checkpoint load
    + remaining rounds) yields a byte-equal terminal
    network (shared keys) to an uninterrupted run,
    AND the #6 round-trip (rebuild via
    ArchitectureRecord + state_dict strict load)
    is byte-equal. The factory does NOT introduce
    new state keys (the embed-aware routing lives
    on the factory instance, NOT in ``state[p]``).
    """
    n_total = 4
    n_pause = 2
    train_loop = _StubTrainLoop()
    s_for_id = wiring.build_graph(
        _config(1), train_loop=train_loop,
    )
    embed_id = _embed_id_of(s_for_id)
    # ---- Run-B: uninterrupted (reference) ----
    torch.manual_seed(0)
    session_b = wiring.build_graph(
        _config(max_rounds=n_total), train_loop=train_loop,
        optimizer_factory=EmbeddingAwareNormuonFactory(
            embed_params={embed_id}, embed_policy="adam_route",
        ),
    )
    session_b.run()
    # ---- Run-A: paused + resumed ----
    torch.manual_seed(0)
    session_a = wiring.build_graph(
        _config(max_rounds=n_pause), train_loop=train_loop,
        optimizer_factory=EmbeddingAwareNormuonFactory(
            embed_params={embed_id}, embed_policy="adam_route",
        ),
    )
    session_a.run()
    from evolutionai.model.catalog import compute_catalog_hash
    from evolutionai.orchestration.run_state import RunStateCheckpoint
    checkpoint = RunStateCheckpoint(
        snapshot=session_a.state_store.capture(
            session_a.net, session_a.optimizer,
        ),
        round=int(session_a.growth_controller._round),  # noqa: SLF001
        recipe_call_count=int(  # noqa: SLF001
            session_a.recipe._call_count,
        ),
        detector_history=list(  # noqa: SLF001
            session_a.growth_controller._history,
        ),
        growth_report={},
        warm_steps_done=int(  # noqa: SLF001
            session_a.state_machine.warm_steps_done,
        ),
        evaluator_call_count=int(  # noqa: SLF001
            session_a.evaluator._call_count,
        ),
        catalog_hash=compute_catalog_hash(),
    )
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        import pathlib
        p = pathlib.Path(d) / "ckpt.pkl"
        checkpoint.save(p)
        loaded = RunStateCheckpoint.load(p)
    # Resume on a FRESH session with the same factory
    # kwargs (the wiring rebuilds the factory from
    # ``embed_aware_factory_kwargs``; here we pass
    # the pre-built factory directly).
    torch.manual_seed(0)
    session_resume = wiring.build_graph(
        # ABSOLUTE max_rounds (n_total), NOT n_total - n_pause: the controller loops
        # while ``_round < max_rounds`` on the RESTORED absolute ``_round``, so the
        # remaining rounds run at their true absolute indices. This mirrors production
        # resume (scripts/grow.py sets ``gc._round = loaded.round`` and keeps the
        # absolute round budget). The per-round global reseed is
        # ``token_batch_fn(seed + _round)``, so the resumed dock/integrate must run at
        # the SAME absolute _round as the uninterrupted run or the stochastic ops
        # desync -- previously masked by the eval corpus's global torch.manual_seed(0)
        # side effect (removed as a footgun), which this test must not rely on.
        _config(max_rounds=n_total),
        train_loop=train_loop,
        optimizer_factory=EmbeddingAwareNormuonFactory(
            embed_params={embed_id}, embed_policy="adam_route",
        ),
    )
    session_resume.state_store.restore(
        session_resume.net, session_resume.optimizer,
        loaded.snapshot,
        optim_factory=session_resume.optimizer_factory,
    )
    session_resume.recipe._call_count = int(  # noqa: SLF001
        loaded.recipe_call_count,
    )
    session_resume.growth_controller._history = list(  # noqa: SLF001
        loaded.detector_history,
    )
    # Restore the ABSOLUTE round counter (production: scripts/grow.py:969
    # ``gc._round = int(loaded.round)``). The prior test omitted this; it byte-matched
    # only because the old eval hack reset the global RNG round-independently.
    session_resume.growth_controller._round = int(  # noqa: SLF001
        loaded.round,
    )
    session_resume.evaluator._call_count = int(  # noqa: SLF001
        loaded.evaluator_call_count,
    )
    session_resume.run()
    # ---- Net byte-equal (shared keys) ----
    a_state = session_resume.net.state_dict()
    b_state = session_b.net.state_dict()
    shared_keys = set(a_state.keys()) & set(b_state.keys())
    assert len(shared_keys) > 0, (
        "no shared keys between the resumed and "
        "uninterrupted runs"
    )
    for k in shared_keys:
        assert torch.equal(a_state[k], b_state[k]), (
            f"embed-aware factory resume diverged at "
            f"key {k!r}"
        )
    # ---- #6 round-trip ----
    from evolutionai.core.types.records import ArchitectureRecord
    from evolutionai.model import record as record_module
    rec: ArchitectureRecord = record_module.capture(session_b.net)
    rebuilt = record_module.rebuild(rec)
    rebuilt.load_state_dict(session_b.net.state_dict(), strict=True)
    fresh_batch = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN))
    with torch.no_grad():
        a = session_b.net(fresh_batch).detach().clone()
        b = rebuilt(fresh_batch).detach().clone()
    assert torch.equal(a, b), (
        "embed-aware factory #6 round-trip diverged"
    )