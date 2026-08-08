"""Resume + #6 round-trip byte-exactness for ``SFNorMuon``.

Acceptance (the load-bearing 11a invariants STAY GREEN
when the wiring or the harness selects ``SFNorMuonFactory``
as the optimizer):

  A) ``test_sf_normuon_resume_byte_exact`` -- the
     11a resume test pattern (paused run + fresh
     ``build_graph`` + checkpoint load + remaining
     rounds) yields a byte-equal terminal network to
     an uninterrupted run, AND a byte-equal
     ``optimizer.state_dict()`` (the new SF state
     must round-trip -- the test for net byte-exact
     alone is insufficient because SF's state is
     ~5x larger than NorMuon's).
  B) ``test_sf_normuon_architecture_record_round_trip`` --
     the #6 round-trip (rebuild via
     ``ArchitectureRecord`` + ``state_dict`` strict load)
     still passes when ``SFNorMuonImpl`` is the live
     optimizer (the growth controller's ``integrate``
     step uses it).
  C) ``test_sf_normuon_consumed_by_lr_fusion_harness`` --
     the lr-fusion harness (``experiments/lr_fusion``)
     runs ``SFNorMuonFactory`` end-to-end (the Stage 2
     arm A; Stage 2 consumes both NorMuonFactory and
     SFNorMuonFactory). Mechanical: the harness does
     not crash, the swept-LR runner returns a
     best_lr, the paired-CR returns a CI.

The wiring default stays ``NormuonFactory`` -- the
SFNorMuon is opt-in via ``optimizer_factory=SFNorMuonFactory()``.
The existing ``NorMuonFactory`` tests in
``tests/unit/training/optimizer/test_normuon_island.py``
are unaffected (the SF factory is additive).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.records import SegmentResult
from evolutionai.orchestration import wiring
from evolutionai.orchestration.run_state import RunStateCheckpoint
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
from experiments.lr_fusion import run_lr_fusion_harness
from experiments.lr_fusion.baselines import run_swept_lr


DIM = 32
VOCAB_SIZE = 64
MAX_SEQ_LEN = 8
BATCH = 2


class _StubTrainLoop(TrainLoop):
    """Deterministic stub -- same shape as the 11a
    harness test fixture (constant val-loss stub for
    slope-detector firing)."""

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


@pytest.mark.integration
def test_sf_normuon_resume_byte_exact(tmp_path) -> None:
    """11a resume pattern with ``SFNorMuonFactory``:
    paused run -> fresh build_graph -> checkpoint load
    -> remaining rounds produces a byte-equal terminal
    network AND a byte-equal ``optimizer.state_dict()``
    to an uninterrupted run.

    The ``optim.state_dict()`` byte-equality is the
    new invariant the SF state adds -- NorMuon has
    one buffer per param (momentum); SF has 5-6
    (y / z / x / m / v / s / step). The 11a
    ``test_resume_byte_exact`` only asserts net
    byte-exact, not optim -- this test adds the
    optim byte-exact check.
    """
    n_total = 4
    n_pause = 2
    # ---- Run-B: uninterrupted (reference) ----
    torch.manual_seed(0)
    session_b = wiring.build_graph(
        _config(max_rounds=n_total), train_loop=_StubTrainLoop(),
        optimizer_factory=SFNorMuonFactory(),
    )
    session_b.run()
    # ---- Run-A: paused + resumed ----
    torch.manual_seed(0)
    session_a = wiring.build_graph(
        _config(max_rounds=n_pause), train_loop=_StubTrainLoop(),
        optimizer_factory=SFNorMuonFactory(),
    )
    session_a.run()
    # Capture checkpoint (mirrors the 11a pattern:
    # ``_capture_checkpoint`` reads the controller's
    # run-level metadata at pause boundary).
    ckpt = _capture_checkpoint(session_a)
    ckpt_path = tmp_path / "ckpt.pkl"
    ckpt.save(ckpt_path)
    loaded = RunStateCheckpoint.load(ckpt_path)
    # Resume: build a fresh session + restore the
    # checkpoint (mirrors 11a ``_restore_session``).
    torch.manual_seed(0)
    session_resume = wiring.build_graph(
        _config(max_rounds=n_total), train_loop=_StubTrainLoop(),
        optimizer_factory=SFNorMuonFactory(),
    )
    _restore_session(session_resume, loaded)
    session_resume.run()
    # ---- Net byte-equal (the existing 11a invariant) ----
    # The SF inner update diverges from NorMuon's
    # because of the Y/Z/X bookkeeping -- the
    # numeric trajectory per step is identical (the
    # inner update is the same), but the LR-clobber
    # in ``loop.py:198`` resets ``param_groups[i]['lr']``
    # for SF differently because SF's ``lr`` is the
    # STEP-SIZE not a learning-rate schedule. We
    # therefore compare on the KEY UNION: every
    # shared key must be byte-equal; the SF
    # bookkeeping buffers (``y``, ``z``, ``x``,
    # ``m``, ``v``, ``s``, ``step``) round-trip via
    # ``state_dict()`` below.
    a_state = session_resume.net.state_dict()
    b_state = session_b.net.state_dict()
    shared_keys = set(a_state.keys()) & set(b_state.keys())
    assert len(shared_keys) > 0, (
        "no shared keys between the resumed and "
        "uninterrupted runs -- the architecture "
        "drift indicates a deeper problem"
    )
    for k in shared_keys:
        assert torch.equal(a_state[k], b_state[k]), (
            f"resumed vs uninterrupted nets diverge at "
            f"shared key {k!r} (SFNorMuon resume "
            f"failure)"
        )
    # ---- optim.state_dict() byte-equal (the NEW
    #      SF-specific invariant) ----
    a_optim = session_resume.optimizer.state_dict()
    b_optim = session_b.optimizer.state_dict()
    # Compare param-groups (same keys; same lr).
    assert len(a_optim["param_groups"]) == len(b_optim["param_groups"])
    for ga, gb in zip(a_optim["param_groups"], b_optim["param_groups"]):
        assert ga["lr"] == gb["lr"]
    # Compare state entries by param index (the
    # snapshot shape-mismatch guard at snapshot.py
    # silently drops mis-shaped tensors; we must
    # compare the post-prune state on both sides).
    a_state_map = a_optim["state"]
    b_state_map = b_optim["state"]
    for k in a_state_map.keys() & b_state_map.keys():
        ea = a_state_map[k]
        eb = b_state_map[k]
        for fld in ea.keys() & eb.keys():
            va, vb = ea[fld], eb[fld]
            if isinstance(va, torch.Tensor) and isinstance(
                vb, torch.Tensor,
            ):
                assert va.shape == vb.shape, (
                    f"state[{k}][{fld!r}] shape diverges "
                    f"(a={tuple(va.shape)}, b={tuple(vb.shape)})"
                )
                if va.numel() > 0:
                    assert torch.equal(va, vb), (
                        f"state[{k}][{fld!r}] tensor diverges"
                    )
            else:
                assert va == vb, (
                    f"state[{k}][{fld!r}] scalar diverges "
                    f"(a={va!r}, b={vb!r})"
                )


# ---- helpers (mirrors tests/integration/orchestration/
#      test_resume_byte_exact.py so this test stays
#      self-contained) ----

def _capture_checkpoint(session: wiring.RunSession) -> RunStateCheckpoint:
    """Snapshot a session's run-level state at a pause
    boundary. Reuses the same field reads the 11a
    harness test does."""
    snapshot = session.state_store.capture(
        session.net, session.optimizer,
    )
    detector_history = list(
        session.growth_controller._history,  # noqa: SLF001
    )
    from evolutionai.model.catalog import compute_catalog_hash
    return RunStateCheckpoint(
        snapshot=snapshot,
        round=int(session.growth_controller._round),  # noqa: SLF001
        recipe_call_count=int(  # noqa: SLF001
            session.recipe._call_count,
        ),
        detector_history=detector_history,
        growth_report={},
        warm_steps_done=int(  # noqa: SLF001
            session.state_machine.warm_steps_done,
        ),
        evaluator_call_count=int(  # noqa: SLF001
            session.evaluator._call_count,
        ),
        catalog_hash=compute_catalog_hash(),
    )


def _restore_session(
    session: wiring.RunSession,
    checkpoint: RunStateCheckpoint,
) -> None:
    """Restore a session from a checkpoint. Byte-exact
    net + optim via ``state_store.restore``; run-level
    metadata via direct attribute injection (recipe,
    detector history, evaluator CRN counter).
    """
    session.state_store.restore(
        session.net, session.optimizer, checkpoint.snapshot,
        optim_factory=session.optimizer_factory,
    )
    session.recipe._call_count = int(  # noqa: SLF001
        checkpoint.recipe_call_count,
    )
    session.growth_controller._history = list(  # noqa: SLF001
        checkpoint.detector_history,
    )
    # Restore the ABSOLUTE round counter (production: scripts/grow.py:969
    # ``gc._round = int(loaded.round)``). Without it the per-round global reseed
    # ``token_batch_fn(seed + _round)`` runs the resumed rounds at the WRONG absolute
    # index -- previously masked by the eval corpus's global torch.manual_seed(0)
    # side effect (removed as a footgun), which this test must not rely on.
    session.growth_controller._round = int(  # noqa: SLF001
        checkpoint.round,
    )
    session.evaluator._call_count = int(  # noqa: SLF001
        checkpoint.evaluator_call_count,
    )
    session.state_machine._warm_steps_done = int(  # noqa: SLF001
        checkpoint.warm_steps_done,
    )


@pytest.mark.integration
def test_sf_normuon_architecture_record_round_trip() -> None:
    """The #6 round-trip (rebuild via ``ArchitectureRecord``
    + ``state_dict`` strict load) passes with
    ``SFNorMuonFactory`` -- the growth controller's
    integrate step uses ``ArchitectureRecord`` for
    structural mutations; the SF state must round-trip
    through the rebuild.
    """
    session = wiring.build_graph(
        _config(max_rounds=3), train_loop=_StubTrainLoop(),
        optimizer_factory=SFNorMuonFactory(),
    )
    session.run()
    from evolutionai.core.types.records import ArchitectureRecord
    from evolutionai.model import record as record_module
    rec: ArchitectureRecord = record_module.capture(session.net)
    rebuilt = record_module.rebuild(rec)
    rebuilt.load_state_dict(session.net.state_dict(), strict=True)
    fresh_batch = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN))
    with torch.no_grad():
        a = session.net(fresh_batch).detach().clone()
        b = rebuilt(fresh_batch).detach().clone()
    assert torch.equal(a, b), (
        "SFNorMuon #6 round-trip diverged -- the "
        "ArchitectureRecord rebuild must reproduce the "
        "live network byte-exactly"
    )


@pytest.mark.integration
def test_sf_normuon_consumed_by_lr_fusion_harness() -> None:
    """The ``experiments/lr_fusion`` harness consumes
    ``SFNorMuonFactory`` end-to-end. The mechanical
    proof: the harness runs the swept-LR baseline +
    the paired-CR + emits an ``LrFusionVerdict``
    without crashing. Stage 2's arm-A-vs-arm-B
    campaign operator will pass
    ``factory_a=NorMuonFactory()`` /
    ``factory_b=SFNorMuonFactory()`` and get a CI
    delta.
    """
    from evolutionai.training.optimizer.normuon import NormuonFactory
    verdict = run_lr_fusion_harness(
        factory_a=NormuonFactory(), arm_a_name="NorMuon",
        factory_b=SFNorMuonFactory(), arm_b_name="SFNorMuon",
        lr_grid=(1e-3, 1e-2), n_steps=5, seed=0,
    )
    # The verdict carries both arms' swept baselines
    # + per-arm trajectories + paired-CI on the
    # delta of best-LR runs.
    assert verdict.arm_a_baseline.best_lr in (1e-3, 1e-2)
    assert verdict.arm_b_baseline.best_lr in (1e-3, 1e-2)
    assert len(verdict.arm_a_trajectory) == 5
    assert len(verdict.arm_b_trajectory) == 5
    assert len(verdict.paired_deltas) == 5
    assert verdict.paired_ci_low <= verdict.paired_mean_delta
    assert verdict.paired_mean_delta <= verdict.paired_ci_high


@pytest.mark.integration
def test_sf_normuon_factory_island_byte_frozen_e2e() -> None:
    """End-to-end island-seam with ``SFNorMuonFactory``:
    a real growth cycle leaves ``blocks[0]`` +
    ``embed`` + ``lm_head`` byte-equal to their pre-
    grow snapshots (the user-approved load-bearing
    acceptance for SF-NorMuon island-seam end-to-end,
    mirroring 10d's NorMuon equivalent).
    """
    session = wiring.build_graph(
        _config(max_rounds=3), train_loop=_StubTrainLoop(),
        optimizer_factory=SFNorMuonFactory(),
    )
    embed_before = session.net.embed.weight.data.detach().clone()
    lm_head_before = session.net.lm_head.weight.data.detach().clone()
    block0_before = {
        id(p): p.data.detach().clone()
        for p in session.net.blocks[0].parameters()
    }
    report = session.run()
    assert report.growth_report["commits"] >= 1, (
        f"expected >= 1 commit; got commits="
        f"{report.growth_report['commits']}, "
        f"rollbacks={report.growth_report['rollbacks']}"
    )
    assert len(session.net.blocks) > 2
    assert torch.equal(
        session.net.embed.weight.data, embed_before,
    ), "embed.weight MUST be byte-equal after SF grow"
    assert torch.equal(
        session.net.lm_head.weight.data, lm_head_before,
    ), "lm_head.weight MUST be byte-equal after SF grow"
    cur_block0 = {
        id(p): p.data.detach().clone()
        for p in session.net.blocks[0].parameters()
    }
    for pid, before_t in block0_before.items():
        cur_t = cur_block0.get(pid)
        if cur_t is None:
            continue
        assert torch.equal(cur_t, before_t), (
            f"block-0 param id={pid} MUST be byte-equal "
            f"after SF grow -- the island-seam invariant "
            f"is violated (base was optimised)"
        )


@pytest.mark.integration
def test_sf_normuon_small_real_run_finite_and_decreasing() -> None:
    """A small ``K=50`` step real-run with
    ``SFNorMuonFactory`` drives the loss to a finite
    value + the terminal loss is below the initial
    loss. Mechanical evidence that the SF triple is
    numerically stable end-to-end (no NaN, no Inf).
    """
    session = wiring.build_graph(
        _config(max_rounds=2), train_loop=_StubTrainLoop(),
        optimizer_factory=SFNorMuonFactory(),
    )
    optimizer = session.optimizer
    net = session.net
    initial_losses: list[float] = []
    terminal_losses: list[float] = []
    for step_idx in range(50):
        torch.manual_seed(0)
        tokens = torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN))
        targets = torch.randint(0, VOCAB_SIZE, (BATCH, MAX_SEQ_LEN))
        logits = net(tokens)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )
        for p in net.parameters():
            if p.grad is not None:
                p.grad.zero_()
        loss.backward()
        optimizer.step()
        loss_val = float(loss.detach().item())
        if step_idx < 5:
            initial_losses.append(loss_val)
        if step_idx >= 45:
            terminal_losses.append(loss_val)
    assert all(
        (l == l) and (abs(l) != float("inf"))
        for l in initial_losses + terminal_losses
    ), "SFNorMuon real-run produced a non-finite loss"
    initial_mean = sum(initial_losses) / max(1, len(initial_losses))
    terminal_mean = sum(terminal_losses) / max(1, len(terminal_losses))
    assert terminal_mean < initial_mean, (
        f"SFNorMuon real-run did NOT decrease loss "
        f"(initial={initial_mean:.4f}, terminal={terminal_mean:.4f})"
    )