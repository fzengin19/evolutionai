"""WARM-leg real-flow tests (F11-2, faz11-12 plan §1).

Until now every ``EngineSM`` caller used ``warm_steps=0``, so the WARM
phase of the WARM -> GROW -> DONE machine was structurally present but
never exercised with REAL training. These tests pin:

  1. WARM actually TRAINS: with a real ``TrainLoopImpl`` wired the
     grow.py way (loop built first, then re-pointed at ``session.net``
     + ``session.optimizer``), the network's parameters CHANGE during
     the WARM phase alone (growth stopped before round 1).
  2. The WARM -> GROW transition fires exactly at ``warm_steps``.
  3. Mid-WARM resume: a run interrupted after k warm steps, persisted
     via the PRODUCTION save helper, resumes in state WARM with
     ``warm_steps_done == k`` and executes EXACTLY the remaining
     ``target - k`` warm segments (no repeat, no skip).

CPU-runnable by design (tiny corpus + tiny net); the campaign operator's
GPU run uses the same code path with larger budgets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.orchestration import wiring
from scripts import grow


DIM = 32
VOCAB = 64
SEQ_LEN = 8
BATCH = 4


class _CountingLoop(TrainLoop):
    """Delegating wrapper counting ``run_segment`` calls.

    ``EngineSM`` drives WARM one step per ``run_segment`` call, so the
    call count IS the executed warm-step count when growth is stopped
    before its first round.
    """

    def __init__(self, inner: TrainLoop) -> None:
        self.inner = inner
        self.calls = 0

    def run_segment(self, **kwargs):
        self.calls += 1
        return self.inner.run_segment(**kwargs)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _tiny_corpus(path: Path, seed: int):
    from evolutionai.data.corpus import MemmapCorpus

    tokens = np.random.RandomState(seed).randint(
        0, VOCAB, size=2048, dtype=np.uint16,
    )
    path.write_bytes(tokens.tobytes())
    corpus = MemmapCorpus(path, vocab_size=VOCAB)
    corpus.set_seq_len(SEQ_LEN)
    corpus.batch_size = BATCH
    return corpus


def _config(warm_steps: int) -> dict:
    return {
        "model": {
            "dim": DIM,
            "vocab_size": VOCAB,
            "max_seq_len": SEQ_LEN,
            "n_blocks": 2,
            "n_heads": 4,
            "head_dim": 8,
            "batch_size": BATCH,
        },
        "growth": {
            "max_rounds": 1,
            "train_steps_per_round": 1,
            "integrate_max_steps": 1,
            "lr": 1e-3,
            "seed": 0,
            "min_history": 2,
            "window": 2,
            "slope_threshold": 1.0,
            "regression_margin": 0.05,
            "val_regression_eps": 1.0,
        },
        "freeze": {"thaw_steps": 2},
        "consolidation": {"ratio": 0.01, "min_samples": 2, "seed": 0},
        "warm_steps": int(warm_steps),
    }


def _session_with_real_loop(tmp_path: Path, *, warm_steps: int):
    """Build a RunSession whose TrainLoop is a REAL ``TrainLoopImpl``
    re-pointed at ``session.net`` -- the exact grow.py wiring pattern
    (grow.py builds the loop around a placeholder net first, then
    re-points ``loop.net`` / ``loop.optimizer`` at the session's).
    """
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss

    train_corpus = _tiny_corpus(tmp_path / "train.bin", seed=0)
    val_corpus = _tiny_corpus(tmp_path / "dev.bin", seed=1)

    placeholder = torch.nn.Linear(4, 4)
    loop_impl = wiring.build_train_loop(
        net=placeholder,
        corpus=train_corpus,
        optimizer=torch.optim.SGD(placeholder.parameters(), lr=0.1),
        schedule=None,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        device="cpu",
    )
    loop = _CountingLoop(loop_impl)
    torch.manual_seed(0)
    session = wiring.build_graph(
        _config(warm_steps=warm_steps),
        train_loop=loop,
        corpus=train_corpus,
        val_corpus=val_corpus,
    )
    # grow.py's single-model invariant: the loop trains the SAME net
    # the growth controller grows.
    loop_impl.net = session.net
    loop_impl.optimizer = session.optimizer
    return session, loop


@pytest.mark.integration
def test_warm_leg_trains_for_real_then_transitions(tmp_path: Path) -> None:
    warm_target = 5
    session, loop = _session_with_real_loop(
        tmp_path, warm_steps=warm_target,
    )
    before = {
        k: v.detach().clone() for k, v in session.net.state_dict().items()
    }
    # Stop as soon as WARM completes: the growth controller then sees a
    # tripped stop_flag before its first round, so ALL parameter change
    # observed below happened in the WARM phase.
    report = session.run(
        stop_flag=lambda: (
            session.state_machine.warm_steps_done >= warm_target
        ),
    )
    assert report.warm_steps == warm_target
    assert loop.calls == warm_target, (
        f"WARM should drive exactly {warm_target} run_segment calls, "
        f"got {loop.calls}"
    )
    # The WARM -> GROW transition fired (GROW then stopped at 0 rounds
    # and the machine terminated).
    assert report.state == "DONE"
    assert report.growth_report.get("rounds", 0) == 0
    after = session.net.state_dict()
    changed = [
        k for k in before if not torch.equal(before[k], after[k])
    ]
    assert changed, (
        "no parameter changed during the WARM phase -- WARM is not "
        "actually training (the F11-2 no-op regression)"
    )


@pytest.mark.integration
def test_mid_warm_resume_continues_with_remaining_steps_only(
    tmp_path: Path,
) -> None:
    warm_target = 6
    interrupt_at = 2

    # ---- Run-A: interrupted after k warm steps, persisted. ----
    session_a, loop_a = _session_with_real_loop(
        tmp_path, warm_steps=warm_target,
    )
    session_a.run(
        stop_flag=lambda: (
            session_a.state_machine.warm_steps_done >= interrupt_at
        ),
    )
    assert loop_a.calls == interrupt_at
    # Interrupted mid-WARM: run() returned via the stop flag with the
    # machine still short of the warm target.
    assert session_a.state_machine.warm_steps_done == interrupt_at
    ckpt_path = tmp_path / "run_state.pkl"
    grow._save_run_state_checkpoint(session_a, ckpt_path)

    # ---- Resume: fresh session, restore, complete the warm leg. ----
    session_b, loop_b = _session_with_real_loop(
        tmp_path, warm_steps=warm_target,
    )
    grow._restore_run_state_checkpoint(session=session_b, path=ckpt_path)
    assert session_b.state_machine.state == "WARM", (
        "resume with warm_steps_done < target must re-enter WARM, "
        "not skip to GROW"
    )
    assert session_b.state_machine.warm_steps_done == interrupt_at
    report = session_b.run(
        stop_flag=lambda: (
            session_b.state_machine.warm_steps_done >= warm_target
        ),
    )
    assert report.warm_steps == warm_target
    assert loop_b.calls == warm_target - interrupt_at, (
        f"resumed run must execute EXACTLY the remaining "
        f"{warm_target - interrupt_at} warm segments, got {loop_b.calls}"
    )
