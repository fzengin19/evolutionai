"""RESUME INVARIANT test (Phase 11a vertical slice).

Acceptance (the user's "load-bearing" -- the resume
mechanic must produce a byte-equal terminal network):

  Two runs with the same seed:
    Run-A (paused): drive ``max_rounds=k`` rounds, capture a
                    ``RunStateCheckpoint``, then on a FRESH
                    ``build_graph`` session load the
                    checkpoint + complete the remaining
                    ``N - k`` rounds. Final network ``A``.
    Run-B (uninterrupted): drive ``N`` rounds in one go
                    without pausing. Final network ``B``.

  The two networks MUST be byte-equal:
    ``state_dict_A == state_dict_B``
  AND their forward outputs on a fixed batch must be
  identical:
    ``net_A(batch) == net_B(batch)``.

The byte-equality depends on the FULL CRN chain being
persisted:
  1. ``StateStoreImpl.capture`` (net+optim+RNG+arch_record).
  2. ``recipe_call_count`` -- next ``next()`` returns the
     same LegoSpec.
  3. ``detector_history`` -- ``SlopeSaturationDetector``
     is a pure function of the history.
  4. ``evaluator_call_count`` -- ``EvalDriver`` uses
     ``seed + call_count`` as the CRN seed.
  5. The growth controller's own counters
     (commits / rollbacks / final_loss).

If any of these is missing, the resumed run diverges from
the uninterrupted run (the user explicitly listed this as a
mechanic in the 11a acceptance).

This test is the load-bearing proof that ``run_state.py``
+ ``StateStoreImpl`` + ``SlopeSaturationDetector`` +
``EvalDriver`` + ``AlternatingLegoRecipe`` compose into a
pausable, resumable, deterministic engine. Mechanical-done;
the campaign-level question of "is the resumed model
useful" is out of scope.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.records import SegmentResult
from evolutionai.orchestration import wiring
from scripts import grow


DIM = 32
VOCAB_SIZE = 64
MAX_SEQ_LEN = 8
BATCH = 2


class _StubTrainLoop(TrainLoop):
    """Deterministic stub. Each ``run_segment`` returns a
    constant ``closing_loss=0.5`` so the slope detector's
    history is flat and the detector fires on round 2.

    The same TrainLoop instance is used across BOTH runs
    (paused and uninterrupted) -- the test surface captures
    one stub, then drives Run-A and Run-B sequentially on
    the SAME stub, with deterministic step counts. This
    guarantees the train path is identical (no CRN
    divergence on the train side).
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
            "dim": DIM,
            "vocab_size": VOCAB_SIZE,
            "max_seq_len": MAX_SEQ_LEN,
            "n_blocks": 2,
            "n_heads": 4,
            "head_dim": 8,
        },
        "growth": {
            "max_rounds": max_rounds,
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
        "warm_steps": 0,
    }


@pytest.mark.integration
def test_resume_byte_exact_with_uninterrupted_run(tmp_path) -> None:
    """The load-bearing 11a acceptance: a paused run resumed
    from a fresh ``build_graph`` produces a byte-equal
    terminal network to an uninterrupted run with the same
    seed.
    """
    n_total = 4
    n_pause = 2
    # ---- Run-B: uninterrupted (reference). ----
    torch.manual_seed(0)
    train_loop_b = _StubTrainLoop()
    session_b = wiring.build_graph(
        _config(max_rounds=n_total), train_loop=train_loop_b,
    )
    report_b = session_b.run()

    # ---- Run-A: paused + resumed. ----
    torch.manual_seed(0)
    train_loop_a = _StubTrainLoop()
    session_a = wiring.build_graph(
        _config(max_rounds=n_pause), train_loop=train_loop_a,
    )
    # Drive ``n_pause`` rounds.
    report_a_first = session_a.run()
    # §10.b round-4 QA (G.4): capture via the PRODUCTION save helper
    # (``scripts/grow.py``) instead of a test-local re-implementation, so
    # this load-bearing test exercises the exact save/restore path a real
    # campaign uses (incl. _round + counter persistence).
    ckpt_path = tmp_path / "ckpt.pkl"
    grow._save_run_state_checkpoint(session_a, ckpt_path)
    # Resume: a FRESH ``build_graph`` session built with the ORIGINAL
    # ``max_rounds=n_total``. The production restore re-injects ``_round``
    # (= n_pause), and the run loop ``while self._round < max_rounds`` then
    # drives exactly the remaining ``n_total - n_pause`` rounds with the
    # SAME per-round CRN seeds (``seed + _round``) the uninterrupted run
    # used -- the correct byte-exact contract (NOT a reduced max_rounds).
    train_loop_a2 = _StubTrainLoop()
    session_resume = wiring.build_graph(
        _config(max_rounds=n_total),
        train_loop=train_loop_a2,
    )
    # Restore byte-exact net + optim + run-level metadata via the
    # PRODUCTION restore helper (the single resume contract).
    grow._restore_run_state_checkpoint(session_resume, ckpt_path)
    # Drive the remaining rounds.
    report_a_resumed = session_resume.run()

    # ---- Acceptance ----
    # 1) Both runs reported the same terminal shape.
    assert report_a_resumed.state == "DONE"
    assert report_b.state == "DONE"
    # 2) The two networks are byte-equal: state_dict strict.
    a_state = session_resume.net.state_dict()
    b_state = session_b.net.state_dict()
    assert set(a_state.keys()) == set(b_state.keys()), (
        "resumed and uninterrupted nets MUST have the same "
        "state_dict keys"
    )
    for k in a_state.keys():
        assert torch.equal(a_state[k], b_state[k]), (
            f"resumed and uninterrupted nets diverge at "
            f"state_dict key {k!r}; the resume path lost "
            f"CRN state somewhere (recipe / detector / "
            f"evaluator / optim / RNG)."
        )
    # 3) Forward output byte-exact (the user-approved surface).
    fresh_batch = torch.randint(
        0, VOCAB_SIZE, (1, MAX_SEQ_LEN),
    )
    with torch.no_grad():
        a_forward = session_resume.net(fresh_batch).detach().clone()
        b_forward = session_b.net(fresh_batch).detach().clone()
    assert torch.equal(a_forward, b_forward), (
        "resumed and uninterrupted forward outputs differ; "
        "resume path did not preserve CRN state end-to-end"
    )


def _assert_byte_equal_nets(net_a, net_b) -> None:
    a_state = net_a.state_dict()
    b_state = net_b.state_dict()
    assert set(a_state.keys()) == set(b_state.keys())
    for k in a_state.keys():
        assert torch.equal(a_state[k], b_state[k]), (
            f"nets diverge at state_dict key {k!r}"
        )
    fresh_batch = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN))
    with torch.no_grad():
        assert torch.equal(net_a(fresh_batch), net_b(fresh_batch))


@pytest.mark.integration
def test_interrupted_run_resumes_byte_exact_from_round_checkpoint(
    tmp_path,
) -> None:
    """F11-1 acceptance (faz11-12 plan §1): a run built with the FULL
    ``max_rounds=N`` budget, interrupted by ``stop_flag`` after k rounds,
    must be resumable from the ROUND-BOUNDARY checkpoint the
    ``on_round_end`` hook wrote DURING the run (not a post-run save),
    and the resumed terminal network must be byte-equal to an
    uninterrupted N-round run.
    """
    n_total = 4
    n_pause = 2
    # ---- Run-B: uninterrupted (reference). ----
    torch.manual_seed(0)
    session_b = wiring.build_graph(
        _config(max_rounds=n_total), train_loop=_StubTrainLoop(),
    )
    report_b = session_b.run()
    assert report_b.state == "DONE"

    # ---- Run-A: full budget + per-round persistence, stopped at k. ----
    torch.manual_seed(0)
    ckpt_path = tmp_path / "run_state.pkl"
    live_ref: dict = {}
    save_rounds: list[int] = []

    def _save_round(round_index: int) -> None:
        # Same lazy-session pattern scripts/grow.py wires in production.
        save_rounds.append(int(round_index))
        grow._save_run_state_checkpoint(live_ref["session"], ckpt_path)

    session_a = wiring.build_graph(
        _config(max_rounds=n_total),
        train_loop=_StubTrainLoop(),
        on_round_end=_save_round,
    )
    live_ref["session"] = session_a
    session_a.run(
        stop_flag=lambda: (
            session_a.growth_controller._round >= n_pause  # noqa: SLF001
        ),
    )
    # The hook fired at EVERY completed round and the checkpoint exists
    # mid-run (this is the crash-safety property itself).
    assert save_rounds == list(range(1, n_pause + 1))
    assert ckpt_path.exists()
    assert not ckpt_path.with_name(ckpt_path.name + ".tmp").exists()

    # ---- Simulated crash: abandon session_a, resume from the file. ----
    session_resume = wiring.build_graph(
        _config(max_rounds=n_total), train_loop=_StubTrainLoop(),
    )
    grow._restore_run_state_checkpoint(
        session=session_resume, path=ckpt_path,
    )
    report_resumed = session_resume.run()
    assert report_resumed.state == "DONE"
    _assert_byte_equal_nets(session_resume.net, session_b.net)


@pytest.mark.integration
def test_round_end_hook_failure_crashes_loudly(tmp_path) -> None:
    """F11-1: a persistence-hook failure must PROPAGATE (wrapped in
    ``RoundEndHookError``), never be swallowed into a rollback -- a
    multi-hour run silently continuing WITHOUT persistence is the
    worst outcome.
    """
    from evolutionai.growth.growth_controller import RoundEndHookError

    def _broken_hook(round_index: int) -> None:
        raise OSError("disk full")

    session = wiring.build_graph(
        _config(max_rounds=2),
        train_loop=_StubTrainLoop(),
        on_round_end=_broken_hook,
    )
    with pytest.raises(RoundEndHookError):
        session.run()