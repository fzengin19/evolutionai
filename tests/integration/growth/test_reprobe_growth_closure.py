"""Test ``_make_reprobe_closure`` with fake planners and sessions.

The closure's job is to:

* resolve a fresh ``BatchPlan`` via ``scripts._reprobe.reprobe_max_batch``;
* on success, side-effect ``apply_batch_plan`` on the live train_loop +
  both corpora + growth_controller;
* preserve the previous plan on OOM or planner failure;
* read the live ``RunSession`` from ``_closure_session_ref``.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from evolutionai.core.types.records import BatchPlan

from scripts import _reprobe as reprobe_mod
from scripts import grow as grow_mod


@dataclass
class _FakeTrainLoop:
    accum_steps: int = 1

    def set_accum_steps(self, n: int) -> None:
        self.accum_steps = n


@dataclass
class _FakeCorpus:
    batch_size: int = 4

    def set_batch_size(self, n: int) -> None:
        self.batch_size = n

    def random_batch(self, batch_size: int, rng: Any):
        del rng
        return [[0] * 4 for _ in range(int(batch_size))], None


@dataclass
class _FakeGrowthController:
    bound_token_batch: Any = None
    _active_batch_plan: BatchPlan | None = None

    def bind_token_batch_fn(self, fn: Any) -> None:
        self.bound_token_batch = fn


@dataclass
class _FakeStateStore:
    restored: bool = False

    def restore(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self.restored = True


@dataclass
class _FakeStateMachine:
    """Mimics ``EngineSM`` for the resume contract (§10.b Gap C).

    ``_restore_run_state_checkpoint`` now goes through
    ``state_machine.resume(loaded)`` (the single resume contract), so the
    fake must expose a ``resume`` that mirrors ``EngineSM.resume``'s
    ``state_after_warm`` / ``warm_steps_done`` handling.
    """

    _warm_steps_done: int = 0
    _warm_steps_target: int = 0
    state: str = "WARM"

    @property
    def warm_steps_done(self) -> int:
        return self._warm_steps_done

    def resume(self, loaded: Any) -> None:
        warm_done = int(loaded.warm_steps_done)
        report = dict(getattr(loaded, "growth_report", {}) or {})
        if warm_done >= self._warm_steps_target:
            self.state = report.get("state_after_warm", "GROW")
        else:
            self.state = "WARM"
        self._warm_steps_done = warm_done


@dataclass
class _FakeSession:
    train_loop: _FakeTrainLoop = field(default_factory=_FakeTrainLoop)
    train_corpus: _FakeCorpus = field(default_factory=_FakeCorpus)
    val_corpus: _FakeCorpus = field(default_factory=_FakeCorpus)
    growth_controller: _FakeGrowthController = field(
        default_factory=_FakeGrowthController,
    )
    state_store: _FakeStateStore = field(default_factory=_FakeStateStore)
    net: Any = field(default_factory=object)
    optimizer: Any = field(default_factory=object)
    optimizer_factory: Any = field(default_factory=object)
    recipe: Any = field(default_factory=lambda: SimpleNamespace(_call_count=0))
    evaluator: Any = field(default_factory=lambda: SimpleNamespace(_call_count=0))
    state_machine: _FakeStateMachine = field(default_factory=_FakeStateMachine)


@dataclass
class _FakePlanner:
    max_ok: int = 8
    raise_all: bool = False

    def __call__(self, net: Any, micro_batch: int) -> reprobe_mod.ProbeVerdict:
        del net
        if self.raise_all:
            raise RuntimeError("planner failure")
        kind = (
            reprobe_mod.ProbeVerdictKind.FITS
            if micro_batch <= self.max_ok
            else reprobe_mod.ProbeVerdictKind.OOM
        )
        return reprobe_mod.ProbeVerdict(kind=kind)


@pytest.fixture
def session_ref():
    """Pin the module-level dict around each test."""
    saved = dict(grow_mod._closure_session_ref)
    grow_mod._closure_session_ref.clear()
    yield grow_mod._closure_session_ref
    grow_mod._closure_session_ref.clear()
    grow_mod._closure_session_ref.update(saved)


def test_closure_is_callable_returns_closure() -> None:
    closure = grow_mod._make_reprobe_closure(
        micro_batch_high=64,
        seq_len=4,
        device="cpu",
        planner=lambda n, b: reprobe_mod.ProbeVerdict(
            kind=reprobe_mod.ProbeVerdictKind.FITS,
        ),
    )
    assert callable(closure)


def test_closure_applies_shrunk_plan_to_all_four_consumers(session_ref) -> None:
    """Given: active micro=32 no longer fits. Then: shrink to 8 everywhere."""
    session = _FakeSession(
        train_loop=_FakeTrainLoop(accum_steps=1),
        train_corpus=_FakeCorpus(batch_size=32),
        val_corpus=_FakeCorpus(batch_size=32),
    )
    active = BatchPlan.build(
        target_tokens=128,
        micro_batch=32,
        seq_len=4,
        accum_steps=1,
    )
    session.growth_controller._active_batch_plan = active
    session_ref["session"] = session
    closure = grow_mod._make_reprobe_closure(
        micro_batch_high=64,
        seq_len=4,
        device="cpu",
        planner=_FakePlanner(max_ok=8),
    )

    new_plan = closure(object())

    assert new_plan is not None
    assert new_plan.micro_batch == 8
    assert new_plan.target_tokens_per_step == 128
    assert new_plan.accum_steps == 4
    assert session.train_loop.accum_steps == new_plan.accum_steps
    assert session.train_corpus.batch_size == 8
    assert session.val_corpus.batch_size == 8
    assert session.growth_controller._active_batch_plan == new_plan
    assert session.growth_controller.bound_token_batch is not None


def test_closure_preserves_previous_plan_on_all_oom(session_ref) -> None:
    """Given: planner OOMs every candidate. Then: no consumer mutates."""
    session = _FakeSession(
        train_loop=_FakeTrainLoop(accum_steps=3),
        train_corpus=_FakeCorpus(batch_size=4),
        val_corpus=_FakeCorpus(batch_size=4),
    )
    pre_accum = session.train_loop.accum_steps
    pre_batch = session.train_corpus.batch_size
    pre_active = BatchPlan.build(
        target_tokens=16, micro_batch=4, seq_len=4, accum_steps=1,
    )
    session.growth_controller._active_batch_plan = pre_active
    session_ref["session"] = session

    closure = grow_mod._make_reprobe_closure(
        micro_batch_high=4,
        seq_len=4,
        device="cpu",
        planner=_FakePlanner(max_ok=0),
    )

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        new_plan = closure(object())

    assert new_plan is None
    assert session.train_loop.accum_steps == pre_accum
    assert session.train_corpus.batch_size == pre_batch
    assert session.growth_controller._active_batch_plan == pre_active


def test_closure_planner_exception_no_consumer_mutation(
    session_ref, capsys,
) -> None:
    """§10.b: a planner that RAISES (a programming bug, surfaced by the
    pure helper as ``PlannerError``) must be caught INSIDE the closure --
    it never escapes into the growth controller (whose round
    ``try/except`` would false-rollback the commit). The closure keeps
    the previous plan, warns, and emits a ``probe_planner_error``
    telemetry event.
    """
    session = _FakeSession(
        train_loop=_FakeTrainLoop(accum_steps=2),
        train_corpus=_FakeCorpus(batch_size=4),
        val_corpus=_FakeCorpus(batch_size=4),
    )
    pre_active = BatchPlan.build(
        target_tokens=32, micro_batch=4, seq_len=4, accum_steps=2,
    )
    session.growth_controller._active_batch_plan = pre_active
    session_ref["session"] = session
    closure = grow_mod._make_reprobe_closure(
        micro_batch_high=4,
        seq_len=4,
        device="cpu",
        planner=_FakePlanner(raise_all=True),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # The closure must NOT raise (no escape into the controller).
        new_plan = closure(object())

    assert new_plan is None
    assert session.train_loop.accum_steps == 2
    assert session.train_corpus.batch_size == 4
    assert session.val_corpus.batch_size == 4
    assert session.growth_controller._active_batch_plan == pre_active
    assert any("planner error" in str(w.message).lower() for w in caught), caught
    # Loud telemetry: a structured ``probe_planner_error`` JSON line.
    out = capsys.readouterr().out
    assert "probe_planner_error" in out, out


def test_closure_default_path_routes_through_engine(
    session_ref, monkeypatch,
) -> None:
    """Autofit plan FA-3: with no injected planner the closure makes ONE
    call into the central engine adapter (``_fit_plan_via_engine`` ->
    ``wiring.autofit_batch_plan``), preserving the current plan's
    effective token budget, and applies the returned plan."""
    captured: dict = {}
    engine_plan = BatchPlan.build(
        target_tokens=16, micro_batch=8, seq_len=4, accum_steps=1,
    )

    def spy(**kwargs):
        captured.update(kwargs)
        return engine_plan

    monkeypatch.setattr(grow_mod, "_fit_plan_via_engine", spy)
    monkeypatch.setattr(grow_mod.torch.cuda, "is_available", lambda: True)

    session = _FakeSession(
        train_loop=_FakeTrainLoop(accum_steps=1),
        train_corpus=_FakeCorpus(batch_size=4),
        val_corpus=_FakeCorpus(batch_size=4),
    )
    session.growth_controller._active_batch_plan = BatchPlan.build(
        target_tokens=16, micro_batch=4, seq_len=4, accum_steps=1,
    )
    session_ref["session"] = session

    closure = grow_mod._make_reprobe_closure(
        micro_batch_high=64,
        seq_len=4,
        device="cuda",  # not CPU, so the default engine path is selected
        perf_fast=True,
        optimizer_factory="FACTORY",
    )
    new_plan = closure(object())

    assert new_plan == engine_plan
    assert captured["perf_fast"] is True
    assert captured["optimizer_factory"] == "FACTORY"
    # Effective token budget preserved (FA-3 growth policy).
    assert captured["target_tokens"] == 16
    assert captured["micro_batch_high"] == 64
    assert session.growth_controller._active_batch_plan == engine_plan


def test_closure_engine_unfittable_keeps_previous_plan(
    session_ref, monkeypatch, capsys,
) -> None:
    """FA-4 meets OOM-safety: mid-campaign, an engine that cannot fit
    even micro_batch=1 on the grown net (RuntimeError) must NOT crash
    the run NOR escape into the controller -- the previous plan is
    kept, a warning + telemetry line are emitted."""

    def boom(**kwargs):
        raise RuntimeError("not even micro_batch=1 fits")

    monkeypatch.setattr(grow_mod, "_fit_plan_via_engine", boom)
    monkeypatch.setattr(grow_mod.torch.cuda, "is_available", lambda: True)

    pre_active = BatchPlan.build(
        target_tokens=16, micro_batch=4, seq_len=4, accum_steps=1,
    )
    session = _FakeSession(
        train_loop=_FakeTrainLoop(accum_steps=1),
        train_corpus=_FakeCorpus(batch_size=4),
        val_corpus=_FakeCorpus(batch_size=4),
    )
    session.growth_controller._active_batch_plan = pre_active
    session_ref["session"] = session

    closure = grow_mod._make_reprobe_closure(
        micro_batch_high=64,
        seq_len=4,
        device="cuda",
        optimizer_factory="FACTORY",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = closure(object())

    assert result is None
    assert session.growth_controller._active_batch_plan == pre_active
    assert any("no fitting plan" in str(w.message) for w in caught), caught
    out = capsys.readouterr().out
    assert "probe_planner_error" in out, out


def test_run_probe_with_timeout_converts_slow_probe_to_oom() -> None:
    """§10.b: a probe that overruns the wall-clock ceiling becomes a
    controlled OOM verdict (reason=probe_timeout), NOT a PlannerError."""
    import time

    def _slow_planner(net, micro_batch):
        del net, micro_batch
        time.sleep(0.5)
        return reprobe_mod.ProbeVerdict(
            kind=reprobe_mod.ProbeVerdictKind.FITS,
        )

    verdict, timed_out = grow_mod._run_probe_with_timeout(
        _slow_planner, object(), 8, timeout_s=0.05,
    )

    assert timed_out is True
    assert verdict.kind is reprobe_mod.ProbeVerdictKind.OOM
    assert verdict.reason == "probe_timeout"


def test_run_probe_with_timeout_passes_through_fast_probe() -> None:
    """A fast probe is returned verbatim with ``timed_out=False``."""
    def _fast_planner(net, micro_batch):
        del net, micro_batch
        return reprobe_mod.ProbeVerdict(
            kind=reprobe_mod.ProbeVerdictKind.FITS, peak_reserved_gb=1.0,
        )

    verdict, timed_out = grow_mod._run_probe_with_timeout(
        _fast_planner, object(), 8, timeout_s=30.0,
    )

    assert timed_out is False
    assert verdict.kind is reprobe_mod.ProbeVerdictKind.FITS
    assert verdict.peak_reserved_gb == 1.0


def test_run_probe_with_timeout_propagates_real_error() -> None:
    """A non-OOM planner error is NOT swallowed by the timeout wrapper --
    it propagates so ``_reprobe`` surfaces a loud PlannerError."""
    def _broken_planner(net, micro_batch):
        del net, micro_batch
        raise RuntimeError("planner bug")

    with pytest.raises(RuntimeError, match="planner bug"):
        grow_mod._run_probe_with_timeout(
            _broken_planner, object(), 8, timeout_s=30.0,
        )


def test_closure_emits_probe_telemetry_per_candidate(
    session_ref, capsys,
) -> None:
    """§10.b: every probed candidate emits a structured probe_telemetry
    line (verdict, micro_batch, reserved, allocated, elapsed)."""
    session = _FakeSession(
        train_loop=_FakeTrainLoop(accum_steps=1),
        train_corpus=_FakeCorpus(batch_size=4),
        val_corpus=_FakeCorpus(batch_size=4),
    )
    session.growth_controller._active_batch_plan = BatchPlan.build(
        target_tokens=16, micro_batch=4, seq_len=4, accum_steps=1,
    )
    session_ref["session"] = session

    closure = grow_mod._make_reprobe_closure(
        micro_batch_high=4,
        seq_len=4,
        device="cpu",
        planner=_FakePlanner(max_ok=4),
    )
    closure(object())

    lines = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if "probe_telemetry" in line
    ]
    # The docstring claims EVERY probed candidate emits a line; the binary
    # search over [1, 4] probes more than one candidate, so assert the
    # required keys on ALL of them, not just the first.
    assert len(lines) >= 2, lines
    for ev in lines:
        for key in (
            "micro_batch",
            "verdict",
            "peak_reserved_gb",
            "peak_allocated_gb",
            "elapsed_ms",
            "reason",
        ):
            assert key in ev, (key, ev)


def test_closure_firewall_swallows_apply_batch_plan_fault(
    session_ref, capsys,
) -> None:
    """§10.b firewall: an exception from the apply path (NOT a
    PlannerError) must NOT escape into the controller's swallowing
    except (which would false-roll-back the commit). The closure keeps
    the previous plan, emits reprobe_closure_error, and returns None."""

    class _RaisingCorpus(_FakeCorpus):
        def set_batch_size(self, n: int) -> None:
            raise RuntimeError("corpus rebuild race")

    pre_active = BatchPlan.build(
        target_tokens=16, micro_batch=4, seq_len=4, accum_steps=1,
    )
    session = _FakeSession(
        train_loop=_FakeTrainLoop(accum_steps=1),
        train_corpus=_RaisingCorpus(batch_size=4),
        val_corpus=_FakeCorpus(batch_size=4),
    )
    session.growth_controller._active_batch_plan = pre_active
    session_ref["session"] = session

    closure = grow_mod._make_reprobe_closure(
        micro_batch_high=8,
        seq_len=4,
        device="cpu",
        planner=_FakePlanner(max_ok=8),
    )

    # Must NOT raise (no escape into the controller).
    result = closure(object())

    assert result is None
    # Previous plan preserved (apply failed before the bookkeeping write).
    assert session.growth_controller._active_batch_plan == pre_active
    out = capsys.readouterr().out
    assert "reprobe_closure_error" in out, out


def test_closure_no_op_when_session_ref_empty() -> None:
    closure = grow_mod._make_reprobe_closure(
        micro_batch_high=8,
        seq_len=4,
        device="cpu",
        planner=_FakePlanner(max_ok=8),
    )
    assert closure(object()) is None


def test_closure_reprobe_end_to_end_matches_helper() -> None:
    plan = BatchPlan.build(
        target_tokens=64, micro_batch=4, seq_len=4, accum_steps=4,
    )
    expected = reprobe_mod.reprobe_max_batch(
        net=object(),
        current_plan=plan,
        planner=_FakePlanner(max_ok=8),
        micro_batch_high=64,
        seq_len=4,
    )
    assert expected is not None
    assert expected.micro_batch == 8
    assert expected.accum_steps == 2
    assert expected.effective_tokens == 64


def test_seed_initial_batch_plan_uses_campaign_target() -> None:
    session = _FakeSession(
        train_loop=_FakeTrainLoop(accum_steps=9),
        train_corpus=_FakeCorpus(batch_size=7),
        val_corpus=_FakeCorpus(batch_size=7),
    )

    plan = grow_mod._seed_initial_batch_plan(
        session=session,
        batch_size=16,
        seq_len=4,
    )

    assert plan.target_tokens_per_step == 64
    assert plan.micro_batch == 16
    assert plan.accum_steps == 1
    assert session.growth_controller._active_batch_plan == plan
    assert session.train_loop.accum_steps == 9
    assert session.train_corpus.batch_size == 7
    assert session.val_corpus.batch_size == 7


def test_current_batch_plan_prefers_controller_plan(session_ref) -> None:
    session = _FakeSession()
    plan = BatchPlan.build(
        target_tokens=128,
        micro_batch=32,
        seq_len=4,
        accum_steps=1,
    )
    session.growth_controller._active_batch_plan = plan
    session_ref["session"] = session

    assert grow_mod._current_batch_plan_or_default(
        net=object(), seq_len=4,
    ) == plan


def test_resume_batch_plan_overrides_initial_seed(monkeypatch) -> None:
    session = _FakeSession()
    seed = grow_mod._seed_initial_batch_plan(
        session=session,
        batch_size=32,
        seq_len=4,
    )
    resumed = BatchPlan.build(
        target_tokens=128,
        micro_batch=8,
        seq_len=4,
        accum_steps=4,
    )
    loaded = SimpleNamespace(
        snapshot=object(),
        recipe_call_count=0,
        detector_history=[],
        evaluator_call_count=0,
        warm_steps_done=0,
        round=0,
        growth_report={},
        batch_plan=resumed,
    )

    from evolutionai.orchestration import run_state

    monkeypatch.setattr(
        run_state.RunStateCheckpoint,
        "load",
        staticmethod(lambda path: loaded),
    )

    grow_mod._restore_run_state_checkpoint(session=session, path=object())

    assert seed != resumed
    assert session.growth_controller._active_batch_plan == resumed
    assert session.train_loop.accum_steps == 4
    assert session.train_corpus.batch_size == 8
    assert session.val_corpus.batch_size == 8


def test_restore_reinjects_growth_controller_counters(monkeypatch) -> None:
    """§10.b round-4 QA (C-1/C-2): the production restore path re-injects
    the growth controller's _round / _commits / _rollbacks / _final_loss
    so a resumed run continues from the paused round (and reports correct
    counters), NOT from round 0."""
    session = _FakeSession()
    loaded = SimpleNamespace(
        snapshot=object(),
        recipe_call_count=0,
        detector_history=[],
        evaluator_call_count=0,
        warm_steps_done=0,
        round=3,
        growth_report={
            "growth_commits": 2,
            "growth_rollbacks": 1,
            "final_loss": 0.5,
        },
        batch_plan=None,
    )

    from evolutionai.orchestration import run_state

    monkeypatch.setattr(
        run_state.RunStateCheckpoint,
        "load",
        staticmethod(lambda path: loaded),
    )

    grow_mod._restore_run_state_checkpoint(session=session, path=object())

    gc = session.growth_controller
    assert gc._round == 3
    assert gc._commits == 2
    assert gc._rollbacks == 1
    assert gc._final_loss == 0.5


def test_resume_none_batch_plan_keeps_initial_seed(monkeypatch) -> None:
    session = _FakeSession()
    seed = grow_mod._seed_initial_batch_plan(
        session=session,
        batch_size=32,
        seq_len=4,
    )
    loaded = SimpleNamespace(
        snapshot=object(),
        recipe_call_count=0,
        detector_history=[],
        evaluator_call_count=0,
        warm_steps_done=0,
        round=0,
        growth_report={},
        batch_plan=None,
    )

    from evolutionai.orchestration import run_state

    monkeypatch.setattr(
        run_state.RunStateCheckpoint,
        "load",
        staticmethod(lambda path: loaded),
    )

    grow_mod._restore_run_state_checkpoint(session=session, path=object())

    assert session.growth_controller._active_batch_plan == seed
    assert session.train_loop.accum_steps == 1


def test_sf_normuon_is_no_longer_blocked() -> None:
    """Phase-0 fix: the probe now builds the REAL optimizer (full-net,
    resident two-step), so sf_normuon is measured correctly and is NO
    LONGER blocked with exit 2. Without data files it falls through to the
    data-missing exit (3), proving it got PAST the old startup guard."""
    rc = grow_mod.main(["--optimizer", "sf_normuon", "--data", "/nonexistent"])
    assert rc != 2
    assert rc == 3
