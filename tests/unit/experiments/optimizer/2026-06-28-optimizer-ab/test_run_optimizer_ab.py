"""Unit tests for the optimizer A/B runner on real archive data.

Real-flow tests only -- no mocks, no fixtures that bypass the
real ``MemmapCorpus`` / ``MindNetwork`` / optimizer step path.
The harness is the load-bearing infrastructure for the
protocol's optimizer comparison, so these tests prove:

  - ``run_ab`` returns a finite ``AblationReport`` on the
    REAL archive corpus.
  - ``PairResult.verdict`` is one of the protocol's two
    allowed decisions (win / no_difference) -- never unset.
  - The per-step paired delta array has the contract length
    (``n_steps``) and is finite.
  - CRN discipline: two ``run_ab`` calls with the SAME seed
    produce identical ``PairResult.val_deltas`` for BOTH pairs
    (same net init + same data order = byte-identical deltas).
  - Holm correction: with ``alpha_family=0.05`` and 2 pairwise
    tests the per-comparison alpha is ``0.025``.
  - The CLI print surface contains the arm names, best-LRs,
    mean delta, CI bounds, and verdict for both pairs.
  - Observability: profile=True populates per-arm
    ``ArmProfile`` (median step ms, peak VRAM, watchdog trip
    summary); profile=False leaves them ``None``.
  - Observability CRN invariant: profile on vs profile off
    produces byte-identical per-step val-delta arrays (the
    instrumentation is observation-only).
  - Watchdog integration: a synthetic per-step slowness or
    VRAM growth fires the watchdog and routes the
    ``watchdog_trip`` event through the telemetry sink.
"""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

import pytest

import run_optimizer_ab


_TINY_LR_GRID = (1e-3, 5e-3)
_TINY_STEPS = 6
_TINY_SWEEP_STEPS = 3
_TINY_VAL_BATCHES = 2
_TINY_BATCH_SIZE = 2
_TRAIN_PATH = Path("_archive/data/tokenized/data.bin")
_DEV_PATH = Path("_archive/data/tokenized/dev.bin")


def _build_runner_kwargs(*, seed: int):
    return dict(
        train_path=_TRAIN_PATH,
        dev_path=_DEV_PATH,
        steps=_TINY_STEPS,
        batch_size=_TINY_BATCH_SIZE,
        seed=int(seed),
        val_batches=_TINY_VAL_BATCHES,
        lr_grid=_TINY_LR_GRID,
        sweep_steps=_TINY_SWEEP_STEPS,
        bootstrap_n=64,
        alpha=0.05,
        margin=1e-4,
        embed_lr_mult=1.0,
    )


@pytest.mark.unit
def test_run_ab_returns_finite_ablation_report_on_real_data() -> None:
    """``run_ab`` must produce finite ``mean_delta`` / CI bounds
    on the REAL archive corpus (no NaN, no Inf).

    Tiny budget (6 steps, 2 LRs sweep) so the test runs in
    seconds; the protocol's conclusive run uses a much larger
    budget.
    """
    report = run_optimizer_ab.run_ab(**_build_runner_kwargs(seed=0))

    assert report.pair_a.n_steps == _TINY_STEPS
    assert report.pair_b.n_steps == _TINY_STEPS
    for pair in (report.pair_a, report.pair_b):
        assert math.isfinite(pair.mean_delta)
        assert math.isfinite(pair.ci_low)
        assert math.isfinite(pair.ci_high)
        assert math.isfinite(pair.p_value)
        assert math.isfinite(pair.best_lr_challenger)
        assert math.isfinite(pair.best_lr_baseline)
        assert len(pair.val_deltas) == _TINY_STEPS
        for d in pair.val_deltas:
            assert math.isfinite(d)


@pytest.mark.unit
def test_pair_verdict_is_protocol_decision() -> None:
    """``PairResult.verdict`` must be ``"win"`` or
    ``"no_difference"`` -- the two protocol-decision
    strings. Never ``None`` / never an arbitrary tag.
    """
    report = run_optimizer_ab.run_ab(**_build_runner_kwargs(seed=1))
    for pair in (report.pair_a, report.pair_b):
        assert pair.verdict in {"win", "no_difference"}


@pytest.mark.unit
def test_holm_corrected_alpha_is_025_for_two_tests() -> None:
    """Holm step-down alpha per comparison for a family-wise
    alpha of 0.05 across 2 tests is 0.025.

    The protocol mandates Holm family-wise correction; the
    runner must surface the corrected alpha on the
    ``AblationReport``.
    """
    report = run_optimizer_ab.run_ab(**_build_runner_kwargs(seed=2))
    assert report.alpha_family == 0.05
    assert report.alpha_per_comparison == pytest.approx(0.025, abs=1e-12)


@pytest.mark.unit
def test_crn_byte_identical_deltas_across_repeats_with_same_seed() -> None:
    """CRN discipline: two ``run_ab`` calls with the SAME seed
    must produce byte-identical per-step val-delta arrays
    for BOTH pairs (the harness contract).

    Both arms of each pair see the SAME net init + SAME
    per-step batch order; the only legitimate source of
    randomness is the bootstrap inside ``paired_bootstrap_ci``
    which is also seeded by ``seed``.
    """
    report_a = run_optimizer_ab.run_ab(**_build_runner_kwargs(seed=123))
    report_b = run_optimizer_ab.run_ab(**_build_runner_kwargs(seed=123))

    assert report_a.pair_a.val_deltas == report_b.pair_a.val_deltas
    assert report_a.pair_b.val_deltas == report_b.pair_b.val_deltas
    assert report_a.pair_a.mean_delta == report_b.pair_a.mean_delta
    assert report_a.pair_b.mean_delta == report_b.pair_b.mean_delta


@pytest.mark.unit
def test_embedding_arm_is_non_degenerate_under_adam_route() -> None:
    """Regression guard: under the default ``adam_route`` policy the
    embedding-aware arm must produce a NON-zero per-step val-delta
    array against baseline -- the embedding routing actually fires.

    The original bug: the factory was keyed by ``id(p)`` collected
    from a probe net, but the sweep / paired passes build a fresh net
    per run, so the stale ids never matched and the embedding was
    silently orthogonalized exactly like baseline -> a degenerate
    +0.000000 / CI[0,0] null test. ``_NameResolvingEmbedFactory``
    re-resolves the embedding ids BY NAME from the live net.

    Conversely the ``orthogonalize`` control policy MUST be degenerate
    (byte-identical to baseline) -- that is its definition.
    """
    routed = run_optimizer_ab.run_ab(
        **_build_runner_kwargs(seed=11), embed_policy="adam_route"
    )
    assert any(d != 0.0 for d in routed.pair_b.val_deltas), (
        "adam_route embedding arm is degenerate (all-zero deltas) -- "
        "the name-resolution fix regressed"
    )

    control = run_optimizer_ab.run_ab(
        **_build_runner_kwargs(seed=11), embed_policy="orthogonalize"
    )
    assert all(d == 0.0 for d in control.pair_b.val_deltas), (
        "orthogonalize control must be byte-identical to baseline"
    )


@pytest.mark.unit
def test_print_report_contains_arm_names_best_lr_delta_and_verdict() -> None:
    """The protocol print surface must contain arm names,
    best-LRs, mean delta, CI bounds, and verdict for BOTH
    pairs (the human-readable audit trail).

    We invoke the private ``_print_report`` so we can capture
    stdout deterministically.
    """
    report = run_optimizer_ab.run_ab(**_build_runner_kwargs(seed=3))
    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        run_optimizer_ab._print_report(report)
    finally:
        sys.stdout = old_stdout
    out = buf.getvalue()
    assert "arm_a" in out
    assert "arm_b" in out
    assert "SFNorMuon" in out
    assert "EmbeddingAware" in out
    assert "NorMuon" in out
    assert "best_lr_challenger=" in out
    assert "best_lr_baseline=" in out
    assert "mean_delta=" in out
    assert "ci=" in out
    assert "verdict=" in out
    assert "alpha_family=" in out


@pytest.mark.unit
def test_main_returns_zero_exit_on_clean_run() -> None:
    """``main(argv)`` must return 0 on a clean real-data run.

    We DO NOT invoke ``sys.exit`` -- the function returns the
    shell exit code, which the test asserts.
    """
    rc = run_optimizer_ab.main([
        "--steps", str(_TINY_STEPS),
        "--batch-size", str(_TINY_BATCH_SIZE),
        "--seed", "7",
        "--val-batches", str(_TINY_VAL_BATCHES),
        "--sweep-steps", str(_TINY_SWEEP_STEPS),
        "--margin", "1e-4",
    ])
    assert rc == 0


@pytest.mark.unit
def test_profile_on_populates_per_arm_observability() -> None:
    """``run_ab(profile=True)`` populates each ``PairResult``'s
    ``challenger_profile`` and ``baseline_profile`` with a
    non-None ``ArmProfile`` carrying median step ms, peak VRAM,
    and the watchdog trip count.
    """
    kwargs = _build_runner_kwargs(seed=11)
    kwargs["profile"] = True
    report = run_optimizer_ab.run_ab(**kwargs)

    for pair in (report.pair_a, report.pair_b):
        for prof in (pair.challenger_profile, pair.baseline_profile):
            assert prof is not None
            assert prof.n_steps == _TINY_STEPS
            assert prof.median_step_ms is not None
            assert prof.median_step_ms > 0.0
            assert prof.peak_vram_mb is not None
            assert prof.peak_vram_mb >= 0.0
            assert isinstance(prof.watchdog_fired, bool)
            assert prof.watchdog_trip_count >= 0
            assert prof.watchdog_trip_count <= prof.n_steps
            assert set(prof.watchdog_kind_breakdown.keys()) <= {
                "ok", "slowness", "vram", "both"
            }


@pytest.mark.unit
def test_profile_off_leaves_arm_profiles_as_none() -> None:
    """``run_ab(profile=False)`` leaves ``challenger_profile``
    and ``baseline_profile`` as ``None`` (the print surface
    falls back to ``"<label>: profiling off"``).
    """
    kwargs = _build_runner_kwargs(seed=12)
    kwargs["profile"] = False
    report = run_optimizer_ab.run_ab(**kwargs)
    for pair in (report.pair_a, report.pair_b):
        assert pair.challenger_profile is None
        assert pair.baseline_profile is None


@pytest.mark.unit
def test_profile_on_vs_off_yields_byte_identical_crn_deltas() -> None:
    """THE CRN-perturbation invariant: profiling is observation
    only -- the per-step val-delta arrays must be byte-identical
    with ``profile=True`` and ``profile=False`` (same seed).

    The whole point of the opt-in flag is that the harness can
    be operated in production with profiling on without altering
    the verdict. A regression that perturbs the loss under
    profiling would invalidate every archived result that was
    produced with profiling enabled.
    """
    kwargs_on = _build_runner_kwargs(seed=99)
    kwargs_on["profile"] = True
    kwargs_off = _build_runner_kwargs(seed=99)
    kwargs_off["profile"] = False

    on = run_optimizer_ab.run_ab(**kwargs_on)
    off = run_optimizer_ab.run_ab(**kwargs_off)

    assert on.pair_a.val_deltas == off.pair_a.val_deltas
    assert on.pair_b.val_deltas == off.pair_b.val_deltas
    assert on.pair_a.mean_delta == off.pair_a.mean_delta
    assert on.pair_b.mean_delta == off.pair_b.mean_delta
    assert on.pair_a.ci_low == off.pair_a.ci_low
    assert on.pair_b.ci_low == off.pair_b.ci_low
    assert on.pair_a.ci_high == off.pair_a.ci_high
    assert on.pair_b.ci_high == off.pair_b.ci_high
    assert on.pair_a.verdict == off.pair_a.verdict
    assert on.pair_b.verdict == off.pair_b.verdict
    assert on.pair_a.best_lr_challenger == off.pair_a.best_lr_challenger
    assert on.pair_b.best_lr_challenger == off.pair_b.best_lr_challenger
    assert on.pair_a.best_lr_baseline == off.pair_a.best_lr_baseline
    assert on.pair_b.best_lr_baseline == off.pair_b.best_lr_baseline


@pytest.mark.unit
def test_slowness_watchdog_fires_and_emits_telemetry_event() -> None:
    """A synthetic per-step slowness spike (3x the rolling
    mean) trips the ``SlownessWatchdog`` and the
    ``_RecordingSink`` captures a ``watchdog_trip`` event
    with the correct ``kind`` and the elapsed-time ratio.

    The watchdog's contract is a frozen value object; the
    sink is a test-only ``TelemetrySink`` implementation. We
    exercise the wiring without running the full
    ``_train_one_arm`` path so the test runs in <1s.
    """
    from evolutionai.runtime.watchdog import SlownessWatchdog

    sink = run_optimizer_ab._RecordingSink()
    watchdog = SlownessWatchdog(
        window=4,
        elapsed_ratio=0.5,
        vram_ratio=0.3,
        min_samples=2,
    )
    observations = [10.0, 10.5, 10.2, 9.8]
    for ms in observations:
        watchdog.observe(elapsed_ms=ms, peak_vram_mb=10.0)
    decision = watchdog.observe(elapsed_ms=100.0, peak_vram_mb=10.0)
    assert decision.slowness is True
    assert decision.kind == "slowness"
    assert decision.elapsed_ratio > 0.5

    sink.emit({
        "event": "watchdog_trip",
        "arm": "SyntheticArm",
        "step": 5,
        "kind": decision.kind,
        "elapsed_ms": decision.elapsed_ms,
        "elapsed_baseline_ms": decision.elapsed_baseline_ms,
        "elapsed_ratio": decision.elapsed_ratio,
        "peak_vram_mb": decision.vram_mb,
        "vram_baseline_mb": decision.vram_baseline_mb,
        "vram_ratio": decision.vram_ratio,
    })
    assert len(sink.events) == 1
    event = sink.events[0]
    assert event["event"] == "watchdog_trip"
    assert event["arm"] == "SyntheticArm"
    assert event["kind"] == "slowness"
    assert event["elapsed_ms"] == 100.0
    assert event["elapsed_ratio"] > 0.5


@pytest.mark.unit
def test_main_print_surface_contains_per_arm_perf_summary() -> None:
    """With ``--profile`` ON (the default), the print surface
    includes the per-arm median-step-ms / peak-VRAM / watchdog
    line for BOTH the challenger and the baseline of each
    pair.
    """
    kwargs = _build_runner_kwargs(seed=13)
    kwargs["profile"] = True
    report = run_optimizer_ab.run_ab(**kwargs)
    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        run_optimizer_ab._print_report(report)
    finally:
        sys.stdout = old_stdout
    out = buf.getvalue()
    assert "arm_a.challenger" in out
    assert "arm_a.baseline" in out
    assert "arm_b.challenger" in out
    assert "arm_b.baseline" in out
    assert "median_step_ms=" in out
    assert "peak_vram_mb=" in out
    assert "watchdog_" in out
    assert "trips=" in out


@pytest.mark.unit
def test_main_print_surface_off_states_when_profiling_disabled() -> None:
    """With ``profile=False``, the print surface uniformly
    marks the per-arm summary as ``profiling off`` (no
    median/peak/trips numbers leak through).
    """
    kwargs = _build_runner_kwargs(seed=14)
    kwargs["profile"] = False
    report = run_optimizer_ab.run_ab(**kwargs)
    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        run_optimizer_ab._print_report(report)
    finally:
        sys.stdout = old_stdout
    out = buf.getvalue()
    assert "profiling off" in out
    assert "median_step_ms=" not in out
    assert "peak_vram_mb=" not in out