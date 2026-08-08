"""Module-import contract tests: every Phase 0 stub module must be importable."""

from __future__ import annotations

import pkgutil
from pathlib import Path

import pytest
from evolutionai.serving import static as _static_module  # namespace package, no __file__

SERVING_STATIC_DIR = Path(next(iter(_static_module.__path__)))


def _import(name: str) -> None:
    __import__(name)


@pytest.mark.unit
def test_runtime_modules_importable() -> None:
    """All modules under ``evolutionai.runtime`` import cleanly."""
    for name in ("env", "precision", "memory", "compile", "device"):
        _import(f"evolutionai.runtime.{name}")


@pytest.mark.unit
def test_telemetry_modules_importable() -> None:
    """All modules under ``evolutionai.telemetry`` import cleanly."""
    for name in ("progress", "profiler", "trackio_sink"):
        _import(f"evolutionai.telemetry.{name}")


@pytest.mark.unit
@pytest.mark.parametrize(
    "axis",
    ["position", "attention", "ffn", "norm", "cross"],
)
def test_model_axes_modules_importable(axis: str) -> None:
    """Each ``model.axes.<axis>.*`` module imports without error."""
    package = __import__(f"evolutionai.model.axes.{axis}", fromlist=["*"])
    for _finder, name, _is_pkg in pkgutil.iter_modules(package.__path__):
        _import(f"evolutionai.model.axes.{axis}.{name}")
    assert package.__name__.startswith("evolutionai.model.axes.")


@pytest.mark.unit
def test_mutation_modules_importable() -> None:
    """``evolutionai.mutation`` and all subpackages import cleanly.

    Phase 9.5b removed the seven dead operators (``atom_swap``,
    ``micro``, ``duplicate``, ``depth_remove``, ``depth_explorer``,
    ``width_grow``, ``topology``); ``depth_add`` is the only
    surviving operator and backs the Lego / Insert-Lego paradigm
    (plan §A.1 + Phase 9a).
    """
    _import("evolutionai.mutation")
    for submodule in ("base", "catalog"):
        _import(f"evolutionai.mutation.{submodule}")
    _import("evolutionai.mutation.operators.depth_add")
    for init in ("function_preserving", "symmetry_break"):
        _import(f"evolutionai.mutation.init.{init}")
    for integ in ("asymmetric_optim", "frozen_warmup", "mask_ramp"):
        _import(f"evolutionai.mutation.integration.{integ}")


@pytest.mark.unit
def test_data_modules_importable() -> None:
    """All modules under ``evolutionai.data`` import cleanly."""
    for name in ("corpus", "buckets", "prefetch", "index", "tokenizer"):
        _import(f"evolutionai.data.{name}")


@pytest.mark.unit
def test_signals_modules_importable() -> None:
    """All modules under ``evolutionai.signals`` import cleanly."""
    for name in ("collector", "candidates", "diagnostics", "proxies"):
        _import(f"evolutionai.signals.{name}")


@pytest.mark.unit
def test_training_modules_importable() -> None:
    """All modules under ``evolutionai.training`` (incl. optim/schedule) import cleanly."""
    for name in ("loop", "evaluator", "grad_guard", "losses", "checkpoint"):
        _import(f"evolutionai.training.{name}")
    for name in ("factory", "state_transfer", "adamw", "normuon"):
        _import(f"evolutionai.training.optimizer.{name}")
    for name in ("wsd", "skyladder"):
        _import(f"evolutionai.training.schedule.{name}")


@pytest.mark.unit
def test_evolution_modules_importable() -> None:
    """All surviving modules under ``evolutionai.evolution`` import cleanly.

    Phase 9.5b removed the dead operator-stack modules
    (``apoptosis`` / ``arena_log`` / ``meta_predictor`` /
    ``probe`` / ``sampling`` / ``tournament`` / ``triage``) and
    the ``selection/`` directory (paired-CI / gates / scorer
    migrated to ``experiments/ab_harness/`` in Phase 9.5a, then
    the originals removed here). The remaining modules
    (``watchdog`` / ``lineage`` / ``detector``) feed Phase 10's
    ``GrowthController``.

    Note (plan section A.2, A.3 Phase 8): ``snapshot`` was migrated
    from ``evolutionai.evolution.snapshot`` to
    ``evolutionai.growth.snapshot`` in Phase 8.
    """
    for name in ("extrapolation", "plateau"):
        _import(f"evolutionai.evolution.detector.{name}")
    for name in ("lineage", "watchdog"):
        _import(f"evolutionai.growth.{name}")


@pytest.mark.unit
def test_growth_modules_importable() -> None:
    """All modules under ``evolutionai.growth`` import cleanly.

    The growth/ package is the post-Phase 7.5 home for the
    long-horizon evolutionary controller (plan section A.2, A.3
    Phase 8). Each module migrates in its own phase; only
    ``snapshot`` is shipped as of Phase 8.
    """
    for name in ("snapshot", "watchdog", "lineage"):
        _import(f"evolutionai.growth.{name}")


@pytest.mark.unit
def test_orchestration_modules_importable() -> None:
    """All modules under ``evolutionai.orchestration`` import cleanly.

    ``wiring`` is the composition root (Phase 11a wired);
    ``state_machine`` / ``run_state`` are the warm-grow-done
    engine and the resume-byte-exact checkpoint path.
    The Phase-0 ``growth_trainer`` stub was removed in 11a
    (the real ``GrowthController`` lives in
    ``evolutionai.growth.growth_controller``).
    """
    for name in ("wiring", "state_machine", "run_state"):
        _import(f"evolutionai.orchestration.{name}")


@pytest.mark.unit
def test_inference_modules_importable() -> None:
    """All modules under ``evolutionai.inference`` import cleanly."""
    for name in ("generate", "chat"):
        _import(f"evolutionai.inference.{name}")


@pytest.mark.unit
def test_serving_modules_importable() -> None:
    """All modules under ``evolutionai.serving`` (incl. routes) import cleanly."""
    for name in ("app", "tasks", "commands", "broadcaster"):
        _import(f"evolutionai.serving.{name}")
    for name in (
        "arena",
        "data",
        "inference",
        "lineage",
        "signals",
        "tokenizer",
        "train",
        "verify",
    ):
        _import(f"evolutionai.serving.routes.{name}")


@pytest.mark.unit
@pytest.mark.parametrize(
    "filename",
    ["index.html", "app.js", "style.css"],
)
def test_static_files_present(filename: str) -> None:
    """The serving static bundle (T8) ships index/app/style files."""
    target = SERVING_STATIC_DIR / filename
    assert target.is_file(), f"Static file missing: {target}"
    assert target.stat().st_size > 0, f"Static file is empty: {target}"
