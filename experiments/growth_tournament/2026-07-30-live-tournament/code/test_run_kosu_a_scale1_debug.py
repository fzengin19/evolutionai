"""Acceptance tests for the scale_1 gate-debug run script
(``run_kosu_a_scale1_debug.py``).

These tests pin the SPEC's intent without touching the production
detector / rollback-gate paths -- the SPEC explicitly forbids
overriding either of those for this run (they are the very
mechanisms this run is meant to observe). All tests are CPU-fast,
Tier 1, and require no GPU / corpus.

Each test names the single edit that turns it red in a comment.
"""
from __future__ import annotations

import dataclasses
import sys
import types
from pathlib import Path

# ---------------------------------------------------------------------------
# ``run_kosu_a`` (the module our SUT imports from) does
# ``import torch`` at module load. None of the tests in this file
# actually exercise any torch-dependent path: they only read
# ``RUN_A_SPEC`` / ``SCALE1_DEBUG_SPEC`` (frozen dataclass instances
# with no torch in their values), invoke ``_parse_args`` (pure
# argparse), or call ``main()`` with a monkeypatched ``KosuADriver``
# stub whose ``.run()`` returns a fixed dict. So on a CPU-only
# worker without a torch install we stub the parts of torch the
# import-time transitive closure reaches -- this keeps the suite
# runnable there, exactly the SPEC's "no GPU/corpus touched" intent.
#
# CRITICAL: this stubbing MUST be guarded. On a host where a real
# torch is installed (e.g. the real dev/CI host that this directory's
# other tests assume -- see ``conftest.py``'s autouse fixtures, which
# do a fresh ``import torch`` per test for RNG isolation and VRAM
# reclamation), the previous unconditional ``sys.modules["torch"] =
# _torch`` assignment clobbered the already-loaded real torch with
# a bare-stub whose ``manual_seed``/``cuda.is_available``/etc. are
# no-ops. That silently defeated the sibling tests' RNG-isolation
# guarantee (``torch.manual_seed(0)`` became a no-op) and their
# VRAM-OOM-reclamation guarantee (``torch.cuda.is_available()``
# became ``False``, so ``empty_cache``/``synchronize`` never ran),
# for the rest of the pytest session, because pytest collects
# (imports) every test module before any test runs. The guard
# below -- "try the real import first; only stub on ImportError" --
# fixes this: a real torch import leaves ``sys.modules`` untouched,
# and a missing-torch import still gets the CPU-only stubs it needs.
# ---------------------------------------------------------------------------
try:
    import torch as _real_torch  # noqa: F401
    # Real torch is available -- do NOT install stubs. Importing
    # ``run_kosu_a`` below will use the real torch in its module
    # body, exactly as it would in any sibling test file in this
    # directory, and the rest of this test file (which only reads
    # dataclass values, parses args, and monkeypatches ``KosuADriver``)
    # never reaches any torch-dependent path.
except ImportError:
    class _DummyTorchModule:
        """Bare stand-in: never instantiated, never called by the tests
        in this file (only by import-time class-body evaluations)."""

    _torch = types.ModuleType("torch")
    _torch.Tensor = object
    _torch.float32 = "float32"
    _torch.float16 = "float16"
    _torch.bfloat16 = "bfloat16"
    _torch.int64 = "int64"
    _torch.int32 = "int32"
    _torch.long = "long"
    _torch.float = "float"
    _torch.bool = "bool"
    _torch.no_grad = lambda: type(
        "_ng", (), {
            "__enter__": lambda self: None,
            "__exit__": lambda self, *a: None,
        },
    )()
    _torch.tensor = lambda *a, **k: None
    _torch.zeros = lambda *a, **k: None
    _torch.ones = lambda *a, **k: None
    _torch.full = lambda *a, **k: None
    _torch.arange = lambda *a, **k: None
    _torch.stack = lambda *a, **k: None
    _torch.cat = lambda *a, **k: None
    _torch.sum = lambda *a, **k: None
    _torch.mean = lambda *a, **k: None
    _torch.manual_seed = lambda *a, **k: None
    _torch.softmax = lambda *a, **k: None
    _torch.device = lambda *a, **k: None
    _torch.dtype = lambda *a, **k: None
    sys.modules["torch"] = _torch

    _torch_nn = types.ModuleType("torch.nn")
    _torch_nn.Module = _DummyTorchModule
    _torch_nn.Parameter = _DummyTorchModule
    _torch_nn.Linear = _DummyTorchModule
    _torch_nn.Embedding = _DummyTorchModule
    _torch_nn.ModuleList = _DummyTorchModule
    _torch_nn.ModuleDict = _DummyTorchModule
    _torch_nn.functional = types.ModuleType("torch.nn.functional")
    sys.modules["torch.nn"] = _torch_nn
    sys.modules["torch.nn.functional"] = _torch_nn.functional
    _torch.nn = _torch_nn

    _torch_cuda = types.ModuleType("torch.cuda")
    _torch_cuda.is_available = lambda: False
    _torch_cuda.manual_seed_all = lambda *a, **k: None
    _torch_cuda.empty_cache = lambda: None
    _torch_cuda.synchronize = lambda: None
    sys.modules["torch.cuda"] = _torch_cuda
    _torch.cuda = _torch_cuda

    _torch_optim = types.ModuleType("torch.optim")
    _torch_optim.Optimizer = _DummyTorchModule
    _torch_optim.AdamW = _DummyTorchModule
    _torch_optim.SGD = _DummyTorchModule
    sys.modules["torch.optim"] = _torch_optim
    _torch.optim = _torch_optim

    _torch_utils = types.ModuleType("torch.utils")
    _torch_utils_data = types.ModuleType("torch.utils.data")
    _torch_utils_data.DataLoader = _DummyTorchModule
    _torch_utils_data.Dataset = _DummyTorchModule
    _torch_utils_data.TensorDataset = _DummyTorchModule
    sys.modules["torch.utils"] = _torch_utils
    sys.modules["torch.utils.data"] = _torch_utils_data
    _torch.utils = _torch_utils

    _torch_dist = types.ModuleType("torch.distributed")
    _torch_dist.is_available = lambda: False
    _torch_dist.is_initialized = lambda: False
    _torch_dist.init_process_group = lambda *a, **k: None
    sys.modules["torch.distributed"] = _torch_dist
    _torch.distributed = _torch_dist

import pytest  # noqa: E402

# Module path bootstrap -- mirrors test_run_kosu_a.py:35-42 and
# test_relative_slowdown_detector_nonfinite.py. The new script lives
# in the same ``code/`` directory as its sibling tests.
_THIS = Path(__file__).resolve().parent
_REPO = _THIS.parents[3]
for _p in (str(_REPO), str(_THIS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_kosu_a  # noqa: E402
import run_kosu_a_scale1_debug  # noqa: E402
from run_kosu_a import RUN_A_SPEC  # noqa: E402
from run_kosu_a_scale1_debug import (  # noqa: E402
    SCALE1_DEBUG_SPEC,
    _parse_args,
    main,
)


# Fields the SPEC §1 explicitly documents as the ONLY differences
# between SCALE1_DEBUG_SPEC and RUN_A_SPEC. Computed once and
# re-asserted by T3 (the documented-difference set) and T4 (the
# inherited-not-overridden set).
# ``debug_ckpt_round_interval`` was added by the Faz 6 SPEC for
# intermediate checkpoints (default 0 on RUN_A_SPEC; 10 here so the
# stuck-gate window is sampled every 10 rounds).
_DOCUMENTED_OVERRIDES = frozenset({
    "base_scale",
    "base_n_legos",
    "base_inner_layers",
    "base_device",
    "base_autofit",
    "growth_events",
    "total_ceiling_seconds",
    "train_steps_per_round",
    "max_rounds_cap",
    "debug_ckpt_round_interval",
})


def _changed_fields(left: object, right: object) -> set[str]:
    """Return the set of field names whose values differ between two
    dataclass instances.

    Works for any two dataclasses of the same type -- the SPEC tests
    pin both directions (``SCALE1_DEBUG_SPEC`` vs ``RUN_A_SPEC``) so
    the helper is written to be agnostic about which side is
    ``left`` / ``right``.
    """
    changed: set[str] = set()
    for field in dataclasses.fields(left):
        if getattr(left, field.name) != getattr(right, field.name):
            changed.add(field.name)
    return changed


def _override_kwargs_in_scale1_spec_construction() -> set[str]:
    """Return the set of field names passed as kwargs to the
    ``dataclasses.replace`` call that builds ``SCALE1_DEBUG_SPEC``.

    Implemented by parsing the source of
    ``run_kosu_a_scale1_debug.py`` and pulling out every
    ``name=value`` line inside the SCALE1_DEBUG_SPEC construction.
    This is intentionally source-level (not a runtime inspection):
    it answers the SPEC's "did you add a new override without
    updating the documented set?" question by reading exactly what
    the author wrote, not by re-deriving the spec from
    dataclasses.fields (which would conflate runtime overrides
    with the dataclass's own field list).
    """
    import ast

    src = Path(run_kosu_a_scale1_debug.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "SCALE1_DEBUG_SPEC"
        ):
            assert isinstance(node.value, ast.Call), (
                f"T3 helper: SCALE1_DEBUG_SPEC must be a "
                f"dataclasses.replace(...) call; got {type(node.value).__name__}"
            )
            kwargs: set[str] = set()
            for kw in node.value.keywords:
                kwargs.add(kw.arg)
            return kwargs
    raise AssertionError(
        "T3 helper: could not find SCALE1_DEBUG_SPEC = ... assignment in "
        f"{run_kosu_a_scale1_debug.__file__!r}"
    )


# ===========================================================================
# T1: ``growth_events == 2``, NOT 1.
# Why 2 and not 1: the round loop's ``stop_flag`` is checked at the
# TOP of every iteration -- with ``growth_events=1`` the loop exits
# the SAME iteration the first Lego commits, before any post-commit
# round runs. ``growth_events=2`` keeps the loop alive after the
# first commit so post-commit gate-diagnostic rows are written.
#
# Must fail when: ``growth_events`` is set to ``1`` in the spec.
# ===========================================================================
def test_t1_growth_events_is_two_not_one() -> None:
    """T1 -- SCALE1_DEBUG_SPEC requests TWO growth events, not one.

    See SPEC §1 stop_flag reasoning -- with ``growth_events=1`` the
    round loop would exit before any post-commit diagnostic row is
    written, defeating the purpose of this run.
    """
    assert SCALE1_DEBUG_SPEC.growth_events == 2, (
        f"T1: SCALE1_DEBUG_SPEC.growth_events must be 2 (keeps the "
        f"round loop alive after the first commit so post-commit "
        f"gate-diagnostic rows land); got {SCALE1_DEBUG_SPEC.growth_events}"
    )


# ===========================================================================
# T2: rollback thresholds are UNCHANGED from RUN_A_SPEC.
# The rollback gate (``regression_rollback_enabled``,
# ``regression_margin``, ``val_regression_eps``) is a SEPARATELY-WIRED
# mechanism from the natural trigger; relaxing it (as the no-growth /
# forced-growth dry-run siblings do for their own reasons) would
# defeat the observational purpose of this run.
#
# Must fail when: any of the three fields is hardcoded to a
# permissive value (``1e9``-style) in the spec constant.
# ===========================================================================
def test_t2_rollback_thresholds_inherited_from_run_a_spec() -> None:
    """T2 -- the post-integration rollback gate keeps RUN_A_SPEC's
    own production values: ``regression_margin=0.002``,
    ``val_regression_eps=1.0``, ``regression_rollback_enabled=True``.
    """
    assert SCALE1_DEBUG_SPEC.regression_margin == RUN_A_SPEC.regression_margin, (
        f"T2: regression_margin must inherit RUN_A_SPEC's "
        f"{RUN_A_SPEC.regression_margin}; got "
        f"{SCALE1_DEBUG_SPEC.regression_margin}"
    )
    assert SCALE1_DEBUG_SPEC.val_regression_eps == RUN_A_SPEC.val_regression_eps, (
        f"T2: val_regression_eps must inherit RUN_A_SPEC's "
        f"{RUN_A_SPEC.val_regression_eps}; got "
        f"{SCALE1_DEBUG_SPEC.val_regression_eps}"
    )
    assert (
        SCALE1_DEBUG_SPEC.regression_rollback_enabled
        == RUN_A_SPEC.regression_rollback_enabled
    ), (
        f"T2: regression_rollback_enabled must inherit RUN_A_SPEC's "
        f"{RUN_A_SPEC.regression_rollback_enabled}; got "
        f"{SCALE1_DEBUG_SPEC.regression_rollback_enabled}"
    )


# ===========================================================================
# T3: only the documented fields are listed as overrides on
# ``SCALE1_DEBUG_SPEC``. Catches silent scope creep in EITHER
# direction (a future contributor quietly adding
# ``base_tokens_target=40_000_000`` OR quietly dropping one of the
# explicit overrides from the dataclasses.replace call).
#
# IMPORTANT: this test compares the OVERRIDE SET (the kwargs listed
# in the ``dataclasses.replace`` call) to the documented set, NOT
# the DIFF SET (the fields whose values actually differ from
# RUN_A_SPEC). Several documented overrides (``base_inner_layers``,
# ``base_device``, ``base_autofit``, ``train_steps_per_round``,
# ``max_rounds_cap``) happen to match RUN_A_SPEC's defaults, so
# they do not contribute to the diff -- but they ARE listed in the
# ``dataclasses.replace`` call on purpose, following the sibling
# script ``run_kosu_a_control.py``'s
# ``CONTROL_SPEC``-explicitly-listing convention (so a reader does
# not have to cross-reference ``RUN_A_SPEC`` to know this is a
# real-GPU / autofit-enabled / inner-layer-8 seam). The test that
# catches silent scope creep MUST therefore compare against the
# override set, not the diff set.
#
# Must fail when: any field in the override set changes without
# updating _DOCUMENTED_OVERRIDES. Adding a new override (e.g.
# ``base_tokens_target``) without updating the documented set is the
# silent-scope-creep failure mode this test exists to catch.
# ===========================================================================
def test_t3_only_documented_fields_overridden_on_run_a_spec() -> None:
    """T3 -- the set of fields explicitly listed as kwargs in
    SCALE1_DEBUG_SPEC's ``dataclasses.replace`` call is EXACTLY the
    documented set. No silent additions, no silent omissions.
    """
    actual = _override_kwargs_in_scale1_spec_construction()
    assert actual == _DOCUMENTED_OVERRIDES, (
        f"T3: SCALE1_DEBUG_SPEC must be built with exactly the "
        f"documented overrides {sorted(_DOCUMENTED_OVERRIDES)}; got "
        f"{sorted(actual)}. Either an override was added without "
        f"updating the documented set (silent scope creep), or one "
        f"was dropped without removing it from the documented set."
    )
    # Belt-and-suspenders: every field that ACTUALLY changes the
    # value must be listed in the documented overrides (catches a
    # hypothetical case where someone lists the override but with a
    # value equal to the default -- that override is then a no-op
    # and the documented set is misleading).
    actual_diff = _changed_fields(SCALE1_DEBUG_SPEC, RUN_A_SPEC)
    assert actual_diff <= _DOCUMENTED_OVERRIDES, (
        f"T3: every field that actually changes value must be in "
        f"the documented overrides; got a real change in "
        f"{sorted(actual_diff - _DOCUMENTED_OVERRIDES)} which is not "
        f"in the documented set {sorted(_DOCUMENTED_OVERRIDES)}."
    )


# ===========================================================================
# T4: ``base_tokens_target`` / ``base_phase_ceiling_seconds`` /
# ``base_micro_batch`` are INHERITED, not overridden.
# Redundant with T3's set check but pins the specific HIGH finding
# this SPEC fixes: shrinking the base budget to make the debug run
# finish sooner would invalidate the comparison against the
# production-stuck-gate observation.
#
# Must fail when: any of those three fields is reintroduced as an
# override (e.g. ``base_tokens_target=40_000_000``).
# ===========================================================================
def test_t4_base_budget_inherited_not_overridden() -> None:
    """T4 -- the base-phase budget inherits RUN_A_SPEC's own values
    (``base_tokens_target=150_000_000``, ``base_phase_ceiling_seconds``
    =4h, ``base_micro_batch=64``). Shrinking any of these would
    invalidate the comparison against the production-stuck-gate run.
    """
    assert (
        SCALE1_DEBUG_SPEC.base_tokens_target == RUN_A_SPEC.base_tokens_target
    ), (
        f"T4: base_tokens_target must inherit RUN_A_SPEC's "
        f"{RUN_A_SPEC.base_tokens_target}; got "
        f"{SCALE1_DEBUG_SPEC.base_tokens_target} -- shrinking the base "
        f"budget to make the debug run finish sooner would invalidate "
        f"the comparison against the production-stuck-gate observation"
    )
    assert (
        SCALE1_DEBUG_SPEC.base_phase_ceiling_seconds
        == RUN_A_SPEC.base_phase_ceiling_seconds
    ), (
        f"T4: base_phase_ceiling_seconds must inherit RUN_A_SPEC's "
        f"{RUN_A_SPEC.base_phase_ceiling_seconds}; got "
        f"{SCALE1_DEBUG_SPEC.base_phase_ceiling_seconds}"
    )
    assert (
        SCALE1_DEBUG_SPEC.base_micro_batch == RUN_A_SPEC.base_micro_batch
    ), (
        f"T4: base_micro_batch must inherit RUN_A_SPEC's "
        f"{RUN_A_SPEC.base_micro_batch}; got "
        f"{SCALE1_DEBUG_SPEC.base_micro_batch}"
    )


# ===========================================================================
# T5: ``main()`` never asserts a specific ``commits`` / ``status`` value.
# This run may legitimately end with ``commits == 0`` (natural
# saturation might never fire within the ceiling) or with one docked
# gate that never opens a path to a second commit; either outcome is
# observational data, NOT a pass/fail condition. The sibling scripts'
# ``if commits < 1: return 1`` blocks must NOT be re-applied here.
#
# Test: monkeypatch ``KosuADriver`` to a stub whose ``.run()``
# returns ``commits=0``, call ``main()``, and assert it returns 0.
#
# Must fail when: an ``if commits < 1: return 1`` block is copied
# from the sibling scripts into this run's ``main()``.
# ===========================================================================
def test_t5_main_returns_zero_for_zero_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """T5 -- ``main()`` returns 0 even when the driver reports
    ``commits=0``. The script must not assert a specific
    ``commits``/``status`` value.
    """
    # A stub whose ``.run()`` returns ``commits=0`` -- the
    # observational "natural saturation never fired" outcome.
    # Implemented as a class so the call site
    # ``KosuADriver(run_dir=..., spec=SCALE1_DEBUG_SPEC, device="cuda")``
    # behaves like a normal constructor invocation: return an
    # instance, then call ``.run()`` on it. The stub captures the
    # constructor kwargs so the test can assert the script still
    # forwards the CLI args correctly.
    captured: dict[str, object] = {}

    class _StubDriver:
        def __init__(self, *, run_dir, spec, device):
            captured["run_dir"] = run_dir
            captured["spec"] = spec
            captured["device"] = device

        def run(self) -> dict[str, object]:
            return {
                "status": "round_ceiling",
                "commits": 0,
                "rollbacks": 0,
                "docked_legos": 0,
                "event_records": 0,
            }

    monkeypatch.setattr(run_kosu_a_scale1_debug, "KosuADriver", _StubDriver)

    rc = main(["--run-dir", str(tmp_path)])
    assert rc == 0, (
        f"T5: main() must return 0 whenever driver.run() returns "
        f"without raising, even when commits=0 (the natural outcome "
        f"this debug run is designed to OBSERVE). Got rc={rc}. "
        f"Likely cause: an `if commits < 1: return 1` block was copied "
        f"from a sibling Faz 6 dry-run script into main()."
    )
    # The CLI args were forwarded to the driver constructor (sanity
    # check that the stub actually exercised the main() call site).
    assert captured["run_dir"] == tmp_path
    assert captured["spec"] is SCALE1_DEBUG_SPEC
    assert captured["device"] == "cuda"
    # The JSON record was printed (sanity check that main() reached
    # its tail, not just an early-return path).
    captured_stdout = capsys.readouterr().out
    assert '"commits": 0' in captured_stdout, (
        f"T5: main() must print the JSON record (so the run-script "
        f"user sees the result on stdout); got stdout={captured_stdout!r}"
    )


# ===========================================================================
# T6: ``_parse_args`` accepts only ``--run-dir``.
# Argparse's required-arg behavior: passing no args raises
# ``SystemExit``; passing ``--run-dir <path>`` succeeds and stores
# the path on the namespace.
#
# Must fail when: ``--run-dir`` is made optional, OR an extra
# required flag is added to the parser.
# ===========================================================================
def test_t6_parse_args_requires_run_dir(tmp_path: Path) -> None:
    """T6 -- ``_parse_args`` accepts exactly ``--run-dir`` and nothing
    else; calling with no args raises ``SystemExit`` (argparse's
    required-arg behavior); calling with ``--run-dir <path>`` stores
    the path on the namespace.
    """
    # Required-arg path: argparse calls ``sys.exit(2)`` on a missing
    # required flag, which surfaces as ``SystemExit`` to the caller.
    with pytest.raises(SystemExit):
        _parse_args([])

    # Happy path: ``--run-dir`` is the only flag, and its value is
    # stored on the namespace as a ``Path``.
    ns = _parse_args(["--run-dir", str(tmp_path)])
    assert ns.run_dir == tmp_path, (
        f"T6: --run-dir must be stored on the namespace as a Path; "
        f"got {ns.run_dir!r} (type {type(ns.run_dir).__name__})"
    )


# ===========================================================================
# T3-reinforcement: a SPEC-implied sanity check that the bare
# ``KosuADriver`` (no subclass) is used, and that the script does not
# shadow it with a stub. This is implicit in T5 (the stub it patches
# IN is ``run_kosu_a_scale1_debug.KosuADriver``, which must be the
# SAME class that the script imports from ``run_kosu_a``). A
# regression that introduces a local ``KosuADriver`` subclass in
# ``run_kosu_a_scale1_debug.py`` would break the SPEC's
# "no KosuADriver subclass is needed" claim, even though T1-T6 would
# still pass individually.
# ===========================================================================
def test_script_uses_bare_kosu_a_driver_not_a_subclass() -> None:
    """T-implicit -- the script's ``KosuADriver`` symbol IS the bare
    ``run_kosu_a.KosuADriver`` class, not a local subclass. The SPEC
    states "no ``KosuADriver`` subclass is needed"; this test pins
    that property.
    """
    assert run_kosu_a_scale1_debug.KosuADriver is run_kosu_a.KosuADriver, (
        f"SCALE1_DEBUG_SPEC script must import the bare KosuADriver "
        f"from run_kosu_a (the SPEC explicitly says no subclass is "
        f"needed); got {run_kosu_a_scale1_debug.KosuADriver!r} vs "
        f"{run_kosu_a.KosuADriver!r}"
    )
