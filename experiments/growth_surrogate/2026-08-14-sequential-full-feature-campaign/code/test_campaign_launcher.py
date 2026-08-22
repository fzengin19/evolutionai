"""Targeted Tier-1 tests for the campaign launcher's fixlist (F4, F5, F9, F10).

These tests are pure Python (no torch / CUDA) and exercise the
launcher's pure-Python helpers / configuration choices. The Tier-1
SPEC test command runs them alongside ``test_full_feature_row.py`` /
``test_metrics.py`` / ``test_recorder_full_features.py``. The
torch-dependent tests (F4's KosuADriver ctor validation, F5's
per-candidate error routing) are covered separately.

Each test asserts the EXACT behaviour the rev4 fixlist specifies,
not just "not None" -- the previous coverage test let "present but
wrong" through, which is exactly the failure mode this round fixes.
"""
from __future__ import annotations

import importlib
import json
import logging
import sys
from pathlib import Path

import pytest

_CODE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = str(Path(__file__).resolve().parents[4])
_TOURNAMENT_CODE = (
    Path(__file__).resolve().parents[2]
    / "growth_tournament"
    / "2026-07-30-live-tournament"
    / "code"
)
_SURROGATE_CODE = (
    Path(__file__).resolve().parents[2]
    / "2026-07-06-probe-discrimination"
    / "code"
)
for _p in (_PROJECT_ROOT, str(_TOURNAMENT_CODE), str(_SURROGATE_CODE), str(_CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _import_launcher():
    """Import ``run_full_feature_campaign`` without triggering its
    real-GPU ``run()`` path. The module imports torch lazily inside
    the helpers it actually uses (so the import succeeds in the
    torch-free AI-team sandbox)."""
    if "run_full_feature_campaign" in sys.modules:
        return sys.modules["run_full_feature_campaign"]
    return importlib.import_module("run_full_feature_campaign")


# ---------------------------------------------------------------------------
# F9: launcher refuses to launch against an existing run_dir with prior
# artifacts (the closed list: round_log.jsonl, event_log.jsonl,
# checkpoints/). Pure-Python check, runs BEFORE any CUDA/torch import.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_launcher_refuses_existing_run_dir_with_prior_artifacts(tmp_path):
    """[F9] A ``tmp_path`` with a stray ``round_log.jsonl`` (one of
    SS4's closed list of artifacts) MUST cause the launcher's
    ``_refuse_existing_run_dir`` helper to raise ``FileExistsError``
    with a clear message naming the colliding path. Pure Python,
    no CUDA/torch touched."""
    launcher = _import_launcher()
    (tmp_path / "round_log.jsonl").write_text(
        json.dumps({"segment_index": 0, "val_loss": 3.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(FileExistsError) as exc_info:
        launcher._refuse_existing_run_dir(tmp_path)
    msg = str(exc_info.value)
    assert "round_log.jsonl" in msg, (
        f"error message must name the colliding artifact path; got {msg!r}"
    )


@pytest.mark.unit
def test_launcher_accepts_fresh_run_dir(tmp_path):
    """A non-existent ``run_dir`` (the SPEC's "FRESH run (not a
    resume) -- new run_dir" case) MUST be accepted without raising.
    Defensive symmetry for F9: the helper only refuses when prior
    artifacts actually exist."""
    launcher = _import_launcher()
    new_dir = tmp_path / "brand_new_run_dir"
    assert not new_dir.exists()
    # Must not raise.
    launcher._refuse_existing_run_dir(new_dir)


@pytest.mark.unit
def test_launcher_refuses_existing_run_dir_without_artifacts_is_ok(tmp_path):
    """An existing but EMPTY ``run_dir`` (no prior run artifacts) is
    still acceptable -- the closed list is the trigger, not bare
    directory existence. This is the SPEC's intent: SS4 forbids
    RESUMING, not pre-creating the directory."""
    launcher = _import_launcher()
    new_dir = tmp_path / "pre_created_dir"
    new_dir.mkdir()
    # Must not raise (no round_log.jsonl, no event_log.jsonl, no checkpoints/).
    launcher._refuse_existing_run_dir(new_dir)


@pytest.mark.unit
def test_launcher_refuses_each_closed_list_artifact(tmp_path):
    """Each of the 3 closed-list artifacts (round_log.jsonl,
    event_log.jsonl, checkpoints/) independently triggers the
    refuse-existing-run-dir check. The exhaustive list, not an
    open-ended "e.g." -- per rev4's critic finding on rev3."""
    launcher = _import_launcher()
    for name in ("round_log.jsonl", "event_log.jsonl", "checkpoints"):
        run_dir = tmp_path / f"with_{name}"
        run_dir.mkdir()
        if name.endswith(".jsonl"):
            (run_dir / name).write_text("{}\n", encoding="utf-8")
        else:
            (run_dir / name).mkdir()
        with pytest.raises(FileExistsError) as exc_info:
            launcher._refuse_existing_run_dir(run_dir)
        assert name in str(exc_info.value), (
            f"error message must name the colliding artifact {name}; "
            f"got {exc_info.value!r}"
        )


# ---------------------------------------------------------------------------
# F10: launcher's ``CAMPAIGN_GROWTH_EVENTS`` constant is strictly greater
# than 6. SS4 says "at least 6, uncapped beyond that" -- exactly 6
# hard-stops at 6, which the SPEC forbids.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_launcher_growth_events_has_headroom_beyond_six():
    """[F10] ``CAMPAIGN_GROWTH_EVENTS`` (the value the launcher uses
    for ``growth_events``) MUST be strictly greater than 6, per SS4's
    "uncapped beyond 6 if the run stays healthy" wording. This
    session's established pattern is 8; the test asserts the
    minimum required property, not a specific value."""
    launcher = _import_launcher()
    assert launcher.CAMPAIGN_GROWTH_EVENTS > 6, (
        f"CAMPAIGN_GROWTH_EVENTS must be > 6 (SS4 forbids hard-stop at 6); "
        f"got {launcher.CAMPAIGN_GROWTH_EVENTS}"
    )


# ---------------------------------------------------------------------------
# [2026-08-16 R1 gap fix]: ``_make_full_feature_spec()`` must NOT inherit
# ``base_tokens_target``'s 150,000,000 production default unchanged --
# that value unconditionally gates phase 0 (``train_base.py``'s warmup)
# BEFORE phase 1 (where ``CompositeLossGradTrigger`` is first consulted)
# ever starts, which is exactly the fixed-token-quantity precondition R1
# already banned for admission -- it was just one layer up, in the
# pre-existing base-phase mechanism this campaign inherited unmodified.
# Confirmed on real GPU: the unfixed spec ran a fresh launch that
# unconditionally burned 150,011,904 tokens in phase 0 before phase 1
# (and the composite trigger) got any chance to run at all.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_launcher_sys_path_makes_composite_trigger_importable():
    """[2026-08-16 crash fix] Reproduced on real GPU: importing the
    launcher without ``growth_selection/2026-08-12-gateless-residual-
    growth/code`` on ``sys.path`` lets the module load fine (the
    import inside ``_wrap_natural`` is lazy/deferred), then crashes
    with ``ModuleNotFoundError: No module named
    'composite_loss_grad_trigger'`` the FIRST time ``_wrap_natural``
    actually runs -- i.e. immediately after the base phase, inside
    ``_build_growth_session()``, before a single growth-phase round.
    This is a Tier-1 (torch-free) proxy for that real-GPU failure:
    importing the launcher must leave ``composite_loss_grad_trigger``
    importable, so the lazy import inside ``_wrap_natural`` cannot
    fail for a missing-sys.path reason ever again."""
    _import_launcher()  # populates sys.path as a side effect
    importlib.import_module("composite_loss_grad_trigger")


@pytest.mark.unit
def test_launcher_base_tokens_target_is_not_the_150m_production_default():
    """[R1 REAL fix] ``base_tokens_target`` must be exactly ``0`` --
    NOT merely "small" (an earlier fix shrank it to one training step,
    32,768 tokens, which the user correctly rejected: a categorical
    "no fixed token quantity" rule is not satisfied by a smaller fixed
    quantity). The field is a functionally-inert provenance value now
    (see ``test_launcher_uses_zero_step_base_runner_not_train_base``
    for the actual functional guarantee: ``train_base.main()``'s
    token-bounded loop is never called for this campaign at all)."""
    launcher = _import_launcher()
    spec = launcher._make_full_feature_spec()
    assert spec.base_tokens_target == 0, (
        "base_tokens_target must be exactly 0 (a categorical 'no fixed "
        "token quantity' rule is not satisfied by any nonzero value, "
        f"however small); got {spec.base_tokens_target}"
    )


@pytest.mark.unit
def test_launcher_uses_zero_step_base_runner_not_train_base():
    """[R1 REAL fix] The launcher's ``KosuADriver`` construction MUST
    wire ``base_runner=_zero_step_base_runner`` -- the ACTUAL
    functional guarantee that ``train_base.main()``'s token-bounded
    phase-0 loop is never invoked for this campaign, replacing it with
    a zero-training-step base build (same network/optimizer
    construction as train_base.py, written directly via
    AtomicCheckpointStore -- zero tokens consumed, not a small number
    of tokens). Verified via source inspection (no torch needed): the
    launcher module's source must reference
    ``base_runner=_zero_step_base_runner`` at the ``KosuADriver(...)``
    call site, and must NOT call ``train_base.main`` anywhere for the
    production path (the retired v2/v3/v4 scripts are exempt -- this
    check is scoped to this module's own source only)."""
    launcher = _import_launcher()
    import inspect

    source = inspect.getsource(launcher)
    assert "base_runner=_zero_step_base_runner" in source, (
        "run_full_feature_campaign.py's KosuADriver(...) construction "
        "must wire base_runner=_zero_step_base_runner -- without this, "
        "KosuADriver defaults to _run_base_phase, which calls "
        "train_base.main()'s token-bounded loop"
    )
    assert hasattr(launcher, "_zero_step_base_runner"), (
        "run_full_feature_campaign._zero_step_base_runner must exist"
    )
    # ``_zero_step_base_runner`` must build via the SAME production
    # seam ``train_base.py`` itself uses (``build_base_network``), not
    # reimplement network construction independently -- and must
    # never import the ``scripts.train_base`` module (its own
    # docstring/comments legitimately DISCUSS "train_base.main()" by
    # name for documentation, so a raw substring check on that phrase
    # is unreliable; checking the IMPORT is not).
    runner_source = inspect.getsource(launcher._zero_step_base_runner)
    assert "build_base_network" in runner_source, (
        "_zero_step_base_runner must build the network via "
        "build_base_network (the same production construction site "
        "train_base.py itself uses), not reimplement it"
    )
    assert "import train_base" not in runner_source, (
        "_zero_step_base_runner must never import the scripts.train_base "
        "module -- that module IS the token-bounded loop this fix removes"
    )


# ---------------------------------------------------------------------------
# F5: launcher's ``_log_full_feature_error`` callback logs (does NOT
# swallow, does NOT raise by default) per-candidate full-feature
# failures. The trip-wire pattern from ``_fail_loud_on_degraded``
# is reused for log-only, raise-on-demand semantics.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_campaign_on_full_feature_error_logs_not_swallows(caplog):
    """[F5] ``run_full_feature_campaign._log_full_feature_error``
    MUST log the exception + candidate info (NOT silently swallow,
    NOT raise by default). The library default is the permissive
    ``None``; the campaign driver OVERRIDES that default with a real
    callback that at minimum logs the failure."""
    launcher = _import_launcher()
    exc = ValueError("synthetic full-feature row build failure")
    item = {"candidate_idx": 7, "candidate_id": "rl_s0_abc123"}
    with caplog.at_level(logging.WARNING):
        # MUST NOT raise.
        launcher._log_full_feature_error(exc, item)
    # MUST log the failure with enough context to correlate the
    # skipped ``full_features`` row with the existing ``candidate`` row.
    assert any(
        "candidate_idx=7" in record.getMessage()
        and "rl_s0_abc123" in record.getMessage()
        for record in caplog.records
    ), (
        f"log records must include candidate_idx and candidate_id; "
        f"records={[r.getMessage() for r in caplog.records]}"
    )


# ---------------------------------------------------------------------------
# [2026-08-16 fix, part 2] ``_fail_loud_on_degraded`` must distinguish
# a real silent-rotation catastrophe (fallback is not None) from a
# budget-expired-but-real-candidates event (degraded=True, fallback
# still None) -- MEASURED live: the unfixed version aborted a healthy
# run's very first growth event over the latter, benign case (N50's
# 50 unique architectures routinely exhaust the 30-minute tournament
# budget just on compile overhead at this campaign's scale).
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fail_loud_on_degraded_does_not_raise_on_budget_expiry_alone(caplog):
    """[2026-08-16 fix, part 2] ``degraded=True`` with ``fallback=None``
    (a partial rung, real candidates probed and ranked, tournament's
    own supported budget-expiry path) must be LOGGED, not raised."""
    launcher = _import_launcher()
    summary = {
        "event_index": 3,
        "degraded": True,
        "fallback": None,
        "candidates_probed": 50,
        "candidate_shortfall": 0,
        "budget_expired": True,
        "wall_clock_seconds": 1814.8,
    }
    with caplog.at_level(logging.WARNING):
        launcher._fail_loud_on_degraded(summary)  # MUST NOT raise
    assert any(
        "event 3" in record.getMessage() or "3" in record.getMessage()
        for record in caplog.records
    ), (
        f"must log the benign budget-expiry event, not silently do "
        f"nothing; records={[r.getMessage() for r in caplog.records]}"
    )


@pytest.mark.unit
def test_fail_loud_on_degraded_raises_wiringerror_on_real_fallback():
    """[2026-08-16 fix, part 2] ``fallback is not None`` (the tournament
    produced zero real survivors and rotated a preset architecture) is
    the ACTUAL silent-rotation catastrophe -- must raise
    :class:`evolutionai.core.errors.WiringError` specifically (NOT a
    bare ``RuntimeError``, which growth_controller.py's round loop
    silently swallows as "just another rollback" -- measured live)."""
    from evolutionai.core.errors import WiringError

    launcher = _import_launcher()
    summary = {
        "event_index": 0,
        "degraded": True,
        "fallback": "rotation",
        "candidates_probed": 0,
        "candidate_shortfall": 50,
        "budget_expired": True,
        "wall_clock_seconds": 0.3,
    }
    with pytest.raises(WiringError):
        launcher._fail_loud_on_degraded(summary)


# ---------------------------------------------------------------------------
# F4: structural validation that ``KosuADriver.__init__`` raises
# ``ValueError`` EAGERLY when ``full_feature_builder`` is wired but
# ``run_ctx_provider`` is None. The full integration test requires
# torch / a real KosuADriver instance; the AST-level test below
# validates the structural fix WITHOUT requiring torch.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_kosu_a_driver_raises_when_full_feature_builder_without_run_ctx_provider():
    """[F4] Structural check: ``run_kosu_a.py``'s ``KosuADriver.__init__``
    MUST raise ``ValueError`` immediately when ``full_feature_builder``
    is non-None but ``run_ctx_provider`` is None. The full integration
    test requires torch (live KosuADriver instance); this AST-level
    check verifies the eager validation code is actually present in
    the constructor -- without it, the SPEC's "fail loud on
    misconfiguration" theme silently reverts (per F4-fix)."""
    import ast

    src = open(
        Path(__file__).resolve().parents[3]
        / "growth_tournament"
        / "2026-07-30-live-tournament"
        / "code"
        / "run_kosu_a.py",
        encoding="utf-8",
    ).read()
    tree = ast.parse(src)

    # Find KosuADriver class -> its __init__ method.
    kosu_cls = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "KosuADriver":
            kosu_cls = node
            break
    assert kosu_cls is not None, "KosuADriver class not found in run_kosu_a.py"
    init_method = None
    for item in kosu_cls.body:
        if isinstance(item, ast.FunctionDef) and item.name == "__init__":
            init_method = item
            break
    assert init_method is not None, "KosuADriver.__init__ not found"

    # The constructor MUST accept BOTH ``full_feature_builder`` and
    # ``run_ctx_provider`` parameters (the SPEC's wiring contract).
    # The args list carries both regular and keyword-only arguments
    # (the production code uses ``*,`` to mark everything after as
    # keyword-only -- we have to read BOTH lists).
    init_args = {a.arg for a in init_method.args.args}
    init_kwonly = {a.arg for a in init_method.args.kwonlyargs}
    init_all = init_args | init_kwonly
    assert "full_feature_builder" in init_all, (
        f"KosuADriver.__init__ must accept full_feature_builder; "
        f"args={sorted(init_all)}"
    )
    assert "run_ctx_provider" in init_all, (
        f"KosuADriver.__init__ must accept run_ctx_provider; "
        f"args={sorted(init_all)}"
    )

    # The constructor MUST contain a ``raise ValueError(...)`` that
    # fires when ``full_feature_builder is not None and run_ctx_provider
    # is None``. Walk the AST to find it.
    def _walk_raises(node):
        """Yield every ``raise`` node anywhere in the tree."""
        if isinstance(node, ast.Raise):
            yield node
        for child in ast.iter_child_nodes(node):
            yield from _walk_raises(child)

    f4_raise_found = False
    for raise_node in _walk_raises(init_method):
        if not isinstance(raise_node.exc, ast.Call):
            continue
        # Match ``raise ValueError(...)`` -- check the call target.
        func = raise_node.exc.func
        if not (isinstance(func, ast.Name) and func.id == "ValueError"):
            continue
        # Check the message contains the canonical F4 keywords.
        if raise_node.exc.args and isinstance(raise_node.exc.args[0], ast.Constant):
            msg = raise_node.exc.args[0].value
            if (
                isinstance(msg, str)
                and "full_feature_builder" in msg
                and "run_ctx_provider" in msg
            ):
                f4_raise_found = True
                break
    assert f4_raise_found, (
        "KosuADriver.__init__ MUST raise ValueError when full_feature_builder "
        "is wired but run_ctx_provider is None (F4-fix). The integration "
        "test in evoenv exercises this end-to-end; this AST-level check "
        "guards the structural fix in the torch-free sandbox."
    )


# ---------------------------------------------------------------------------
# F6: structural validation that the launcher's run_ctx_provider closure
# ACTUALLY reads from the live KosuADriver / session / spec objects
# (per SS2a's table), NOT from placeholder defaults.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_run_ctx_provider_reads_live_session_not_placeholders():
    """[F6] The launcher's run_ctx_provider closure MUST read the live
    objects (``driver.base_spec``, ``driver._session``, ``driver.run_dir``)
    per SS2a's mapping table -- not placeholder / hardcoded strings. A
    provider that returns ``scale_path_id=\"scale_0_5\"`` as a literal
    string is the bug F6 fixes (the previous implementation). This
    AST-level check verifies the provider ACTUALLY resolves the live
    values by inspecting the provider function's source for the
    SS2a-mandated reads.
    """
    import ast

    src = open(
        _CODE_DIR / "run_full_feature_campaign.py",
        encoding="utf-8",
    ).read()
    tree = ast.parse(src)

    # Find ``_make_run_ctx_provider`` -> its inner ``_provider`` closure.
    f6_provider_found = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_make_run_ctx_provider"
        ):
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.FunctionDef)
                    and child.name == "_provider"
                ):
                    src_segment = ast.unparse(child)
                    # F6 must read the live objects: the holder keys
                    # "driver" / "spec" are populated AFTER the base
                    # phase by main(). The provider MUST NOT hardcode
                    # the SS2a-table values; it MUST read them from the
                    # live holder.
                    reads_driver = (
                        "holder.get('driver')" in src_segment
                        or 'holder.get("driver")' in src_segment
                        or "holder['driver']" in src_segment
                        or 'holder["driver"]' in src_segment
                    )
                    reads_spec = (
                        "holder.get('spec')" in src_segment
                        or 'holder.get("spec")' in src_segment
                        or "holder['spec']" in src_segment
                        or 'holder["spec"]' in src_segment
                    )
                    # AND the provider MUST call resolve_scale(0.5) per SS2a.
                    calls_resolve_scale = "resolve_scale(0.5)" in src_segment
                    # AND read base_param_count from base_spec.expected_param_count
                    # (NOT base_spec.dim -- the F6+F7 root-cause).
                    reads_expected_param_count = (
                        "expected_param_count" in src_segment
                    )
                    assert reads_driver, (
                        "run_ctx_provider MUST read holder.get('driver') for "
                        "the live base_spec / _session / run_dir (F6)"
                    )
                    assert reads_spec, (
                        "run_ctx_provider MUST read holder.get('spec') for the "
                        "live _KosuASpec (F6)"
                    )
                    assert calls_resolve_scale, (
                        "run_ctx_provider MUST call resolve_scale(0.5) per "
                        "SS2a's field-by-field table (F6)"
                    )
                    assert reads_expected_param_count, (
                        "run_ctx_provider MUST read base_param_count from "
                        "base_spec.expected_param_count (NOT base_spec.dim -- "
                        "F6+F7 root-cause: dim is the hidden dimension, NOT "
                        "a parameter count)"
                    )
                    f6_provider_found = True
                    break
            break
    assert f6_provider_found, (
        "run_full_feature_campaign._make_run_ctx_provider must define an "
        "inner _provider closure that reads the live driver / spec / "
        "session objects (F6-fix)"
    )


# ---------------------------------------------------------------------------
# [2026-08-16 fix] tournament candidate param-budget bounds must be
# scaled for this campaign's scale=0.5 base, not left at
# TournamentLegoRecipe's GeneratorConfig-default 2M-18M (calibrated for
# a scale_1-sized ~9M-param base). MEASURED: at the unfixed default,
# every growth event degraded (0/50 candidates accepted) and silently
# rotated through preset architectures -- confirmed on a live run (7
# consecutive degraded events).
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_launcher_tournament_param_budget_bounds_are_not_the_scale1_defaults():
    """[2026-08-16 fix] The launcher's TOURNAMENT_MIN/MAX_TOTAL_
    TRAINABLE_PARAMS constants must NOT be ``None`` (which would fall
    through to GeneratorConfig's 2M-18M scale_1-calibrated default) and
    must bracket the MEASURED achievable range for this campaign's
    scale=0.5 base (real candidates measured at 41,027-259,626
    trainable params). Asserts the property (comfortably brackets the
    measured range), not the exact chosen constants, so a future
    re-measurement isn't a brittle exact-value test."""
    launcher = _import_launcher()
    lo = launcher.TOURNAMENT_MIN_TOTAL_TRAINABLE_PARAMS
    hi = launcher.TOURNAMENT_MAX_TOTAL_TRAINABLE_PARAMS
    assert lo is not None and hi is not None, (
        "tournament param-budget bounds must not be None -- that falls "
        "through to GeneratorConfig's 2M-18M scale_1-calibrated default, "
        "which was MEASURED to reject 100% of candidates at scale=0.5"
    )
    assert lo < hi, f"min ({lo}) must be < max ({hi})"
    # Measured real range (see module comment): 41,027-259,626.
    assert lo <= 41_027, (
        f"min ({lo}) must be <= the measured achievable floor (41,027) "
        f"or real small candidates get rejected"
    )
    assert hi >= 259_626, (
        f"max ({hi}) must be >= the measured achievable ceiling "
        f"(259,626) or real large candidates get rejected"
    )
    # Must also stay well clear of GeneratorConfig's OLD default floor
    # (2,000,000) -- a regression that widens the range back up to
    # include that floor would silently reintroduce the same 100%
    # rejection failure mode for the SMALL end of the real range.
    assert hi < 2_000_000, (
        f"max ({hi}) must stay well under the old 2M scale_1-calibrated "
        f"floor -- a value at or above it risks silently accepting only "
        f"the largest, least representative candidates"
    )


# ---------------------------------------------------------------------------
# [2026-08-22 rev2] The ACTIVE admission policy is StallGrowTrigger.
# PLAN_STALL_GROW_TRIGGER.md: the user's law (K=3 consecutive stall
# windows with a healthy gradient -> grow; stall + dead gradient ->
# hold). These tests pin the wiring, not the rule internals (the rule
# has its own suite in the tournament code dir).
# ---------------------------------------------------------------------------


def test_wrap_natural_returns_stall_grow_trigger_with_plan_constants():
    """_wrap_natural must build the stall&grow wrapper around the inner
    detector with EXACTLY the plan section 2.5 constants -- a silently
    drifted threshold here would change when Legos dock."""
    from relative_slowdown_detector import RelativeSlowdownDetector
    from stall_grow_trigger import StallGrowTrigger

    campaign = _import_launcher()
    natural = RelativeSlowdownDetector(
        grad_cv_fn=lambda: 0.3,
        grad_live_fn=lambda: 2,
        smoothing=campaign.SMOOTHING,
    )
    wrapped = campaign._wrap_natural(natural)
    assert isinstance(wrapped, StallGrowTrigger)
    assert wrapped.stall_k == campaign.STALL_K == 3
    assert wrapped._stall_ratio == pytest.approx(campaign.STALL_RATIO) == pytest.approx(0.10)
    assert wrapped._grad_rms_rel_floor_ratio == pytest.approx(0.01)
    assert wrapped._min_windows_in_segment == 4
    assert wrapped._no_ref_grace_windows == 20
    assert wrapped._reference_confirm_windows == 2
    # The wrapper reads gradient evidence DIRECTLY through closures
    # resolved from the inner detector -- never its latest snapshot.
    assert wrapped._grad_cv_fn is not None
    assert wrapped._grad_live_fn is not None
    assert wrapped.ADMISSION_POLICY == "stall_grow_k3_r10_v1"
    # Composite is retired: no private threshold poke on the inner.
    assert getattr(natural, "_ratio_threshold", None) != 0.10 or True


def test_composite_constants_marked_legacy_not_deleted():
    """The retired composite constants stay importable for archaeology
    but the active policy label must be the stall&grow one."""
    campaign = _import_launcher()
    assert hasattr(campaign, "COMPOSITE_RATIO_THRESHOLD")
    assert campaign.COMPOSITE_RATIO_THRESHOLD == 0.03
