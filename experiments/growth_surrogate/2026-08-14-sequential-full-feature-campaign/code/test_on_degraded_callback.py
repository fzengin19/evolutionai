"""SS1b acceptance: ``on_degraded_tournament`` callback fires on every
degraded / fallback event, with the correct summary dict.

The callback is constructor-injected; when None (the default) every
existing caller is byte-identical. When supplied, it fires once per
degraded event with the SAME summary dict ``_last_event_summary``
ends up holding (post-``recorder.finalize``, post-budget-update, so
the callback always sees the final, consistent view).

Tier: requires torch (the recipe's constructor pulls in
``evolutionai.core.interfaces.lego`` etc.). Mirrors the SS1a file's
rationale: the SPEC's test command runs in ``evoenv``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_CODE_DIR = str(Path(__file__).resolve().parent)
_PROJECT_ROOT = str(Path(__file__).resolve().parents[4])
# `[FIX 2026-08-16]` ``Path(__file__).resolve().parents[2]`` from this
# file resolves to ``experiments/growth_surrogate/`` (the path setup
# must navigate to ``experiments/`` first, then descend into the
# sibling ``growth_tournament/`` subtree). The prior ``parents[2]``
# rooted the constructed path under
# ``experiments/growth_surrogate/growth_tournament/2026-07-30-live
# -tournament/code`` -- a path that does not exist, so the tests
# crashed with ``ModuleNotFoundError: No module named
# 'tournament_recipe'`` whenever they ran BEFORE
# ``test_tournament.py`` populated ``sys.path`` (e.g. when run
# alone, or in any collection order that put the surrogate
# experiment ahead of the tournament one).
_TOURNAMENT_CODE = (
    Path(__file__).resolve().parents[3]
    / "growth_tournament"
    / "2026-07-30-live-tournament"
    / "code"
)
for _p in (_PROJECT_ROOT, str(_TOURNAMENT_CODE), _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# `[FIX 2026-08-15]` A duck-typed ``state_store`` (only a ``.step``
# attribute) let ``TournamentLegoRecipe.next()``'s guard-capture code skip
# these tests' zero-candidate path without an AttributeError -- but the
# production code path was changed to accommodate that shortcut, which
# broke ``test_state_hash_identical_after_tournament`` (capturing the guard
# snapshot AFTER candidate generation no longer round-trips the RNG state
# candidate generation consumes). Reverted the production change; these
# tests now use the REAL, trivially-cheap ``StateStoreImpl`` instead, same
# as every other test in ``test_tournament.py`` (e.g. lines 246/348/1432).
from evolutionai.growth.snapshot import StateStoreImpl  # noqa: E402


# ---------------------------------------------------------------------------
# Test 1: callback fires once per degraded event, with the summary dict.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_on_degraded_tournament_callback_fires_on_fallback_event(monkeypatch, tmp_path):
    """A synthetic tournament whose candidate pool is empty (forcing
    fallback to ``rotation``) MUST invoke ``on_degraded_tournament`` with
    the event summary dict. The callback fires after
    ``_last_event_summary`` is populated, so the summary is the same
    shape as the one the recipe exposes on ``.last_event_summary``."""
    # Imported inside the test (top-level imports would force torch).
    from tournament_recipe import TournamentLegoRecipe  # noqa: E402

    import torch  # noqa: E402

    # A trivial CPU network + loop + candidate_specs that produces ZERO
    # candidates (forcing fallback). We use ``candidate_specs=[]`` so the
    # pool size is exactly 0 -> rung_plan normalises to () ->
    # ``ranked_final`` is empty -> ``fallback="rotation"``.
    net = torch.nn.Linear(2, 2)
    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    state_store = StateStoreImpl(step=0)

    class _Loop:
        corpus = None
        schedule = None
        scaler = None

    loop = _Loop()
    calls: list[dict] = []

    def _on_degraded(summary: dict) -> None:
        calls.append(dict(summary))

    recipe = TournamentLegoRecipe(
        net=net,
        optim=optim,
        train_loop=loop,
        state_store=state_store,
        optim_factory=lambda net, **kw: optim,
        rung_plan=((0, 0),),  # 0 candidates planned; normalised to ()
        n_candidates_initial=0,
        budget_seconds=120.0,
        candidate_seed=0,
        candidate_pool_size=0,
        candidate_specs=[],
        out_dir=tmp_path,
        event_index=0,
        fallback_on_budget=True,
        fallback_preset="rotation",
        on_degraded_tournament=_on_degraded,
    )
    spec = recipe.next()
    assert len(calls) == 1, (
        f"callback must fire exactly once per degraded event; got {len(calls)}"
    )
    summary = calls[0]
    # The summary must carry the campaign-relevant signals.
    assert summary.get("degraded") is True, (
        f"summary must carry degraded=True (the trigger condition); got {summary!r}"
    )
    assert summary.get("fallback") == "rotation", (
        f"summary must carry fallback='rotation' (the fallback reason); "
        f"got {summary.get('fallback')!r}"
    )
    assert summary.get("candidates_probed") == 0
    assert summary.get("event_index") == 0


# ---------------------------------------------------------------------------
# Test 2: callback default is None -- existing callers byte-identical.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_on_degraded_tournament_default_is_none(monkeypatch, tmp_path):
    """Constructing without ``on_degraded_tournament`` MUST not raise, and
    ``recipe._on_degraded_tournament`` MUST be None. Existing arms A/B
    callers (which pass no callback) are byte-identical to today."""
    from tournament_recipe import TournamentLegoRecipe  # noqa: E402

    import torch  # noqa: E402

    net = torch.nn.Linear(2, 2)
    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    state_store = StateStoreImpl(step=0)

    class _Loop:
        corpus = None

    loop = _Loop()
    recipe = TournamentLegoRecipe(
        net=net,
        optim=optim,
        train_loop=loop,
        state_store=state_store,
        optim_factory=lambda net, **kw: optim,
        rung_plan=((0, 0),),
        n_candidates_initial=0,
        budget_seconds=120.0,
        candidate_seed=0,
        candidate_pool_size=0,
        candidate_specs=[],
        out_dir=tmp_path,
        event_index=0,
        fallback_on_budget=True,
        fallback_preset="rotation",
        # NO on_degraded_tournament kwarg -- must default to None.
    )
    assert recipe._on_degraded_tournament is None, (
        f"default callback must be None; got {recipe._on_degraded_tournament!r}"
    )
    # Running a degraded event must NOT raise (the None callback is a no-op,
    # byte-identical to today).
    spec = recipe.next()
    assert spec is not None


# ---------------------------------------------------------------------------
# Test 3: callback is invoked AFTER _last_event_summary is populated, so the
# summary the caller sees is the SAME one ``.last_event_summary`` exposes.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_on_degraded_tournament_summary_matches_last_event_summary(tmp_path):
    """The callback receives the same summary dict that the recipe exposes
    on ``recipe.last_event_summary`` after the event completes -- by
    construction (``self._last_event_summary = {...}`` is assigned BEFORE
    the callback is invoked)."""
    from tournament_recipe import TournamentLegoRecipe  # noqa: E402

    import torch  # noqa: E402

    net = torch.nn.Linear(2, 2)
    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    state_store = StateStoreImpl(step=0)

    class _Loop:
        corpus = None

    loop = _Loop()
    captured: list[dict] = []

    def _on_degraded(summary: dict) -> None:
        captured.append(dict(summary))

    recipe = TournamentLegoRecipe(
        net=net,
        optim=optim,
        train_loop=loop,
        state_store=state_store,
        optim_factory=lambda net, **kw: optim,
        rung_plan=((0, 0),),
        n_candidates_initial=0,
        budget_seconds=120.0,
        candidate_seed=0,
        candidate_pool_size=0,
        candidate_specs=[],
        out_dir=tmp_path,
        event_index=0,
        fallback_on_budget=True,
        fallback_preset="rotation",
        on_degraded_tournament=_on_degraded,
    )
    recipe.next()
    assert len(captured) == 1
    assert captured[0] == recipe.last_event_summary, (
        f"callback summary must equal recipe.last_event_summary; "
        f"callback={captured[0]!r} last_event_summary={recipe.last_event_summary!r}"
    )
