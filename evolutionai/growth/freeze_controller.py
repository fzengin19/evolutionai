"""PeriodicUnfreezeController (Phase 10b, plan section A.1).

A deterministic freeze / thaw / consolidate cycle:

  - The controller owns a single ``frozen`` set of parameter ids
    (``id(p)`` from ``nn.Parameter``). At construction time the
    caller passes the INITIAL frozen set (typically ``embed`` +
    ``lm_head`` + plain-block parameters -- the non-Lego base of the
    live MindNetwork).
  - Each ``step()`` call increments an internal round counter. Every
    ``thaw_steps`` rounds, the controller:
      (a) THAWS: clears the frozen set (all previously frozen
          parameters become available for the optimiser; the
          ``is_frozen(pid)`` predicate returns False).
      (b) CONSOLIDATES: calls the injected ``consolidate_fn`` ONCE
          per thaw event. The sampler is a Phase 10c surface
          (``ConsolidationSampler``); the 10b controller only owns
          the CALLBACK shape, not the implementation.
  - Between thaw events the controller is in a "frozen" phase
    where ``is_frozen(pid)`` returns True for every id in the
    snapshot.

Caveat (10b-mechanical-done): "does periodic unfreeze +
consolidation actually lift the plateau ceiling" is a
CAMPAIGN-only question. The 10b unit tests pin the TRANSITIONS
(freeze -> frozen params stay byte-stable; thaw -> frozen
params start updating; consolidate -> the sampler callback
runs). Whether the GEOMETRY of the cycle is right is left
to the campaign operator.

Phase 10c stale-PID fix (rollback-robust):
  The frozen set is held as a Python ``set`` of ``id(p)`` values.
  After a ``StateStoreImpl.restore`` (Path B), the underlying
  ``Parameter`` objects MAY be re-allocated; the old ``id(p)``
  values become stale (the new params have different Python
  identities even if the underlying tensor data is the same).
  The 10c fix: the controller takes an OPTIONAL
  ``param_resolver: Callable[[], Iterable[int]]`` -- typically a
  closure over the live ``net`` returning fresh ``id(p)`` values
  for the base + embed + lm_head parameters. ``refresh_frozen()``
  re-reads the resolver and replaces the frozen set wholesale.
  The controller does NOT call the resolver automatically inside
  ``step()`` -- the caller (``GrowthControllerImpl.run`` after a
  successful rollback) drives the refresh. When ``param_resolver``
  is ``None`` (the 10b defaults), the controller retains its
  pre-Phase-10c behaviour (frozen set stays as set at
  construction; no auto-refresh). This keeps the 10b
  backwards-compat surface intact.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from evolutionai.core.interfaces.growth import FreezeController


class PeriodicUnfreezeController(FreezeController):
    """Frozen -> thaw -> consolidate -> frozen cycle.

    See module docstring for the caveat. The controller owns no
    state about whether the network is in a particular phase
    besides the frozen set + the round counter.

    Phase 10c: ``refresh_frozen()`` re-reads the injected
    ``param_resolver`` (if any) and replaces the frozen set
    wholesale. The controller never holds a stale-PID set across
    a ``StateStoreImpl.restore`` -- the rollback path in the
    outer ``GrowthControllerImpl.run`` calls ``refresh_frozen()``
    after every rollback.
    """

    def __init__(
        self,
        frozen: Iterable[int] | None = None,
        *,
        thaw_steps: int = 2,
        consolidate_fn: Callable[[], None] | None = None,
        param_resolver: Callable[[], Iterable[int]] | None = None,
    ) -> None:
        if thaw_steps < 1:
            raise ValueError(
                f"PeriodicUnfreezeController thaw_steps must be >= 1; "
                f"got {thaw_steps}"
            )
        self._frozen: set[int] = set(frozen) if frozen is not None else set()
        self._thaw_steps: int = int(thaw_steps)
        self._round: int = 0
        self._consolidate_fn: Callable[[], None] | None = (
            consolidate_fn
        )
        # 10c rollback-robust: optional resolver for re-reading
        # ``id(p)`` after a StateStore restore. The closure is
        # supplied by the composition root
        # (``orchestration.wiring.build_growth_controller``) so the
        # controller itself never imports ``MindNetwork`` /
        # ``evolutionai.model`` -- the layer-3 module boundary is
        # preserved (plan section 3.8 / 3.9-A).
        self._param_resolver: Callable[[], Iterable[int]] | None = (
            param_resolver
        )

    @property
    def frozen(self) -> frozenset[int]:
        """Read-only view of the current frozen set."""
        return frozenset(self._frozen)

    def is_frozen(self, pid: int) -> bool:
        return int(pid) in self._frozen

    def step(self) -> None:
        """Advance the round counter; thaw + consolidate on the
        ``thaw_steps`` boundary.
        """
        self._round += 1
        if self._round % self._thaw_steps == 0:
            self._frozen.clear()
            if self._consolidate_fn is not None:
                self._consolidate_fn()

    def refresh_frozen(self) -> None:
        """10c rollback-robust entry point: re-read the frozen set
        from the injected ``param_resolver`` (if any). Replaces the
        existing ``_frozen`` set wholesale so that any
        ``StateStoreImpl.restore``-induced re-allocation of
        ``nn.Parameter`` Python objects is reflected in the
        controller's view.

        Behaviour when ``param_resolver is None``: the frozen set
        is left untouched (10b backwards-compat -- the controller
        was constructed with a literal ``frozen={...}`` that the
        caller owns and refreshes externally). When
        ``param_resolver`` is set, the frozen set is replaced with
        ``set(param_resolver())`` (the resolver returns the
        CURRENT live ``id(p)`` values; any stale pids in the prior
        set are dropped, any newly-allocated pids are added).
        """
        if self._param_resolver is None:
            return
        self._frozen = set(self._param_resolver())