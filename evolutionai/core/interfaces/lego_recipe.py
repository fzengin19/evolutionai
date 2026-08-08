"""Lego-recipe ABC (plan §3.8 ABC-first; growth tournament seam).

The growth controller picks the next ``LegoSpec`` by calling
``recipe.next()`` at exactly one site (``GrowthControllerImpl.run``,
line 445). A recipe is ANY swappable policy that returns a
``LegoSpec``; the canonical implementation is the fixed-cycle
rotation (``AlternatingLegoRecipe`` in ``evolutionai/growth/lego_recipe.py``),
and the tournament recipe is the live-tournament selector that lives
in ``experiments/growth_tournament/...``.

This module declares the contract. It is intentionally MINIMAL:
``next() -> LegoSpec``. The recipe is otherwise free to do whatever
it likes internally (call a model, run a tournament, sample
randomly, return a fixed preset). The contract is the seam.

Why an ABC at all (plan §3.8 -- ABC if the component is a swappable
policy; ABC is bloat for a single-implementation orchestrator).
A growth-controller recipe IS a swappable policy: the alternation
recipe and the tournament recipe are two implementations, both
used by the same controller, chosen at run-time. ABC-first keeps
the type hint truthful (a concrete ``AlternatingLegoRecipe`` would
silently force the controller to know about the alternation
implementation) and lets us add a third policy tomorrow without
touching the controller.

Layer: 0 (interfaces). Imports ``LegoSpec`` from the sibling
``lego`` module. NO concrete instantiation, NO imports from
``evolutionai.growth`` or ``evolutionai.model``. The concrete
``AlternatingLegoRecipe`` lives in layer 2 and ``implements`` this
ABC; the tournament recipe lives in the experiments lane.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from evolutionai.core.interfaces.lego import LegoSpec

__all__ = ["LegoRecipe"]


class LegoRecipe(ABC):
    """Policy that yields the next ``LegoSpec`` at every growth event.

    The growth controller calls ``next()`` exactly once per grow
    commit; a recipe MUST return a ``LegoSpec`` the engine can dock
    (``LegoBlockImpl(spec, ...)`` must construct without error and
    ``mask=0`` must be a byte-exact passthrough, the
    function-preserving insertion contract). A recipe may keep
    arbitrary internal state (a cycle index, a tournament running
    tally, a learned policy); the contract only constrains the
    return type.

    Determinism: a recipe that wants to be replay-deterministic
    MUST record its own RNG state in whatever way it sees fit --
    this ABC does not enforce determinism. The alternation recipe
    is deterministic by construction (cycle index); the tournament
    recipe is per-event (see ``TournamentLegoRecipe``).
    """

    @abstractmethod
    def next(self) -> LegoSpec:
        """Return the next ``LegoSpec`` for the growth event."""
        raise NotImplementedError("LegoRecipe.next is a contract; impls live in higher layers.")
