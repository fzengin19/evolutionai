"""Alternating Lego recipe (Phase 10a).

    Yields Lego ``LegoSpec`` instances by alternating between
    ``cold`` (mamba-weighted; the post-Phase-9b ``A_seq`` preset) and
    ``warm`` (softmax-weighted; the post-Phase-9b ``B_ctx`` preset).
    The user-approved pattern is mamba <-> attention rotation;
    ``dev`` (mamba + softmax blend; the post-Phase-9b ``C_hybrid``
    preset) is available but NOT part of the default alternation
    because it dilutes the alternation signal -- callers can opt
    into it via ``LegoRecipe(cycle=("cold", "dev", "warm"))`` or
    similar.

The recipe is deterministic: a fresh ``next()`` call always returns
the same LegoSpec for the same step index. The cycle resets when
the controller asks for more than ``len(cycle)`` specs.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from evolutionai.config.growth import LEGO_PRESETS, resolve_lego_preset
from evolutionai.core.interfaces.lego import LegoSpec
from evolutionai.core.interfaces.lego_recipe import LegoRecipe
from evolutionai.model.lego.spec import build_lego_spec


_DEFAULT_CYCLE: tuple[str, ...] = ("cold", "warm")


class AlternatingLegoRecipe(LegoRecipe):
    """Deterministic LegoSpec iterator over a fixed cycle.

    The cycle is a tuple of preset names; ``next()`` walks the cycle
    cyclically. ``preset_for_step(step_idx)`` lets the controller
    peek without advancing. Both calls return a fresh ``LegoSpec``
    so the spec is independent of the underlying preset (mutation
    safe).
    """

    def __init__(self, cycle: Sequence[str] | None = None) -> None:
        names = tuple(cycle) if cycle is not None else _DEFAULT_CYCLE
        if not names:
            raise ValueError("recipe cycle must contain at least one preset")
        for n in names:
            if n not in LEGO_PRESETS:
                raise ValueError(
                    f"recipe cycle contains unknown preset {n!r}; "
                    f"available: {sorted(LEGO_PRESETS)}"
                )
        self._cycle = names
        self._call_count = 0

    @property
    def cycle(self) -> tuple[str, ...]:
        return self._cycle

    def preset_for_step(self, step_idx: int) -> LegoSpec:
        """Peek at the preset for ``step_idx`` without consuming."""
        if step_idx < 0:
            raise ValueError(f"step_idx must be >= 0; got {step_idx}")
        preset = resolve_lego_preset(self._cycle[step_idx % len(self._cycle)])
        return build_lego_spec(preset)

    def next(self) -> LegoSpec:
        spec = self.preset_for_step(self._call_count)
        self._call_count += 1
        return spec

    def __iter__(self) -> Iterator[LegoSpec]:
        while True:
            yield self.next()