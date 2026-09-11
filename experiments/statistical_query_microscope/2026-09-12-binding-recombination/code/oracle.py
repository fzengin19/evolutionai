"""The two queries the apparatus gate needs, and nothing else.

`key_exact` and `recency` are here because `preregistration_d.md` section 8
requires G0 to give a complete answer with no model in the room. The shortcut
and structural query families of the contract are a later delivery: they are
only meaningful against frozen model outputs, which do not exist yet.

Both read the prefix. Neither is given the target.
"""

from __future__ import annotations

from . import corpus as C


def scene_agents(scene: C.Scene) -> list[int]:
    """U-scene: the distinct agents present, which the constraints make `F`."""
    return [agent for agent, _, _ in scene.facts]


def key_exact(scene: C.Scene) -> list[int]:
    """The agent of the fact whose relation AND object match the query.

    This reads the generator's answer. That is the point: the queried key
    occurs in exactly one fact, so a correct generator and a correct scorer
    make this exact, and anything else is a defect in one of them. It is the
    oracle, never a candidate.
    """
    _, relation, obj = scene.queried
    return [a for a, r, o in scene.facts if r == relation and o == obj]


def recency(scene: C.Scene) -> list[int]:
    """The agent of the last fact. Correct by construction at distance 0."""
    return [scene.facts[-1][0]]


def top_one(selected: list[int], present: list[int]) -> int | None:
    """A single prediction, or `None` where the selection is not a singleton.

    No smoothing, no tie-break that invents a winner: `preregistration_d.md`
    inherits C's rule that a selection query is uniform over its selected set,
    and a set of two has no top-1. G0 asserts the oracle's set is a singleton,
    so `None` here is exactly the failure it is looking for.
    """
    if len(selected) == 1 and selected[0] in present:
        return selected[0]
    return None
