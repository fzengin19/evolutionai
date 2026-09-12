"""The structural candidates of `preregistration_c.md` section 9.3, plus the union.

`key_union` is nominated by `exploratory_dev_diagnosis.md` and is NOT a G2
candidate: it enters the test side only through a pre-registration written
before test is opened. It is here because the diagnosis asks whether the model's
small candidate set IS this set, which is a question about set overlap and about
where errors land -- never about whether the answer is inside it, which is
arithmetic (`|key_union| = 3` and the truth is always in it).

Like the shortcut bases, each query returns a distribution over U-scene with no
smoothing, and an empty selection falls back to uniform over U-scene and is
counted.
"""

from __future__ import annotations

QUERY_IDS = (
    "key_relation", "key_object",
    "key_window_1", "key_window_2", "key_window_3",
    "key_union",
)

WINDOWED = {"key_window_1": 1, "key_window_2": 2, "key_window_3": 3}


def _uniform(agents) -> dict:
    return {agent: 1.0 / len(agents) for agent in agents}


def _selected(selection, agents) -> tuple[dict, bool]:
    """`(distribution, was_empty)` -- the empty case is uniform and is counted."""
    kept = [agent for agent in dict.fromkeys(selection) if agent in agents]
    if not kept:
        return _uniform(agents), True
    return {agent: 1.0 / len(kept) for agent in kept}, False


def relation_matches(record) -> list[int]:
    _, relation, _ = record["queried"]
    return [a for a, r, _o in record["facts"] if r == relation]


def object_matches(record) -> list[int]:
    _, _, obj = record["queried"]
    return [a for a, _r, o in record["facts"] if o == obj]


def union_agents(record) -> list[int]:
    return list(dict.fromkeys(relation_matches(record) + object_matches(record)))


def distractors(record) -> tuple[int | None, int | None]:
    """The two half-match agents that are not the answer, named apart.

    `relation_distractors = object_distractors = 1` makes each of these exactly
    one agent; `None` would mean the generator's constraint had been broken, so
    the caller can assert on it rather than average over it.
    """
    truth = record["queried"][0]
    by_relation = [a for a in relation_matches(record) if a != truth]
    by_object = [a for a in object_matches(record) if a != truth]
    return (
        by_relation[0] if len(by_relation) == 1 else None,
        by_object[0] if len(by_object) == 1 else None,
    )


def key_relation(record, agents):
    return _selected(relation_matches(record), agents)


def key_object(record, agents):
    return _selected(object_matches(record), agents)


def key_union(record, agents):
    return _selected(union_agents(record), agents)


def key_window(record, agents, width: int):
    """`key_exact` restricted to the last `width` facts before the query.

    The query block sits after every fact, so "searching back at most k facts
    from the query" is the last k facts of the scene. `distance` is how far back
    the queried fact sits, so the key is found exactly when `distance < width`.
    """
    _, relation, obj = record["queried"]
    window = record["facts"][max(0, len(record["facts"]) - width):]
    return _selected([a for a, r, o in window if r == relation and o == obj], agents)


QUERIES = {
    "key_relation": key_relation,
    "key_object": key_object,
    "key_union": key_union,
    "key_window_1": lambda record, agents: key_window(record, agents, 1),
    "key_window_2": lambda record, agents: key_window(record, agents, 2),
    "key_window_3": lambda record, agents: key_window(record, agents, 3),
}
