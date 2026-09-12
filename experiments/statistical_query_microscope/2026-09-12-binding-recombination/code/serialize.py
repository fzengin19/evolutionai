"""One scene, one JSON line, and back again without loss.

Prefix, target position and target are stored as three separate fields rather
than as one token list a reader has to slice correctly. A reader that slices
it wrong is a reader that silently trains on its own answer, and that is not a
mistake any downstream test would catch.
"""

from __future__ import annotations

import json

from . import corpus as C


def to_record(scene: C.Scene) -> dict:
    tokens = scene.tokens()
    at = scene.target_position
    return {
        "split": scene.split,
        "condition": scene.condition,
        "facts_per_scene": scene.facts_per_scene,
        "distance": scene.distance,
        "pair_id": scene.pair_id,
        "member": scene.member,
        "facts": [list(f) for f in scene.facts],
        "queried_at": scene.queried_at,
        "queried": list(scene.queried),
        "queried_block": C.block_of(*scene.queried),
        "prefix": list(tokens[:at]),
        "target_position": at,
        "target": tokens[at],
        "tokens": list(tokens),
    }


def order_of(record: dict) -> str:
    """Read the role order off the record's own tokens, not off a new field.

    The first fact is `agent, X, Y, ;`, so the token after the agent says which
    role was written first. Inferring it costs one comparison and keeps the
    record schema -- and therefore every corpus hash frozen before the
    vocabulary control existed -- exactly as it was.
    """
    return "aro" if record["tokens"][2] >= C.RELATION_BASE else "aor"


def from_record(record: dict) -> C.Scene:
    return C.Scene(
        facts=tuple(tuple(f) for f in record["facts"]),
        queried_at=record["queried_at"],
        split=record["split"],
        condition=record["condition"],
        facts_per_scene=record["facts_per_scene"],
        distance=record["distance"],
        pair_id=record["pair_id"],
        member=record["member"],
        fact_order=order_of(record),
    )


def dumps(scene: C.Scene) -> str:
    return json.dumps(to_record(scene), separators=(",", ":"), sort_keys=True)


def loads(line: str) -> C.Scene:
    return from_record(json.loads(line))
