"""Pure mutation action classification helpers."""
from __future__ import annotations

from typing import Literal

MutationType = Literal["atom", "micro", "depth", "dup", "topology", "width"]


def mutation_type(action: str) -> MutationType:
    if action.startswith("micro:"):
        return "micro"
    if action.startswith(("depth_add:", "depth_remove:")):
        return "depth"
    if action.startswith("dup:"):
        return "dup"
    if action.startswith("topology:"):
        return "topology"
    if action.startswith("width:"):
        return "width"
    if action.startswith("atom:") or ":" not in action:
        return "atom"
    raise ValueError(f"unknown mutation action prefix: {action!r}")


def same_type_streak(
    candidate_action: str,
    recent_commits: list[str | None],
    *,
    threshold: int = 3,
) -> int:
    """Return consecutive same-type streak length if it reaches threshold."""
    candidate_type = mutation_type(candidate_action)
    streak = 0
    for action in reversed(recent_commits):
        if action is None:
            break
        try:
            current_type = mutation_type(action)
        except ValueError:
            break
        if current_type != candidate_type:
            break
        streak += 1
    return streak if streak >= int(threshold) else 0
