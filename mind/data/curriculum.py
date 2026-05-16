"""Curriculum mixer — A4 data-season rotation (master plan §8.2, §11).

This module is the canonical location per the Master Plan file-tree (§11).
The actual logic lives in `mind/evolution/season.py` to keep evolution-specific
code out of the data package. This file re-exports the public API so callers
can use `from mind.data import season_mix` rather than reaching into the
evolution subpackage.

Phase 1 (warmup, 0 → 5K steps):     100% Turkish-general — stable ramp
Phase 2 (bilingual, 5K → 30K):       70% Turkish + 30% English — baseline
Phase 3 (season, 30K → ∞):          bucket-led rotation, dominant bucket
                                     changes every `season_period` steps:
                                     tr_general → en_general → tr_long →
                                     code → recall → tr_general → ...

See also: `mind/evolution/season.py` for the reference implementation.
"""

from __future__ import annotations

# Re-export the full public API from the evolution package.
from mind.evolution.season import (
    SeasonConfig,
    SEASON,
    current_phase,
    dominant_bucket,
    season_mix,
)

__all__ = [
    "SeasonConfig",
    "SEASON",
    "current_phase",
    "dominant_bucket",
    "season_mix",
]
