"""A4 data-season curriculum rotation (master plan §8.2, Faz 8).

The training corpus mixing ratio shifts across the run as a curriculum:

  Phase 1 (warmup, 0 → 5K steps):     100% Turkish-general — stable ramp
  Phase 2 (bilingual, 5K → 30K):       70% Turkish + 30% English — baseline
  Phase 3 (season, 30K → ∞):           bucket-led rotation, dominant bucket
                                       changes every `season_period` steps:
                                       tr_general → en_general → tr_long →
                                       code → recall → tr_general → ...

This module is **pure**: it tells the data sampler "what mixing weights to
use at step N". The actual data sampling is the engine's job (it asks here,
then draws batches from the corresponding corpora in those proportions).

Buckets referenced by `season_mix` must exist in the bucket dict the engine
passes in. Missing buckets get 0 weight — they don't crash the rotation,
which lets V0 (2 buckets) work with the same curriculum logic Faz 11+ uses
(5 buckets).
"""
from __future__ import annotations

from dataclasses import dataclass


# Default phase thresholds. Calibration only — engine reads from SeasonConfig.
@dataclass(frozen=True)
class SeasonConfig:
    """Curriculum phase boundaries + season rotation period."""

    warmup_end_step: int = 5000
    bilingual_end_step: int = 30000

    # In phase 3, which bucket dominates? Rotation order (looped) and
    # `season_period` steps per dominant slot.
    rotation: tuple[str, ...] = (
        "tr_general", "en_general", "tr_long", "code", "recall",
    )
    season_period: int = 10000

    # Bucket-name aliases used in V0 vs V1 corpora. V0 only has `tr_dev`/
    # `en_dev`; we map them to "tr_general" / "en_general" in the rotation.
    aliases: tuple[tuple[str, str], ...] = (
        ("tr_general", "tr_dev"),
        ("en_general", "en_dev"),
    )

    # In the dominant slot, what fraction of batches come from the dominant
    # bucket vs others? 0.6 → 60% dominant, 40% spread over the rest.
    dominant_share: float = 0.6


SEASON = SeasonConfig()


def _alias(name: str, cfg: SeasonConfig) -> str:
    """Map rotation names like 'tr_general' to actual corpus keys like 'tr_dev'."""
    for canonical, alias in cfg.aliases:
        if name == canonical:
            return alias
    return name


def season_mix(
    step: int,
    available_buckets: list[str],
    cfg: SeasonConfig = SEASON,
) -> dict[str, float]:
    """Return mixing weights over `available_buckets` for the given step.

    Returned dict sums to 1.0 (or close to it modulo float rounding); buckets
    not relevant at this step get 0. The engine uses these as sampling
    probabilities when drawing a training batch.

    Examples:
      - step=0:    100% tr_general (mapped to tr_dev if that's the V0 alias)
      - step=10000:  70% tr / 30% en
      - step=50000: 60% (current dominant slot) / 40% spread over rest
    """
    if not available_buckets:
        return {}

    avail = set(available_buckets)

    # Phase 1 — warmup: 100% Turkish-general
    if step < cfg.warmup_end_step:
        tr = _alias("tr_general", cfg)
        weights: dict[str, float] = {b: 0.0 for b in available_buckets}
        if tr in avail:
            weights[tr] = 1.0
            return weights
        # Fallback: uniform if we don't have the canonical TR bucket.
        return {b: 1.0 / len(available_buckets) for b in available_buckets}

    # Phase 2 — bilingual: 70% TR, 30% EN
    if step < cfg.bilingual_end_step:
        tr = _alias("tr_general", cfg)
        en = _alias("en_general", cfg)
        weights: dict[str, float] = {b: 0.0 for b in available_buckets}
        if tr in avail and en in avail:
            weights[tr] = 0.7
            weights[en] = 0.3
            return weights
        # If only one of the two exists, give it 100%.
        if tr in avail:
            weights[tr] = 1.0
            return weights
        if en in avail:
            weights[en] = 1.0
            return weights
        return {b: 1.0 / len(available_buckets) for b in available_buckets}

    # Phase 3 — season rotation. Pick the dominant slot for this step.
    elapsed = step - cfg.bilingual_end_step
    slot_idx = (elapsed // cfg.season_period) % len(cfg.rotation)
    dominant_canonical = cfg.rotation[slot_idx]
    dominant = _alias(dominant_canonical, cfg)

    weights = {b: 0.0 for b in available_buckets}
    if dominant in avail:
        weights[dominant] = cfg.dominant_share
        # Spread the remainder over the OTHER available buckets evenly.
        others = [b for b in available_buckets if b != dominant]
        if others:
            share = (1.0 - cfg.dominant_share) / len(others)
            for b in others:
                weights[b] = share
        else:
            weights[dominant] = 1.0
    else:
        # The current dominant bucket isn't in `available_buckets` (e.g. V0
        # only has 2 buckets but rotation points at tr_long). Fall back to
        # uniform across whatever we have so training doesn't stall.
        n = len(available_buckets)
        for b in available_buckets:
            weights[b] = 1.0 / n
    return weights


def current_phase(step: int, cfg: SeasonConfig = SEASON) -> str:
    """Human-readable phase name for the UI / arena_log."""
    if step < cfg.warmup_end_step:
        return "warmup"
    if step < cfg.bilingual_end_step:
        return "bilingual"
    return "season"


def dominant_bucket(step: int, cfg: SeasonConfig = SEASON) -> str | None:
    """Return the canonical dominant-bucket name in phase 3 (None in earlier phases)."""
    if step < cfg.bilingual_end_step:
        return None
    elapsed = step - cfg.bilingual_end_step
    slot_idx = (elapsed // cfg.season_period) % len(cfg.rotation)
    return cfg.rotation[slot_idx]
