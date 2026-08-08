"""Name to config resolver (Layer 1; plan §3.8).

The UI sends a preset name; it is resolved here. No business logic -- just a
name lookup table. Only ``cold``, ``warm`` and ``dev`` are registered
(plan §3.9-B).
"""

from __future__ import annotations

from evolutionai.config.train import TrainConfig, cold, dev, warm

PRESETS: dict[str, TrainConfig] = {
    "cold": cold,
    "warm": warm,
    "dev": dev,
}


def resolve_train(preset_name: str) -> TrainConfig:
    """Resolve a train preset name to a TrainConfig instance.

    Raises ``KeyError`` with a helpful message listing available presets
    if ``preset_name`` is not in ``PRESETS``.
    """
    if preset_name not in PRESETS:
        available = sorted(PRESETS.keys())
        raise KeyError(
            f"Unknown train preset '{preset_name}'. "
            f"Available: {available}. "
            f"Allowed: cold, warm, dev (plan §3.9-B)."
        )
    return PRESETS[preset_name]
