"""Signal collector / diagnostics (Layer 1; plan §3.8)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SignalsConfig:
    """Signal collector / diagnostics (Layer 1)."""

    enabled: bool = True
    snapshot_every_n_steps: int = 50
    diagnostic_metrics: tuple[str, ...] = (
        "loss",
        "grad_norm",
        "activation_norm",
        "param_norm",
        "lr",
        "wall_time",
    )
