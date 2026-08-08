"""LegoSpec build helper (Layer 2; plan section 3.8).

The ``LegoSpec`` value-object lives in ``evolutionai.core.interfaces.lego``
(Layer 0, the contracts layer). This module is the Layer-2 adapter that
turns a ``LegoPreset`` (Layer 1) into a concrete ``LegoSpec`` ready for
instantiation.

The build is deterministic and side-effect-free: given a preset, the
returned ``LegoSpec`` is identical across calls (no implicit RNG, no
time-dependent state). Layer 2 composition sites may call
``build_lego_spec`` because ``LegoPreset`` is itself a Layer-1 value
object that does not count as a "concrete" graph node under section
3.9's mechanical gate.
"""

from __future__ import annotations

from evolutionai.config.growth import LegoPreset
from evolutionai.core.interfaces.lego import LegoSpec

__all__ = ["build_lego_spec"]


def build_lego_spec(preset: LegoPreset) -> LegoSpec:
    """Turn a ``LegoPreset`` into a frozen ``LegoSpec``."""
    return LegoSpec(
        name=preset.name,
        layers=tuple(dict(layer) for layer in preset.layers),
        hyper_ports=tuple(preset.hyper_ports),
        gate_type=str(preset.gate_type),
        exit_gate=bool(preset.exit_gate),
        exit_gate_max_iters=int(preset.exit_gate_max_iters),
        extras=dict(preset.extras),
    )