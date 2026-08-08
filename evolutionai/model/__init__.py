"""Layer 2 model package: mutable networks, axes, and architecture records.

The five model axes (position, attention, ffn, norm, cross) live under
``evolutionai.model.axes``. The concrete mutable network ``MindNetwork``
is the canonical swappable implementation; concrete instantiation
happens exclusively in ``evolutionai.orchestration.wiring``.
"""
