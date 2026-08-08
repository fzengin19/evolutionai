"""Five model axes (position, attention, ffn, norm, cross).

Each axis is a sub-package exposing its own ABC and concrete
implementations. The composition root (``evolutionai.orchestration.wiring``)
is the only place that picks a concrete axis factory.
"""
