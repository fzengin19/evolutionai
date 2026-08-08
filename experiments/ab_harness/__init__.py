"""A/B harness -- Phase 9.5a, plan section A.3.

Compares two ``Lego`` button-configs under a matched CRN probe
(same seed, same data, same batch order) and emits a ``Verdict``
through the ``WinnerGate`` ABC. The harness is a *machine*: it does
NOT declare a winner on a real Lego configuration in 9.5a. The
\"plastik statiği yener\" campaign is a separate runtime step that
the user triggers after this phase closes (plan §A.3 row 165).

This package lives under ``experiments/`` by design: the
``experiments_forbidden`` import-linter contract (see
``tests/architecture/test_layering.py``) forbids ``evolutionai/`` from
importing anything under ``experiments/`` (one-way import). The
harness may import from ``evolutionai/`` (training loop, value
objects, model, data, core interfaces) but never the other way
around.

The pure-statistics submodule (``statistics.py``) MUST have zero
``evolutionai`` imports so it can be unit-tested in isolation and
later re-used by other experiments (or external tooling) without
dragging in the runtime graph. ``driver.py`` and ``evaluator.py``
ARE allowed to import from ``evolutionai/`` because they orchestrate
a real training loop.
"""

from __future__ import annotations

__all__: list[str] = []