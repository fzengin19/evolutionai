"""Frozen serving-layer constants (faz11-12 plan D-G).

NO KNOB CREEP: none of these is a user knob. ``scripts/serve.py`` is
flagless; changing a value here is a deliberate commit. Only the
entrypoint script reads this module -- serving business logic receives
everything via constructor injection (plan §3.8).
"""

from __future__ import annotations

from pathlib import Path

SERVING_HOST = "127.0.0.1"
SERVING_PORT = 8700

# Root under which every run directory lives; run ids are RELATIVE
# paths below it (e.g. "base/main"), validated by the path guard.
RUNS_ROOT = Path("runs")
