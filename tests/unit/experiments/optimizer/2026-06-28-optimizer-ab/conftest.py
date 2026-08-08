"""Pytest configuration for the optimizer A/B tests.

The runner lives under a directory whose name contains
hyphens (``2026-06-28-optimizer-ab``) so it cannot be
imported as a normal ``experiments.optimizer.*`` submodule.
We inject the runner's directory onto ``sys.path`` here so
the test module can do a clean ``import run_optimizer_ab``.
The runtime is unaffected -- the runner is invoked as a
script via ``python3 experiments/optimizer/2026-06-28-optimizer-ab/code/run_optimizer_ab.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_RUNNER_DIR = (
    Path(__file__).resolve()
    .parents[5]
    / "experiments"
    / "optimizer"
    / "2026-06-28-optimizer-ab"
    / "code"
).resolve()
if str(_RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(_RUNNER_DIR))