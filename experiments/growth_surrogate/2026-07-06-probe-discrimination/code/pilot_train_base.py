#!/usr/bin/env python3
"""Back-compat wrapper: the ~8.9M direct-tied scale-1 base is just `scale == 1`.

The real, generic path is `train_scaled_base.py --scale S`. This wrapper exists only so
the historical command keeps working; it forwards to `--scale 1`:

    ~/.venvs/evolutionai-mamba/bin/python \
        experiments/growth_surrogate/2026-07-06-probe-discrimination/code/pilot_train_base.py

Output: runs/base/scale_1/checkpoints/ (NEVER runs/base/main). Resume is automatic.
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main(argv: list[str] | None = None) -> int:
    from train_scaled_base import main as scaled_main
    return scaled_main(["--scale", "1", *(argv or [])])


if __name__ == "__main__":
    raise SystemExit(main())
