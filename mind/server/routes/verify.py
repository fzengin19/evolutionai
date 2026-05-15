"""Faz 0 verification routes — wraps scripts/verify_rocm.run_all() over HTTP."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter


_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


router = APIRouter()


@router.post("/rocm")
def verify_rocm() -> dict[str, Any]:
    """Run the 5-check ROCm/PyTorch smoke from scripts/verify_rocm.py."""
    import verify_rocm  # type: ignore[import-not-found]
    return verify_rocm.run_all()
