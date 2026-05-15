"""Faz 1 verification routes — wraps scripts/verify_v0.run_all()."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter


_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


router = APIRouter()


@router.post("/smoke")
def v0_smoke() -> dict[str, Any]:
    """Run the 6-check V0 seed smoke (build + param count + forward + 5-step train)."""
    import verify_v0  # type: ignore[import-not-found]
    return verify_v0.run_all()
