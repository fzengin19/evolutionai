"""Faz 2a tokenizer routes — wraps scripts/verify_tokenizer.run_all()."""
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
def tokenizer_smoke() -> dict[str, Any]:
    """Run the 6-check tokenizer smoke (load + vocab + specials + round-trip + chat)."""
    import verify_tokenizer  # type: ignore[import-not-found]
    return verify_tokenizer.run_all()
