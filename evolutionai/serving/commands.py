"""CommandBus: the UI's only write channel into a live run (plan D-B).

Master plan §A.6 D5: commands NEVER touch the model, the optimizer, or
CUDA. The bus writes one sentinel file -- ``<run_dir>/STOP`` -- which
the runner's ``stop_flag`` reads at the step boundary (see
``evolutionai.runtime.stop_sentinel``). This module deliberately
imports no torch (a test locks that).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evolutionai.runtime.stop_sentinel import STOP_SENTINEL_NAME
from evolutionai.serving.paths import safe_run_dir


class CommandBus:
    """Sentinel-file command writer for run directories."""

    def __init__(self, runs_root: Path) -> None:
        self._runs_root = Path(runs_root)

    def stop_path(self, run_id: str) -> Path:
        return safe_run_dir(self._runs_root, run_id) / STOP_SENTINEL_NAME

    def request_stop(self, run_id: str) -> dict[str, Any]:
        """Create the STOP sentinel (idempotent).

        The runner sees it within its poll interval, writes a closing
        checkpoint and exits 0; ``--resume`` continues byte-exactly.
        """
        path = self.stop_path(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        already = path.exists()
        if not already:
            path.touch()
        return {"path": str(path), "already_requested": bool(already)}

    def stop_requested(self, run_id: str) -> bool:
        return self.stop_path(run_id).exists()

    def clear_stop(self, run_id: str) -> bool:
        """Remove a pending stop request (e.g. operator changed their
        mind before the runner polled). Returns whether one existed."""
        path = self.stop_path(run_id)
        try:
            existed = path.exists()
            if existed:
                path.unlink()
            return existed
        except OSError:
            return False
