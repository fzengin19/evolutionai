"""Runtime / device / VRAM policy and file system paths (Layer 1; plan §3.8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Paths:
    """File system paths (Layer 1)."""

    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent
    )
    tokenizer_assets_dir: Path = field(
        default_factory=lambda: (
            Path(__file__).resolve().parent.parent.parent / "data" / "tokenizer_assets"
        ).resolve()
    )
    data_tokenized: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent / "data" / "tokenized"
    )
    checkpoints_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent / "checkpoints"
    )
    experiments_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent / "experiments"
    )
