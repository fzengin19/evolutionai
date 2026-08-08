"""Single source of truth for amp dtype (bf16/fp16/fp32).

Layer 1 owns the canonical precision-name -> torch-dtype mapping
(plan section 2). The mapping is a pure string lookup so this module
never instantiates a value-object dataclass from a non-value-object
layer (plan section 3.8 composition-root rule). The
``PrecisionContext``-typed ``autocast_dtype`` helper lives in
``evolutionai.training.precision`` and re-exports the same mapping.
"""

from __future__ import annotations

import torch

_AMP_DTYPE_BY_NAME: dict[str, torch.dtype | None] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": None,
}


def amp_dtype_for_name(name: str) -> torch.dtype | None:
    """Return the autocast dtype for ``name``, or ``None`` for fp32.

    Strict: unknown names raise ``ValueError``.
    """
    if name not in _AMP_DTYPE_BY_NAME:
        raise ValueError(
            f"unknown precision name {name!r}; expected one of {sorted(_AMP_DTYPE_BY_NAME)}"
        )
    return _AMP_DTYPE_BY_NAME[name]


__all__ = ["amp_dtype_for_name"]
