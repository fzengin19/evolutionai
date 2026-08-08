"""Arm definitions for the KDA / AttnRes pilot.

Every arm is the SAME skeleton -- 6 blocks, softmax alternating with a linear
attention, swiglu + pre_rms -- so the only thing that varies between arms is
the axis kind under test. Linear-attention layers take ``nope`` (their decay +
short conv carry position); softmax layers take ``rope``.

The experiment is the caller: it INJECTS these specs into the engine's own
``ModelBuilder``. Nothing here patches or subclasses production code.
"""

from __future__ import annotations

N_LAYERS = 6

# (attention kind used on the odd layers, cross kind used on every layer)
ARMS: dict[str, dict[str, str]] = {
    "hybrid_gdn": {"linear": "gdn", "cross": "none"},
    "hybrid_kda": {"linear": "kda", "cross": "none"},
    "gdn_attnres": {"linear": "gdn", "cross": "attn_res"},
    # Input-INDEPENDENCE control: same sources and parameter count as
    # gdn_attnres, pseudo-query frozen at zero => uniform weights forever.
    # This is the arm that isolates "input-dependent weighting" from
    # "differenced sources" (see injected_registry.py).
    "gdn_attnres_uniform": {"linear": "gdn", "cross": "attn_res_uniform"},
    "gdn_multiskip": {"linear": "gdn", "cross": "multi_skip"},
}

CONTROL = "hybrid_gdn"

_NOPE_ATTENTION = frozenset({"gdn", "kda", "mamba", "mamba2", "mamba3"})


def block_specs(arm: str) -> tuple[dict[str, str], ...]:
    """Per-block axis kinds for ``arm`` (the ModelBuilder ``block_specs``)."""
    cfg = ARMS[arm]
    specs: list[dict[str, str]] = []
    for idx in range(N_LAYERS):
        attention = "softmax" if idx % 2 == 0 else cfg["linear"]
        specs.append(
            {
                "position": "nope" if attention in _NOPE_ATTENTION else "rope",
                "attention": attention,
                "ffn": "swiglu",
                "norm": "pre_rms",
                # Block 0 has no prior to attend over; leaving the kind uniform
                # keeps the state_dict shape comparable and costs one no-op.
                "cross": cfg["cross"],
            }
        )
    return tuple(specs)
