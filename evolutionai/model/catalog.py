"""Engine catalog hash (SPEC v2 — product-line phase A1).

The ``catalog_hash`` pins the lego / axis kinds the engine has shipped
with at base-build time. A growth commit must run against a network
whose catalog matches the one captured in the run-state; a mismatch is
a hard error (no silent adoption), so a campaign operator who edits the
Lego / axis registry sees the failure at the FIRST growth attempt, not
weeks into a long run.

Hash payload (canonical JSON, sorted keys, no whitespace):

    {
        "generator_version": <str>,   # ENGINE_GENERATOR_VERSION
        "axis_kinds": {               # registered kind names per axis
            "position":  [...sorted...],
            "attention": [...sorted...],
            "ffn":       [...sorted...],
            "norm":      [...sorted...],
            "cross":     [...sorted...],
        },
        "lego_presets": {             # registered Lego presets + their
            "<name>": [               # per-layer axis-kind variants
                {"position": ..., "attention": ..., "ffn": ...,
                 "norm": ..., "cross": ...},
                ...,
            ],
            ...,
        },
    }

The hash is SHA-256 hex of the canonical JSON. The lego presets and
the axis registry are read AT HASH TIME (not at import time) so a
late registration in a downstream module cannot silently change a
hash captured earlier in the run.

Bumping ``ENGINE_GENERATOR_VERSION`` invalidates every existing
checkpoint (the saved hash will no longer match) -- a deliberate
escape hatch for catastrophic engine changes where continuing to
grow against the old catalog would be unsound.
"""

from __future__ import annotations

import hashlib
import json

# Bump ONLY when the engine's structural semantics change in a way
# that makes an in-flight growth campaign unsound (e.g. a new axis
# kind with different mamba2 SSD semantics, or a lego preset whose
# shape changed). Cosmetic edits (a new axis kind that is never used
# by any active preset) leave the hash untouched; bump at the same
# commit that introduces the breaking change so the in-flight runs
# see the explicit rejection at the first growth attempt.
ENGINE_GENERATOR_VERSION = "1"


def compute_catalog_hash(
    *,
    generator_version: str = ENGINE_GENERATOR_VERSION,
    registry=None,
) -> str:
    """Return the SHA-256 hex of the canonical catalog JSON.

    Args:
        generator_version: the engine's generator-version constant
            (``ENGINE_GENERATOR_VERSION`` by default).
        registry: an optional ``AxisRegistry`` to hash against. When
            ``None`` (the default) the live ``AxisRegistry.default()``
            is read at hash time -- the call does not pin a registry,
            so a test fixture can inject a custom registry.

    Returns:
        64-character lower-case hex SHA-256 digest.
    """
    if registry is None:
        from evolutionai.model.registry import AxisRegistry

        registry = AxisRegistry.default()

    # The composite ``AxisRegistry.default()`` exposes per-axis
    # family registries via classmethods (``registry.position()``
    # returns the position family registry). Calling as a method
    # matters -- ``registry.position`` is a function, not the
    # family registry.
    position_reg = registry.position()
    attention_reg = registry.attention()
    ffn_reg = registry.ffn()
    norm_reg = registry.norm()
    cross_reg = registry.cross()

    # Local import to keep the value-object layer (config/) free of
    # layer-2 imports at module load time. ``LEGO_PRESETS`` is a
    # frozen mapping of ``name -> LegoPreset``; the hash reads only
    # the names + per-layer axis-kind dicts (the variant identifiers).
    from evolutionai.config.growth import LEGO_PRESETS

    payload: dict = {
        "generator_version": str(generator_version),
        "axis_kinds": {
            "position": sorted(position_reg.kinds()),
            "attention": sorted(attention_reg.kinds()),
            "ffn": sorted(ffn_reg.kinds()),
            "norm": sorted(norm_reg.kinds()),
            "cross": sorted(cross_reg.kinds()),
        },
        "lego_presets": {
            name: [dict(layer) for layer in preset.layers]
            for name, preset in sorted(LEGO_PRESETS.items())
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


__all__ = ["ENGINE_GENERATOR_VERSION", "compute_catalog_hash"]
