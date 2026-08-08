"""M2 -- lego catalog + known-bad controls (pure, CPU, no model build).

Two candidate groups:
  * REASONABLE -- the shipped presets (`cold`/`warm`/`dev`, the single source of
    truth for known-good shapes) plus a small curated set of single-attention
    stacks. These bootstrap the "should not be flagged" side.
  * KNOWN-BAD CONTROLS -- the POSITIVE controls that make Phase 1 falsifiable.
    Each carries a `pathology` tag applied at INJECTION time (M3), separated by
    failure type so a construct-time failure is never counted as probe
    discrimination:
      - `non_fp_init`  : dock WITHOUT function-preserving zero-init -> the block
                         perturbs the base -> `identity_check` must fail.
      - `dead_island`  : the island gets no gradient -> `dead_gradient`.
      - `divergent`    : pathological init -> CRN loss rises above base.
      - `construct_fail`: an invalid axis value -> must NOT build at all
                         (a DISTINCT category, not probe-discrimination evidence).

This module only DESCRIBES candidates; building/docking/pathology-application is
M3's job. Everything here is a structural (axis-value) check -- no GPU, no model.
"""
from __future__ import annotations

from dataclasses import dataclass

from evolutionai.config.growth import resolve_lego_preset
from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec
from evolutionai.model.lego.spec import build_lego_spec

# Valid axis values -- mirrors the model registry (a structural check that needs
# no model build). A test locks these against the live registry if it drifts.
VALID_AXES: dict[str, frozenset[str]] = {
    "position": frozenset({"rope", "nope", "kerple", "latent"}),
    "attention": frozenset(
        {"softmax", "relu2", "differential", "sigmoid", "sparse", "mamba", "mamba2",
         "gdn"}
    ),
    "ffn": frozenset({"swiglu", "geglu", "vanilla", "relu2_ffn"}),
    "norm": frozenset({"pre_rms", "post_rms", "sandwich", "deep"}),
    "cross": frozenset({"none", "single_skip", "multi_skip", "hyper"}),
}

CONTROL_PATHOLOGIES: frozenset[str] = frozenset(
    {"non_fp_init", "dead_island", "divergent", "construct_fail"}
)


@dataclass(frozen=True)
class Candidate:
    """One catalog entry. `pathology` is None for reasonable candidates."""

    name: str
    kind: str  # "reasonable" | "control_bad"
    spec: LegoSpec
    pathology: str | None = None


def _layer(
    attention: str, position: str, *, ffn: str = "swiglu", norm: str = "pre_rms",
    cross: str = "none",
) -> dict:
    return {
        "position": position, "attention": attention, "ffn": ffn, "norm": norm,
        "cross": cross,
    }


def _pos_for(attention: str) -> str:
    # SSD/mamba/delta-rule axes carry position implicitly; attention axes
    # use rotary.
    return "nope" if attention in ("mamba", "mamba2", "gdn") else "rope"


def reasonable_candidates() -> list[Candidate]:
    out: list[Candidate] = []
    # Shipped presets verbatim -- the known-good shapes (plan agrees with code).
    for key in ("cold", "warm", "dev"):
        preset = resolve_lego_preset(key)
        out.append(
            Candidate(f"preset_{key}_{preset.name}", "reasonable", build_lego_spec(preset))
        )
    # Curated single-attention stacks, depth 1 and 2, no hyper-coupling.
    for attn in ("softmax", "sparse", "mamba2", "differential", "mamba"):
        pos = _pos_for(attn)
        for depth in (1, 2):
            name = f"{attn}_d{depth}"
            layers = tuple(_layer(attn, pos) for _ in range(depth))
            out.append(
                Candidate(name, "reasonable",
                          LegoSpec(name=name, layers=layers, gate_type=GATE_PLASTIC))
            )
    return out


def control_candidates() -> list[Candidate]:
    good = LegoSpec(
        name="ctrl_base", layers=(_layer("softmax", "rope"),), gate_type=GATE_PLASTIC
    )
    return [
        Candidate("control_non_fp_init", "control_bad", good, "non_fp_init"),
        Candidate("control_dead_island", "control_bad", good, "dead_island"),
        Candidate("control_divergent", "control_bad", good, "divergent"),
        # Deliberately invalid attention axis -> must fail to build.
        Candidate(
            "control_construct_fail", "control_bad",
            LegoSpec(name="ctrl_bad",
                     layers=(_layer("__nonexistent_axis__", "rope"),),
                     gate_type=GATE_PLASTIC),
            "construct_fail",
        ),
    ]


def all_candidates() -> list[Candidate]:
    return reasonable_candidates() + control_candidates()


def spec_axes_valid(spec: LegoSpec) -> tuple[bool, str]:
    """True iff every layer's five axes are known-valid values."""
    for i, layer in enumerate(spec.layers):
        for axis, valid in VALID_AXES.items():
            v = layer.get(axis)
            if v not in valid:
                return False, f"layer{i}.{axis}={v!r}"
    return True, ""
