"""Base dimensions + Lego presets for the mutable network (Layer 1; plan §3.8).

Phase 9a delta: ``LegoPreset`` value-object carries the cold/warm/dev
configs for the building-block growth lane. The preset carries a
``name`` (stable identifier consumed by ``LegoSpec.name``), a
``layers`` tuple of inner axis dicts (one per Lego-internal layer), a
``hyper_ports`` tuple of base-tap indices the Lego reads from, an
``exit_gate`` flag, and (Phase 9b) a ``gate_type`` selector.

Phase 9b delta: ``gate_type`` is one of ``"plastic"`` (default,
learnable DockingGate) or ``"static"`` (frozen DockingGate). All three
shipped presets (``A_seq``, ``B_ctx``, ``C_hybrid``) use ``"plastic"``
— the hyper-coupled ``C_hybrid`` preset in particular MUST be
plastic so its gate can drift during training; a static
hyper-coupled gate would be a permanent zero-add and the test C
prior-canliligi evidence would silently fail. Heterogeneous
gate-type composition is constructed at test time, not via preset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from evolutionai.core.interfaces.lego import GATE_PLASTIC, GATE_TYPES


@dataclass
class GrowthConfig:
    """Base dimensions for the mutable network (Layer 1)."""

    min_layers: int = 4
    max_layers: int = 24
    width_choices: tuple[int, ...] = (256, 384, 512, 640, 768)
    depth_step: int = 1
    mutation_budget_per_tournament: int = 8
    tournament_interval_steps: int = 1000


@dataclass(frozen=True)
class LegoPreset:
    """A named Lego type config (Phase 9a, Phase 9b gate_type).

    The preset is the public, human-editable form of a ``LegoSpec``.
    Wiring builds the matching ``LegoSpec`` from the preset at
    composition-root time (plan §3.8 — concrete instantiation only in
    ``orchestration/wiring.py``).

    Attributes:
        name: Stable identifier (``"A_seq"``, ``"B_ctx"``, ``"C_hybrid"``).
        layers: One axis dict per Lego-internal layer. Each dict has
            the same five-axis shape as a ``MindNetwork`` block spec
            (``position``, ``attention``, ``ffn``, ``norm``, ``cross``).
        hyper_ports: Indices into the captured base hidden states.
            Empty tuple = no hyper-coupling (pure passthrough Lego).
        gate_type: ``"plastic"`` (default) or ``"static"``. Controls
            whether the Lego's ``DockingGate`` is in the trainable
            island.
        exit_gate: Whether the Lego runs a bounded gated recurrence
            (Phase 9c; fixed-iteration, NOT ACT/ponder-style
            dynamic halting).
        exit_gate_max_iters: Number of inner-stack passes inside the
            Lego when ``exit_gate=True``. ``1`` disables the loop;
            ``2`` (default) means one extra pass. Lives in the
            preset so the recurrence configuration is editable
            per-preset (Faz 9.5 A/B harness, etc.).
        extras: Catch-all for axis-specific inner knobs.
    """

    name: str
    layers: tuple[dict, ...]
    hyper_ports: tuple[int, ...] = field(default_factory=tuple)
    gate_type: str = GATE_PLASTIC
    exit_gate: bool = False
    exit_gate_max_iters: int = 2
    extras: dict[str, int | float | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("LegoPreset.name must be a non-empty string")
        if not self.layers:
            raise ValueError(
                f"LegoPreset({self.name!r}) must carry at least one inner layer"
            )
        if self.gate_type not in GATE_TYPES:
            raise ValueError(
                f"LegoPreset({self.name!r}) gate_type must be one of "
                f"{sorted(GATE_TYPES)}; got {self.gate_type!r}"
            )
        if self.exit_gate_max_iters < 1:
            raise ValueError(
                f"LegoPreset({self.name!r}) exit_gate_max_iters must be "
                f">= 1; got {self.exit_gate_max_iters}"
            )
        seen: set[int] = set()
        for port in self.hyper_ports:
            if not isinstance(port, int) or port < 0:
                raise ValueError(
                    f"LegoPreset({self.name!r}) hyper_ports must be non-negative "
                    f"ints; got {port!r}"
                )
            if port in seen:
                raise ValueError(
                    f"LegoPreset({self.name!r}) hyper_ports has duplicate index {port}"
                )
            seen.add(port)


# Phase 9a presets (plan §A.1 names: A_seq / B_ctx / C_hybrid). Each
# preset carries one or two inner layers so a Lego can grow from a
# single Block up to a stacked two-Block sub-network. hyper_ports is
# empty for A_seq / B_ctx (no hyper-coupling in this phase) and (0,)
# for C_hybrid so the second inner layer can attend to the base
# hidden state two blocks upstream.

_LEGO_A_SEQ = LegoPreset(
    name="A_seq",
    layers=(
        {
            "position": "rope",
            "attention": "mamba",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        },
        {
            "position": "rope",
            "attention": "mamba",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        },
    ),
)

_LEGO_B_CTX = LegoPreset(
    name="B_ctx",
    layers=(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        },
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        },
    ),
)

_LEGO_C_HYBRID = LegoPreset(
    name="C_hybrid",
    layers=(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        },
        {
            "position": "rope",
            "attention": "mamba",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        },
    ),
    hyper_ports=(0,),
)


LEGO_PRESETS: dict[str, LegoPreset] = {
    "cold": _LEGO_A_SEQ,
    "warm": _LEGO_B_CTX,
    "dev": _LEGO_C_HYBRID,
}


# ---------------------------------------------------------------------------
# Genesis hybrid base -- memory-hierarchy per-layer spec (ported from the
# ``mind`` archive's Genesis hybrid base to the evolutionai axis names +
# Mamba-2/SSD).
#
# Brain-inspired memory hierarchy (NOT a biological copy): softmax layers give
# global grounding at the endpoints, mamba2 (SSD) layers carry long-range
# state (NoPE -- the SSM encodes position implicitly), and sparse (windowed)
# layers do local exact recall. The deep half (i >= 60%) adds hyper
# cross-connections (identity at init -> function-preserving) for gradient
# flow. Uniform dim throughout (no transition tax). This is only the STARTING
# shape; the growth engine mutates it live.
#
# vs the archive: attention "mamba" -> "mamba2" (SSD fast path) and
# "sparse_softmax" -> "sparse" (the registered windowed axis name).
# ---------------------------------------------------------------------------


def genesis_hybrid_block_specs(n_layers: int = 16) -> tuple[dict[str, str], ...]:
    """Return the Genesis memory-hierarchy per-layer block specs.

    (2026-07-05 redesign, docs/plans/2026-07-05-new-base-redesign-plan.md.)
    Bottom layers are LOCAL (Turkish morphology resolves in micro-context,
    so no O(n^2) global attention on un-abstracted raw tokens): a global
    layer only appears after some abstraction. Mixing by PRECEDENCE:
      1. the 25/50/75% marks + the last layer -> softmax (the 4 globals)
      2. odd index -> mamba2 (NoPE, long-range SSM memory)
      3. else -> sparse (RoPE, windowed local recall)
    Only 4 O(n^2) softmax layers keep the frozen base cheap when the
    sequence length is extended later. (The interior globals were meant to
    be differential; the binding experiment returned NO-GO -- differential
    does not beat softmax at seq<=256 -- so they are softmax; differential
    stays a growth-time challenger.) Deep 40% carry a hyper cross.

    The committed cross has no dead twin: ``MindNetwork`` now defaults
    ``base_cross`` to the no-op ``"none"`` (not the new-cross kind), so a
    hyper layer becomes ``MaskedCross(none, hyper)`` at mask=1 -- the spec
    only needs to carry ``cross``.
    """
    if n_layers < 2:
        raise ValueError(f"genesis base needs >= 2 layers; got {n_layers}")
    deep_start = int(n_layers * 0.6)  # hyper on the deep tail (i >= 60%)
    globals_ = {
        max(1, round(n_layers * 0.25)),
        round(n_layers * 0.5),
        round(n_layers * 0.75),
        n_layers - 1,
    }
    specs: list[dict[str, str]] = []
    for i in range(n_layers):
        cross = "hyper" if i >= deep_start else "none"
        if i in globals_:
            attention, position = "softmax", "rope"  # global (after abstraction)
        elif i % 2 == 1:
            attention, position = "mamba2", "nope"  # long-range SSM memory
        else:
            attention, position = "sparse", "rope"  # windowed local recall
        specs.append(
            {
                "position": position,
                "attention": attention,
                "ffn": "swiglu",
                "norm": "pre_rms",
                "cross": cross,
            }
        )
    return tuple(specs)


def resolve_lego_preset(name: str) -> LegoPreset:
    """Return the Lego preset registered under ``name``.

    Raises ``KeyError`` when the preset is unknown — the failure mode
    matches the registry's ``build`` API so the upper-level
    ``GrowthController`` gets a clean error before it commits.
    """
    try:
        return LEGO_PRESETS[name]
    except KeyError as exc:
        raise KeyError(
            f"unknown Lego preset {name!r}; available: {sorted(LEGO_PRESETS)}"
        ) from exc