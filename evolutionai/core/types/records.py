"""Architecture records and runtime result records (plan §3)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


@dataclass(frozen=True)
class ArchitectureRecord:
    """Captured snapshot of a network's architecture (plan §3.2).

    Round-trip invariant: capture → rebuild → state_dict strict load (#6).

    Phase 9a delta: ``lego_specs`` carries a per-block Lego
    specification (parallel to ``block_specs``). ``None`` at index ``i``
    means plain ``MaskedBlock``; a dict at index ``i`` means
    ``MaskedBlock(IdentityBlock, LegoBlockImpl(dict))``. Default
    ``None`` preserves backwards-compat with snapshots captured before
    Phase 9a.
    """

    n_blocks: int
    block_specs: tuple[dict, ...]  # one per block, opaque payload
    cross_specs: tuple[dict, ...]
    dim: int
    vocab_size: int
    max_seq_len: int
    # First-class attention shape metadata. Required for the rebuild
    # path to reproduce the captured network exactly (plan §3.2 ABC
    # contract — every layer-2 composition site needs the attention
    # shape to wire attention axes); a heuristic dim // 4 silently
    # corrupts state-dict strict-load for any non-default shape.
    n_heads: int
    head_dim: int
    # FactorizedEmbedding rank. Default 0 = plain nn.Embedding.
    # rank > 0 changes the state-dict keys (embed.factor, embed.proj,
    # embed.head_weight) so round-trip must persist it.
    factorized_emb_rank: int = 0
    # Per-head Q/K RMSNorm flag (network-level). Adds ``q_norm`` /
    # ``k_norm`` params to every attention axis, so the rebuild path
    # must persist it or state-dict strict-load fails after a
    # snapshot / rollback / resume. Default False = archive-compatible.
    qk_norm: bool = False
    # FFN width multiplier (hidden_dim = ffn_mult * dim). Default 4 =
    # pre-existing Block behaviour, so snapshots captured before this
    # field rebuild identically.
    ffn_mult: int = 4
    # Parallel Lego spec per block (Phase 9a). ``None`` ⇒ plain Block;
    # a dict ⇒ ``MaskedBlock(IdentityBlock, LegoBlockImpl(dict))``.
    # Length MUST equal ``n_blocks`` when not ``None``. Absent in older
    # snapshots; ``rebuild`` defaults to ``None`` for backwards-compat.
    lego_specs: tuple[dict | None, ...] | None = None
    # Per-block wrapper fidelity (2026-08-22, real v9 campaign crash).
    # ``True`` at index ``i`` means block ``i`` was built through the
    # injected ``masked_block_factory`` (its class differs from plain
    # ``MaskedBlock``, e.g. a campaign's ``GatelessResidualMaskedBlock``
    # dock) -- the rebuild MUST route exactly that block through the
    # same factory. ``False`` = plain ``MaskedBlock`` even when the
    # block carries a Lego spec (a base's EMBEDDED Legos are built
    # plain; uniformly factory-wrapping them adds phantom submodules
    # like ``residual_proj.weight`` and strict-load fails with missing
    # keys). ``None`` = legacy snapshot without the field; rebuild then
    # keeps the post-93d28be uniform behaviour (every Lego-form block
    # through the factory). Length MUST equal ``n_blocks`` when not
    # ``None``.
    custom_wrapper_flags: tuple[bool, ...] | None = None


class VerdictKind(StrEnum):
    """Tournament outcome."""

    WINNER = "winner"
    REJECTED = "rejected"
    NO_OP = "no_op"


@dataclass(frozen=True)
class Verdict:
    """Outcome of a WinnerGate decision (plan §3.5)."""

    kind: VerdictKind
    reason: str
    score: float | None = None
    threshold: float | None = None


class FireDecisionKind(StrEnum):
    """PlateauDetector outcome."""

    FIRE = "fire"
    WAIT = "wait"
    ABORT = "abort"


@dataclass(frozen=True)
class FireDecision:
    """Plateau detector's verdict on whether to trigger a tournament."""

    kind: FireDecisionKind
    reason: str
    confidence: float = 0.0


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of a probe (trial training run) for a candidate.

    The optional ``snapshot`` and ``descriptor`` fields are NOT
    part of the frozen value-object (Snapshot is a value-object too
    but its net_state is a deeply nested dict; carrying it as a
    field would bloat callers). Callers that need to roll back
    receive the snapshot via the probe's return-path wrapper, or
    capture one themselves before calling ``probe.run``.
    """

    candidate_id: str
    final_loss: float
    steps_used: int
    baseline_loss: float
    converged: bool
    reason: str = ""


@dataclass(frozen=True)
class IntegrationReport:
    """Outcome of an IntegrationStrategy (plan §3.4)."""

    steps_used: int
    final_loss: float
    converged: bool
    reason: str


@dataclass(frozen=True)
class SignalSnapshot:
    """Captured network signals at a forward pass (plan §3 — signals layer)."""

    block_idx: int
    metrics: dict[str, float]
    timestamp: float


@dataclass(frozen=True)
class SegmentResult:
    """Outcome of a single TrainLoop.run_segment call (plan §3.7).

    Returned by the step-loop owner to its driver (Probe / IntegrationStrategy).
    Carries the minimum data needed for downstream decisions: the closing
    loss of the segment, the step count, and any forward-pass metrics
    captured along the way.
    """

    closing_loss: float
    steps_used: int
    loss_curve: tuple[float, ...]  # bounded; truncation is up to the impl
    extras: dict[str, float]


@dataclass(frozen=True)
class Snapshot:
    """Captured model + optimizer + scaler state (plan §3.5 StateStore).

    Used by ``StateStore.capture`` and ``StateStore.restore`` to round-trip
    the trainable state of a network. The wrapper fields are typed as
    ``Any`` because the concrete payload shapes (model state dict,
    optimizer state dict, GradScaler state, RNG tensor) are produced
    and consumed by higher-layer ``StateStore`` impls -- this
    value-object only carries the immutable metadata needed to identify
    and re-load a snapshot. ``Any`` (vs. ``object``) lets mypy accept
    downstream attribute / item access without scattering per-call-site
    ``cast`` calls.

    ``arch_record`` is the captured ``ArchitectureRecord`` (plan §3.2).
    When the live architecture has been mutated (depth_add, etc.) the
    restore path rebuilds the network from this record so the index-
    shift / key-collision class of bugs is impossible by construction
    (plan §A.6 D1: "rollback = structural delete, no zombies").
    Optional for backward compatibility with snapshots captured by
    older ``StateStore`` impls that predate this field.
    """

    step: int
    net_state: Any
    optim_state: Any
    scaler_state: Any | None = None
    rng_state: Any | None = None
    arch_record: ArchitectureRecord | None = None


@dataclass(frozen=True)
class InitContext:
    """Context passed to ``InitStrategy.init`` when initialising a new
    mutation's freshly-built module (plan §3.3).

    Carries the minimum info the init strategy needs to produce a
    function-preserving initialisation (Net2Wider / SPARKLING-RMS / zero-init):
    the source mutation descriptor, the target index, and any extra params.
    """

    target_idx: int
    descriptor_kind: str
    extra: dict[str, float]


# ---------------------------------------------------------------------------
# Phase 4 (training/) value-objects — plan §6 row 4
# ---------------------------------------------------------------------------


class OptimizerKind(StrEnum):
    """Trainable optimizer selection (plan §3.6).

    Swappable via ``OptimizerFactory`` implementations. AdamW is the default
    for stable training; Normuon is an experimental second-order-ish optimiser
    used in tournament comparisons (plan §3.4).
    """

    ADAMW = "adamw"
    NORMUON = "normuon"


class ScheduleKind(StrEnum):
    """Learning-rate schedule selection (plan §3.6).

    ``SkyLadder`` is the default (warmup -> plateau -> cooldown stairs);
    ``WSD`` is the warmup-stabilise-decay schedule.
    """

    SKYLADDER = "skyladder"
    WSD = "wsd"


class PrecisionKind(StrEnum):
    """Numeric precision selection (plan §3.6, invariant #10).

    ``BF16`` never constructs a ``GradScaler`` (bf16 has enough dynamic
    range that loss scaling is harmful). ``FP16`` requires a scaler to
    prevent underflow in the backward pass. ``FP32`` is the unaccelerated
    baseline.
    """

    FP32 = "fp32"
    BF16 = "bf16"
    FP16 = "fp16"


@dataclass(frozen=True)
class PrecisionContext:
    """Precision + scaler state for the training loop (plan §3.6, #10).

    The ``scaler`` field is intentionally typed as ``object`` because the
    concrete class is ``torch.cuda.amp.GradScaler`` for FP16 and ``None``
    for FP32 / BF16 — kept loose to avoid leaking torch.cuda into the
    value-object layer.
    """

    kind: PrecisionKind
    scaler_enabled: bool
    scaler: object | None = None  # type: ignore[type-arg]


@dataclass(frozen=True)
class BatchPlan:
    """The campaign-resolved batch shape (plan §B1).

    A ``BatchPlan`` is a value-object that fully describes how one
    effective optimization step is composed: ``accum_steps`` micro-batches
    of ``micro_batch`` rows of ``seq_len`` tokens, summing to
    ``effective_tokens``. ``target_tokens_per_step`` is preserved verbatim
    from policy so the campaign contract is auditable even when the
    effective batch overshoots (ceil, not round-down).

    ``frozen=True`` is load-bearing: ``apply_batch_plan`` and any consumer
    (checkpoint extra, run-state pickle, growth hook) reads all 5 fields
    and MUST NOT mutate. Partial population is impossible -- callers that
    do not know all 5 fields must derive them via
    :func:`evolutionai.training.batch_policy.build_batch_plan`.
    """

    micro_batch: int
    accum_steps: int
    seq_len: int
    target_tokens_per_step: int
    effective_tokens: int

    @classmethod
    def build(
        cls,
        *,
        target_tokens: int,
        micro_batch: int,
        seq_len: int,
        accum_steps: int,
    ) -> "BatchPlan":
        """Sanctioned factory: every consumer reads a fully-populated
        ``BatchPlan`` and never half-populates. Plan §B1 pins this as
        the ONLY allowed construction path -- ``BatchPlan(...)``
        direct instantiation is reserved for ``wiring.py`` and the
        test surface; runtime helpers (batch policy, scripts) MUST
        call this factory.

        The factory lives on the value-object (``core/types``) so the
        architecture gate ``tests/architecture/test_layering.py``
        permits it; ``evolutionai.training.batch_policy`` would be
        flagged otherwise (concrete instantiation outside wiring +
        value-object layers, plan §3.8 / §3.9-A).
        """
        return cls(
            micro_batch=micro_batch,
            accum_steps=accum_steps,
            seq_len=seq_len,
            target_tokens_per_step=target_tokens,
            effective_tokens=micro_batch * accum_steps * seq_len,
        )


class LossOutput:
    """Structured loss output from a ``LossFn`` (plan §3.6).

    ``scalar_tensor`` is the differentiable tensor consumed by
    ``backward()``; ``scalar`` is its detached float shadow used by
    telemetry and aggregation paths. ``per_token`` is the mean over
    non-ignored targets (may be ``None`` for losses without a target
    mask). ``extras`` carries auxiliary values the loss wants to surface
    (label-smooth KLD, focal gamma term, etc.).

    ``token_count`` is the UNCLAMPED count of non-ignored target
    positions feeding the loss (plan §A0). It is the weight the loss
    contributes to a downstream token-weighted aggregation and the
    gradient magnitude a micro-step must ``/=`` to compose with
    ``accum_steps`` siblings in a single effective step. It is
    intentionally NOT clamped: ``0`` is a load-bearing invariant for
    fully-ignored batches (poisoned-window signal); aggregators must
    short-circuit on ``count == 0`` rather than substitute a fake
    denominator. Default is ``1`` for backwards compatibility with
    call-sites that pre-date the §A0 contract; ``LossFn`` implementations
    MUST overwrite it with the true count.

    Deferred mode (hot-path sync budget): a loss on the training hot
    path may construct this record WITHOUT eager floats — pass
    ``scalar=None`` and (optionally) ``token_count_tensor=`` a 0-dim
    device tensor instead of ``token_count``. The float shadows are
    then materialized LAZILY on first attribute access (one device
    sync at the reader's cadence, not between forward and backward).
    Callers that never touch ``.scalar`` / ``.token_count`` (the
    train loop's micro-step) pay no sync at all. Eager constructions
    keep byte-identical behavior.
    """

    __slots__ = (
        "scalar_tensor",
        "extras",
        "token_count_tensor",
        "_scalar",
        "_per_token",
        "_token_count",
        "_deferred",
    )

    def __init__(
        self,
        scalar_tensor: object,
        scalar: float | None = None,
        per_token: float | None = None,
        extras: dict[str, float] | None = None,
        token_count: int | None = None,
        *,
        token_count_tensor: object | None = None,
    ) -> None:
        self.scalar_tensor = scalar_tensor
        self.extras = extras
        self.token_count_tensor = token_count_tensor
        self._scalar = scalar
        self._per_token = per_token
        self._token_count = token_count
        self._deferred = scalar is None

    @property
    def scalar(self) -> float:
        if self._scalar is None:
            tensor = self.scalar_tensor
            detach = getattr(tensor, "detach", None)
            self._scalar = (
                float(detach().item()) if callable(detach) else float(tensor)  # type: ignore[arg-type]
            )
        return self._scalar

    @property
    def per_token(self) -> float | None:
        if self._per_token is not None:
            return self._per_token
        # Deferred constructions come from mean-reduced losses where the
        # per-token mean IS the scalar; eager constructions keep the
        # explicit ``None`` ("no target mask") semantics.
        return self.scalar if self._deferred else None

    @property
    def token_count(self) -> int:
        if self._token_count is None:
            if self.token_count_tensor is not None:
                self._token_count = int(self.token_count_tensor.item())  # type: ignore[union-attr]
            else:
                self._token_count = 1
        return self._token_count


@dataclass
class EngineReport:
    """Phase 11a value-object: the top-level engine lifecycle
    outcome.

    Lives in ``core.types`` (Layer 0) so the ``orchestration``
    layer may instantiate / consume it without violating the
    concrete-only-in-wiring rule (plan §3.8 / §3.9-A). The
    ``EngineSM.run`` method returns one of these; the
    campaign runner / test surface consumes it.

    Attributes:
        state: terminal state machine value (``"DONE"``).
        warm_steps: total warm-phase steps consumed.
        growth_report: ``GrowthReport.__dict__`` from the
            inner growth controller (commits / rollbacks /
            rounds / ``final_loss`` / ``final_block_count``).
    """

    state: str
    warm_steps: int
    growth_report: dict[str, Any]
