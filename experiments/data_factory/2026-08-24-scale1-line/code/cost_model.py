"""Cost and serving-shape quantities computed ANALYTICALLY from the spec.

Protocol section 5.D. Two things make this family worth its own module:

* `flops_per_token` needs no measurement, which makes it the ONLY cost signal
  available at PROPOSAL stage -- before a single step is spent on a candidate.
* `state_bytes_per_token` and `kv_growth_class` are the difference between a
  constant-state block and one whose state grows linearly with context. The
  generator mixes softmax attention with mamba-family, gated-delta, sparse and
  differential variants, and at serving time that difference is enormous.
  Today it is invisible in our data; a block that lowers loss while making
  inference cost grow with context looks identical to one that does not.

Every number here is a MODEL, not a measurement, and it says so: the counts
are leading-order and ignore norms, biases and elementwise work. They are
comparable ACROSS candidates, which is what they are for. Measured throughput
is recorded separately and never replaced by these.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Mapping, Sequence

from .row_contract import MeasurementStatus

#: Bytes per stored element at serving precision. bf16 is what this project
#: trains and serves at; stated here so the arithmetic is auditable.
BYTES_PER_ELEMENT = 2


class KVGrowthClass(str, Enum):
    """How a block's per-sequence state scales with context length."""

    #: State is bounded by the block's own size: mamba-family, gated delta.
    CONSTANT = "constant"
    #: State grows with every token: any block keeping a key/value cache.
    LINEAR_IN_CONTEXT = "linear_in_context"
    #: Sub-linear, e.g. a block attending to a fixed-size window or a sparse
    #: subset. Recorded distinctly rather than rounded to one of the others.
    SUBLINEAR_IN_CONTEXT = "sublinear_in_context"


#: Which attention family each registered kind belongs to, for cost purposes.
#: Kinds are cited by their real registry names -- a citation is not a name
#: this line chose (protocol H11).
_KV_GROWTH_BY_ATTENTION: dict[str, KVGrowthClass] = {
    "softmax": KVGrowthClass.LINEAR_IN_CONTEXT,
    "relu2": KVGrowthClass.LINEAR_IN_CONTEXT,
    "sigmoid": KVGrowthClass.LINEAR_IN_CONTEXT,
    "differential": KVGrowthClass.LINEAR_IN_CONTEXT,
    "sparse": KVGrowthClass.SUBLINEAR_IN_CONTEXT,
    "mamba": KVGrowthClass.CONSTANT,
    "mamba2": KVGrowthClass.CONSTANT,
    "mamba3": KVGrowthClass.CONSTANT,
    "mamba3_mimo": KVGrowthClass.CONSTANT,
    "gdn": KVGrowthClass.CONSTANT,
    "kda": KVGrowthClass.CONSTANT,
}

#: Differential attention runs two attention maps and subtracts them, so its
#: quadratic term and its cache are both doubled.
_ATTENTION_MAP_MULTIPLIER: dict[str, float] = {"differential": 2.0}

#: Sparse attention attends to a fraction of the context. The fraction is a
#: MODELLING ASSUMPTION, recorded as such: it makes sparse blocks comparable
#: to dense ones without claiming to be their measured cost.
SPARSE_ATTENDED_FRACTION = 0.25

#: Gated FFN families compute two projections into the hidden width before
#: combining them, so their first matmul is twice a vanilla FFN's.
_GATED_FFN_KINDS = frozenset({"swiglu", "geglu"})


@dataclass(frozen=True)
class CostModel:
    """The analytic cost family of one candidate block."""

    flops_per_token: float
    attention_flops_per_token: float
    ffn_flops_per_token: float
    state_bytes_per_token: int
    kv_growth_class: str
    parameter_bytes: int
    model_is_analytic: bool = True

    def as_row_block(self) -> dict[str, object]:
        return asdict(self)


def kv_growth_class(attention_kind: str) -> KVGrowthClass:
    """Classify an attention kind. Unknown kinds raise rather than default.

    Defaulting an unrecognised kind to `constant` would understate the serving
    cost of exactly the blocks we know least about.
    """
    try:
        return _KV_GROWTH_BY_ATTENTION[str(attention_kind)]
    except KeyError as exc:
        raise ValueError(
            f"unknown attention kind {attention_kind!r}; add it to the cost "
            "model deliberately rather than letting it default"
        ) from exc


def attention_flops_per_token(
    *,
    attention_kind: str,
    dim: int,
    n_heads: int,
    head_dim: int,
    seq_len: int,
) -> float:
    """Leading-order forward FLOPs per token for one attention layer.

    Two terms: the projections, which are linear in the token, and the
    attention map itself, which is linear in the SEQUENCE for each token --
    i.e. quadratic per sequence. A constant-state family has no map term; its
    recurrence is folded into the projection term as a linear pass.
    """
    inner = int(n_heads) * int(head_dim)
    # q, k, v and the output projection: four dim x inner matmuls, 2 FLOPs
    # each (one multiply, one add).
    projection = 4.0 * 2.0 * int(dim) * inner

    growth = kv_growth_class(attention_kind)
    if growth is KVGrowthClass.CONSTANT:
        # A recurrent scan touches its state once per token. The state is the
        # inner width, so the term is linear rather than sequence-dependent.
        return projection + 2.0 * inner

    attended = float(seq_len)
    if growth is KVGrowthClass.SUBLINEAR_IN_CONTEXT:
        attended *= SPARSE_ATTENDED_FRACTION
    # Scores and the value-weighted sum: two inner x attended matmuls.
    mapped = 2.0 * 2.0 * inner * attended
    mapped *= _ATTENTION_MAP_MULTIPLIER.get(str(attention_kind), 1.0)
    return projection + mapped


def ffn_flops_per_token(*, ffn_kind: str, dim: int, hidden_mult: float) -> float:
    """Leading-order forward FLOPs per token for one feed-forward layer."""
    hidden = float(dim) * float(hidden_mult)
    projections = 3.0 if str(ffn_kind) in _GATED_FFN_KINDS else 2.0
    return projections * 2.0 * float(dim) * hidden


def state_bytes_per_token(
    *,
    attention_kind: str,
    n_heads: int,
    head_dim: int,
    depth: int,
) -> int:
    """Serving state added per token of context, in bytes.

    A constant-state block adds NOTHING per token -- its state is bounded by
    its own size -- so this is zero for the mamba family and for gated delta.
    A cached block stores a key and a value per layer per token.
    """
    if kv_growth_class(attention_kind) is KVGrowthClass.CONSTANT:
        return 0
    inner = int(n_heads) * int(head_dim)
    per_layer = 2 * inner * BYTES_PER_ELEMENT
    per_layer *= int(_ATTENTION_MAP_MULTIPLIER.get(str(attention_kind), 1.0))
    if kv_growth_class(attention_kind) is KVGrowthClass.SUBLINEAR_IN_CONTEXT:
        per_layer = int(per_layer * SPARSE_ATTENDED_FRACTION)
    return per_layer * int(depth)


def build(
    *,
    attention_kind: str,
    ffn_kind: str,
    dim: int,
    n_heads: int,
    head_dim: int,
    ffn_hidden_mult: float,
    depth: int,
    seq_len: int,
    trainable_params: int,
) -> CostModel:
    """The whole analytic family for one candidate spec.

    Available at PROPOSAL stage: everything here comes from the spec, so a
    candidate can be costed before it is probed.
    """
    per_layer_attention = attention_flops_per_token(
        attention_kind=attention_kind,
        dim=dim,
        n_heads=n_heads,
        head_dim=head_dim,
        seq_len=seq_len,
    )
    per_layer_ffn = ffn_flops_per_token(
        ffn_kind=ffn_kind, dim=dim, hidden_mult=ffn_hidden_mult
    )
    attention_total = per_layer_attention * int(depth)
    ffn_total = per_layer_ffn * int(depth)
    return CostModel(
        flops_per_token=attention_total + ffn_total,
        attention_flops_per_token=attention_total,
        ffn_flops_per_token=ffn_total,
        state_bytes_per_token=state_bytes_per_token(
            attention_kind=attention_kind,
            n_heads=n_heads,
            head_dim=head_dim,
            depth=depth,
        ),
        kv_growth_class=kv_growth_class(attention_kind).value,
        parameter_bytes=int(trainable_params) * BYTES_PER_ELEMENT,
    )


def as_cost_block(
    *,
    analytic: CostModel,
    measured: Mapping[str, Any] | None = None,
    memory: Mapping[str, Any] | None = None,
    memory_trace: Mapping[str, Any] | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """Assemble the whole section 5.D block for one row.

    The analytic and the measured halves are kept in NAMED sub-blocks rather
    than flattened together, because they answer the same question with
    different authority: one is a model of what the block would cost, the
    other is what it did cost on this device on this day. Flattening them
    would leave a reader holding twelve numbers with no way to tell which is
    which, and the analytic half is the one that exists at proposal stage.

    A row where the probe never ran still carries the analytic half in full --
    that is the point of it -- and says so with a status and a reason.
    """
    measurable = measured is not None and memory is not None
    return {
        "status": (
            MeasurementStatus.MEASURED.value
            if measurable
            else MeasurementStatus.NOT_MEASURABLE.value
        ),
        "reason": "" if measurable else str(reason or "the probe ran no steps"),
        "analytic": analytic.as_row_block(),
        "measured": dict(measured) if measured is not None else None,
        "memory": dict(memory) if memory is not None else None,
        # Present on EVERY row, including a candidate nothing could build:
        # `before_dock` and `after_restore` exist whether or not a dock
        # succeeded, and a dock that raised partway can still have leaked.
        "memory_trace": dict(memory_trace) if memory_trace else None,
    }


def decompose_memory(
    *, peak_reserved_bytes: int, parameter_bytes: int, optimizer_state_bytes: int
) -> dict[str, int]:
    """Split one opaque peak into the three things it is made of.

    Activation bytes are what is LEFT after parameters and optimizer state,
    which is the only way to get at them without instrumenting every layer.
    The residual is clamped at zero and the fact that it was clamped is
    recorded, because a negative residual means the three numbers were not
    measured on the same scope -- a real defect, not a rounding artifact.
    """
    residual = int(peak_reserved_bytes) - int(parameter_bytes) - int(
        optimizer_state_bytes
    )
    return {
        "peak_reserved_bytes": int(peak_reserved_bytes),
        "parameter_bytes": int(parameter_bytes),
        "optimizer_state_bytes": int(optimizer_state_bytes),
        "activation_bytes": max(0, residual),
        "decomposition_inconsistent": residual < 0,
    }


#: The four moments of the section 6.4 memory trace, in the order they are
#: taken. The order is part of the meaning: `before_dock` after `after_dock`
#: would silently turn "the cost of holding this candidate" into its negative.
MEMORY_TRACE_POINTS: tuple[str, ...] = (
    "before_dock",
    "after_dock",
    "peak",
    "after_restore",
)


def memory_trace_point(
    name: str, reading: Mapping[str, Any] | None, reason: str = ""
) -> dict[str, Any]:
    """One point of the trace, measured or honestly absent.

    A point that could not be taken keeps its place in the trace with a
    reason, exactly as a capture point does. Dropping it would leave a
    shorter trace, and a shorter trace reads as a probe that took fewer
    measurements rather than one whose reader could not answer.
    """
    if name not in MEMORY_TRACE_POINTS:
        raise ValueError(f"{name!r} is not one of the trace points {MEMORY_TRACE_POINTS}")
    if reading is None:
        return {
            "point": name,
            "status": MeasurementStatus.NOT_MEASURABLE.value,
            "reason": str(reason or "the memory reader could not answer"),
            "allocated_bytes": None,
            "reserved_bytes": None,
        }
    return {
        "point": name,
        "status": MeasurementStatus.MEASURED.value,
        "reason": "",
        "allocated_bytes": _optional_int(reading.get("allocated_bytes")),
        "reserved_bytes": _optional_int(reading.get("reserved_bytes")),
    }


def memory_trace(points: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The whole trace, plus the one number it exists to produce.

    `leak_bytes` is `after_restore - before_dock`. It is the only measurement
    in the line that can notice a probe which does not give the memory back,
    and a probe that leaks corrupts every event after it: the next candidate
    starts higher and looks more expensive than it is. It is `None` when
    either end of the subtraction is missing -- an unmeasurable difference,
    never a zero, because zero is the answer that means "no leak".
    """
    ordered = [dict(point) for point in points]
    baseline = _measured_allocated(ordered, "before_dock")
    final = _measured_allocated(ordered, "after_restore")
    leak = None if baseline is None or final is None else int(final - baseline)
    return {
        "points": ordered,
        "leak_bytes": leak,
        # A flag rather than a halt. Halts are pre-registered; a threshold
        # invented here would be a constant living in code, which section 9
        # forbids for exactly the reason that it could be tuned after the
        # data is seen.
        "leaked": bool(leak is not None and leak > 0),
    }


def _measured_allocated(points: Sequence[Mapping[str, Any]], name: str) -> int | None:
    for point in points:
        if point.get("point") != name:
            continue
        if point.get("status") != MeasurementStatus.MEASURED.value:
            return None
        value = point.get("allocated_bytes")
        return None if value is None else int(value)
    return None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
