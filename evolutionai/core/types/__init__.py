"""Value-object types shared across all layers (frozen dataclasses, enums)."""

from evolutionai.core.types.descriptors import (
    MutationDescriptor,
    MutationHandle,
    MutationKind,
    TransitionRewire,
)
from evolutionai.core.types.kuark import AxisKind, KuarkConfig
from evolutionai.core.types.progress import Bests, ProgressSnapshot, RunState
from evolutionai.core.types.records import (
    ArchitectureRecord,
    FireDecision,
    InitContext,
    IntegrationReport,
    LossOutput,
    OptimizerKind,
    PrecisionContext,
    PrecisionKind,
    ProbeResult,
    ScheduleKind,
    SegmentResult,
    SignalSnapshot,
    Snapshot,
    Verdict,
)
from evolutionai.core.types.stats import MaterialGains, PairedStats

__all__ = [
    "ArchitectureRecord",
    "AxisKind",
    "Bests",
    "FireDecision",
    "InitContext",
    "IntegrationReport",
    "KuarkConfig",
    "LossOutput",
    "MaterialGains",
    "MutationDescriptor",
    "MutationHandle",
    "MutationKind",
    "OptimizerKind",
    "PairedStats",
    "PrecisionContext",
    "PrecisionKind",
    "ProbeResult",
    "ProgressSnapshot",
    "RunState",
    "ScheduleKind",
    "SegmentResult",
    "SignalSnapshot",
    "Snapshot",
    "TransitionRewire",
    "Verdict",
]
