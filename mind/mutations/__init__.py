"""mind/mutations — evolutionary mutation operators for MindModel."""
from __future__ import annotations

from mind.mutations.atom_swap import AtomSwap
from mind.mutations.micro import MicroMutation
from mind.mutations.macro_depth import DepthAdd, DepthRemove
from mind.mutations.topology import TopologyMutation
from mind.mutations.macro_width import WidthGrow
from mind.mutations.duplication import Duplicate
from mind.mutations.identity import IdentityBlock
from mind.mutations.warm_init import warm_init, WarmInitReport
from mind.mutations._shape import first_param_device, infer_block_shape
from mind.mutations.dispatcher import (
    MutationApplyResult,
    enumerate_all_actions,
    apply,
    apply_result,
    absorb,
)

__all__ = [
    "AtomSwap",
    "MicroMutation",
    "DepthAdd",
    "DepthRemove",
    "TopologyMutation",
    "WidthGrow",
    "Duplicate",
    "IdentityBlock",
    "warm_init",
    "WarmInitReport",
    "first_param_device",
    "infer_block_shape",
    "enumerate_all_actions",
    "MutationApplyResult",
    "apply",
    "apply_result",
    "absorb",
]
