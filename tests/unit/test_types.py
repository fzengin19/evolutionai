"""Value-object invariants for core/types (plan §3.3, §3.5, §3.7)."""

from __future__ import annotations

import dataclasses

import pytest
from evolutionai.core.types import (
    ArchitectureRecord,
    MutationDescriptor,
    MutationHandle,
    MutationKind,
    RunState,
)
from evolutionai.core.types.descriptors import TransitionRewire
from evolutionai.core.types.progress import RunStatePhase


@pytest.mark.unit
def test_mutation_descriptor_frozen() -> None:
    """``MutationDescriptor`` is frozen: mutation raises ``FrozenInstanceError``."""
    descriptor = MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        descriptor.target_idx = 7  # type: ignore[misc]


@pytest.mark.unit
def test_mutation_descriptor_equality() -> None:
    """Equal fields imply equality; differing fields imply inequality."""
    a = MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=3)
    b = MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=3)
    c = MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=4)
    d = MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=None)
    assert a == b, "Two same-field MutationDescriptors must compare equal"
    assert a != c, "Different target_idx must break equality"
    assert a != d, "Different target_idx must break equality"


@pytest.mark.unit
def test_mutation_kind_enum_values() -> None:
    """``DEPTH_ADD`` is the only surviving kind in Phase 9.5b -- the
    dead operator-stack entries (atom_swap, micro, duplicate,
    depth_remove, depth_explorer, width_grow, topology) were
    removed in commit 1.
    """
    actual = {member.name for member in MutationKind}
    assert actual == {"DEPTH_ADD"}, (
        f"MutationKind must contain exactly DEPTH_ADD after Phase 9.5b; "
        f"got {sorted(actual)}"
    )


@pytest.mark.unit
def test_run_state_construction() -> None:
    """``RunState`` is constructible and exposes its fields as readable attributes."""
    state = RunState(
        phase=RunStatePhase.STEADY,
        remaining_budget_steps=1000,
        remaining_budget_mutations=5,
        current_tournament_id="t-001",
        last_committed_step=42,
    )
    assert state.phase == RunStatePhase.STEADY
    assert state.remaining_budget_steps == 1000
    assert state.remaining_budget_mutations == 5
    assert state.current_tournament_id == "t-001"
    assert state.last_committed_step == 42


@pytest.mark.unit
def test_architecture_record_roundtrip() -> None:
    """``ArchitectureRecord`` builds, repr's, and compares equal (frozen dataclass).

    Note: ``block_specs`` and ``cross_specs`` carry dict payloads, so the
    record itself is not hashable — equality is the load-bearing invariant.
    """
    record = ArchitectureRecord(
        n_blocks=4,
        block_specs=({"axis": "rope"}, {"axis": "rope"}),
        cross_specs=(),
        dim=512,
        vocab_size=1000,
        max_seq_len=128,
        n_heads=8,
        head_dim=64,
        factorized_emb_rank=0,
    )
    text = repr(record)
    assert "ArchitectureRecord" in text
    assert "n_blocks=4" in text
    same = ArchitectureRecord(
        n_blocks=4,
        block_specs=({"axis": "rope"}, {"axis": "rope"}),
        cross_specs=(),
        dim=512,
        vocab_size=1000,
        max_seq_len=128,
        n_heads=8,
        head_dim=64,
        factorized_emb_rank=0,
    )
    assert record == same
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.n_blocks = 5  # type: ignore[misc]


@pytest.mark.unit
def test_transition_rewire_defaults() -> None:
    """``TransitionRewire`` defaults to ``needs_t_in=False`` / ``needs_t_out=False``."""
    rewire = TransitionRewire()
    assert rewire.needs_t_in is False
    assert rewire.needs_t_out is False
    assert rewire.in_dim is None
    assert rewire.out_dim is None


@pytest.mark.unit
def test_mutation_handle_is_mutable() -> None:
    """``MutationHandle`` is intentionally mutable (carries a live nn.Module)."""
    descriptor = MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=1)
    handle = MutationHandle(
        wrapped=None,  # type: ignore[arg-type]
        target_idx=1,
        op=descriptor.kind,
    )
    handle.target_idx = 2
    assert handle.target_idx == 2
    handle.removes_slot = True
    assert handle.removes_slot is True
