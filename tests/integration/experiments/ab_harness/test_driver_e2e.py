"""Integration test for ``experiments.ab_harness.driver`` (Phase 9.5a).

Acceptance criterion C: harness end-to-end -- two REAL Lego configs
(e.g. ``exit_gate=True`` vs ``exit_gate=False``) drive a small probe
and produce a Verdict. Acceptance criterion A: same seed + same
config -> byte-equal Verdict across two ``run_ab_probe`` calls.

The VerdictKind is NOT pinned (the harness is a machine, not a
decision-maker; the campaign decides). What IS pinned: the Verdict
is well-formed and deterministic.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.config.growth import resolve_lego_preset
from evolutionai.core.types.records import VerdictKind
from evolutionai.model.lego.spec import build_lego_spec

from experiments.ab_harness.driver import run_ab_probe


BASE_ARCH = {
    "dim": 32,
    "vocab_size": 32,
    "max_seq_len": 8,
    "n_layers": 2,
    "n_heads": 4,
    "head_dim": 8,
}


def _preset_button(name: str, *, exit_gate: bool, exit_gate_max_iters: int = 2) -> dict:
    preset = resolve_lego_preset(name)
    spec = build_lego_spec(preset)
    return {
        "spec": {
            "name": spec.name,
            "layers": [dict(layer) for layer in spec.layers],
            "hyper_ports": list(spec.hyper_ports),
            "gate_type": spec.gate_type,
            "exit_gate": bool(exit_gate),
            "exit_gate_max_iters": int(exit_gate_max_iters),
            "extras": dict(spec.extras),
        }
    }


@pytest.mark.integration
def test_run_ab_probe_same_seed_byte_equal_verdict() -> None:
    """A) Determinism: two calls with the same seed + same configs
    produce byte-equal Verdict objects."""
    button = _preset_button("warm", exit_gate=False)
    v1 = run_ab_probe(
        BASE_ARCH, button, button, n_steps=3, seed=0,
        bootstrap_n=200,
    )
    v2 = run_ab_probe(
        BASE_ARCH, button, button, n_steps=3, seed=0,
        bootstrap_n=200,
    )
    assert v1.kind == v2.kind
    assert v1.score == v2.score
    assert v1.threshold == v2.threshold
    assert v1.reason == v2.reason


@pytest.mark.integration
def test_run_ab_probe_emits_well_formed_verdict() -> None:
    """C) End-to-end: two REAL Lego configs (warm exit_gate=False vs
    warm exit_gate=True) drive a small probe and produce a Verdict
    whose ``kind`` is in the canonical VerdictKind enum.
    """
    button_a = _preset_button("warm", exit_gate=False)
    button_b = _preset_button("warm", exit_gate=True, exit_gate_max_iters=2)
    verdict = run_ab_probe(
        BASE_ARCH, button_a, button_b, n_steps=3, seed=1,
        bootstrap_n=200, equivalence_margin=0.05,
    )
    assert isinstance(verdict.kind, VerdictKind)
    assert verdict.kind in (
        VerdictKind.WINNER, VerdictKind.REJECTED, VerdictKind.NO_OP,
    )
    assert isinstance(verdict.reason, str) and verdict.reason
    assert isinstance(verdict.score, float)
    assert isinstance(verdict.threshold, float)
    assert verdict.threshold == 0.05


@pytest.mark.integration
def test_run_ab_probe_accepts_preset_names() -> None:
    """Driver accepts preset name strings (not just dicts)."""
    v = run_ab_probe(
        BASE_ARCH, "warm", "dev", n_steps=2, seed=0, bootstrap_n=100,
    )
    assert isinstance(v.kind, VerdictKind)


@pytest.mark.integration
def test_run_ab_probe_different_seeds_can_differ() -> None:
    """Different seeds produce different probe draws; the verdict
    field bytes need NOT be equal across seeds. We only assert the
    Verdict is well-formed in both cases."""
    button = _preset_button("dev", exit_gate=True)
    v1 = run_ab_probe(BASE_ARCH, button, button, n_steps=2, seed=0)
    v2 = run_ab_probe(BASE_ARCH, button, button, n_steps=2, seed=1)
    assert isinstance(v1.kind, VerdictKind)
    assert isinstance(v2.kind, VerdictKind)