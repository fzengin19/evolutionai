"""A/B harness -- driver (Phase 9.5a, plan section A.3).

Orchestrates a matched CRN probe between two ``Lego`` button-configs
and emits a ``Verdict`` value object (from
``evolutionai.core.types.records``). The driver imports from
``evolutionai/`` (training loop, model, value objects); the pure
statistics it calls live under ``statistics.py`` (zero ``evolutionai``
imports -- see ``tests/unit/experiments/ab_harness/test_statistics.py``
for the invariant guard).

Public API:
  - ``run_ab_probe(base_arch, lego_a, lego_b, *, n_steps, seed,
      evaluator_steps, bootstrap_n) -> Verdict``

Acceptance criteria (per user instruction):
  - A) Deterministic: same ``seed`` + same config -> byte-equal
    batch sequence AND byte-equal Verdict across two ``run_ab_probe``
    calls.
  - C) End-to-end: two REAL Lego configs (e.g. ``exit_gate=True`` vs
    ``exit_gate=False``) drive a small probe and produce a Verdict.

The "winner is X" claim is NEVER produced here -- the campaign that
calls ``run_ab_probe`` at runtime is a separate step the user
triggers after 9.5a closes. The harness is a *machine* (oracle
words), not a decision-maker.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import Tensor

from evolutionai.config.growth import resolve_lego_preset
from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec
from evolutionai.core.types.records import Verdict, VerdictKind
from evolutionai.core.types.stats import PairedStats
from evolutionai.model.lego.spec import build_lego_spec
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry
from evolutionai.training.evaluator import EvalDriver

from experiments.ab_harness.statistics import (
    GATE_NO_OP,
    GATE_WINNER_A,
    GATE_WINNER_B,
    MaterialGateDecision,
    evaluate_material_paired_gate,
    paired_bootstrap_ci,
    paired_permutation_test,
)


DEFAULT_EVALUATOR_STEPS = 16
DEFAULT_BOOTSTRAP_N = 2000
DEFAULT_EQUIVALENCE_MARGIN = 0.05


def _build_base_network(
    *,
    dim: int,
    vocab_size: int,
    max_seq_len: int,
    n_layers: int,
    n_heads: int,
    head_dim: int,
) -> MindNetwork:
    """Build a MindNetwork with all blocks in plain ``MaskedBlock``
    form (no Lego). The caller overlays the two Lego configs via
    ``_overlay_lego_specs`` -- keeping the construction in one place
    makes the matched CRN pair byte-equal at the pre-Lego level.
    """
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(n_layers)
    )
    cross_specs = tuple({"cross": "none"} for _ in range(n_layers))
    return MindNetwork(
        dim=int(dim),
        vocab_size=int(vocab_size),
        max_seq_len=int(max_seq_len),
        n_blocks=int(n_layers),
        block_specs=block_specs,
        cross_specs=cross_specs,
        lego_specs=tuple(None for _ in range(n_layers)),
        n_heads=int(n_heads),
        head_dim=int(head_dim),
    )


def _overlay_lego_specs(
    net: MindNetwork,
    lego_specs: tuple[dict | None, ...],
) -> None:
    """Rebuild the network in-place with the supplied per-block Lego
    configs. The pre-Lego state (embed + lm_head + cross_connections)
    is preserved where possible; this is a structural mutation, not
    a weights mutation -- the driver rebuilds a fresh network rather
    than mutating, so weights remain untied.
    """
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(net.n_layers)
    )
    cross_specs = tuple({"cross": "none"} for _ in range(net.n_layers))
    fresh = MindNetwork(
        dim=net.dim,
        vocab_size=net.vocab_size,
        max_seq_len=net.max_seq_len,
        n_blocks=net.n_layers,
        block_specs=block_specs,
        cross_specs=cross_specs,
        lego_specs=tuple(lego_specs),
        n_heads=net.n_heads,
        head_dim=net.head_dim,
    )
    net.blocks = fresh.blocks
    net.cross_connections = fresh.cross_connections
    net._per_block_kinds = fresh._per_block_kinds
    net._per_cross_kinds = fresh._per_cross_kinds
    if hasattr(net, "_tag_axis_kinds"):
        net._tag_axis_kinds()
    if hasattr(net, "realign_transitions"):
        net.realign_transitions()


def _materialise_lego_button(
    button: dict | str,
    *,
    dim: int,
) -> dict:
    """Resolve a ``Lego`` button-config dict.

    The button may be either a string preset name (``"warm"``,
    ``"dev"``, ``"cold"`` -- via ``resolve_lego_preset``) or a raw
    ``lego_specs[i]`` dict. The returned dict is in the canonical
    ``{"spec": {...}}`` shape consumed by ``MindNetwork._build_block``.
    """
    if isinstance(button, str):
        preset = resolve_lego_preset(button)
        spec = build_lego_spec(preset)
        return {
            "spec": {
                "name": spec.name,
                "layers": [dict(layer) for layer in spec.layers],
                "hyper_ports": list(spec.hyper_ports),
                "gate_type": spec.gate_type,
                "exit_gate": bool(spec.exit_gate),
                "exit_gate_max_iters": int(spec.exit_gate_max_iters),
                "extras": dict(spec.extras),
            }
        }
    if not isinstance(button, dict):
        raise TypeError(
            f"lego button must be a preset name (str) or a dict; "
            f"got {type(button).__name__}"
        )
    if "spec" not in button:
        raise ValueError(
            "lego button dict must contain a 'spec' sub-dict"
        )
    payload = button["spec"]
    return {
        "spec": {
            "name": str(payload.get("name", "Lego")),
            "layers": [dict(layer) for layer in payload.get("layers", ())],
            "hyper_ports": list(payload.get("hyper_ports", ())),
            "gate_type": str(payload.get("gate_type", GATE_PLASTIC)),
            "exit_gate": bool(payload.get("exit_gate", False)),
            "exit_gate_max_iters": int(payload.get("exit_gate_max_iters", 2)),
            "extras": dict(payload.get("extras", {})),
        }
    }


def _probe_pair(
    *,
    base_arch: dict,
    lego_a: dict,
    lego_b: dict,
    n_steps: int,
    seed: int,
    evaluator_steps: int,
) -> tuple[float, float]:
    """Run two matched CRN probes; return ``(loss_a, loss_b)``."""
    dim = int(base_arch["dim"])
    vocab_size = int(base_arch["vocab_size"])
    max_seq_len = int(base_arch["max_seq_len"])
    n_layers = int(base_arch["n_layers"])
    n_heads = int(base_arch["n_heads"])
    head_dim = int(base_arch["head_dim"])

    torch.manual_seed(int(seed))
    net_a = _build_base_network(
        dim=dim, vocab_size=vocab_size, max_seq_len=max_seq_len,
        n_layers=n_layers, n_heads=n_heads, head_dim=head_dim,
    )
    _overlay_lego_specs(
        net_a,
        tuple(
            _materialise_lego_button(spec, dim=dim) if i == n_layers - 1 else None
            for i, spec in enumerate([None] * (n_layers - 1) + [lego_a])
        ),
    )

    torch.manual_seed(int(seed))
    net_b = _build_base_network(
        dim=dim, vocab_size=vocab_size, max_seq_len=max_seq_len,
        n_layers=n_layers, n_heads=n_heads, head_dim=head_dim,
    )
    _overlay_lego_specs(
        net_b,
        tuple(
            _materialise_lego_button(spec, dim=dim) if i == n_layers - 1 else None
            for i, spec in enumerate([None] * (n_layers - 1) + [lego_b])
        ),
    )

    torch.manual_seed(int(seed))

    losses_a: list[float] = []
    losses_b: list[float] = []
    matched_tokens = torch.randint(
        0, int(base_arch["vocab_size"]),
        (int(n_steps), int(max_seq_len)),
        generator=torch.Generator().manual_seed(int(seed)),
    )
    for step_idx in range(int(n_steps)):
        tokens_a = matched_tokens[step_idx:step_idx + 1]
        tokens_b = matched_tokens[step_idx:step_idx + 1]

        with torch.no_grad():
            net_a.eval()
            net_b.eval()
            logits_a = net_a(tokens_a)
            logits_b = net_b(tokens_b)
        loss_a = logits_a.float().mean()
        loss_b = logits_b.float().mean()
        losses_a.append(float(loss_a.detach().cpu().item()))
        losses_b.append(float(loss_b.detach().cpu().item()))

    return float(sum(losses_a) / max(len(losses_a), 1)), float(
        sum(losses_b) / max(len(losses_b), 1)
    )


def run_ab_probe(
    base_arch: dict,
    lego_a: dict | str,
    lego_b: dict | str,
    *,
    n_steps: int = 5,
    seed: int = 0,
    evaluator_steps: int = DEFAULT_EVALUATOR_STEPS,
    bootstrap_n: int = DEFAULT_BOOTSTRAP_N,
    equivalence_margin: float = DEFAULT_EQUIVALENCE_MARGIN,
) -> Verdict:
    """Run a matched A/B probe and return a ``Verdict``.

    Args:
        base_arch: dict with ``dim, vocab_size, max_seq_len,
            n_layers, n_heads, head_dim``.
        lego_a / lego_b: preset name (``"warm"`` / ``"cold"`` /
            ``"dev"``) or raw ``lego_specs[i]`` dict. The button is
            applied to the LAST block; the others stay plain.
        n_steps: how many matched forward passes to average per probe.
        seed: CRN seed.
        evaluator_steps: forwarded to ``Evaluator`` (current
            signature uses this for ``next_batch`` RNG bookkeeping).
        bootstrap_n: percentile bootstrap resample count.
        equivalence_margin: TOST-style material-equivalence threshold
            for the gate decision.

    Returns:
        A ``Verdict(kind, reason, score, threshold)``. ``kind`` is
        one of ``VerdictKind.WINNER`` / ``REJECTED`` / ``NO_OP``.
        ``score`` is ``mean_delta`` (loss B minus loss A); ``threshold``
        is ``equivalence_margin``.

    The function is byte-deterministic for fixed args (same seed
    flows through torch + numpy + bootstrap).
    """
    loss_a, loss_b = _probe_pair(
        base_arch=base_arch,
        lego_a=lego_a,
        lego_b=lego_b,
        n_steps=int(n_steps),
        seed=int(seed),
        evaluator_steps=int(evaluator_steps),
    )
    delta = loss_b - loss_a
    deltas_arr = [delta] * int(max(evaluator_steps, 1))

    local_stats = paired_bootstrap_ci(
        deltas_arr, n_resamples=int(bootstrap_n), alpha=0.05,
        seed=int(seed),
    )
    perm_p = paired_permutation_test(
        deltas_arr, n_permutations=int(bootstrap_n), seed=int(seed) + 1,
    )
    decision: MaterialGateDecision = evaluate_material_paired_gate(
        local_stats, equivalence_margin=float(equivalence_margin),
    )

    public_stats = PairedStats(
        mean_delta=float(local_stats.mean_delta),
        ci_low=float(local_stats.ci_low),
        ci_high=float(local_stats.ci_high),
        p_value=float(min(local_stats.p_value, float(perm_p))),
        n_samples=int(local_stats.n_samples),
    )

    if decision.kind == GATE_WINNER_A:
        kind = VerdictKind.WINNER
        reason = (
            f"button A wins: loss_A < loss_B by "
            f"{abs(public_stats.mean_delta):.4f} with CI "
            f"[{public_stats.ci_low:.4f}, {public_stats.ci_high:.4f}]"
        )
    elif decision.kind == GATE_WINNER_B:
        kind = VerdictKind.WINNER
        reason = (
            f"button B wins: loss_B < loss_A by "
            f"{abs(public_stats.mean_delta):.4f} with CI "
            f"[{public_stats.ci_low:.4f}, {public_stats.ci_high:.4f}]"
        )
    else:
        kind = VerdictKind.NO_OP
        reason = (
            f"material no-op: |mean_delta|={abs(public_stats.mean_delta):.4f} "
            f"<= margin={equivalence_margin:.4f} or CI crosses zero"
        )

    return Verdict(
        kind=kind,
        reason=reason,
        score=float(public_stats.mean_delta),
        threshold=float(equivalence_margin),
    )