"""Live probe runner for the growth tournament.

The existing offline probe (``experiments/growth_surrogate/.../code/probe.py``)
builds a FRESH ``MemmapCorpus`` + a FRESH ``SFNorMuon`` + a FRESH
``TrainLoopImpl`` per candidate. That is correct for an offline data
factory; it is impossible inside a live growth event (the engine
ALREADY owns the corpus + optimiser + train loop, and a fresh
optimiser would clobber the live one).

The live probe runner DRIVES the wired objects instead:

  * It RECEIVES the already-wired corpus + optimiser factory + train
    loop. No fresh instantiations of any of these.
  * It registers the candidate's freshly-docked Lego block into the
    SHARED optimiser and FULLY deregisters it after each probe so
    candidate ``n+1`` never inherits candidate ``n``'s optimiser state
    (the OPTIMIZER ISLAND DISCIPLINE -- a critical ranking bias if
    violated).
  * It calls ``train_loop.run_segment(steps=K)`` -- the TrainLoop
    remains the SOLE owner of the per-step loop (plan §3.7 ownership
    rule). The probe runner configures ``K``; it does not reimplement
    a step loop.
  * It emits the ``tel`` dict the health gate + raw-drop ranker
    consume (``metrics.objective_broken`` reads these fields).

This module is in the experiments lane (under
``experiments/growth_tournament/.../code/``); it may import
``evolutionai/...`` but ``evolutionai/...`` may never import it.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from evolutionai.core.interfaces.lego import LegoSpec
from crn_source import CRNCorpusAdapter, SharedCRNSource


def _finite_or_none(value) -> float | None:
    """Return a finite float or None -- NaN/Inf/unreadable -> null."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


@contextlib.contextmanager
def _swap_mask(wrapped: Any, value: float):
    """Temporarily set a ``MaskedBlock``'s mask and restore on exit.

    Saves the original ``_mask_val`` (ramp state) and forces a fresh
    mask value for the duration of the probe; restores the original
    in the ``finally`` branch even when the probe raises. The wrapper
    is the docked ``MaskedBlock`` at ``net.blocks[-1]``.
    """
    original = getattr(wrapped, "_mask_val", None)
    set_mask = getattr(wrapped, "set_mask", None)
    if not callable(set_mask):
        raise RuntimeError(
            "LiveProbeRunner: docked block is not a MaskedBlock (no set_mask); "
            "the live probe assumes the engine docks via MaskedBlock."
        )
    set_mask(float(value))
    try:
        yield
    finally:
        if original is not None:
            set_mask(float(original))


def _read_gate_value(wrapped: Any) -> float | None:
    """The newest MaskedBlock's learnable gate scalar (learnable-gate docks)."""
    accessor = getattr(wrapped, "gate_raw_value", None)
    if not callable(accessor):
        return None
    try:
        return _finite_or_none(accessor())
    except Exception:  # noqa: BLE001 -- telemetry read must never break the probe
        return None


@contextlib.contextmanager
def _zero_grad(optim: torch.optim.Optimizer):
    """``zero_grad`` before the probe and again on exit (defensive)."""
    zero = getattr(optim, "zero_grad", None)
    if callable(zero):
        zero(set_to_none=True)
    try:
        yield
    finally:
        if callable(zero):
            zero(set_to_none=True)


def _add_param_group(optim: torch.optim.Optimizer, params: list) -> None:
    """Append a param group for ``params`` to the SHARED optimiser.

    The group's hyper-parameters are derived from the optimiser's
    ``defaults`` so the existing LR / weight-decay settings carry
    over. The new group's tag is ``"new"`` so the schedule's
    ``group_scale`` (``evolutionai.training.loop._apply_scheduled_lrs``)
    routes the freshly-added block's params through the warmup ramp
    when a schedule is wired (a future ``frozen_warmup`` ramp).
    Without this, the wired schedule would flatten every new param
    to the base LR and the ramp contract would silently break.
    """
    if not params:
        return
    new_group = {
        "params": [p for p in params if id(p) not in
                   {id(p) for g in optim.param_groups for p in g["params"]}],
    }
    if not new_group["params"]:
        return
    base_defaults = dict(getattr(optim, "defaults", {}))
    new_group.update(base_defaults)
    new_group.setdefault("group_tag", "new")
    optim.add_param_group(new_group)


def _remove_param_group(optim: torch.optim.Optimizer, params: list) -> None:
    """Remove the param group + state entries for ``params`` from the
    SHARED optimiser.

    Both the param-group AND the per-param ``optim.state`` entries
    are dropped -- a stale state entry is the silent bias (the next
    candidate's params inherit the previous candidate's moments if
    any of the IDs collide; the train loop's gradient-update machinery
    pulls state by param-id). The empty-group residue is also
    cleaned up so the optimiser's param_groups never carries a
    dangling empty entry across candidates.
    """
    target_ids = {id(p) for p in params}
    if not target_ids:
        return
    keep_groups: list[dict] = []
    for group in optim.param_groups:
        kept = [p for p in group.get("params", []) if id(p) not in target_ids]
        if kept:
            new_group = {k: v for k, v in group.items() if k != "params"}
            new_group["params"] = kept
            keep_groups.append(new_group)
    optim.param_groups = keep_groups
    state = getattr(optim, "state", None)
    if isinstance(state, dict):
        stale = [p for p in list(state.keys()) if id(p) in target_ids]
        for p in stale:
            del state[p]


@contextlib.contextmanager
def _scoped_optimizer_island(optim: torch.optim.Optimizer, params: list):
    """Register ``params`` into ``optim`` for the duration of the block.

    On entry: appends a param group for the freshly-docked block's
    params. On exit: removes the group + the per-param state entries.
    Guarantees candidate ``n+1`` never inherits candidate ``n``'s
    optimiser moments. Critical for ranking integrity.
    """
    _add_param_group(optim, params)
    try:
        yield
    finally:
        _remove_param_group(optim, params)


@dataclass
class LiveProbeRunner:
    """Drives the wired ``TrainLoop`` to probe one docked candidate.

    The runner is constructed ONCE per growth event and reused
    across every candidate at every rung; each ``probe(...)`` call
    owns its capture/restore window so the runner is stateless
    between candidates.

    Why a runner instead of free functions: the OptimizerIsland
    discipline (register / deregister) + the mask swap + the
    zero-grad hygiene benefit from a single owner. Free functions
    scattered across the recipe would re-implement the same
    bookkeeping in multiple places -- exactly the kind of duplication
    that lets candidate ``n+1`` inherit candidate ``n``'s state
    one bug-fix later.
    """

    net: Any
    optim: torch.optim.Optimizer
    train_loop: Any
    corpus: Any | None = None
    optim_factory: Any | None = None
    device: str | torch.device = "cuda"
    # The offline probe's NEW_BLOCK_WARMUP_STEPS ramp is deliberately
    # disabled here. The shared TrainLoop schedule, when wired, is the
    # single LR owner; every candidate therefore receives the same
    # schedule path at every rung.
    island_warmup_steps: int = 0

    def __post_init__(self) -> None:
        if self.corpus is None:
            self.corpus = getattr(self.train_loop, "corpus", None)
        if self.optim_factory is None:
            self.optim_factory = getattr(self.train_loop, "optimizer_factory", None)
        if str(self.device) == "cuda":
            try:
                self.device = str(next(self.net.parameters()).device)
            except StopIteration:
                self.device = "cpu"

    def _island_params(self) -> list:
        """The docked block's trainable island params + the wrapper's
        learnable gate scalar.

        Mirrors ``inject.strict_island_params`` (``experiments/growth_surrogate``)
        so the live runner treats ONLY the freshly-docked island as
        trainable -- base + embed + lm_head stay frozen, regardless
        of the engine's product-run A1 window policy.
        """
        blocks = getattr(self.net, "blocks", None)
        if not blocks:
            return []
        block = blocks[-1]
        params: list = []
        new_branch = getattr(block, "new", None)
        if new_branch is not None:
            island_attr = getattr(new_branch, "trainable_island", None)
            if island_attr is not None:
                params.extend(list(island_attr))
        gate = getattr(block, "mask", None)
        if isinstance(gate, torch.nn.Parameter):
            params.append(gate)
        crosses = getattr(self.net, "cross_connections", None)
        if crosses:
            for p in crosses[-1].parameters():
                params.append(p)
        return list(dict.fromkeys(p for p in params if p.requires_grad))

    def _loss_for_batch(self, x: Any, y: Any) -> float:
        """Evaluate through the wired TrainLoop loss path."""
        if isinstance(x, torch.Tensor):
            x_t = x.to(device=self.device, dtype=torch.long)
        else:
            x_t = torch.as_tensor(np.asarray(x), device=self.device, dtype=torch.long)
        if isinstance(y, torch.Tensor):
            y_t = y.to(device=self.device, dtype=torch.long)
        else:
            y_t = torch.as_tensor(np.asarray(y), device=self.device, dtype=torch.long)
        with torch.no_grad():
            compute_loss = getattr(self.train_loop, "_compute_loss", None)
            if callable(compute_loss):
                out, _ = compute_loss(x_t, y_t)
                scalar = getattr(out, "scalar_tensor", None)
                if isinstance(scalar, torch.Tensor):
                    return float(scalar.detach().cpu().item())
                return float(out.scalar)
            logits = self.net(x_t)
            return float(
                torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), y_t.reshape(-1)
                ).detach().cpu().item()
            )

    def frozen_base_series(
        self, crn: SharedCRNSource, train_steps: int
    ) -> list[float]:
        """Measure the live pre-dock network once for a rung."""
        was_training = self.net.training
        self.net.eval()
        try:
            return [
                self._loss_for_batch(*crn.numpy_batch_at(step))
                for step in range(max(1, int(train_steps)))
            ]
        finally:
            self.net.train(was_training)

    def _identity_pass(self, tokens: Any) -> bool:
        """Check the freshly docked wrapper's mask-zero passthrough."""
        if not getattr(self.net, "blocks", None):
            return False
        wrapped = self.net.blocks[-1]
        captured: dict[str, torch.Tensor] = {}

        def before(_module, args):
            if args:
                captured["input"] = args[0].detach().clone()

        def after(_module, _args, output):
            captured["output"] = output.detach().clone()

        pre_handle = wrapped.register_forward_pre_hook(before)
        post_handle = wrapped.register_forward_hook(after)
        try:
            if isinstance(tokens, torch.Tensor):
                tokens_t = tokens.to(device=self.device, dtype=torch.long)
            else:
                tokens_t = torch.as_tensor(
                    np.asarray(tokens), device=self.device, dtype=torch.long
                )
            with _swap_mask(wrapped, 0.0), torch.no_grad():
                self.net(tokens_t)
        except Exception:
            return False
        finally:
            pre_handle.remove()
            post_handle.remove()
        left = captured.get("input")
        right = captured.get("output")
        return left is not None and right is not None and torch.equal(left, right)

    def _grown_loss(self, batch: tuple[Any, Any]) -> float:
        return self._loss_for_batch(*batch)

    @staticmethod
    def _grad_rms(island: list, n_island: int) -> float | None:
        total: torch.Tensor | None = None
        for param in island:
            grad = getattr(param, "grad", None)
            if grad is None:
                continue
            value = grad.detach().float().pow(2).sum()
            total = value if total is None else total + value
        if total is None:
            return None
        return float(total.sqrt().item()) / max(1.0, float(n_island) ** 0.5)

    def probe(
        self,
        *,
        crn: SharedCRNSource | None = None,
        base_loss_series: list[float] | None = None,
        base_x: torch.Tensor | None = None,
        base_y: torch.Tensor | None = None,
        crn_x: torch.Tensor | None = None,
        crn_y: torch.Tensor | None = None,
        train_steps: int,
    ) -> dict:
        """Probe one candidate for ``train_steps`` TrainLoop steps.

        Returns the ``tel`` dict the health gate + ranker consume
        (``metrics.objective_broken`` reads ``crn_base_loss_series``,
        ``crn_grown_loss_series``, ``island_grad_rms_series``,
        ``identity_pass``, ``construct_error``, ``gate_delta``;
        ``metrics.features`` reads the rest).
        """
        if crn is None:
            if base_x is None or base_y is None or crn_x is None or crn_y is None:
                raise ValueError(
                    "probe requires a SharedCRNSource or all compatibility batches"
                )
            crn = SharedCRNSource.from_batches([(base_x, base_y), (crn_x, crn_y)])
        steps = max(0, int(train_steps))
        if base_loss_series is None:
            base_loss_series = self.frozen_base_series(crn, max(steps, 1))
        if not base_loss_series:
            raise ValueError("base_loss_series must not be empty")

        island = self._island_params()
        n_island = int(sum(int(p.numel()) for p in island))
        batches = [crn.numpy_batch_at(step) for step in range(max(1, steps))]
        identity_pass = self._identity_pass(batches[0][0])
        attached = self._grown_loss(batches[0]) if identity_pass else None
        tel: dict = {
            "construct_error": None,
            "identity_pass": bool(identity_pass),
            "gate_delta": _read_gate_value(self.net.blocks[-1]),
            "crn_base_loss_series": [],
            "crn_grown_loss_series": [],
            "crn_delta_series": [],
            "island_grad_rms_series": [],
            "steps": steps,
            "steps_completed": 0,
            "steps_run": 0,
            "base_loss": float(base_loss_series[0]),
            "attached_loss": attached,
            "island_param_count": int(n_island),
            "island_grad_alive_ratio": 0.0,
            "max_loss_spike": None,
            "optimizer_island_warmup_steps": int(self.island_warmup_steps),
            "optimizer_island_warmup_applied": bool(self.island_warmup_steps),
        }
        if not identity_pass or attached is None:
            tel["crn_base_loss_series"] = [float(base_loss_series[0])]
            return tel

        grown_losses = [float(attached)]
        grad_series: list[float | None] = []

        def on_progress(progress: Any) -> None:
            step_index = max(0, int(getattr(progress, "step", 1)) - 1)
            batch = batches[step_index % len(batches)]
            grown_losses.append(float(self._grown_loss(batch)))
            grad_series.append(self._grad_rms(island, n_island))
        original_corpus = getattr(self.train_loop, "corpus", None)
        adapter = CRNCorpusAdapter(crn)
        if original_corpus is not None:
            self.train_loop.corpus = adapter
        try:
            with _scoped_optimizer_island(self.optim, island), _zero_grad(self.optim):
                segment = self.train_loop.run_segment(
                    steps=steps,
                    on_progress=on_progress,
                )
                tel["steps_completed"] = int(
                    getattr(segment, "steps_used", len(grad_series))
                )
                tel["steps_run"] = tel["steps_completed"]
        finally:
            if original_corpus is not None:
                self.train_loop.corpus = original_corpus

        completed = min(int(tel["steps_completed"]), len(grown_losses) - 1)
        grown_losses = grown_losses[: completed + 1]
        grad_series = grad_series[:completed]
        aligned_base = [float(base_loss_series[0])]
        aligned_base.extend(
            float(base_loss_series[i % len(base_loss_series)])
            for i in range(completed)
        )
        tel["crn_base_loss_series"] = aligned_base
        tel["crn_grown_loss_series"] = grown_losses
        tel["crn_delta_series"] = [
            float(grown - base) for base, grown in zip(aligned_base, grown_losses)
        ]
        tel["island_grad_rms_series"] = grad_series
        finite_grads = [
            value for value in grad_series if value is not None and math.isfinite(value)
        ]
        tel["island_grad_alive_ratio"] = (
            float(len(finite_grads) / len(grad_series)) if grad_series else 0.0
        )
        if tel["crn_delta_series"]:
            tel["max_loss_spike"] = max(tel["crn_delta_series"])
        return tel


__all__ = ["LiveProbeRunner"]
