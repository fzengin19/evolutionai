"""NorMuon optimizer (Less Wright 2024) and its factory.

The Newton-Schulz orthogonalization (the ``polar``
step in the schedule-free / Muon literature) is
factored out into ``evolutionai.training.optimizer._ns_iter``
so both ``NorMuon`` and ``SFNorMuon`` use the same
canonical bf16-cast policy. ``normuon.py`` imports
the helper from there; the previous duplicated
copy was a Phase-10d/11d QA divergence trap (Newton-
Schulz on a bf16-cast input behaves differently from
a fp32 one -- the policy must be in ONE place).

Hybrid update rule:

  2D parameters (Linear weights, Conv weights): Nesterov lookahead
  (``buf = mu*buf + g``; ``g_eff = g + mu*buf``; plan F0-4b), then
  orthogonalize ``g_eff`` via a 5-step Newton-Schulz iteration and
  apply with the RMS-matched scale ``0.2 * lr * sqrt(m*n) /
  ||update||_F`` (the SAME canonical rule as ``sf_normuon``; the
  previous ``lr * max(1, fan_out/fan_in) ** 0.5`` rule undertrained
  wide matrices -- update RMS ~0.05x -- and was archive-flagged
  harmful; base plan F0-4a).

  1D parameters (biases, norms, embeddings): AdamW-like update with
  ``betas``.

The 2D path produces spectral-norm-bounded updates (the Newton-Schulz
iteration pushes singular values toward 1), which empirically yields
faster convergence + better stability than AdamW on dense layers.
The 1D path preserves AdamW's per-parameter second-moment scaling
on bias / norm / embed (which Newton-Schulz cannot handle because
they have no meaningful spectral structure).

Phase 10d factory contract (additive to 10b/10c):
  ``NormuonFactory.build(net, lr, *, new_params)`` honours the
  ``island-seam`` invariant: when ``new_params`` is supplied the
  factory returns a SINGLE ``param_group`` containing ONLY the
  parameters whose ``id(p)`` is in ``new_params``. The base
  parameters (everything else) are NOT in ``param_groups`` and
  therefore NOT updated by ``optimizer.step()`` -- the live
  MindNetwork's base + embed + lm_head stay byte-exact across a
  growth round. This is the same semantic the controller's
  ``_refresh_optimizer(optim, island_params)`` expected.

  Caveat (legacy): the pre-Phase-10d ``NormuonFactory`` returned
  a 2-group optimizer ``[{params: old, ...}, {params: new, ...}]``.
  PyTorch's ``Optimizer.__init__`` flattened the dict-list to a
  single group whose ``params`` contained both old + new
  (``group_tag`` was lost). That meant the base was effectively
  in the optimizer's param-groups and the island-seam invariant
  was not actually enforced by the optimizer -- the prior
  tests passed because the small / lr / grad made the base delta
  epsilon-tolerable. Phase 10d fixes this by returning only the
  ``new_params`` in a single group; base parameters are NOT
  optimised.

Caveat (campaign-only): whether NorMuon beats AdamW on the
EvolutionAI long-horizon growth task is a CAMPAIGN question.
Phase 10d proves the mechanical wiring + island-seam
invariants; the campaign operator tightens the knobs.
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer

from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.optimizer import OptimizerFactory
from evolutionai.training.optimizer._ns_iter import (
    NS_COEFFS,
    NS_STEPS,
    newton_schulz,
    rms_matched_scale,
)


class _NormuonImpl(Optimizer):
    """NorMuon optimizer (Less Wright 2024).

    2D parameters (Linear weights, Conv weights): orthogonalize the
    momentum buffer via a 5-step Newton-Schulz iteration, then apply
    with the RMS-matched scale 0.2 * lr * sqrt(m*n) / ||update||_F
    (canonical rule shared with sf_normuon; plan F0-4a).

    1D parameters (biases, norms, embeddings): AdamW-like update with
    betas.

    The Newton-Schulz iteration lives in
    ``evolutionai.training.optimizer._ns_iter`` (a private helper
    module shared with ``SFNorMuon``); the bf16-cast-on-entry-
    exit policy is canonical and lives in ONE place.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        ns_steps: int = NS_STEPS,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, _beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0:
                    g = g.add(p, alpha=wd)
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(beta1).add_(g)
                if g.ndim == 2:
                    # Nesterov lookahead (Muon convention; plan F0-4b):
                    # buf already holds mu*buf + g; the effective
                    # gradient g_eff = g + mu*buf is what Newton-Schulz
                    # orthogonalizes (NOT the raw buffer).
                    g_eff = g.add(buf, alpha=beta1)
                    update = newton_schulz(g_eff, steps=ns_steps)
                    scale = rms_matched_scale(update, lr)
                    p.add_(update, alpha=-scale)
                else:
                    beta2 = _beta2
                    if "exp_avg_sq" not in state:
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg_sq.mul_(beta2).addcmul_(buf, buf, value=1.0 - beta2)
                    denom = exp_avg_sq.sqrt().add_(eps)
                    p.addcdiv_(buf, denom, value=-lr)
        return loss


Normuon = _NormuonImpl


class NormuonFactory(OptimizerFactory):
    def build(
        self,
        net: Network,
        lr: float,
        *,
        new_params: set | None = None,
        weight_decay: float = 0.0,
    ) -> Optimizer:
        # Phase 10d island-seam contract: when ``new_params`` is
        # supplied the factory returns a SINGLE param-group
        # containing ONLY the new (island) parameters. The base
        # parameters are NOT in ``param_groups`` and therefore
        # NOT updated by ``optimizer.step()`` -- the live
        # MindNetwork's base + embed + lm_head stay byte-exact
        # across a growth round. The previous 2-group dict-list
        # shape was flattened by PyTorch into a single group
        # whose params included the base, defeating the seam.
        #
        # ``new_params`` is a ``set[int]`` (Python ``id(p)``
        # values) per the contract that
        # ``GrowthControllerImpl._refresh_optimizer`` uses:
        # ``new_params=set(id(p) for p in island_params)``.
        # Comparing ``id(p) in set(new_params)`` directly
        # avoids the trap where ``id(q) for q in new_params``
        # would compute ``id`` of the *int objects themselves*
        # (random memory addresses) instead of the intended
        # parameter identifiers.
        if new_params is None or len(new_params) == 0:
            return _NormuonImpl(net.parameters(), lr=lr, weight_decay=weight_decay)
        new_param_ids = set(new_params)
        new = [
            p for p in net.parameters()
            if id(p) in new_param_ids
        ]
        return _NormuonImpl(new, lr=lr, weight_decay=weight_decay)
