"""DA-NorMuon: the paper's distance-adaptive scale on our NorMuon direction.

Scale rule (Distance-Aware Muon, arXiv 2605.18999, Algorithm DA):

    rbar_{k+1} = max(rbar_k, ||x_k - x_0||_F)   # over ALL params, global
    eta_k      = min(rbar_{k+1} / sqrt(k+1), CAP)

Direction is IDENTICAL to production sf_normuon's inner NorMuon (2D:
momentum -> Newton-Schulz -> column-variance normalize -> unit
per-element RMS; 1D: bias-corrected Adam), so an A/B against
sf_normuon isolates the scale-over-time policy. Plain iterate -- no
schedule-free triple (that combination is the documented failure mode).

Experiment-side code by design: this class is promoted into
``evolutionai/`` only if it WINS, as a separate deliberate commit.
Everything stays on-device; the only host syncs happen in
``scale_metrics()`` (telemetry cadence).
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer

from evolutionai.training.optimizer._ns_iter import (
    NS_STEPS,
    expand_rows,
    newton_schulz,
)

R0 = 1e-4   # initial radius seed (self-correcting, d-adaptation family)
CAP = 3e-3  # RMS cap: measured divergence at 4e-3 (2026-07-02 diagnostic)


class DANorMuon(Optimizer):
    """Distance-adaptive NorMuon (challenger; see protocol.md)."""

    def __init__(
        self,
        params,
        *,
        weight_decay: float = 0.05,
        mu: float = 0.8,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        ns_steps: int = NS_STEPS,
        r0: float = R0,
        cap: float = CAP,
    ) -> None:
        defaults = dict(
            weight_decay=float(weight_decay), mu=float(mu),
            beta1=float(beta1), beta2=float(beta2), eps=float(eps),
            ns_steps=int(ns_steps),
        )
        super().__init__(params, defaults)
        self._k = 0
        self._r0 = float(r0)
        self._cap = float(cap)
        self._rbar: torch.Tensor | None = None  # 0-dim, on device
        self._eta_k: torch.Tensor | None = None  # 0-dim, on device

    @torch.no_grad()
    def _distance_from_init(self) -> torch.Tensor:
        """Per-element RMS distance ||x_k - x_0||_F / sqrt(N) (on device).

        UNITS ARE LOAD-BEARING (smoke finding, 2026-07-02): the paper's
        rule is only self-consistent when the distance is measured in
        the SAME geometry in which the direction has unit size. Our
        direction has unit per-element RMS, so the distance must be the
        per-element RMS distance -- raw Frobenius over 40M params is
        ~6300x larger and slams eta into the cap by step 2 (observed:
        rbar 88.7 at step 9, NaN by step 22).
        """
        total: torch.Tensor | None = None
        n_elements = 0
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if "x0" not in state:
                    state["x0"] = p.data.detach().clone()
                d = (p.data - state["x0"]).float().pow(2).sum()
                total = d if total is None else total + d
                n_elements += p.numel()
        assert total is not None, "optimizer has no parameters"
        return (total / float(n_elements)).sqrt()

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # --- the paper's DA scale (global, on-device) -------------------
        dist = self._distance_from_init()
        if self._rbar is None:
            self._rbar = torch.full_like(dist, self._r0)
        self._rbar = torch.maximum(self._rbar, dist)
        self._k += 1
        eta_k = (self._rbar / float(self._k ** 0.5)).clamp(max=self._cap)
        self._eta_k = eta_k
        # --- per-param updates (NorMuon direction, unit RMS) ------------
        for group in self.param_groups:
            wd = float(group["weight_decay"])
            mu = float(group["mu"])
            beta1 = float(group["beta1"])
            beta2 = float(group["beta2"])
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                state["step"] += 1
                t = int(state["step"])
                if g.ndim == 2:
                    if "m" not in state:
                        state["m"] = torch.zeros_like(p)
                    state["m"].mul_(mu).add_(g, alpha=(1.0 - mu))
                    P_t = newton_schulz(state["m"], steps=ns_steps)
                    if "v" not in state:
                        state["v"] = torch.zeros(
                            (1, P_t.size(-1)), device=p.device, dtype=p.dtype,
                        )
                    state["v"].mul_(beta2).add_(
                        (P_t * P_t).mean(dim=0, keepdim=True),
                        alpha=(1.0 - beta2),
                    )
                    v_broadcast = expand_rows(state["v"], P_t.size(0))
                    P_hat = P_t / (torch.sqrt(v_broadcast) + eps)
                    # Unit per-element RMS direction: the applied step's
                    # RMS is exactly eta_k (same geometry in which the
                    # production constant means 0.2 * eta).
                    fan_out, fan_in = p.shape
                    norm = torch.linalg.norm(P_hat) + 1e-12
                    direction = P_hat * (
                        float(fan_out * fan_in) ** 0.5
                    ) / norm
                else:
                    if "m" not in state:
                        state["m"] = torch.zeros_like(p)
                    state["m"].mul_(beta1).add_(g, alpha=(1.0 - beta1))
                    if "v" not in state:
                        state["v"] = torch.zeros_like(p)
                    state["v"].mul_(beta2).addcmul_(g, g, value=(1.0 - beta2))
                    m_hat = state["m"] / (1.0 - beta1 ** t)
                    v_hat = state["v"] / (1.0 - beta2 ** t)
                    direction = m_hat / (torch.sqrt(v_hat) + eps)
                p.data.sub_(eta_k * wd * p.data)
                p.data.sub_(eta_k * direction)
        return loss

    @torch.no_grad()
    def scale_metrics(self) -> dict[str, float]:
        """eta_k + rbar, ONE host sync -- telemetry cadence only."""
        if self._eta_k is None or self._rbar is None:
            return {"eta_k": 0.0, "rbar": 0.0, "k": 0.0}
        eta, rbar = torch.stack(
            [self._eta_k.float(), self._rbar.float()]
        ).tolist()
        return {"eta_k": float(eta), "rbar": float(rbar), "k": float(self._k)}
