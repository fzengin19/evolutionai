"""DF-NorMuon: Distance-Free Muon (arXiv 2605.18999) on our direction.

See ../protocol.md for the registered composition. Everything stays
on-device; host syncs only in ``scale_metrics()``.
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer

from evolutionai.training.optimizer._ns_iter import (
    NS_STEPS,
    expand_rows,
    newton_schulz,
)

RHO = 1.0
LAMBDA = 1.0
M_REG = 6.0
DISP_RMS_CAP = 2e-3  # measured stability edge (1e-3 good, 4e-3 fatal)
L_EMA = 0.9


class DFNorMuon(Optimizer):
    """Distance-Free Muon scale rule + NorMuon direction (challenger)."""

    def __init__(
        self,
        params,
        *,
        beta: float,
        weight_decay: float = 0.05,
        mu: float = 0.8,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        ns_steps: int = NS_STEPS,
    ) -> None:
        defaults = dict(
            weight_decay=float(weight_decay), mu=float(mu),
            beta1=float(beta1), beta2=float(beta2), eps=float(eps),
            ns_steps=int(ns_steps),
        )
        super().__init__(params, defaults)
        self._beta = float(beta)
        self._k = 0
        self._n_elements = 0
        self._d: torch.Tensor | None = None       # distance certificate
        self._b: torch.Tensor | None = None       # B_k accumulator
        self._s_norm_sq: torch.Tensor | None = None  # ||S||_F^2 (running)
        self._L: torch.Tensor | None = None       # smoothed secant L
        self._last_R: torch.Tensor | None = None
        self._brake_hits = 0

    # -- helpers ----------------------------------------------------------

    def _zeros(self, ref: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=ref.device, dtype=torch.float32)

    @torch.no_grad()
    def _directions_and_dots(self) -> tuple[dict, dict]:
        """Per-param descent directions s_p = -dir_p + global dots.

        UNIT-NORM FIX (2026-07-02, third diagnostic): the paper's search
        direction satisfies ||s|| <= 1. Per-matrix unit-RMS directions
        give a GLOBAL Frobenius length of sqrt(N) (~6300 here), which
        inflates the ||Rs - y||^2 majorant terms by N and crushes the
        lambda (R - d)^2 distance anchor -- measured: R pinned at ~1e-3
        while d grew freely, displacement stuck ~50x below the known-good
        RMS. The fix divides every direction by sqrt(N): global
        ||s||_F = 1, R lives in Frobenius-distance units, comparable to
        d and ||y||_F, and the anchor works.
        """
        if self._n_elements == 0:
            self._n_elements = sum(
                p.numel()
                for group in self.param_groups
                for p in group["params"]
            )
        inv_sqrt_n = 1.0 / (float(self._n_elements) ** 0.5)
        first = None
        dots = None
        directions: dict = {}
        n = 0
        for group in self.param_groups:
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
                if first is None:
                    first = p
                if "x0" not in state:
                    state["x0"] = p.data.detach().clone()
                    state["S"] = torch.zeros_like(p, dtype=torch.float32)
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
                    v_b = expand_rows(state["v"], P_t.size(0))
                    P_hat = P_t / (torch.sqrt(v_b) + eps)
                    fan_out, fan_in = p.shape
                    norm = torch.linalg.norm(P_hat) + 1e-12
                    direction = P_hat * (float(fan_out * fan_in) ** 0.5) / norm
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
                s_p = -direction * inv_sqrt_n
                directions[p] = s_p
                y = (p.data - state["x0"]).float()
                gf = g.float()
                sf = s_p.float()
                row = torch.stack(
                    [
                        (gf * sf).sum(),           # <g, s>
                        (gf * y).sum(),            # <g, y>
                        (sf * y).sum(),            # <s, y> (raw)
                        y.pow(2).sum(),            # ||y||_F^2
                        (sf * sf).sum(),           # ||s||_F^2
                    ]
                )
                dots = row if dots is None else dots + row
                n += p.numel()
        assert first is not None and dots is not None
        self._n_elements = n
        return directions, {
            "gs": dots[0], "gy": dots[1], "sy_raw": dots[2],
            "yy_raw": dots[3], "ss_raw": dots[4], "ref": first,
        }

    @torch.no_grad()
    def _update_L_and_certificate(self, dots: dict) -> torch.Tensor:
        """Secant-EMA L estimate + the D-adaptation distance proxy."""
        ref = dots["ref"]
        if self._L is None:
            # L FIX (2026-07-02, second diagnostic): the paper assumes L is
            # KNOWN (deterministic theory); an online secant is unusable
            # with stochastic minibatches (dg is noise-dominated at small
            # dx -> L explodes -> steps freeze -> dx stays small: a
            # deadlock, measured L ~ 4e11). So we supply L the way the
            # paper supplies it -- as a known constant -- CALIBRATED from
            # our measured stability data: a gradient-descent-like step
            # ||g||/L should have the known-good RMS of 1e-3, i.e.
            # L = ||g_1||_F / (1e-3 * sqrt(N)). Fixed for the whole run.
            g_norm_sq = None
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    q = p.grad.float().pow(2).sum()
                    g_norm_sq = q if g_norm_sq is None else g_norm_sq + q
            target_step_f = 1e-3 * (float(self._n_elements) ** 0.5)
            self._L = g_norm_sq.sqrt() / target_step_f
        # -- distance certificate -----------------------------------------
        if self._b is None:
            self._b = self._zeros(ref)
            self._d = self._zeros(ref)
            self._s_norm_sq = self._zeros(ref)
        self._b = self._b - dots["gy"]
        s_sq = None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                state["S"].add_(p.grad.float())
                q = state["S"].pow(2).sum()
                s_sq = q if s_sq is None else s_sq + q
        self._s_norm_sq = s_sq
        d_hat = torch.clamp(self._b, min=0.0) / (s_sq.sqrt() + 1e-30)
        self._d = torch.maximum(self._d, d_hat)
        return self._d

    # -- the step ----------------------------------------------------------

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._k += 1
        directions, dots = self._directions_and_dots()
        d = self._update_L_and_certificate(dots)
        n = float(self._n_elements)
        beta = self._beta
        L = self._L
        # Euclidean scalars: raw Frobenius norms + raw inner products
        # (geometry fix -- see _update_L_and_certificate).
        sy = dots["sy_raw"]
        yy = dots["yy_raw"]
        ss = dots["ss_raw"]  # = N for unit-RMS per-matrix directions
        gs = dots["gs"]
        # Q(R) quadratic coefficients (protocol formulas, RMS norms):
        #   A R^2 + B R + const
        A = (
            (L * beta**2 / 2.0) * ss
            + RHO * L * beta**2 * ss
            + M_REG * beta**3 * L * ss
            + (LAMBDA * L * beta**2 / 2.0)
        )
        B = (
            beta * gs
            - (L * beta**2) * sy
            - 2.0 * RHO * L * beta**2 * sy
            + 2.0 * M_REG * beta**2 * (1.0 - beta) * L * sy
            - LAMBDA * L * beta**2 * d
        )
        R = torch.clamp(-B / (2.0 * A + 1e-30), min=0.0)
        self._last_R = R
        # Displacement: delta_p = beta * (R * s_p - y_p); global RMS brake.
        disp_sq = (
            beta**2 * (R * R * dots["ss_raw"]
                       - 2.0 * R * dots["sy_raw"] + dots["yy_raw"])
        )
        disp_rms = (disp_sq / n).clamp(min=0.0).sqrt()
        scale = torch.where(
            disp_rms > DISP_RMS_CAP,
            DISP_RMS_CAP / (disp_rms + 1e-30),
            torch.ones_like(disp_rms),
        )
        self._brake_scale = scale
        for group in self.param_groups:
            wd = float(group["weight_decay"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                y = p.data - state["x0"]
                delta = beta * (R * directions[p] - y)
                p.data.add_(scale * delta)
                p.data.sub_(scale * beta * R * wd * p.data)
        return loss

    @torch.no_grad()
    def scale_metrics(self) -> dict[str, float]:
        """R, d, L, brake scale -- ONE host sync, telemetry cadence only."""
        if self._last_R is None:
            return {"R": 0.0, "d": 0.0, "L": 0.0, "brake_scale": 1.0,
                    "k": 0.0, "beta": self._beta}
        vals = torch.stack(
            [
                self._last_R.float(), self._d.float(), self._L.float(),
                self._brake_scale.float(),
            ]
        ).tolist()
        return {
            "R": float(vals[0]), "d": float(vals[1]), "L": float(vals[2]),
            "brake_scale": float(vals[3]), "k": float(self._k),
            "beta": self._beta,
        }
