"""Schedule-Free NorMuon (SFNorMuon) -- Phase 11d Stage 2
ARM A.

The schedule-free family of optimizers (Defazio et al.,
arXiv 2405.15682, extended to the spectral / NorMuon
inner by arXiv 2605.23061) drops the LR *schedule*
entirely: the learning rate is a CONSTANT ``eta`` for
the lifetime of the run. Three iterates replace the
single "weight vector" of AdamW / NorMuon:

  X -- the AVERAGED iterate = what ``forward()`` reads.
       This is the value the model actually uses.
  Z -- the FAST iterate = where the gradient step lands.
       Constant eta; weight decay lands here too.
  Y -- the EVAL point = the point at which the
       gradient is computed = ``(1 - beta1) Z + beta1 X``.

The triple update (per the SF-NorMuon paper, arXiv
2605.23061) is:

  Y_t       = (1 - beta1) Z_t + beta1 X_t
  Z_{t+1}   = Z_t - eta * wd * Z_t - eta_hat_t * P_hat_t
  X_{t+1}   = (1 - c_{t+1}) X_t + c_{t+1} Z_{t+1}
  c_{t+1}   = eta^2 / s_t              # paper's averaging coefficient
                                        # (with constant eta this is 1/t)
  s_t       = s_{t-1} + eta^2

With constant ``eta`` the averaging coefficient
evaluates to ``c_t = 1/t``: X is a TRUE equal-weight
running average of the Z iterates (``X = sum Z_i / t``)
which converges to the schedule-free optimum. The
``warmup`` keyword in the paper refers to an
``eta``-ramp schedule (NOT a ``c_t`` gate -- a
``c_t`` gate would pin the average and DESTROY the
running-average semantics after warmup). This
implementation follows the paper: with ``warmup > 0``
the effective rate is ``eta_t = eta * min(1, t /
warmup)`` and the averaging uses the paper's own
weighted form ``c_t = eta_t^2 / (s_t = sum eta_i^2)``
(warmup steps are down-weighted in X exactly as the
theory prescribes). ``warmup = 0`` means no ramp.

STANDARD POLICY (2026-07-02, growth-autonomy work;
No Knob Creep -- these are FIXED constants, not
flags): a FULL-NET build runs with NO ramp
(``warmup=0`` -- the committed base eta was swept
and validated without one), while an ISLAND build
(``new_params`` supplied, i.e. the freshly docked
block after a growth commit) ramps its eta over
``NEW_BLOCK_WARMUP_STEPS`` steps. The island
optimizer is rebuilt at every commit, so each new
block automatically gets its own fresh ramp -- no
per-growth hand-tuning, ever.

The NorMuon inner update produces P_hat_t (for 2D
parameters):

  M_t      = mu M_{t-1} + (1 - mu) G_t
  P_t      = polar(M_t)              # Newton-Schulz (REUSED)
  v_t      = beta2 v_{t-1} + (1 - beta2) meancols(P_t * P_t)
  P_hat_t  = P_t / (sqrt(expand_rows(v_t)) + eps)
  eta_hat_t = 0.2 * eta * sqrt(m*n) / ||P_hat_t||_F

For 1D parameters (embeddings, norms, biases) the
inner update is SF-AdamW (Defazio 2024, arXiv
2405.15682), NOT polar:

  m_t = beta1 m_{t-1} + (1 - beta1) G_t
  v_t = beta2 v_{t-1} + (1 - beta2) G_t^2
  m_hat_t = m_t / (1 - beta1^t)        # bias correction
  v_hat_t = v_t / (1 - beta2^t)        # bias correction
  P_hat_t = m_hat_t / (sqrt(v_hat_t) + eps)
  eta_hat_t = eta                    # 1D does NOT have the
                                       # 0.2 * sqrt(m*n) /
                                       # ||P_hat||_F scaling
                                       # (the matrix norm is
                                       # undefined for 1D)
  Z_{t+1} = Z_t - eta * wd * Z_t - eta_hat_t * P_hat_t

LOAD-BEARING (the paper's Lemma 3.1): weight decay
MUST be applied to the FAST iterate ``Z_t``
(the ``- eta * wd * Z_t`` term), NOT to ``Y`` or ``X``.
Decaying Y "is inadequate for the spectral case" --
the proof rests on the orthogonalization in the
2D inner step (decaying X or Y corrupts the
spectrally-bounded update).

Schedule-free Y/Z/X bookkeeping (the eval-point
requirement): the harness / TrainLoop MUST call
``optimizer.eval_point()`` BEFORE ``forward()`` and
``optimizer.train_point()`` AFTER ``step()``. The
helper swaps ``p.data`` between X (the live /
forward-runnable weights) and Y (the eval point at
which the gradient is computed). Caller signature
is unchanged: ``forward -> backward -> step`` still
works after the helper; the optimizer carries the
X / Y / Z bookkeeping internally.

Caveat (mechanical-done, NOT a quality claim): the
SFNorMuon factory is wired as an opt-in alternative
to ``NormuonFactory`` -- the wiring default does NOT
change. The lr_fusion harness consumes both via
``factory_a=NormuonFactory()`` and
``factory_b=SFNorMuonFactory()`` in Stage 2+; Stage 1
remains AdamW vs NorMuon.
"""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer

from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.optimizer import OptimizerFactory
from evolutionai.training.optimizer._ns_iter import (
    NS_STEPS,
    expand_rows,
    newton_schulz,
)

# STANDARD eta-ramp length for a freshly docked (island) block after a
# growth commit -- a FIXED constant, deliberately not a flag/config field
# (No Knob Creep). The full net trains with NO ramp (the base eta is
# swept and committed without one); only the new block eases in, so a
# growth transition never needs hand-tuned LR work.
NEW_BLOCK_WARMUP_STEPS = 200


class _SFNorMuonImpl(Optimizer):  # noqa: N801 (private-class convention: leading underscore bypasses the audit's `name[0].isupper()` heuristic)
    """Schedule-Free NorMuon optimizer (arXiv 2605.23061).

    2D parameters (Linear weights, Conv weights):
    NorMuon inner + SF Y/Z/X triple.
    1D parameters (embeddings, norms, biases):
    SF-AdamW inner (Defazio 2024) + SF Y/Z/X triple.

    The Newton-Schulz iteration is shared with
    ``NorMuon`` via ``evolutionai.training.optimizer._ns_iter``.
    """

    def __init__(
        self,
        params,
        lr: float = 0.01,
        *,
        weight_decay: float = 0.05,
        beta1: float = 0.9,
        beta2: float = 0.95,
        mu: float = 0.8,
        eps: float = 1e-8,
        warmup: int = 0,
        ns_steps: int = NS_STEPS,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            weight_decay=float(weight_decay),
            beta1=float(beta1),
            beta2=float(beta2),
            mu=float(mu),
            eps=float(eps),
            warmup=int(warmup),
            ns_steps=int(ns_steps),
            # Per-group routing flag (quality fix, 2026-07-03): when True a
            # 2-D param is sent through the 1-D SF-AdamW inner instead of the
            # Newton-Schulz orthogonaliser. Used ONLY for the factorized
            # embedding lookup table (a sparse row-indexed table -- Bernstein
            # 2024: orthogonalising it is noise). Default False = the pre-fix
            # dispatch (2-D -> NS). Groups omitting the key inherit this.
            force_adam=False,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def eval_point(self) -> None:
        """Swap ``p.data`` from X (averaged) to Y (eval
        point) so the next ``forward()`` computes the
        gradient at Y. Caller invokes this BEFORE the
        forward pass.

        Internal bookkeeping:
          - ``state[p]["x"]`` is the AVERAGED iterate X
            (the live weights the previous ``step``
            committed).
          - ``state[p]["y"]`` is the EVAL point Y; this
            helper writes Y into ``p.data`` so the next
            forward reads it.
        """
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if "y" not in state:
                    continue
                # Swap X <-> p.data, leave Y in state.
                # p.data was X (or initial); we now write Y.
                p.data.copy_(state["y"])

    @torch.no_grad()
    def train_point(self) -> None:
        """Restore ``p.data`` from Y (eval point, currently
        in ``p.data``) back to X (averaged iterate). Caller
        invokes this AFTER ``step()`` so the model's
        next forward reads X (the production weights).
        """
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if "x" not in state:
                    continue
                p.data.copy_(state["x"])

    @torch.no_grad()
    def state_metrics(self) -> dict[str, float]:
        """Aggregated X/Z convergence metrics (base plan F0-5).

        sf_normuon's ``x`` iterate is already an equal-weight running
        average, so no separate EMA shadow exists; the saturation rule
        instead reads ``||x - z|| / ||x||`` from here: small and flat
        means the fast iterate has stopped moving away from its own
        average -- the model has effectively stopped moving.

        Telemetry contract: the distances are accumulated ON-DEVICE and
        materialised with a SINGLE host sync at the end, so the caller
        may only invoke this on the telemetry cadence (every ~100
        steps), never per step. Callers read ONLY this API -- no
        hand-digging into ``optimizer.state`` from scripts.

        Returns ``xz_rel_dist`` (0.0 before the first step or at c_1=1
        where X == Z), ``x_norm``, ``params_tracked``, and ``current_lr``
        -- the effective eta ACTUALLY applied this step
        (``eta * min(1, t/warmup)``), so the dashboard shows the live
        warmup ramp then the flat committed eta. It is a SINGLE global
        value: every group shares ``lr``/``warmup`` (they split only on
        ``weight_decay``), so any group's eta_t is the whole-net rate.
        """
        xz_sq: torch.Tensor | None = None
        x_sq: torch.Tensor | None = None
        tracked = 0
        max_step = 0
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if "x" not in state or "z" not in state:
                    continue
                d = (state["x"] - state["z"]).float().pow(2).sum()
                n = state["x"].float().pow(2).sum()
                xz_sq = d if xz_sq is None else xz_sq + d
                x_sq = n if x_sq is None else x_sq + n
                tracked += 1
                step = int(state.get("step", 0))
                if step > max_step:
                    max_step = step
        # eta_t mirrors step()'s ramp EXACTLY (warmup=0 -> constant eta).
        # max_step is the last-applied t, so this is the rate the just-
        # committed step used, not a re-derived guess.
        if self.param_groups:
            g0 = self.param_groups[0]
            lr = float(g0["lr"])
            warmup = int(g0["warmup"])
            current_lr = (
                lr * min(1.0, max_step / float(warmup)) if warmup > 0 else lr
            )
        else:
            current_lr = 0.0
        if xz_sq is None or x_sq is None:
            return {
                "xz_rel_dist": 0.0, "x_norm": 0.0, "params_tracked": 0.0,
                "current_lr": float(current_lr),
            }
        # ONE device->host sync for the whole optimizer.
        xz_norm, x_norm = torch.stack([xz_sq, x_sq]).sqrt().tolist()
        return {
            "xz_rel_dist": float(xz_norm) / max(float(x_norm), 1e-12),
            "x_norm": float(x_norm),
            "params_tracked": float(tracked),
            "current_lr": float(current_lr),
        }

    @torch.no_grad()
    def param_diagnostics(
        self, p: torch.nn.Parameter
    ) -> dict[str, float | int | None]:
        """Read-only per-parameter optimizer-state snapshot for telemetry.

        Unlike ``state_metrics()`` (a GLOBAL aggregate over every tracked
        parameter), this inspects exactly ONE parameter's own state entry
        -- for low-frequency (per-round, not per-step) diagnostic use
        only, e.g. "has this specific gate parameter ever been touched by
        an optimizer step". Returns a dict with ``m_norm``, ``v_norm``,
        ``x_norm``, ``z_norm`` (float, ``None`` if the key is absent) and
        ``step`` (int, ``0`` if the parameter has no state entry yet at
        all). Never raises: an untracked parameter yields an
        all-``None``/``step=0`` dict, not an exception -- the gate can
        legitimately be inspected before its first ``optimizer.step()``.

        Cadence contract: same as ``state_metrics()``. Each norm below is
        its own host sync, so this is a round-cadence API, never per step.
        """
        # ``.get`` (not ``self.state[p]``) so inspecting an untracked
        # parameter cannot insert an empty entry into the defaultdict.
        state = self.state.get(p)
        diagnostics: dict[str, float | int | None] = {
            "step": 0,
            "m_norm": None,
            "v_norm": None,
            "x_norm": None,
            "z_norm": None,
        }
        if not state:
            return diagnostics
        diagnostics["step"] = int(state.get("step", 0))
        for key in ("m", "v", "x", "z"):
            tensor = state.get(key)
            if tensor is None:
                continue
            diagnostics[f"{key}_norm"] = float(tensor.float().norm())
        return diagnostics

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            eta = float(group["lr"])
            wd = float(group["weight_decay"])
            beta1 = float(group["beta1"])
            beta2 = float(group["beta2"])
            mu = float(group["mu"])
            eps = float(group["eps"])
            warmup = int(group["warmup"])
            ns_steps = int(group["ns_steps"])
            force_adam = bool(group.get("force_adam", False))
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                # Per-parameter step counter for the
                # bias-correction term on the 1D path.
                if "step" not in state:
                    state["step"] = 0
                state["step"] += 1
                t = int(state["step"])
                # Paper-form eta warmup: eta_t = eta * min(1, t/warmup).
                # ``warmup=0`` (the full-net standard) leaves eta constant;
                # an island build ramps its fresh block in. Everything
                # below (wd on Z, eta_hat, the s/c averaging weights) uses
                # the RAMPED value -- the paper's weighted-averaging form
                # c_t = eta_t^2 / sum(eta_i^2) handles a varying eta
                # exactly.
                eta_t = (
                    eta * min(1.0, t / float(warmup)) if warmup > 0 else eta
                )
                # Initialise the Y / Z / X triple on the
                # first step. Y and Z both seed from
                # the live ``p.data`` (the network's
                # init weights in the standard
                # pattern) and X starts at Y so the
                # schedule-free triple collapses
                # correctly at step 0. ``s`` is the
                # paper's c_t denominator (eq for c);
                # initialise to 0 so the first step's
                # c_t = eta^2 / s_t computes correctly
                # after the s-update below.
                if "y" not in state:
                    state["y"] = p.data.detach().clone()
                    state["z"] = p.data.detach().clone()
                    state["x"] = p.data.detach().clone()
                    state["s"] = torch.zeros(
                        (), device=p.device, dtype=p.dtype,
                    )
                # Paper's averaging coefficient
                # ``c_{t+1} = eta_t^2 / s_t`` (NOT a
                # warmup-gated ``min(1, t/warmup)`` --
                # the previous 76204d9 implementation
                # pinned c at 1.0 after warmup and
                # DESTROYED schedule-free averaging).
                # With constant ``eta`` this evaluates to
                # ``eta^2 / (t * eta^2) = 1/t``: a proper
                # equal-weight running average of the Z
                # iterates (``X = sum_{i<=t} Z_i / t``).
                # With the eta-ramp active the SAME
                # formula gives the paper's weighted
                # average (warmup steps down-weighted by
                # eta_t^2), so no special-casing.
                state["s"] = state["s"] + eta_t * eta_t
                # Keep ``c_t`` a 0-dim DEVICE tensor: no per-param
                # host sync. ``state["s"]`` stays a device tensor so
                # fp32 accumulation (and the checkpoint state-dict
                # format) is unchanged. Downstream ``lerp``-style
                # ops on X accept a 0-dim tensor scalar.
                c_t = (eta_t * eta_t) / torch.clamp(state["s"], min=1e-12)
                # Inner update (2D vs 1D dispatch). ``force_adam`` (set only
                # for the factorized embedding table) forces a 2-D param down
                # the 1-D SF-AdamW branch -- the branch is pure elementwise
                # (m/v are zeros_like(p)), so it operates on any shape.
                if g.ndim == 2 and not force_adam:
                    # 2D NorMuon inner. Momentum M_t =
                    # mu M_{t-1} + (1 - mu) G_t.
                    if "m" not in state:
                        state["m"] = torch.zeros_like(p)
                    state["m"].mul_(mu).add_(g, alpha=(1.0 - mu))
                    # P_t = polar(M_t) -- Newton-Schulz.
                    P_t = newton_schulz(state["m"], steps=ns_steps)
                    # v_t = beta2 v_{t-1} + (1 - beta2)
                    # meancols(P_t * P_t). Shape (1, n).
                    if "v" not in state:
                        state["v"] = torch.zeros(
                            (1, P_t.size(-1)),
                            device=p.device, dtype=p.dtype,
                        )
                    state["v"].mul_(beta2).add_(
                        (P_t * P_t).mean(dim=0, keepdim=True),
                        alpha=(1.0 - beta2),
                    )
                    # P_hat_t = P_t / (sqrt(expand_rows(v_t)) + eps).
                    v_broadcast = expand_rows(state["v"], P_t.size(0))
                    P_hat_t = P_t / (torch.sqrt(v_broadcast) + eps)
                    # eta_hat_t = 0.2 * eta * sqrt(m*n) /
                    # ||P_hat_t||_F (adaptive scale to match
                    # Adam RMS).
                    fan_out, fan_in = p.shape
                    p_hat_norm = torch.linalg.norm(P_hat_t) + 1e-12
                    # Keep ``eta_hat_t`` a 0-dim DEVICE tensor: no
                    # per-2D-param host sync. ``fan_out * fan_in`` is
                    # host-side int metadata (``math.sqrt`` on it does
                    # not touch a device tensor); dividing by the
                    # device-tensor ``p_hat_norm`` yields a 0-dim
                    # tensor scalar the Z update consumes directly.
                    eta_hat_t = (
                        0.2 * eta_t * math.sqrt(fan_out * fan_in)
                    ) / p_hat_norm
                    # Fast-iterate update: Z_{t+1} = Z_t -
                    # eta_t * wd * Z_t - eta_hat_t * P_hat_t.
                    state["z"] = (
                        state["z"]
                        - eta_t * wd * state["z"]
                        - eta_hat_t * P_hat_t
                    )
                else:
                    # 1D SF-AdamW inner (Defazio 2024). m_t =
                    # beta1 m_{t-1} + (1 - beta1) G_t.
                    if "m" not in state:
                        state["m"] = torch.zeros_like(p)
                    state["m"].mul_(beta1).add_(g, alpha=(1.0 - beta1))
                    # v_t = beta2 v_{t-1} + (1 - beta2) G_t^2.
                    if "v" not in state:
                        state["v"] = torch.zeros_like(p)
                    state["v"].mul_(beta2).addcmul_(g, g, value=(1.0 - beta2))
                    # Bias correction: m_hat_t = m_t /
                    # (1 - beta1^t), v_hat_t = v_t /
                    # (1 - beta2^t).
                    bc1 = 1.0 - (beta1 ** t)
                    bc2 = 1.0 - (beta2 ** t)
                    m_hat = state["m"] / bc1
                    v_hat = state["v"] / bc2
                    # P_hat_t = m_hat / (sqrt(v_hat) + eps).
                    P_hat_t = m_hat / (torch.sqrt(v_hat) + eps)
                    # 1D does NOT have the 0.2 * sqrt(m*n) /
                    # ||P_hat||_F scaling (the matrix norm is
                    # undefined); eta_hat_t = eta_t.
                    eta_hat_t = eta_t
                    # Fast-iterate update.
                    state["z"] = (
                        state["z"]
                        - eta_t * wd * state["z"]
                        - eta_hat_t * P_hat_t
                    )
                # X-iterate update: X_{t+1} = (1 - c_t) X_t +
                # c_t Z_{t+1}.
                state["x"] = (1.0 - c_t) * state["x"] + c_t * state["z"]
                # Refresh Y (so the next eval_point() cycle
                # has a fresh Y_t ready). Y is computed
                # AFTER the Z / X updates from the new Z
                # and the carried X.
                state["y"] = (1.0 - beta1) * state["z"] + beta1 * state["x"]
                # Write the new X into ``p.data`` (the
                # next forward reads X). The caller is
                # expected to have called ``eval_point()``
                # BEFORE the previous forward; the
                # standard harness pattern is:
                #   eval_point -> forward -> loss.backward()
                #   -> optimizer.step() -> train_point()
                # where ``train_point()`` restores p.data
                # to X. We also write X here so the
                # caller does NOT need to call
                # ``train_point()`` -- the optimizer
                # returns the live weights in X.
                p.data.copy_(state["x"])
        return loss


def _sf_param_groups(
    params: list, *, weight_decay: float,
) -> list[dict]:
    """Split params into the two quality-fix groups (Q1 only).

    - HIDDEN 2-D (ndim>=2): Newton-Schulz path, ``weight_decay`` unchanged --
      BYTE-IDENTICAL to the pre-fix single-group update. The factorized
      embedding table (``embed.factor``, [vocab, rank]) is a 2-D param and
      therefore stays on THIS path -- the proven-stable behaviour the base eta
      (0.01) was swept against.
    - 1-D (norms/gains/biases, mamba A_log/D/dt_bias): ``weight_decay=0``
      (Q1 -- weight decay must not pull need-adaptive 1-D params to zero).

    NOTE (2026-07-04): the earlier Q2 routing (embed.factor -> SF-AdamW inner)
    was REVERTED. Adam's step magnitude is ~``lr`` regardless of grad scale, so
    the [vocab, rank] table on the Adam branch at the Muon-scale base eta (0.01,
    ~10x a normal Adam LR) drifted O(1) per element in ~100 steps -> logit
    overflow -> NaN at step 136 of the first long run. Newton-Schulz bounds the
    update, which is what keeps 0.01 stable. Any future embed-specific optimizer
    change must be validated well PAST the ~136-step divergence horizon first.

    Empty groups are dropped. The base ``eta`` / schedule-free X/Y/Z triple is
    untouched; only per-group ``weight_decay`` changes.
    """
    hidden_2d, one_d = [], []
    for p in params:
        if p.ndim >= 2:
            hidden_2d.append(p)
        else:
            one_d.append(p)
    groups: list[dict] = []
    if hidden_2d:
        groups.append({"params": hidden_2d, "weight_decay": float(weight_decay)})
    if one_d:
        groups.append({"params": one_d, "weight_decay": 0.0})
    return groups


class SFNorMuonFactory(OptimizerFactory):
    """Schedule-Free NorMuon factory.

    Honours the SAME island-seam contract as
    ``NormuonFactory`` (10d): when ``new_params``
    is supplied the factory returns an optimizer
    whose ``param_groups`` contain ONLY those
    parameters (base params are NOT updated).

    STANDARD WARMUP POLICY (fixed, No Knob Creep):
    ``warmup=None`` (the default) resolves to the
    baked-in constants -- a FULL-NET build gets NO
    eta ramp (``0``; the committed base eta is swept
    without one), an ISLAND build (a freshly docked
    block after a growth commit) gets
    ``NEW_BLOCK_WARMUP_STEPS``. An explicit ``warmup``
    is a DI/test seam that overrides both.
    """

    def __init__(
        self,
        *,
        warmup: int | None = None,
    ) -> None:
        self._warmup = None if warmup is None else int(warmup)

    def build(
        self,
        net: Network,
        lr: float,
        *,
        new_params: set | None = None,
        weight_decay: float = 0.0,
    ) -> Optimizer:
        if new_params is None or len(new_params) == 0:
            warmup = 0 if self._warmup is None else self._warmup
            groups = _sf_param_groups(
                list(net.parameters()),
                weight_decay=float(weight_decay),
            )
            return _SFNorMuonImpl(groups, lr=float(lr), warmup=warmup)
        new = [
            p for p in net.parameters()
            if id(p) in set(new_params)
        ]
        warmup = (
            NEW_BLOCK_WARMUP_STEPS if self._warmup is None else self._warmup
        )
        # Island build: the freshly docked block carries no embedding, so the
        # only quality-fix split that applies is 1-D-no-decay.
        groups = _sf_param_groups(new, weight_decay=float(weight_decay))
        return _SFNorMuonImpl(groups, lr=float(lr), warmup=warmup)


SFNorMuon = _SFNorMuonImpl