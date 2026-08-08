"""MSG (Mask-Scaled Gating) zirhi — function-preserving mutation blending.

Plan §3.4 — eski `_archive/mind/model/masked_block.py`'nin kanitlanmis MSG formu.
Her ``MaskedBlock`` / ``MaskedCross`` IKI modulu birden tutar:

- ``base`` — mutasyon-ONCESI konfigurasyon (orijinal Blok / Cross)
- ``new`` — mutasyon-SONRASI aday konfigurasyon (yeni Blok / Cross)

ve ciktilarini skaler ``mask`` ile harmanlar::

    output = (1 - mask) * base(x) + mask * new(x)

Garantiler:
- ``mask=0`` → output = ``base(x)`` byte-exact (float carpma 0 ile tam; plan §5.0 #2
  function-preserving init'in MSG formu). Zero-init'e GEREK YOK — identity
  mask'ten gelir.
- ``mask=1`` → output = ``new(x)`` (probe'un son %70'inde saf egitim).
- 0 < mask < 1 → her iki forward calisir (yeni dal gradyan alsin diye; ~%25
  compute bedeli — arsivin kabul ettigi trade-off).

Mask buffer olarak yasar (``register_buffer``) → ``.cuda()`` / ``.to()`` ile
tasinir + checkpoint'e serialize olur → ramp-ortasi resume calisir.

NEDEN BU TASARIM (kullanici kaniti + arsiv kaniti, 2026-06-26):
- Zero-init sadece depth_add (toplamsal ekleme) icin function-preserving.
  Phase 9.5b removed the other six config-swap mutations
  (atom_swap / micro / width_grow / topology / duplicate /
  depth_remove / depth_explorer); MSG's blend-with-mask contract
  remains the single mechanism for ``DEPTH_ADD``.
- MSG harmani her mutasyon turu icin function-preserving: mask=0 her
  durumda ``base(x)`` doner.
- Eski projede 888 test yesildi; bu form kanitlanmis.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

__all__ = ["MaskWrapper"]


class MaskWrapper(nn.Module):
    """Holds ``base`` + ``new`` modules and blends them by scalar ``mask``.

    Subclasses (``MaskedBlock``, ``MaskedCross``) override ``forward`` to
    delegate to the wrapped modules with the right signature. The base
    class itself is abstract enough to cover both — it owns the mask
    buffer and the blend machinery; subclasses decide the call signature.

    Mask semantics (plan §3.4):
    - 0.0 → output = base(...) (function-preserving byte-exact)
    - 1.0 → output = new(...) (full mutation)
    - 0 < m < 1 → (1-m) * base + m * new (smooth blend; both forwards run)

    The mask is stored as a 1-element buffer on the same device as the
    parameters so ``.to()`` and ``state_dict()`` carry it automatically.
    """

    base: nn.Module
    new: nn.Module
    mask: torch.Tensor

    def __init__(
        self,
        base: nn.Module,
        new: nn.Module,
        *,
        learnable_gate: bool = False,
        gate_init: float = 1e-4,
    ) -> None:
        super().__init__()
        self.base = base
        self.new = new
        # Match the device of the base module's parameters.
        target_device = torch.device("cpu")
        for p in base.parameters():
            target_device = p.device
            break
        # Phase 10 §C.2 -- LEARNABLE GATE (the growth quality mechanism).
        # A docked block (and ONLY a docked block) carries a trainable
        # LayerScale gate so the model decides how far to open the new
        # block; base / cross wrappers keep the plain ramp buffer. The
        # gate is a 1-D scalar Parameter init ``gate_init`` (1e-4): the
        # dock perturbs the model by ~``gate_init * block_delta`` (within
        # tolerance, function-preserving by design -- NOT byte-exact).
        # Shape ``(1,)`` (ndim 1) routes through sf_normuon's 1-D
        # SF-AdamW inner (eps in the denominator -> NaN-safe), never the
        # 2-D Newton-Schulz path.
        self._learnable_gate: bool = bool(learnable_gate)
        init_val = float(gate_init) if learnable_gate else 0.0
        if learnable_gate:
            self.mask = nn.Parameter(
                torch.full(
                    (1,), init_val, dtype=torch.float32, device=target_device
                )
            )
        else:
            self.register_buffer(
                "mask", torch.zeros((), dtype=torch.float32, device=target_device)
            )
        self._mask_val: float = init_val

    def set_mask(self, value: float) -> None:
        """Clamp ``value`` to ``[0, 1]`` and persist to the mask tensor.

        Writes under ``no_grad`` so the in-place ``fill_`` is legal even
        when ``mask`` is a learnable leaf ``Parameter`` (the docked-gate
        case): ``_identity_check`` forces the gate to 0 for its byte-exact
        passthrough probe, and the dense A/B arm pins the gate at 1.0 --
        both go through here without tripping the leaf-in-place guard.
        """
        clamped = float(min(1.0, max(0.0, float(value))))
        self._mask_val = clamped
        with torch.no_grad():
            self.mask.fill_(clamped)

    def gate_raw_value(self) -> float:
        """Return the live scalar gate value without clamping."""
        return float(self.mask.detach().cpu().reshape(-1)[0])

    def gate_effective_value(self) -> float:
        """Return the scalar gate value after the accepted [0, 1] clamp."""
        raw = self.gate_raw_value()
        return float(min(1.0, max(0.0, raw)))

    @torch.no_grad()
    def project_learnable_gate_(self, optimizer: object | None = None) -> None:
        """Project a trainable gate parameter into the accepted [0, 1] range."""
        if not self._learnable_gate:
            return
        self.mask.clamp_(0.0, 1.0)
        state = getattr(optimizer, "state", None)
        if isinstance(state, dict) and self.mask in state:
            entry = state[self.mask]
            if isinstance(entry, dict):
                for key in ("x", "y", "z"):
                    value = entry.get(key)
                    if isinstance(value, torch.Tensor):
                        value.clamp_(0.0, 1.0)
        self._mask_val = self.gate_raw_value()

    @torch.no_grad()
    def step_mask(self, ramp_steps: int) -> float:
        """Advance the mask one step along a linear 0→1 ramp; return new value.

        ``ramp_steps <= 0`` → snap to 1.0 (probe budget exhausted; full new).
        """
        if ramp_steps <= 0:
            self._mask_val = 1.0
            self.mask.fill_(1.0)
            return 1.0
        new_value = min(1.0, self._mask_val + 1.0 / float(ramp_steps))
        self._mask_val = float(new_value)
        self.mask.fill_(new_value)
        return float(new_value)

    def blend(self, base_out: torch.Tensor, new_out: torch.Tensor) -> torch.Tensor:
        """Compute ``(1 - mask) * base_out + mask * new_out``.

        Fast paths for mask exactly 0 or 1 save one of the two forwards.
        Both forwards must already have been computed by the caller when
        the mask is strictly between 0 and 1 (subclasses decide the
        forward signature).

        A LEARNABLE-gate wrapper ALWAYS takes the Parameter blend (no
        ``_mask_val`` fast-path): the cached float goes stale the moment
        the optimiser moves the gate, and the blend MUST differentiate
        through the live ``mask`` Parameter for gradient to reach the
        gate (the byte-exact-equivalent ``return new_out`` path carries
        no gate and would make the gate inert).
        """
        if not self._learnable_gate:
            if self._mask_val == 0.0:
                return base_out
            if self._mask_val == 1.0:
                return new_out
        m = self.mask.to(base_out.dtype)
        return (1.0 - m) * base_out + m * new_out

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError(
            f"{type(self).__name__} must override forward() to define the "
            "call signature for base / new modules"
        )

    def _load_from_state_dict(
        self,
        state_dict: Any,
        prefix: str,
        local_metadata: Any,
        strict: bool,
        missing_keys: Any,
        unexpected_keys: Any,
        error_msgs: Any,
    ) -> None:
        """Restore ``_mask_val`` from the checkpoint's mask buffer.

        Without this hook, mid-ramp resume would always re-start at mask=0
        (the buffer's default), losing the probe's progress.
        """
        key = prefix + "mask"
        if key in state_dict:
            try:
                self._mask_val = float(state_dict[key].detach().cpu().item())
            except Exception:
                self._mask_val = 0.0
        else:
            self._mask_val = 0.0
            self.mask.fill_(0.0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )
