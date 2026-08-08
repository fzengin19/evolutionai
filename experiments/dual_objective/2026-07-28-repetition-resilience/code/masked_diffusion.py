"""Masked-diffusion (MNTP) corruption and loss, as specified by arXiv 2512.14549.

Alignment contract (the single most breakable thing in this experiment):

    window w[0 .. L]        (seq_len + 1 raw tokens)
    x = w[0 : L]            model input   (length L)
    y = w[1 : L+1]          next-token targets, y[i] == w[i + 1]

The paper's diffusion mode is masked NEXT-token prediction (MNTP): "the
model always uses the hidden state at position i to predict the next token
at position i+1". So masking INPUT position ``j`` hides token ``w[j]``,
and the prediction for it is read at position ``j - 1`` -- whose standard
next-token target ``y[j-1]`` already equals ``w[j]``. The AR head and the
diffusion head therefore share one output convention and one lm_head; the
only difference between the modes is the input and the attention mask.

Position 0 is never masked (no earlier hidden state could predict it).

Loss (paper eq. 4): weighted by ``1/t`` where the mask ratio ``t ~ U(0,1)``
is drawn per sequence and applied i.i.d. per token. Because
``E_t[1/t] = 2``, the paper doubles the autoregressive loss weight; that
part lives in the trainer, which owns the objective mix.

Variance control: ``t`` is drawn by STRATIFIED sampling across the batch
(one uniform offset, one stratum per row, rows shuffled) instead of B
independent uniforms. The batch mean stays an unbiased estimator of the
integral over t, but the estimator variance drops sharply -- this does not
change the estimand. A floor ``t_min`` additionally caps the ``1/t``
weight by truncating the integral below ``t_min``; that is a deliberate,
logged, small bias (it drops a ``t_min``-sized slice of the t range).

A row that draws NO masked token contributes exactly 0, which is what
eq. 4 says it should. Forcing a mask onto such a row and then multiplying
by ``1/t`` would inject a spurious ``ce/(t * (L-1))`` term that is largest
precisely where ``1/t`` is largest -- at ``t = 1e-3`` a single forced
token is worth ~39 nats. So rows are NOT forced; ``t_min`` is instead set
so that the expected masked count is comfortably above 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["DiffusionBatch", "corrupt_for_diffusion", "masked_diffusion_loss"]


@dataclass(frozen=True)
class DiffusionBatch:
    """One corrupted diffusion input plus the positions its loss is read at.

    Attributes:
        inputs: ``x`` with masked positions replaced by ``mask_id``.
        loss_at: bool mask over OUTPUT positions; ``loss_at[b, i]`` is True
            iff input position ``i + 1`` was masked (MNTP offset).
        ratios: per-row mask ratio ``t``, shape ``(batch, 1)``.
    """

    inputs: Tensor
    loss_at: Tensor
    ratios: Tensor


def _stratified_ratios(
    batch: int, *, generator: torch.Generator, device: torch.device, t_min: float
) -> Tensor:
    """Stratified draw of ``t ~ U(0, 1)`` across the batch, floored at ``t_min``."""
    offset = torch.rand(1, generator=generator, device=device)
    order = torch.randperm(batch, generator=generator, device=device)
    strata = (order.to(torch.float32) + offset) / float(batch)
    return strata.clamp_min(float(t_min)).view(batch, 1)


def corrupt_for_diffusion(
    inputs: Tensor,
    *,
    mask_id: int,
    generator: torch.Generator,
    t_min: float = 0.01,
) -> DiffusionBatch:
    """Mask input tokens i.i.d. with per-row ratio ``t`` and return MNTP positions.

    ``inputs`` is ``x`` of shape ``(batch, seq_len)``. Position 0 is never
    masked. Rows that draw no mask contribute zero (the unbiased outcome);
    ``t_min`` keeps that case rare rather than papering over it.
    """
    batch, length = inputs.shape
    if length < 2:
        raise ValueError(f"need seq_len >= 2 for MNTP corruption, got {length}")
    device = inputs.device
    ratios = _stratified_ratios(batch, generator=generator, device=device, t_min=t_min)

    draw = torch.rand(batch, length, generator=generator, device=device)
    mask = draw < ratios
    mask[:, 0] = False
    corrupted = inputs.masked_fill(mask, int(mask_id))

    # MNTP offset: a mask at input position j is read out at position j - 1.
    loss_at = torch.zeros_like(mask)
    loss_at[:, :-1] = mask[:, 1:]
    return DiffusionBatch(inputs=corrupted, loss_at=loss_at, ratios=ratios)


def masked_diffusion_loss(
    logits: Tensor, targets: Tensor, batch: DiffusionBatch
) -> Tensor:
    """Return the ``1/t``-weighted per-token masked-diffusion loss (a scalar).

    Normalised by the number of MASKABLE positions (``seq_len - 1``) so the
    value is on the same per-token scale as the autoregressive CE: with
    ``E[#masked] = t * (L - 1)``, the ``1/t`` weight cancels the expected
    count and leaves a mean cross-entropy.
    """
    length = targets.shape[1]
    flat = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        targets.reshape(-1),
        reduction="none",
    ).view_as(targets)
    per_row = (flat * batch.loss_at).sum(dim=1) / batch.ratios.squeeze(1)
    return (per_row / float(length - 1)).mean()
