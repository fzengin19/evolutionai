"""Autoregressive text generation with configurable sampling strategies.

Supports: greedy (temperature=0), temperature scaling, top-k filtering,
and nucleus / top-p sampling (Holtzman et al., ICLR 2020).

All generation runs in torch.no_grad() — gradients are never needed.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn


@torch.no_grad()
def generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
) -> torch.Tensor:
    """Autoregressive generation with configurable sampling.

    Args:
        model: MindModel (or any nn.Module with forward returning
            (batch, seq, vocab) logits).
        input_ids: LongTensor of shape (batch, seq_len).
        max_new_tokens: Stop after this many new tokens are produced.
        temperature: Softmax temperature. 0.0 = deterministic greedy.
            Values < 1 sharpen the distribution; > 1 flatten it.
        top_k: If > 0, restrict sampling to the k highest-probability tokens.
            0 = disabled.
        top_p: Nucleus threshold. If < 1.0, sample from the smallest set of
            tokens whose cumulative probability >= top_p. 1.0 = disabled.
        eos_token_id: Stop generation when this token is produced.
        pad_token_id: Padding token (used in batched scenarios).

    Returns:
        LongTensor (batch, seq_len + generated_tokens) containing the
        original input_ids followed by all newly generated tokens.
    """
    model.eval()
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    generated = input_ids.clone()

    for _ in range(max_new_tokens):
        # Full forward pass; MindModel computes logits for all positions.
        # The causal mask inside attention ensures earlier positions are
        # used correctly for next-token prediction.
        logits = model(generated)  # (batch, current_seq, vocab)

        # Only the last position is used for the next-token prediction.
        next_logits = logits[:, -1, :]  # (batch, vocab)

        # --- Greedy path ---
        if temperature == 0.0:
            next_token = next_logits.argmax(dim=-1, keepdim=True)
        else:
            # --- Temperature ---
            scaled_logits = next_logits / temperature

            # --- Top-k filtering ---
            if top_k > 0:
                # bottom-k tokens are masked to -inf
                k = min(int(top_k), scaled_logits.size(-1))
                top_k_vals, _ = scaled_logits.topk(k, dim=-1)
                mask = scaled_logits < top_k_vals[:, -1:].expand_as(scaled_logits)
                scaled_logits = scaled_logits.masked_fill(mask, float("-inf"))

            # --- Nucleus / top-p filtering ---
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(
                    scaled_logits, descending=True, dim=-1
                )
                probs = torch.softmax(sorted_logits, dim=-1)
                cumsum_probs = torch.cumsum(probs, dim=-1)

                # Remove tokens that push the cumulative sum above top_p.
                # Keep at least one token (the most probable) by shifting.
                mask_nucleus = cumsum_probs > top_p
                mask_nucleus[..., 1:] = mask_nucleus[..., :-1].clone()
                mask_nucleus[..., 0] = False

                # Scatter the mask back to original ordering.
                mask_nucleus_scattered = torch.zeros_like(scaled_logits).scatter_(
                    -1, sorted_indices, mask_nucleus
                )
                scaled_logits = scaled_logits.masked_fill(
                    mask_nucleus_scattered.bool(), float("-inf")
                )

            # --- Sample from filtered distribution ---
            probs = torch.softmax(scaled_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (batch, 1)

        generated = torch.cat([generated, next_token], dim=-1)

        # --- Early stopping ---
        if eos_token_id is not None and (next_token == eos_token_id).all():
            break
        if pad_token_id is not None and (next_token == pad_token_id).all():
            break

    return generated
