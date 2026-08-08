"""C2 guard: the Mamba block must be CAUSAL (no future-token leak).

Audit 2026-06-28 found the depthwise conv used ``padding=1`` (symmetric) with a
``[..., :s]`` slice, so ``out[t]`` read ``in[t+1]`` -- a one-token future leak,
the same class as the SDPA causal-mask bug. Under the next-token objective that
lets the model peek at its own label. This test perturbs a FUTURE token and
asserts every position at or before it is byte-unchanged.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.model.axes.attention.mamba import MambaAttention

DIM = 16
N_HEADS = 4
HEAD_DIM = 4
SEQ = 8


@pytest.mark.unit
def test_mamba_block_is_causal_no_future_leak() -> None:
    torch.manual_seed(0)
    block = MambaAttention(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    block.eval()

    x = torch.randn(1, SEQ, DIM)
    t = 4  # the "current" position; tokens after t are the future

    x_future = x.clone()
    x_future[0, t + 1, :] += 7.0  # perturb a SINGLE future token (t+1)

    with torch.no_grad():
        out = block(x, None)
        out_future = block(x_future, None)

    # Positions 0..t must NOT change when a strictly-future token moves.
    assert torch.equal(out[0, : t + 1], out_future[0, : t + 1]), (
        "Mamba leaks a future token into earlier positions (non-causal conv)"
    )
    # Sanity: the perturbed/later positions DID change (the test is live).
    assert not torch.equal(out[0, t + 1 :], out_future[0, t + 1 :])
