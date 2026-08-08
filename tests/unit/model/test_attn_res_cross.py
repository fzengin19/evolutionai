"""AttnRes cross guards: identity at init, source algebra, reachability.

The three properties that matter:

1. **Identity at init** -- plan section 3.1's contract for every cross axis.
2. **Source algebra** -- the differenced sources must sum back to ``x``, so the
   ordinary residual stream really is the all-weights-one corner. If this
   breaks, the axis is attending over nested prefixes and measures nothing.
3. **The mechanism is reachable** -- with the gate opened the output must
   actually become the softmax mixture, not stay pinned at ``x``.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.model.axes.cross.attn_res import AttnResCross
from evolutionai.model.registry import AxisRegistry

DIM = 32
B, S = 2, 8
pytestmark = [pytest.mark.unit]


def _priors(n: int) -> list[torch.Tensor]:
    torch.manual_seed(0)
    return [torch.randn(B, S, DIM) for _ in range(n)]


def test_attn_res_is_registered() -> None:
    reg = AxisRegistry.cross()
    assert "attn_res" in reg.kinds()
    assert isinstance(reg.build_cross("attn_res", dim=DIM), AttnResCross)


def test_attn_res_is_identity_at_init() -> None:
    cross = AttnResCross(dim=DIM)
    prior = _priors(4)
    x = torch.randn(B, S, DIM)
    assert torch.equal(cross(x, prior), x), "cross axis must be identity at init"


def test_attn_res_with_no_prior_is_identity() -> None:
    cross = AttnResCross(dim=DIM)
    x = torch.randn(B, S, DIM)
    assert torch.equal(cross(x, []), x)


def test_differenced_sources_sum_back_to_x() -> None:
    """Uniform weight 1 over the sources must reproduce the residual stream."""
    prior = _priors(4)
    x = torch.randn(B, S, DIM)
    sources = [prior[0]]
    sources += [prior[i] - prior[i - 1] for i in range(1, len(prior))]
    sources.append(x - prior[-1])
    torch.testing.assert_close(torch.stack(sources, 0).sum(0), x)


def test_gate_opens_onto_the_softmax_mixture() -> None:
    """gate=1 => output is the depth-softmax mixture (uniform at query=0)."""
    cross = AttnResCross(dim=DIM)
    with torch.no_grad():
        cross.gate.fill_(1.0)
    prior = _priors(4)
    x = torch.randn(B, S, DIM)

    sources = [prior[0]]
    sources += [prior[i] - prior[i - 1] for i in range(1, len(prior))]
    sources.append(x - prior[-1])
    expected = torch.stack(sources, 0).mean(0)  # query=0 -> uniform softmax

    torch.testing.assert_close(cross(x, prior), expected)
    assert not torch.allclose(cross(x, prior), x), "gate did not change anything"


def test_weights_are_input_dependent() -> None:
    """The load-bearing property per the paper's ablation (DenseFormer = no gain)."""
    torch.manual_seed(0)
    cross = AttnResCross(dim=DIM)
    with torch.no_grad():
        cross.gate.fill_(1.0)
        cross.query.normal_(0.0, 1.0)  # a trained query, not the neutral init

    prior = _priors(4)
    x = torch.randn(B, S, DIM)
    out_a = cross(x, prior)

    prior_b = [p.clone() for p in prior]
    prior_b[1] = prior_b[1] * 3.0  # change CONTENT, not the source count
    out_b = cross(x, prior_b)
    assert not torch.allclose(out_a, out_b), "mixture ignored its inputs"


def test_backward_reaches_query_and_gate() -> None:
    cross = AttnResCross(dim=DIM)
    with torch.no_grad():
        cross.gate.fill_(0.5)
    prior = _priors(3)
    x = torch.randn(B, S, DIM, requires_grad=True)
    cross(x, prior).pow(2).mean().backward()
    assert cross.query.grad is not None and torch.any(cross.query.grad != 0)
    assert cross.gate.grad is not None and torch.any(cross.gate.grad != 0)
