"""H1 guard: every optimizer factory APPLIES the weight_decay it is given.

Presets set ``weight_decay=0.1`` but the factories used to build the optimizer
with ``lr`` only, so real runs trained at WD=0 -- a regularizer the config claimed
was on. This asserts each factory threads ``weight_decay`` into its optimizer's
param groups.
"""

from __future__ import annotations

import pytest
import torch.nn as nn

from evolutionai.training.optimizer.adamw import AdamWFactory
from evolutionai.training.optimizer.embedding_aware_normuon import (
    EmbeddingAwareNormuonFactory,
)
from evolutionai.training.optimizer.normuon import NormuonFactory
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory

WD = 0.1


def _net() -> nn.Module:
    return nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))


@pytest.mark.unit
@pytest.mark.parametrize(
    "factory",
    [
        AdamWFactory(),
        NormuonFactory(),
        EmbeddingAwareNormuonFactory(),
    ],
)
def test_factory_applies_weight_decay_to_all_groups(factory) -> None:
    optim = factory.build(_net(), lr=1e-3, weight_decay=WD)
    assert optim.param_groups, "optimizer built no param groups"
    for group in optim.param_groups:
        assert group["weight_decay"] == pytest.approx(WD), (
            f"{type(factory).__name__} dropped weight_decay "
            f"(group has {group.get('weight_decay')!r}, expected {WD})"
        )


@pytest.mark.unit
def test_sf_normuon_applies_wd_to_matrices_excludes_1d() -> None:
    """SFNorMuon quality fix Q1 (2026-07-03): the requested weight_decay is
    APPLIED to the 2-D weight matrices (H1 guard -- NOT silently dropped to 0),
    but 1-D params (norms/gains/biases) are EXCLUDED (weight_decay=0), because
    decaying need-adaptive 1-D params toward zero is harmful.
    """
    optim = SFNorMuonFactory().build(_net(), lr=1e-3, weight_decay=WD)
    assert optim.param_groups, "optimizer built no param groups"
    wds = {}
    for group in optim.param_groups:
        ndim = max(p.ndim for p in group["params"])  # 2-D weights vs 1-D biases
        wds[ndim] = group["weight_decay"]
    assert wds.get(2) == pytest.approx(WD), (
        f"SFNorMuon dropped WD on the 2-D weight matrices: {wds}"
    )
    assert wds.get(1) == pytest.approx(0.0), (
        f"SFNorMuon must exclude 1-D params from WD (Q1): {wds}"
    )
