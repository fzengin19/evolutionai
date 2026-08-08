"""H3 guard: AdamWFactory honours the island-seam ``new_params`` contract.

``new_params`` is a ``set[int]`` of ``id(p)`` values. The old code compared
``id(p) in {id(q) for q in new_params}`` -- re-taking id() of the id-INTS -- so
``new`` was always empty and the base was never frozen on the AdamW path. This
asserts the island param lands in the ``new`` group and nothing else does.
"""

from __future__ import annotations

import pytest
import torch.nn as nn

from evolutionai.training.optimizer.adamw import AdamWFactory


@pytest.mark.unit
def test_adamw_isolates_new_params_into_their_own_group() -> None:
    net = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    params = list(net.parameters())
    island = params[2]  # the 2nd Linear's weight -- the "grown island"

    optim = AdamWFactory().build(net, lr=1e-3, new_params={id(island)})

    groups = {g["group_tag"]: list(g["params"]) for g in optim.param_groups}
    new_ids = {id(p) for p in groups["new"]}
    old_ids = {id(p) for p in groups["old"]}

    assert new_ids == {id(island)}, (
        "island param was not isolated into the 'new' group (H3: new group empty)"
    )
    assert id(island) not in old_ids
    assert len(old_ids) == len(params) - 1
