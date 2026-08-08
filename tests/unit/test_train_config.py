"""Plan §B2 -- ``TrainConfig`` boundary: config carries per-step defaults
ONLY. The ``target_tokens_per_step`` lives at the script boundary where
``args.batch_size`` is known, NOT inside the config dataclass. Plan
§B2 s.252-258 mandates step-0 preservation: the target must equal the
selected micro-batch's tokens. The config cannot enforce that without
knowing the script's chosen micro-batch.

This test pins the boundary: config has no target field; the
responsibility moves to ``scripts/train.py`` and ``scripts/grow.py``
where ``args.batch_size * train_cfg.seq_len`` is the resolved target.
"""

from __future__ import annotations

import pytest
from evolutionai.config.train import TrainConfig, cold, dev, warm


@pytest.mark.unit
def test_train_config_does_not_carry_target_tokens_per_step() -> None:
    """Plan §B2 boundary: target is a script-level concept (depends on
    ``args.batch_size`` which the config does not know). A field here
    would either (a) default to config.batch_size * seq_len, silently
    drifting from the script's actual micro-batch choice, or (b) be
    set explicitly, breaking the "no UI knobs" rule. Neither is
    acceptable. The field is intentionally absent."""

    cfg = TrainConfig()

    assert not hasattr(cfg, "target_tokens_per_step"), (
        "TrainConfig must NOT carry target_tokens_per_step -- the target "
        "depends on the script's selected micro-batch (args.batch_size), "
        "which the config dataclass cannot see"
    )


@pytest.mark.unit
def test_train_config_batch_size_and_seq_len_still_default_consistently() -> None:
    """Even though ``target_tokens_per_step`` was removed, the
    underlying fields that scripts use to derive the target are
    intact."""

    cfg = TrainConfig()

    assert cfg.batch_size == 8
    assert cfg.seq_len == 2048


@pytest.mark.unit
def test_cold_preset_preserves_default_shape() -> None:
    assert cold.batch_size == 8
    assert cold.seq_len == 2048


@pytest.mark.unit
def test_warm_preset_preserves_default_shape() -> None:
    assert warm.batch_size == 8
    assert warm.seq_len == 2048


@pytest.mark.unit
def test_dev_preset_preserves_default_shape() -> None:
    assert dev.batch_size == 2
    assert dev.seq_len == 256