"""Plan §14A.2 + Remediation §3.A2: gradient_underflow_collapse is a hard veto.

A stage-1 probe that returns veto_reason='gradient_underflow_collapse' must
be excluded from the survivor pool, same as nan_or_inf / oom / grad_explode.
"""
from __future__ import annotations

from dataclasses import replace

from mind.config import SELECTION_FULL
from mind.evolution.sampling import Candidate
from mind.evolution.triage import _is_hard_veto, select_survivors


def test_underflow_is_hard_veto_by_default():
    assert _is_hard_veto("gradient_underflow_collapse") is True


def test_classic_hard_vetoes_still_hard():
    for r in ("nan_or_inf", "oom", "grad_explode", "invalid_action"):
        assert _is_hard_veto(r) is True


def test_invalid_action_with_exc_type_still_hard():
    assert _is_hard_veto("invalid_action: KeyError") is True


def test_soft_post_probe_veto_not_hard():
    for r in ("bucket_worst", "train_val_gap", "regression"):
        assert _is_hard_veto(r) is False


def test_underflow_candidate_filtered_from_survivors():
    """select_survivors must drop a gradient_underflow_collapse probe."""
    candidates = [
        (Candidate("uniform", "0.attention.softmax_to_relu2"),
         {"veto_reason": None, "loss_eval_pts": [3.0, 2.9, 2.8]}),
        (Candidate("uniform", "1.attention.softmax_to_relu2"),
         {"veto_reason": "gradient_underflow_collapse",
          "loss_eval_pts": [], "during_ramp": False}),
        (Candidate("uniform", "2.attention.softmax_to_relu2"),
         {"veto_reason": None, "loss_eval_pts": [3.1, 3.0, 2.95]}),
    ]
    survivors = select_survivors(candidates, top_k=3, eval_tail_window=3)
    survivor_actions = {c.action for c in survivors}
    assert "1.attention.softmax_to_relu2" not in survivor_actions, (
        "underflow candidate must not survive to stage-2"
    )
    # The clean candidates DO survive.
    assert "0.attention.softmax_to_relu2" in survivor_actions
    assert "2.attention.softmax_to_relu2" in survivor_actions


def test_config_override_is_respected():
    """Removing underflow from cfg.hard_veto_reasons makes it soft again."""
    cfg = replace(
        SELECTION_FULL,
        hard_veto_reasons=frozenset({"nan_or_inf", "oom", "grad_explode", "invalid_action"}),
    )
    assert _is_hard_veto("gradient_underflow_collapse", cfg=cfg) is False
    assert _is_hard_veto("nan_or_inf", cfg=cfg) is True
