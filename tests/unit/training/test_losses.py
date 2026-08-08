"""LossFn ABC + CrossEntropyLoss + LossAggregator tests (plan §3.6, Phase 4)."""

from __future__ import annotations

import pytest
import torch
from evolutionai.training import losses as _losses_module

BATCH = 4
VOCAB = 16
SEED = 42


def _symbol(name: str) -> object:
    obj = getattr(_losses_module, name, None)
    if obj is None:
        pytest.skip(f"Phase 4 Wave 1 not yet implemented: {_losses_module.__name__}.{name}")
    return obj


def _logits_and_targets(seed: int = SEED) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(BATCH, VOCAB, generator=gen, requires_grad=True)
    targets = torch.randint(0, VOCAB, (BATCH,), generator=gen)
    return logits, targets


@pytest.mark.unit
def test_default_path_ce_accumulates_in_fp32_for_bf16_logits() -> None:
    """M1: the default-path CE upcasts bf16 logits so the log-softmax over a
    large vocab accumulates in fp32, not bf16.

    With bf16 logits, ``F.cross_entropy`` run in bf16 loses precision in the
    log-sum-exp reduction over V classes. The loss must match the fp32
    accumulation of the SAME bf16 logit values (high-precision reference),
    NOT the bf16-accumulated value.
    """
    import torch.nn.functional as F

    ce_cls = _symbol("CrossEntropyLoss")
    big_vocab = 8192
    rows = 64
    gen = torch.Generator().manual_seed(7)
    logits_fp32 = torch.randn(rows, big_vocab, generator=gen) * 4.0
    targets = torch.randint(0, big_vocab, (rows,), generator=gen)

    logits_bf16 = logits_fp32.to(torch.bfloat16)
    # High-precision reference: fp32 accumulation of the bf16 logit values.
    ref_fp32 = float(
        F.cross_entropy(logits_bf16.float(), targets, reduction="mean").item()
    )
    # The path we are guarding against: bf16 accumulation of the same values.
    bf16_acc = float(
        F.cross_entropy(logits_bf16, targets, reduction="mean").item()
    )

    ours = ce_cls().forward(logits_bf16, targets).per_token

    # Sanity: bf16 accumulation actually deviates here, so the test is meaningful.
    assert abs(bf16_acc - ref_fp32) > 1e-3, (
        "test setup failed to make bf16 accumulation deviate; pick harder logits"
    )
    # Our impl must track the fp32 reference, not the lossy bf16 accumulation.
    assert abs(ours - ref_fp32) < 1e-4, (
        f"default-path CE did not accumulate in fp32: ours={ours} "
        f"ref_fp32={ref_fp32} bf16_acc={bf16_acc}"
    )


def test_loss_fn_abc_cannot_be_instantiated() -> None:
    loss_fn_cls = _symbol("LossFn")
    with pytest.raises(TypeError):
        loss_fn_cls()


def test_loss_fn_subclass_must_implement_forward() -> None:
    loss_fn_cls = _symbol("LossFn")

    class _BrokenLoss(loss_fn_cls):
        pass

    with pytest.raises(TypeError):
        _BrokenLoss()


def test_cross_entropy_forward_returns_loss_output() -> None:
    cross_entropy_cls = _symbol("CrossEntropyLoss")
    loss_output_cls = _symbol("LossOutput")
    logits, targets = _logits_and_targets()
    loss = cross_entropy_cls()
    out = loss.forward(logits, targets)
    assert isinstance(out, loss_output_cls)
    assert torch.isfinite(torch.tensor(out.scalar))


def test_cross_entropy_gradient_is_finite() -> None:
    cross_entropy_cls = _symbol("CrossEntropyLoss")
    logits, targets = _logits_and_targets()
    loss = cross_entropy_cls()
    out = loss.forward(logits, targets)
    out.scalar_tensor.backward()
    assert torch.isfinite(logits.grad).all()


def test_cross_entropy_reduction_sum_is_larger_than_mean() -> None:
    cross_entropy_cls = _symbol("CrossEntropyLoss")
    logits, targets = _logits_and_targets()
    mean_loss = cross_entropy_cls(reduction="mean").forward(logits, targets).scalar
    sum_loss = cross_entropy_cls(reduction="sum").forward(logits, targets).scalar
    assert sum_loss > mean_loss


def test_cross_entropy_ignore_index_masks_target() -> None:
    cross_entropy_cls = _symbol("CrossEntropyLoss")
    logits, targets = _logits_and_targets()
    targets_with_ignore = targets.clone()
    targets_with_ignore[0] = -100
    masked_loss = cross_entropy_cls(ignore_index=-100).forward(logits, targets_with_ignore).scalar
    full_loss = cross_entropy_cls().forward(logits, targets).scalar
    assert masked_loss != full_loss


def test_loss_aggregator_empty_returns_zero() -> None:
    aggregator_cls = _symbol("LossAggregator")
    agg = aggregator_cls()
    assert agg.mean() == 0.0


def test_loss_aggregator_running_mean_over_three_losses() -> None:
    aggregator_cls = _symbol("LossAggregator")
    agg = aggregator_cls()
    for value in (1.0, 3.0, 5.0):
        agg.add(value)
    assert agg.mean() == pytest.approx(3.0)


def test_loss_aggregator_reset_clears_state() -> None:
    aggregator_cls = _symbol("LossAggregator")
    agg = aggregator_cls()
    agg.add(2.0)
    agg.add(4.0)
    agg.reset()
    assert agg.mean() == 0.0


@pytest.mark.unit
def test_cross_entropy_build_output_scalar_equals_per_token_in_mean_mode() -> None:
    """Mean-mode regression: ``scalar`` and ``per_token`` are the same float."""
    cross_entropy_cls = _symbol("CrossEntropyLoss")
    loss = cross_entropy_cls(reduction="mean")
    logits, targets = _logits_and_targets()
    out = loss.forward(logits, targets)
    assert out.scalar == pytest.approx(out.per_token)


@pytest.mark.unit
def test_loss_output_token_count_field_exists() -> None:
    """Phase A0: ``LossOutput.token_count`` is a first-class field defaulting to 1.

    The default of 1 preserves backwards compatibility for non-token losses
    (e.g. label-smooth, focal) that do not yet implement token counting; the
    accumulation loop relies on this to derive ``sum_loss_tensor =
    scalar_tensor * token_count`` without crashing on legacy ``LossOutput``
    producers.
    """
    loss_output_cls = _symbol("LossOutput")
    out = loss_output_cls(scalar_tensor=torch.tensor(1.0), scalar=1.0)
    assert hasattr(out, "token_count"), (
        "LossOutput must expose a token_count attribute for accumulation"
    )
    assert out.token_count == 1, (
        "token_count default must be 1 (legacy / non-token losses), "
        f"got {out.token_count!r}"
    )


@pytest.mark.unit
def test_cross_entropy_default_path_token_count_equals_batch_size() -> None:
    """Phase A0: default-path CE reports the exact non-ignored target count.

    For a dense batch with no ``ignore_index`` hits, ``token_count`` must
    equal the number of target rows (BATCH * T for sequence losses, BATCH
    for flat targets). This is the foundation for token-weighted
    accumulation.
    """
    cross_entropy_cls = _symbol("CrossEntropyLoss")
    loss = cross_entropy_cls(reduction="mean")
    logits, targets = _logits_and_targets()
    out = loss.forward(logits, targets)
    assert out.token_count == BATCH, (
        f"expected token_count == BATCH ({BATCH}), got {out.token_count}"
    )


@pytest.mark.unit
def test_cross_entropy_token_count_excludes_ignore_index_targets() -> None:
    """Phase A0: ``ignore_index`` rows are NOT counted in ``token_count``.

    When some targets are masked with ``ignore_index=-100``, the token
    count must reflect only the surviving (non-ignored) target rows. This
    is the asymmetry that makes a naive ``1/accum`` scaling WRONG for
    packed / padded batches.
    """
    cross_entropy_cls = _symbol("CrossEntropyLoss")
    loss = cross_entropy_cls(ignore_index=-100)
    logits, targets = _logits_and_targets()
    targets_with_ignore = targets.clone()
    targets_with_ignore[0] = -100
    targets_with_ignore[2] = -100
    out = loss.forward(logits, targets_with_ignore)
    assert out.token_count == BATCH - 2, (
        f"expected token_count == BATCH-2 ({BATCH - 2}), got {out.token_count}"
    )


@pytest.mark.unit
def test_cross_entropy_all_ignored_reports_token_count_zero() -> None:
    """Phase A0: all-ignored batch reports ``token_count == 0`` (unclamped).

    This is the load-bearing invariant for accumulation. The exposed
    ``token_count`` field must NOT be clamped to 1 -- the loop relies on
    ``token_count == 0`` to detect poisoned windows and discard the
    effective step. The internal safe denominator (for the loss division
    itself) remains clamped inside ``_build_output``.
    """
    cross_entropy_cls = _symbol("CrossEntropyLoss")
    loss = cross_entropy_cls(ignore_index=-100)
    logits, targets = _logits_and_targets()
    all_ignored = torch.full_like(targets, -100)
    out = loss.forward(logits, all_ignored)
    assert out.token_count == 0, (
        f"all-ignored batch must report token_count == 0, got {out.token_count}"
    )
    assert torch.isfinite(torch.tensor(out.scalar)).item()


@pytest.mark.unit
def test_cross_entropy_token_count_in_sum_reduction() -> None:
    """Phase A0: ``reduction='sum'`` path also reports the correct token count.

    Sum-reduction consumes the same non-ignored mask; ``token_count``
    must agree across reduction modes so accumulation can use a single
    formula.
    """
    cross_entropy_cls = _symbol("CrossEntropyLoss")
    loss_sum = cross_entropy_cls(reduction="sum")
    loss_mean = cross_entropy_cls(reduction="mean")
    logits, targets = _logits_and_targets()
    targets_with_ignore = targets.clone()
    targets_with_ignore[1] = -100
    out_sum = loss_sum.forward(logits, targets_with_ignore)
    out_mean = loss_mean.forward(logits, targets_with_ignore)
    assert out_sum.token_count == out_mean.token_count, (
        "token_count must agree across reduction modes"
    )
    assert out_sum.token_count == BATCH - 1


@pytest.mark.unit
def test_loss_output_token_count_is_first_class_attribute() -> None:
    """Phase A0: ``token_count`` is a real attribute, not stuffed into ``extras``.

    AGENTS.md §1.3 (value-object > string) and Phase A0 design: token
    count is first-class, not an ad-hoc ``extras`` key. This guards
    against a regression where someone tries to demote it back to a
    string-keyed dict entry.
    """
    loss_output_cls = _symbol("LossOutput")
    out = loss_output_cls(
        scalar_tensor=torch.tensor(1.0), scalar=1.0, extras={"aux": 2.0}
    )
    # token_count is a first-class attribute (default 1), never an
    # ``extras`` dict entry.
    assert out.token_count == 1
    assert "token_count" not in (out.extras or {}), (
        "token_count must be a first-class attribute, not an extras key"
    )
    # Deferred mode: a device-tensor count materializes lazily.
    deferred = loss_output_cls(
        scalar_tensor=torch.tensor(2.0),
        token_count_tensor=torch.tensor(7),
    )
    assert deferred.token_count == 7


@pytest.mark.unit
def test_cross_entropy_flce_path_is_wired_when_liger_available() -> None:
    """When ``lm_head_weight`` is supplied, the FLCE path must be reachable
    and return a valid ``LossOutput`` with a real ``scalar_tensor`` (the
    caller needs a tensor to ``.backward()`` on).

    The kernel itself is GPU/CUDA-targeted; on this CPU sandbox the
    underlying triton kernel cannot compile (read-only triton cache).
    This test therefore only exercises the lazy import + signature
    contract; the actual numerical parity is measured on GPU in the
    campaign harness.
    """
    cross_entropy_cls = _symbol("CrossEntropyLoss")
    try:
        from liger_kernel.transformers.fused_linear_cross_entropy import (  # noqa: F401
            LigerFusedLinearCrossEntropyLoss,
        )
    except Exception:
        pytest.skip("liger_kernel not installed; FLCE path unavailable")

    from evolutionai.training.losses import _liger_fused_linear_cross_entropy

    flce_cls = _liger_fused_linear_cross_entropy()
    assert flce_cls is not None
    flce_instance = flce_cls(ignore_index=-100, reduction="mean")
    assert flce_instance is not None


@pytest.mark.unit
def test_fused_path_defers_all_host_syncs() -> None:
    """Hot-path sync budget: the fused CE path must not call ``.item()``.

    Regression lock for the base-run defect where the loss eagerly
    materialized ``float(scalar_tensor.item())`` + ``int(count.sum())``
    BETWEEN forward and backward, stalling the CPU every micro-step.
    The fused path must return a deferred ``LossOutput``; the float
    shadows materialize only when a reader asks (telemetry cadence).
    Runs on CUDA (mandatory GPU verification) where the Liger kernel
    is actually usable; skips only when unavailable.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required: fused-path sync budget is a GPU contract")
    try:
        from liger_kernel.transformers.fused_linear_cross_entropy import (  # noqa: F401
            LigerFusedLinearCrossEntropyLoss,
        )
    except Exception:
        pytest.skip("liger_kernel not installed; FLCE path unavailable")

    cross_entropy_cls = _symbol("CrossEntropyLoss")
    ce = cross_entropy_cls()
    dim, vocab, rows = 32, 64, 8
    gen = torch.Generator().manual_seed(3)
    hidden = torch.randn(rows, dim, generator=gen).cuda().requires_grad_(True)
    weight = torch.randn(vocab, dim, generator=gen).cuda()
    targets = torch.randint(0, vocab, (rows,), generator=gen).cuda()

    calls = {"n": 0}
    original_item = torch.Tensor.item

    def _counting_item(self: torch.Tensor):  # noqa: ANN202
        calls["n"] += 1
        return original_item(self)

    torch.Tensor.item = _counting_item  # type: ignore[method-assign]
    try:
        out = ce(hidden, targets, lm_head_weight=weight)
    finally:
        torch.Tensor.item = original_item  # type: ignore[method-assign]
    # One sync is INSIDE liger_kernel itself (ops/fused_linear_cross_entropy
    # `total_n_non_ignore = target_mask.sum().item()`) and is not ours to
    # remove. OUR wrapper must add ZERO on top of that.
    assert calls["n"] <= 1, (
        f"fused CE path performed {calls['n']} host sync(s) during forward; "
        "only the single liger-internal sync is allowed (deferred LossOutput)"
    )
    # The shadows still materialize correctly on demand.
    assert out.token_count == rows
    assert out.scalar == pytest.approx(float(out.scalar_tensor.detach().item()))
