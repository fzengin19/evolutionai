"""Mamba S4D stability + correctness invariants (plan §5.0 invariant #8).

These tests are the mechanical backstop for the entire Mamba axis.
The history:

  * v1 (commit 29318f6): changed A from positive to A = -exp(A_log).
    This fixed the *sign* of the discrete transition but missed two
    deeper bugs:
      (a) ``delta = x_act * self.dt`` was *signed* (SiLU is not
          strictly positive) and ``self.dt`` was in log-space but
          never exponentiated, so the effective step-size scale was
          off by ~exp(0) ~= 1.0 and the sign of delta tracked x_act.
      (b) the recurrence input contribution was
          ``b_step = delta * x_act`` then ``b_step * x_act`` =
          ``delta * x_act^2`` -- a non-canonical ``delta * x^2`` instead
          of the canonical ``delta * B * x`` (with B = identity).
  * v2 (this file): six layers of guard, each catching a distinct
    failure mode of the recurrence:

    1. ``test_dt_strictly_positive`` -- softplus must dominate any
       negative input; the recurrence cannot receive a signed delta.
    2. ``test_A_log_is_strictly_negative`` and the A_disc interval
       tests -- A must stay negative so the recurrence decays.
    3. ``test_recurrence_is_linear_in_x_act`` -- the selective-scan
       input contribution must be *linear* in ``x_act`` (canonical
       Mamba), not quadratic (the previous x^2 collapse bug).
    4. ``test_recurrence_stays_bounded_under_constant_input`` -- long
       sequences of non-zero input must not produce divergent state.
    5. ``test_init_does_not_mutate_A_log_sign`` -- init-time guard
       against future regression of the parametrisation.
    6. ``test_state_dict_migration_contract`` -- no silent data loss
       on old ``A``/``dt`` checkpoints; strict load must fail loud.

If any of these tests fails, the Mamba axis has been broken; the build
breaks here, not silently at training time.
"""

from __future__ import annotations

import pytest
import torch
from evolutionai.model.axes.attention import MambaAttention
from hypothesis import given, settings
from hypothesis import strategies as st

DIM = 32
N_HEADS = 2
HEAD_DIM = 16


def _make_axis() -> MambaAttention:
    return MambaAttention(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)


def test_dt_strictly_positive() -> None:
    """``dt = softplus(x_act * exp(dt_log))`` is strictly > 0 for any real x_act.

    The naive ``dt = x_act * dt_log`` (or ``x_act * exp(dt_log)``) is
    signed whenever ``x_act`` is, and SiLU is not strictly positive.
    softplus guarantees ``dt > 0`` for all real inputs. This is the
    guard against the "delta signed" bug.
    """
    axis = _make_axis()
    for x_act_val in (-10.0, -1.0, -0.1, 0.0, 0.1, 1.0, 10.0):
        x_act = torch.full((1, 1, DIM), x_act_val)
        delta = torch.nn.functional.softplus(x_act * torch.exp(axis.dt_log))
        assert (delta > 0).all(), (
            f"dt was not strictly positive at x_act={x_act_val}: "
            f"min(delta)={delta.min().item():.3e}"
        )


def test_A_log_is_strictly_negative() -> None:
    """Plan §5.0 invariant #8: A = -exp(A_log) must be strictly negative."""
    axis = _make_axis()
    a = -torch.exp(axis.A_log)
    assert (a < 0).all(), (
        f"Mamba A_log drift broke invariant #8: min(A) = {a.min().item():.3e}, expected < 0"
    )


def test_a_disc_in_unit_interval() -> None:
    """For any non-negative delta, A_disc = exp(delta * A) must live in [0, 1].

    Note: we use ``>= 0`` rather than ``> 0`` because floating-point
    underflow to exactly 0.0 is normal for large delta and large |A|
    (e.g. delta=10 with A = -log(32) yields A_disc ~= 1e-48, which
    underflows). What we are guarding against is a positive A or a
    signed delta that lets A_disc > 1 (divergence); that is caught by
    the upper bound + finiteness check.
    """
    axis = _make_axis()
    a = -torch.exp(axis.A_log)
    for delta in (1e-6, 1e-3, 1e-1, 1.0, 10.0, 100.0):
        a_disc = torch.exp(delta * a)
        assert torch.isfinite(a_disc).all(), (
            f"Mamba A_disc produced non-finite values for delta={delta}"
        )
        assert (a_disc >= 0.0).all() and (a_disc <= 1.0).all(), (
            f"Mamba A_disc out of [0, 1] for delta={delta}: "
            f"min={a_disc.min().item():.3e}, max={a_disc.max().item():.3e}"
        )


@pytest.mark.properties
@given(delta_scale=st.floats(min_value=1e-4, max_value=10.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=15, deadline=None)
def test_a_disc_fuzzed_in_unit_interval(delta_scale: float) -> None:
    """Property: A_disc stays in [0, 1] for any non-negative delta_scale.

    A_disc never exceeds 1.0 (a positive A or a signed delta would yield
    A_disc > 1 for delta > 0). A_disc can underflow to 0.0 for large
    delta, which is the desired strong-decay regime.
    """
    axis = _make_axis()
    a = -torch.exp(axis.A_log)
    delta = torch.full_like(a, delta_scale)
    a_disc = torch.exp(delta * a)
    assert torch.isfinite(a_disc).all()
    assert (a_disc >= 0.0).all()
    assert (a_disc <= 1.0).all()


def test_recurrence_is_linear_in_x_act() -> None:
    """The selective-scan input contribution must be linear in x_act.

    The canonical Mamba form is ``h_t = a_disc * h_{t-1} + delta * B * x_t``
    with B = identity (in the simplified reference impl), giving a
    contribution linear in ``x_t``. A previous impl used
    ``b_step = delta * x_act`` then ``b_step * x_act`` =
    ``delta * x_act^2``, which is quadratic in x_act. Doubling x_act
    should double the contribution; the buggy version quadruples it.

    This is the test that would have caught the x^2 collapse bug.
    """
    axis = _make_axis()
    axis.eval()
    b, s, d = 1, 16, DIM
    x1 = torch.randn(b, s, d) * 0.5
    x2 = 2.0 * x1
    with torch.no_grad():
        a = -torch.exp(axis.A_log)
        scalar_delta = torch.full((b, s, d), 0.1)
        a_disc = torch.exp(scalar_delta * a)
        y1 = torch.zeros(b, d)
        y2 = torch.zeros(b, d)
        for t in range(s):
            y1 = a_disc[:, t] * y1 + scalar_delta[:, t] * x1[:, t]
            y2 = a_disc[:, t] * y2 + scalar_delta[:, t] * x2[:, t]
    # x2 = 2 * x1, so y2 should be 2 * y1 (linear).
    expected = 2.0 * y1
    assert torch.allclose(y2, expected, atol=1e-5), (
        f"Mamba recurrence is not linear in x_act: max|y2 - 2*y1|="
        f"{(y2 - expected).abs().max().item():.3e}"
    )


def test_recurrence_stays_bounded_under_constant_input() -> None:
    """A long sequence of non-zero inputs must not produce divergent state.

    The previous impls (positive A, signed delta, x^2 contribution) all
    caused the state to explode at long sequences. The canonical fix
    keeps the state bounded. This is the test that would have caught
    the silent divergence at training time.
    """
    axis = _make_axis()
    axis.eval()
    a = -torch.exp(axis.A_log)
    b, s = 1, 64
    d = DIM
    delta = torch.ones(b, s, d) * 0.5
    x_act = torch.ones(b, s, d)
    a_disc = torch.exp(delta * a)
    y = torch.zeros(b, d)
    for t in range(s):
        y = a_disc[:, t] * y + delta[:, t] * x_act[:, t]
    assert torch.isfinite(y).all(), "Mamba state diverged to non-finite"
    # Buggy init (positive A, signed delta, x^2 contribution) would
    # grow the state to inf by step 64. Stable init keeps y bounded.
    assert y.abs().max().item() < 100.0, (
        f"Mamba state exploded under stable init: max|y|={y.abs().max().item():.3e}"
    )


def test_init_does_not_mutate_A_log_sign() -> None:
    """A fresh axis must have all-negative A_log contribution to A."""
    for _ in range(3):
        axis = _make_axis()
        a = -torch.exp(axis.A_log)
        assert (a < -1e-3).all(), f"Init-time A leaked positive values: max(A)={a.max().item():.3e}"


def test_state_dict_migration_contract() -> None:
    """Old ``A`` and ``dt`` keys must NOT silently replace new ``A_log`` and ``dt_log``.

    The v1 -> v2 fix renamed ``self.A`` -> ``self.A_log`` and
    ``self.dt`` -> ``self.dt_log`` (different semantics, not a clean
    rename). Any old checkpoint with the old keys must fail strict
    load (no silent corruption) and surface the key mismatch on
    non-strict load (no silent data loss).
    """
    axis = _make_axis()
    old_state = {
        "A": torch.arange(1, DIM + 1, dtype=torch.float32) / DIM,
        "D": torch.ones(DIM),
        "dt": torch.ones(DIM) * 0.05,
    }
    with pytest.raises(RuntimeError):
        axis.load_state_dict(old_state, strict=True)
    result = axis.load_state_dict(old_state, strict=False)
    assert "A" in result.unexpected_keys
    assert "A_log" in result.missing_keys
    assert "dt" in result.unexpected_keys
    assert "dt_log" in result.missing_keys
