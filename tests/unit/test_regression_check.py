from __future__ import annotations

import math

from evolutionai.growth.regression_check import is_val_regression


def test_nonfinite_and_threshold_regressions() -> None:
    assert is_val_regression(math.nan, 1.0) is True
    assert is_val_regression(math.inf, 1.0) is True
    assert is_val_regression(0.5, 1.0) is False
    assert is_val_regression(1.5, 1.0) is True
