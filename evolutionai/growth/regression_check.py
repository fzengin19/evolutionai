from __future__ import annotations

import math


def is_val_regression(post_val: float, threshold: float) -> bool:
    """Return whether post-integration validation counts as a regression.

    A non-finite post-validation loss is always a regression because it
    cannot be meaningfully compared with a finite threshold.
    """
    return not math.isfinite(post_val) or post_val > threshold
