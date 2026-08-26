"""Is this block actually transforming anything, or is it a decorated pass-through?

Protocol section 5.E. Once the chain is deep, loss stops explaining whether the
model is still learning, so the mechanism is recorded directly. These three
quantities, read on the block's own input and output, answer a question no
loss-derived number can:

* **cosine similarity** between input and output. Near 1.0 means the block is
  returning what it was given.
* **relative residual norm**, `||out - in|| / ||in||`. Near 0 means the same
  thing from the other direction, and unlike the cosine it also catches a
  block that scales without rotating.
* **effective rank** of the output. A block whose output collapses onto a few
  directions is not using the width it was given, however good its loss looks.

Together with the gate value they separate a block that is doing work from one
that has learned to get out of the way.

The maths is written against plain nested sequences so it is testable without a
device; the probe runner passes real activations in.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Sequence

from .row_contract import MeasurementStatus

Matrix = Sequence[Sequence[float]]

#: Singular values below this fraction of the largest are treated as zero when
#: forming the entropy. Pinned rather than tuned: it is the point below which a
#: direction carries less than a part in ten thousand of the spectrum's energy.
SPECTRUM_FLOOR = 1e-4


@dataclass(frozen=True)
class RepresentationEffect:
    input_output_cosine: float | None
    relative_residual_norm: float | None
    effective_rank: float | None
    output_dimension: int
    sample_size: int

    def as_row_block(self) -> dict[str, object]:
        """The block one row carries, stamped as a real reading.

        The status travels with the numbers rather than being added by the
        caller: a caller that forgot it would produce a block the contract
        reads as unscheduled, which is the difference between "this block
        barely moved its input" and "nobody looked".
        """
        block: dict[str, object] = asdict(self)
        block["status"] = MeasurementStatus.MEASURED.value
        block["reason"] = ""
        return block


def _flatten(matrix: Matrix) -> list[float]:
    return [float(value) for row in matrix for value in row]


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(float(a) * float(b) for a, b in zip(left, right))


def _norm(values: Sequence[float]) -> float:
    return math.sqrt(_dot(values, values))


def input_output_cosine(block_input: Matrix, block_output: Matrix) -> float | None:
    """Cosine between the flattened input and output. `None` if either is zero.

    A zero-norm side has no direction, so the cosine is undefined rather than
    zero -- and the difference matters, because a zero output is a very
    different finding from an orthogonal one.
    """
    left, right = _flatten(block_input), _flatten(block_output)
    if len(left) != len(right):
        raise ValueError(
            f"input and output must have the same shape, got {len(left)} and {len(right)}"
        )
    left_norm, right_norm = _norm(left), _norm(right)
    if left_norm == 0.0 or right_norm == 0.0:
        return None
    return _dot(left, right) / (left_norm * right_norm)


def relative_residual_norm(block_input: Matrix, block_output: Matrix) -> float | None:
    """`||out - in|| / ||in||`. `None` when the input is zero."""
    left, right = _flatten(block_input), _flatten(block_output)
    if len(left) != len(right):
        raise ValueError("input and output must have the same shape")
    left_norm = _norm(left)
    if left_norm == 0.0:
        return None
    residual = [b - a for a, b in zip(left, right)]
    return _norm(residual) / left_norm


def effective_rank(matrix: Matrix) -> float | None:
    """Entropy-based effective rank of the output.

    `exp(H)` where `H` is the Shannon entropy of the normalized singular-value
    spectrum. Continuous rather than a hard count, so a nearly-degenerate
    direction lowers the number instead of stepping it. A full-rank isotropic
    output returns the dimension; a rank-one output returns 1.
    """
    rows = [[float(value) for value in row] for row in matrix]
    if not rows or not rows[0]:
        return None
    singular = _singular_values(rows)
    if not singular:
        return None
    largest = max(singular)
    if largest <= 0.0:
        return None
    kept = [value for value in singular if value / largest >= SPECTRUM_FLOOR]
    total = sum(kept)
    if total <= 0.0:
        return None
    weights = [value / total for value in kept]
    entropy = -sum(w * math.log(w) for w in weights if w > 0.0)
    return math.exp(entropy)


def _singular_values(rows: list[list[float]]) -> list[float]:
    """Singular values via the eigenvalues of the Gram matrix.

    Uses numpy when it is available -- it always is in this environment, the
    corpus is a memmap -- and the Gram route rather than a direct SVD because
    the activation sample is tall and thin, so the Gram matrix is small.
    """
    import numpy as np

    array = np.asarray(rows, dtype=np.float64)
    gram = array.T @ array
    eigenvalues = np.linalg.eigvalsh(gram)
    return [float(math.sqrt(max(0.0, value))) for value in eigenvalues]


def measure(block_input: Matrix, block_output: Matrix) -> RepresentationEffect:
    """The whole family for one activation sample."""
    rows = [[float(v) for v in row] for row in block_output]
    return RepresentationEffect(
        input_output_cosine=input_output_cosine(block_input, block_output),
        relative_residual_norm=relative_residual_norm(block_input, block_output),
        effective_rank=effective_rank(block_output),
        output_dimension=len(rows[0]) if rows else 0,
        sample_size=len(rows),
    )
