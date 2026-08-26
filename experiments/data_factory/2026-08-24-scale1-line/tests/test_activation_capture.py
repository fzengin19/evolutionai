"""The matrices survive the probe, on the schedule that was pre-registered.

Protocol section 6.3, pre-registration section 9.6. The defect this file
exists to catch is the line's recurring one: a representation family that
reports a cosine, a residual norm and an effective rank -- three numbers that
look like a measurement -- while the two matrices they were read off are
discarded at the moment they are cheapest to keep.

The tests below therefore check three separable things, because a pass on any
one of them alone would be the same defect in a new costume:

* the SCHEDULE is what section 9.6 says, and does not vary by candidate;
* the MATRICES reach a real store and come back unchanged;
* the capture is billed to the instrument, not to the candidate.
"""
from __future__ import annotations

import base64
import json
import pathlib
import random
import struct
import tempfile
import zlib

import pytest

from scale1_line.activation_capture import ActivationCapture
from scale1_line.capture_schedule import capture_steps
from scale1_line.row_contract import MeasurementStatus
from scale1_line.side_store import FLOAT32_MATRIX_DTYPE, SideStore


def _store() -> SideStore:
    return SideStore(pathlib.Path(tempfile.mkdtemp()) / "store")


def _matrix(scale: float = 1.0) -> list[list[float]]:
    return [[scale * (row * 3 + col) / 7.0 for col in range(3)] for row in range(4)]


# --------------------------------------------------------------------------
# The schedule


def test_the_schedule_is_the_pre_registered_one():
    """Section 9.6 verbatim: 0, powers of two, and the final step."""
    assert capture_steps(50) == (0, 1, 2, 4, 8, 16, 32, 50)
    assert capture_steps(125) == (0, 1, 2, 4, 8, 16, 32, 64, 125)
    assert capture_steps(400) == (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 400)
    assert capture_steps(1_000) == (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1_000)
    assert capture_steps(3_000) == (
        0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1_024, 2_048, 3_000,
    )


def test_a_final_step_that_is_a_power_of_two_is_captured_once_not_twice():
    """Otherwise the horizon would be paid for twice and the row would carry
    two points at the same step, which reads as a duplicated measurement."""
    assert capture_steps(64) == (0, 1, 2, 4, 8, 16, 32, 64)
    assert len(set(capture_steps(64))) == len(capture_steps(64))


def test_a_probe_of_no_steps_is_refused_rather_than_reduced_to_a_dock_snapshot():
    with pytest.raises(ValueError, match="at least 1 step"):
        capture_steps(0)


def test_the_schedule_does_not_vary_with_the_candidate():
    """The H5-shaped property, tested as behaviour rather than read as a rule.

    A capture path that fired more often for candidates that looked promising
    would manufacture missingness correlated with the outcome -- which is
    indistinguishable in the data from a real effect. `capture_steps` takes a
    horizon and nothing else, so the test is that two very different probes at
    the same horizon visit exactly the same steps.
    """
    healthy = _run_capture(horizon=16, output=_matrix(1.0))
    dying = _run_capture(horizon=16, output=_matrix(0.0))
    assert _steps(healthy) == _steps(dying) == list(capture_steps(16))


def _run_capture(*, horizon: int, output, store=None, sampler=None):
    def default_sampler(handle, batch):
        return _matrix(), output

    capture = ActivationCapture(
        horizon=horizon,
        sampler=sampler or default_sampler,
        diagnostic_batch=("fixed", 900000000),
        store=store if store is not None else _store(),
    )
    capture.capture(0, handle="docked")
    for step in range(1, horizon + 1):
        capture.capture(step, handle="docked")
    return capture


def _steps(capture) -> list[int]:
    return [point["step_index"] for point in capture.points]


# --------------------------------------------------------------------------
# The matrices


def test_the_matrices_reach_the_store_and_come_back_unchanged():
    """The whole point of L5. Five scalars are derivable from these; nothing
    derives these from five scalars."""
    store = _store()
    capture = _run_capture(horizon=4, output=_matrix(2.0), store=store)
    points = [p for p in capture.points if p["status"] == MeasurementStatus.MEASURED.value]
    assert len(points) == len(capture_steps(4))

    read_back = store.get_matrix(points[0]["output"])
    expected = _matrix(2.0)
    assert len(read_back) == len(expected)
    for got_row, want_row in zip(read_back, expected):
        assert got_row == pytest.approx(want_row, rel=1e-6)


def test_a_matrix_is_packed_rather_than_printed():
    """Section 6.3's measured claim, as a property of the bytes on disk.

    A float printed as text costs about three times the four bytes it is, and
    this schedule stores thousands of matrices per event. The check is that
    the payload is packed binary, not that it is merely smaller -- a smaller
    file could also mean a smaller sample.
    """
    store = _store()
    # Pseudo-random rather than a smooth ramp, deliberately. A degenerate
    # matrix -- 64 copies of one arithmetic sequence -- compresses better as
    # TEXT than as packed floats, and a fixture like that would prove the
    # opposite of what section 6.3 measured. Real activations look like this.
    noise = random.Random(0)
    rows = [[noise.gauss(0.0, 1.0) for _ in range(64)] for _ in range(64)]
    ref = store.put_matrix(rows, schema_id="representation/activation_output")
    assert ref.dtype == FLOAT32_MATRIX_DTYPE

    path = next(store.root.rglob("*.json.z"))
    envelope = json.loads(zlib.decompress(path.read_bytes()).decode("utf-8"))
    packed = base64.b64decode(envelope["payload"]["base64"])
    assert len(packed) == 64 * 64 * 4, "the payload is not raw float32"
    assert struct.unpack("<f", packed[:4])[0] == pytest.approx(rows[0][0], rel=1e-6)

    as_text = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    assert len(zlib.compress(as_text)) > len(path.read_bytes())


def test_a_ragged_sample_is_refused_rather_than_padded():
    """Padding would put invented numbers into an activation matrix, and
    nothing downstream could tell them from measured ones."""
    with pytest.raises(ValueError, match="rectangular"):
        _store().put_matrix([[1.0, 2.0], [3.0]], schema_id="representation/x")


def test_reading_a_packed_matrix_as_json_is_refused():
    store = _store()
    ref = store.put([[1.0, 2.0]], schema_id="representation/x")
    with pytest.raises(ValueError, match="not 'float32_base64'"):
        store.get_matrix(ref)


# --------------------------------------------------------------------------
# Failure is data


def test_a_capture_point_that_fails_is_recorded_at_its_step_with_its_reason():
    """H4. One failed picture does not void eleven good ones, and it does not
    vanish -- a missing point would shorten the list, and a shorter list reads
    as a schedule that was never on."""
    calls = {"n": 0}

    def flaky(handle, batch):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("the device dropped the sample")
        return _matrix(), _matrix(1.5)

    capture = _run_capture(horizon=8, output=None, sampler=flaky)
    assert _steps(capture) == list(capture_steps(8))
    failed = [p for p in capture.points if p["status"] == MeasurementStatus.NOT_MEASURABLE.value]
    assert len(failed) == 1
    assert "the device dropped the sample" in failed[0]["reason"]
    assert failed[0]["input"] is None and failed[0]["output"] is None
    measured = [p for p in capture.points if p["status"] == MeasurementStatus.MEASURED.value]
    assert len(measured) == len(capture_steps(8)) - 1


def test_without_a_store_the_points_say_so_instead_of_going_quiet():
    capture = ActivationCapture(
        horizon=4,
        sampler=lambda handle, batch: (_matrix(), _matrix()),
        diagnostic_batch=("fixed", 1),
        store=None,
    )
    for step in capture_steps(4):
        capture.capture(step, handle="docked")
    assert _steps(capture) == list(capture_steps(4))
    for point in capture.points:
        assert point["status"] == MeasurementStatus.NOT_MEASURABLE.value
        assert "side store" in point["reason"]


def test_the_sampler_is_handed_the_fixed_diagnostic_batch():
    """Comparability across capture points and across candidates depends on
    the input being the same text every time. A sampler reading the step's own
    training batch would move for two reasons at once."""
    seen = []

    def sampler(handle, batch):
        seen.append(batch)
        return _matrix(), _matrix()

    _run_capture(horizon=4, output=None, sampler=sampler)
    assert seen, "the sampler was never called"
    assert all(batch == ("fixed", 900000000) for batch in seen)


def test_two_identical_samples_cost_one_entry():
    """Content-addressing, doing the job section 6.3 counts on: the block's
    input is a function of the frozen base and a fixed batch, so many capture
    points produce identical input matrices."""
    store = _store()
    capture = _run_capture(horizon=8, output=_matrix(2.0), store=store)
    digests = {point["input"]["digest"] for point in capture.points}
    assert len(digests) == 1
    assert len(list(store.root.rglob("*.json.z"))) == 2
