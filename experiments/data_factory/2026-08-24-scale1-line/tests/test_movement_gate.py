"""The gate that asks whether a family MEASURES, and the proof that it works.

Protocol section 12, phase B. Section 17 records four defects of one shape: a
field populated, a row valid, a suite green, and a measurement that never
happened. A gate asking "is the field present" has been shown not to work here
four times over.

The load-bearing tests below are not the ones where the gate passes. They are
the ones where a family is DISCONNECTED on purpose and the gate has to notice
-- because a gate that has never been seen to fail is indistinguishable from
one that cannot.
"""
from __future__ import annotations

import pytest

from test_measurement_families import _contract_row

from scale1_line.movement_gate import (
    CONSTANT_BY_DESIGN,
    MINIMUM_COHORT,
    certify,
)
from scale1_line.row_contract import STEP_ALIGNED_SERIES


def _cohort(size=6, steps=8):
    """A cohort that MOVES: each candidate differs, each series advances."""
    rows = []
    for index in range(size):
        row = _contract_row()
        row["candidate_id"] = f"cand_{index:03d}"
        probe = dict(row["probe"])
        probe["steps_requested"] = steps
        for name in STEP_ALIGNED_SERIES:
            if name == "island_layer_grad_rms_series":
                probe[name] = [[0.1 + 0.01 * index + 0.001 * s] for s in range(steps)]
            elif name in CONSTANT_BY_DESIGN:
                probe[name] = ([""] * steps) if "reason" in name or "source" in name else [32_768.0] * steps
            elif name == "loss_status_series":
                probe[name] = ["measured"] * steps
            else:
                probe[name] = [0.1 + 0.01 * index + 0.001 * s for s in range(steps)]
        probe["chunk_seal"] = {
            **row["probe"]["chunk_seal"],
            "chunks": [],
            "status": "not_measurable",
            "reason": "this fixture is about movement, not durability",
        }
        row["probe"] = probe
        row["representation"] = {
            **row["representation"],
            "input_output_cosine": 0.9 - 0.01 * index,
        }
        capability = dict(row["capability"])
        capability["sets"] = {
            name: {**block, "accuracy": block["accuracy"] + 0.01 * index}
            for name, block in capability["sets"].items()
        }
        row["capability"] = capability
        row["cost"] = {
            **row["cost"],
            "memory": {
                **(row["cost"]["memory"] or {}),
                "peak_reserved_bytes": 6_000_000_000 + 1_000 * index,
            },
        }
        rows.append(row)
    return rows


def test_a_cohort_that_measures_passes():
    """The control. Every refusal below is only meaningful because this
    passes."""
    report = certify(_cohort())
    assert report.ok, [v.name + ": " + v.detail for v in report.failures()]


# --- disconnecting a family on purpose ------------------------------------


@pytest.mark.parametrize(
    "series", [n for n in STEP_ALIGNED_SERIES if n not in CONSTANT_BY_DESIGN]
)
def test_a_family_that_stopped_measuring_is_caught(series):
    """The proof the gate works, run once per family.

    A collector that kept appending but stopped reading -- the exact shape of
    all four recorded defects -- produces a series that is present, correctly
    lengthed, step-aligned, and identical everywhere.
    """
    rows = _cohort()
    for row in rows:
        length = len(row["probe"][series])
        row["probe"][series] = (
            [[0.5]] * length if series == "island_layer_grad_rms_series"
            else ["frozen"] * length if isinstance(row["probe"][series][0], str)
            else [0.5] * length
        )

    report = certify(rows)
    assert not report.ok
    assert series in [v.name for v in report.failures()]
    assert "does not depend on the candidate" in dict(
        (v.name, v.detail) for v in report.failures()
    )[series]


def test_a_family_that_never_ran_is_caught():
    """Empty everywhere: the family records nothing at all."""
    rows = _cohort()
    for row in rows:
        row["probe"]["island_grad_rms_series"] = []
    report = certify(rows)
    failure = next(v for v in report.failures() if v.name == "island_grad_rms_series")
    assert "records nothing" in failure.detail


def test_a_series_frozen_within_each_probe_is_caught():
    """It differs between candidates and never moves inside one. A gate that
    only compared candidates would call this measured -- and it is the shape
    of a reading taken once at dock time and repeated for every step."""
    rows = _cohort()
    for index, row in enumerate(rows):
        length = len(row["probe"]["gate_value_series"])
        row["probe"]["gate_value_series"] = [1e-4 + 1e-6 * index] * length
    report = certify(rows)
    failure = next(v for v in report.failures() if v.name == "gate_value_series")
    assert failure.moves_across_candidates is True
    assert failure.moves_across_steps is False


def test_a_disconnected_representation_family_is_caught():
    rows = _cohort()
    for row in rows:
        row["representation"]["input_output_cosine"] = 0.98
    report = certify(rows)
    assert "representation" in [v.name for v in report.failures()]


def test_a_memory_reader_returning_one_number_is_caught():
    """The L10 latent bug, as the gate would see it: a peak never reset reads
    the same for every candidate after the biggest one."""
    rows = _cohort()
    for row in rows:
        row["cost"]["memory"]["peak_reserved_bytes"] = 6_000_000_000
    report = certify(rows)
    assert "cost.memory" in [v.name for v in report.failures()]


# --- what the gate refuses to certify -------------------------------------


def test_the_gate_refuses_a_cohort_too_small_to_be_an_event():
    """A gate run over a handful of rows proves whatever wrote them moves,
    which is the question it exists to avoid answering."""
    report = certify(_cohort(size=MINIMUM_COHORT - 1))
    assert not report.ok
    assert report.refusals
    assert not report.verdicts, "no family may be certified from a refused cohort"


def test_rows_from_probes_that_did_not_complete_do_not_count_toward_the_cohort():
    rows = _cohort()
    for row in rows[2:]:
        row["probe"]["probe_status"] = "failed"
    report = certify(rows)
    assert report.refusals


# --- the exemptions are named, not blanket --------------------------------


def test_a_constant_by_design_series_is_exempt_with_its_reason():
    """A blanket exemption list that grows by habit is how a gate stops
    working, so every exemption carries the reason it is one."""
    report = certify(_cohort())
    for name, reason in CONSTANT_BY_DESIGN.items():
        verdict = next(v for v in report.verdicts if v.name == name)
        assert verdict.ok
        assert reason in verdict.detail


def test_every_exemption_names_a_real_series():
    """An exemption for a series that no longer exists is an exemption nobody
    will notice has stopped applying."""
    assert set(CONSTANT_BY_DESIGN) <= set(STEP_ALIGNED_SERIES)


def test_a_disconnected_capability_family_is_caught():
    """The pooled Turkish score is the primary signal of section 5.F. A scorer
    that returned the same number for every candidate would be a scorer that
    is not looking at the candidate."""
    rows = _cohort()
    for row in rows:
        row["capability"]["sets"] = {
            name: {**block, "accuracy": 0.6}
            for name, block in row["capability"]["sets"].items()
        }
    report = certify(rows)
    assert "capability" in [v.name for v in report.failures()]


def test_the_primary_signal_is_read_by_the_name_the_block_declares():
    """Not by a constant repeated in the gate. A second copy of that name
    would be a second thing to keep in step, and the one that drifts is the
    copy nobody is reading."""
    rows = _cohort()
    for row in rows:
        row["capability"]["primary_turkish_signal"] = "not_a_set"
    report = certify(rows)
    failure = next(v for v in report.failures() if v.name == "capability")
    assert "records nothing" in failure.detail
