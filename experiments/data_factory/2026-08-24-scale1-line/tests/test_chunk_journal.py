"""Measurements become durable before the row is sealed.

Protocol section 6.7, rule stated in 9.6. The arithmetic is the argument: an
N3000 probe that dies at step 2900 loses 2900 steps of measurement that cost
real GPU time and can never be re-measured, because the candidate, the
optimizer state and the corpus window are gone with it. An incomplete probe
still never enters ranking -- but under H3 the data is the product, and under
H4 a failure is a record rather than an error.

So the load-bearing test in this file is the recovery one: a probe whose row
was never written must still be readable from its chunks alone.
"""
from __future__ import annotations

import pathlib
import tempfile

import pytest

from scale1_line.chunk_journal import CHUNK_SCHEMA_ID, ChunkJournal, recover
from scale1_line.ledger import Ledger
from scale1_line.preregistration import CHUNK_STEPS
from scale1_line.row_contract import STEP_ALIGNED_SERIES, MeasurementStatus
from scale1_line.side_store import SideStore
from scale1_line.step_series import StepSeries


def _store() -> SideStore:
    return SideStore(pathlib.Path(tempfile.mkdtemp()) / "store")


def _series(steps: int) -> StepSeries:
    series = StepSeries()
    for index in range(steps):
        series.loss.append(3.0 - 0.001 * index)
        series.learning_rate.append(1e-4)
        series.island_grad_rms.append(0.1)
        series.island_layer_grad_rms.append([0.1])
        series.gate_value.append(1e-4)
        series.optimizer_relative_distance.append(0.01)
        series.step_seconds.append(0.01)
        series.loss_status.append("measured")
        series.step_abort_reason.append("")
        series.window_tokens.append(32_768.0)
        series.grad_pre_clip_norm.append(0.4)
        series.grad_clipped.append(0.0)
        series.grad_finite.append(1.0)
        series.grad_observation_reason.append("")
        series.gate_pre_projection.append(1e-4)
        series.observer_seconds.append(0.001)
        series.lr_source.append("optimizer")
        series.island_weight_norm.append(1.0)
        series.island_distance_from_init.append(0.01)
        series.island_update_norm.append(0.001)
        series.update_to_weight_ratio.append(0.001)
        series.grad_to_weight_ratio.append(0.4)
        series.allocated_bytes.append(1.0e9)
    return series


def _run(steps, *, store, manifest=None, chunk_steps=4, die_at=None):
    """Feed a journal one step at a time, optionally dying part way."""
    journal = ChunkJournal(
        candidate_id="cand_7",
        horizon=steps,
        crn_seed=11,
        store=store,
        manifest=manifest,
        chunk_steps=chunk_steps,
    )
    series = StepSeries()
    full = _series(steps)
    block = full.as_probe_block()
    for index in range(steps):
        if die_at is not None and index == die_at:
            return journal, series
        _append_step(series, full, index)
        journal.observe(series, len(series.loss))
    return journal, series


def _append_step(series, full, index):
    for name in (
        "loss", "learning_rate", "island_grad_rms", "island_layer_grad_rms",
        "gate_value", "optimizer_relative_distance", "step_seconds",
        "loss_status", "step_abort_reason", "window_tokens",
        "grad_pre_clip_norm", "grad_clipped", "grad_finite",
        "grad_observation_reason", "gate_pre_projection", "observer_seconds",
        "lr_source", "island_weight_norm", "island_distance_from_init",
        "island_update_norm", "update_to_weight_ratio", "grad_to_weight_ratio",
        "allocated_bytes",
    ):
        getattr(series, name).append(getattr(full, name)[index])


# --- the pre-registered size ----------------------------------------------


def test_the_chunk_size_is_the_shortest_horizon():
    """50 so no probe is cut into pieces smaller than the smallest thing the
    line measures: N50 is one chunk, N3000 is sixty."""
    assert CHUNK_STEPS == 50
    assert 3_000 // CHUNK_STEPS == 60


# --- flushing -------------------------------------------------------------


def test_a_chunk_is_written_every_time_one_accumulates():
    store = _store()
    journal, series = _run(12, store=store, chunk_steps=4)
    assert [c["step_start"] for c in journal.chunks] == [0, 4, 8]
    assert [c["step_end"] for c in journal.chunks] == [4, 8, 12]


def test_the_tail_is_flushed_on_the_way_out():
    """Without this the worst-case claim is false: a clean death would still
    discard everything since the last chunk boundary."""
    store = _store()
    journal, series = _run(10, store=store, chunk_steps=4)
    assert journal.chunks[-1]["step_end"] == 8, "8 of 10 steps are durable so far"

    journal.flush_tail(series, len(series.loss))
    assert journal.chunks[-1]["step_end"] == 10
    seal = journal.seal(len(series.loss))
    assert seal["steps_covered"] == 10


def test_a_short_final_chunk_is_still_a_chunk():
    """N125 at 50 steps a chunk is 50, 50, 25, and the seal includes the 25."""
    store = _store()
    journal, series = _run(125, store=store, chunk_steps=50)
    journal.flush_tail(series, len(series.loss))
    assert [c["step_end"] - c["step_start"] for c in journal.chunks] == [50, 50, 25]


def test_a_flush_that_fails_does_not_kill_the_probe():
    """A telemetry error must not cost a candidate's entire data. The seal
    reports itself unmeasurable, which is the truth."""

    class _BrokenStore:
        def put(self, payload, *, schema_id, shape=None, dtype="float64"):
            raise OSError("the disk is full")

    journal, series = _run(8, store=_BrokenStore(), chunk_steps=4)
    seal = journal.seal(len(series.loss))
    assert seal["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert "disk is full" in seal["reason"]


def test_without_a_store_the_seal_says_so():
    journal, series = _run(8, store=None, chunk_steps=4)
    seal = journal.seal(len(series.loss))
    assert seal["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert "side store" in seal["reason"]


# --- the manifest ---------------------------------------------------------


def test_every_chunk_reaches_the_manifest(tmp_path):
    """Without the manifest, recovering the chunks of a probe whose row was
    never written means walking the entire store."""
    store = _store()
    manifest = Ledger(tmp_path / "chunks.jsonl", keyed=False)
    journal, series = _run(12, store=store, manifest=manifest, chunk_steps=4)

    rows = list(Ledger(tmp_path / "chunks.jsonl", keyed=False).read_all())
    assert [row["chunk_index"] for row in rows] == [0, 1, 2]
    assert all(row["candidate_id"] == "cand_7" for row in rows)


def test_a_chunk_carries_its_own_identity():
    """An orphan chunk is the evidence of a probe whose row does not exist,
    and one that cannot say whose it is cannot be recovered at all."""
    store = _store()
    journal, series = _run(8, store=store, chunk_steps=4)
    payload = store.get({"digest": journal.chunks[0]["digest"]})
    assert payload["candidate_id"] == "cand_7"
    assert payload["horizon"] == 8
    assert payload["crn_seed"] == 11
    assert payload["step_start"] == 0 and payload["step_end"] == 4
    assert set(payload["series"]) == set(STEP_ALIGNED_SERIES)


# --- recovery: what the module exists for ---------------------------------


def test_a_probe_that_died_is_recovered_from_its_chunks_alone(tmp_path):
    """The load-bearing test. No row was ever written; the manifest names the
    chunks and the store holds them, and the two rebuild every series up to
    the last flush."""
    store = _store()
    manifest = Ledger(tmp_path / "chunks.jsonl", keyed=False)
    journal, series = _run(
        3_000, store=store, manifest=manifest, chunk_steps=50, die_at=2_900
    )
    journal.flush_tail(series, len(series.loss))

    rows = list(Ledger(tmp_path / "chunks.jsonl", keyed=False).read_all())
    recovered = recover(rows, store, candidate_id="cand_7", horizon=3_000)

    assert len(recovered["crn_grown_loss_series"]) == 2_900, (
        "the steps that cost real GPU time and can never be re-measured were "
        "lost with the row that was never written"
    )
    for name in STEP_ALIGNED_SERIES:
        assert len(recovered[name]) == 2_900, f"{name} is not step-aligned"
    assert recovered["crn_grown_loss_series"][:3] == pytest.approx(
        [3.0, 2.999, 2.998]
    )


def test_recovery_refuses_a_gapped_manifest(tmp_path):
    """A silently gapped series would be step-misaligned, and an offline
    reader joining step 40 of one series to step 39 of another produces
    features that are plausible and wrong."""
    store = _store()
    manifest = Ledger(tmp_path / "chunks.jsonl", keyed=False)
    journal, series = _run(12, store=store, manifest=manifest, chunk_steps=4)

    rows = list(Ledger(tmp_path / "chunks.jsonl", keyed=False).read_all())
    del rows[1]
    with pytest.raises(ValueError, match="gapped series"):
        recover(rows, store, candidate_id="cand_7", horizon=12)


def test_recovery_ignores_another_candidates_chunks(tmp_path):
    store = _store()
    manifest = Ledger(tmp_path / "chunks.jsonl", keyed=False)
    _run(8, store=store, manifest=manifest, chunk_steps=4)

    other = ChunkJournal(
        candidate_id="cand_other",
        horizon=8,
        crn_seed=11,
        store=store,
        manifest=manifest,
        chunk_steps=4,
    )
    series = _series(4)
    other.observe(series, 4)

    rows = list(Ledger(tmp_path / "chunks.jsonl", keyed=False).read_all())
    recovered = recover(rows, store, candidate_id="cand_7", horizon=8)
    assert len(recovered["crn_grown_loss_series"]) == 8


# --- the other half of the check ------------------------------------------


def test_a_seal_that_does_not_match_its_row_is_caught():
    """The two-path discipline. The row's series and the chunks were written
    by different code at different moments in the probe, so a disagreement
    means one of them is wrong -- and without both, neither is ever checked.

    The row contract cannot ask this: a validator cannot reach the store.
    """
    from scale1_line.chunk_journal import verify_chunk_seal

    store = _store()
    journal, series = _run(12, store=store, chunk_steps=4)
    journal.flush_tail(series, len(series.loss))

    probe = dict(series.as_probe_block())
    probe["chunk_seal"] = journal.seal(len(series.loss))

    ok, why = verify_chunk_seal(probe, store)
    assert ok, why

    # One value moved after sealing. Nothing in the row itself could tell.
    probe["crn_grown_loss_series"] = list(probe["crn_grown_loss_series"])
    probe["crn_grown_loss_series"][7] = 99.0
    ok, why = verify_chunk_seal(probe, store)
    assert not ok
    assert "differing first at 7" in why


def test_a_seal_whose_chunks_are_gone_is_caught():
    """A promise that fails only when someone tries to keep it."""
    from scale1_line.chunk_journal import verify_chunk_seal

    store = _store()
    journal, series = _run(8, store=store, chunk_steps=4)
    journal.flush_tail(series, len(series.loss))

    probe = dict(series.as_probe_block())
    seal = journal.seal(len(series.loss))
    seal["chunks"][0] = {**seal["chunks"][0], "digest": "f" * 32}
    probe["chunk_seal"] = seal

    ok, why = verify_chunk_seal(probe, store)
    assert not ok
    assert "cannot be read back" in why


def test_an_unsealed_probe_is_not_reported_as_a_mismatch():
    """A probe with no store journalled nothing. That is recorded, and it is
    not a disagreement between two records -- there is only one."""
    from scale1_line.chunk_journal import verify_chunk_seal

    journal, series = _run(8, store=None, chunk_steps=4)
    probe = dict(series.as_probe_block())
    probe["chunk_seal"] = journal.seal(len(series.loss))
    ok, why = verify_chunk_seal(probe, _store())
    assert ok, why
