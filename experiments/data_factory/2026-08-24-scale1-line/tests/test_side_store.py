"""The content-addressed side store (protocol section 6.2).

What is being protected here is not disk layout. It is the guarantee that a
row referencing a stored sample still means, months later, what it meant when
it was written -- because the sample cannot be re-measured: the candidate, the
optimizer state and the corpus window are all gone.
"""
from __future__ import annotations

import json
import zlib

import pytest

from scale1_line.side_store import STORE_FORMAT_VERSION, SideStore, StoredRef


def test_the_same_payload_stored_twice_costs_one_copy():
    """Content-addressing, stated as the property that makes it worth having.

    Two candidates that produced identical samples -- a null canary and a
    gate-zero block, say -- must not each pay for a copy.
    """
    store = SideStore(pytest.importorskip("pathlib").Path(_tmp()))
    first = store.put([[1.0, 2.0], [3.0, 4.0]], schema_id="activation_sample")
    second = store.put([[1.0, 2.0], [3.0, 4.0]], schema_id="activation_sample")

    assert first.digest == second.digest
    entries = list(store.root.rglob("*.json.z"))
    assert len(entries) == 1, f"stored {len(entries)} copies of one payload"


def test_a_stored_sample_comes_back_exactly():
    store = SideStore(_tmp())
    payload = [[0.5, -0.25], [1e-9, 3.0]]
    ref = store.put(payload, schema_id="activation_sample", dtype="float32")

    assert store.get(ref) == payload
    assert ref.shape == (2, 2)
    assert ref.dtype == "float32"
    assert ref.schema_id == "activation_sample"


def test_a_reference_can_be_carried_as_plain_row_data():
    """A row is JSON. The reference has to survive that round trip."""
    store = SideStore(_tmp())
    ref = store.put([1.0, 2.0, 3.0], schema_id="direction_sketch")

    row_value = json.loads(json.dumps(ref.as_row_value()))
    assert store.get(row_value) == [1.0, 2.0, 3.0]
    assert row_value["schema_id"] == "direction_sketch"
    assert row_value["shape"] == [3]


def test_an_entry_that_no_longer_hashes_to_its_name_is_refused():
    """The failure this catches is the one nothing else could.

    A row whose reference quietly resolves to different bytes than it was
    written against produces analysis that is wrong in a way no downstream
    check can see -- the numbers are all present, all plausible, and about a
    different measurement.
    """
    store = SideStore(_tmp())
    ref = store.put([1.0, 2.0], schema_id="activation_sample")

    path = next(store.root.rglob("*.json.z"))
    envelope = json.loads(zlib.decompress(path.read_bytes()).decode("utf-8"))
    envelope["payload"] = [1.0, 99.0]  # tampered, name unchanged
    path.write_bytes(
        zlib.compress(json.dumps(envelope, separators=(",", ":"), sort_keys=True).encode())
    )

    with pytest.raises(ValueError, match="not the bytes the row was written against"):
        store.get(ref)


def test_a_missing_entry_says_so_rather_than_returning_nothing():
    store = SideStore(_tmp())
    absent = StoredRef(
        digest="0" * 32,
        schema_id="activation_sample",
        shape=(1,),
        dtype="float64",
        byte_length=0,
    )
    with pytest.raises(FileNotFoundError, match="references bytes"):
        store.get(absent)


def test_an_entry_is_self_describing_without_the_code_that_wrote_it():
    """A stored tensor that needs its writer in order to be read has a deadline."""
    store = SideStore(_tmp())
    store.put([[1.0], [2.0]], schema_id="activation_sample", dtype="bfloat16")

    path = next(store.root.rglob("*.json.z"))
    envelope = json.loads(zlib.decompress(path.read_bytes()).decode("utf-8"))
    assert envelope["store_format_version"] == STORE_FORMAT_VERSION
    assert envelope["schema_id"] == "activation_sample"
    assert envelope["shape"] == [2, 1]
    assert envelope["dtype"] == "bfloat16"


def test_the_store_does_not_create_itself_just_by_being_constructed():
    """Building a reader must not leave an empty store somewhere wrong."""
    import pathlib
    import tempfile

    root = pathlib.Path(tempfile.mkdtemp()) / "not_yet"
    SideStore(root)
    assert not root.exists()


def _tmp():
    import pathlib
    import tempfile

    return pathlib.Path(tempfile.mkdtemp()) / "store"
