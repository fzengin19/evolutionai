"""What data a row was measured on (pre-registration section 9.7)."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import pytest

from scale1_line.data_identity import (
    BatchGeometry,
    IdentityCache,
    data_identity_block,
    digest_file,
    digest_json,
)


def _write(content: bytes) -> Path:
    path = Path(tempfile.mkdtemp()) / "tokens.bin"
    path.write_bytes(content)
    return path


def test_two_files_of_the_same_length_are_not_the_same_corpus():
    """The whole reason a length-only fingerprint was rejected.

    A corpus regenerated with different content and the same size is exactly
    the confusion this field exists to prevent, and it is the case a cheap
    fingerprint cannot see.
    """
    first = _write(b"A" * 4096)
    second = _write(b"B" * 4096)

    assert digest_file(first).byte_length == digest_file(second).byte_length
    assert digest_file(first).digest != digest_file(second).digest


def test_the_expensive_digest_is_computed_once_per_file():
    """Section 9.7 pins the corpus digest at once per TOUR.

    Counted, not asserted in prose: the file is roughly 40 GB in a real run,
    so a cache that quietly missed would turn minutes into hours and would
    look like the pipeline being slow rather than like a defect.
    """
    path = _write(b"tokens" * 1000)
    cache = IdentityCache()

    first = cache.identify(path)
    second = cache.identify(path)
    third = cache.identify(path)

    assert first == second == third
    assert len(cache) == 1, "the cache stored more than one entry for one file"


def test_a_file_that_changed_is_re_digested_rather_than_trusted():
    """The cheap key decides whether to LOOK, never what the answer is."""
    path = _write(b"first")
    cache = IdentityCache()
    before = cache.identify(path)

    time.sleep(0.01)
    path.write_bytes(b"second content, different length")
    os.utime(path, None)
    after = cache.identify(path)

    assert after.digest != before.digest, (
        "a changed corpus kept its old identity, so a row would claim to have "
        "been measured on data it never saw"
    )
    assert len(cache) == 2


def test_a_missing_tokenizer_is_recorded_as_a_gap_not_defaulted_away():
    """Token ids are meaningless without knowing what produced them."""
    corpus = digest_file(_write(b"tokens"))
    block = data_identity_block(
        corpus=corpus,
        tokenizer=None,
        vocabulary_size=26_112,
        geometry=BatchGeometry(
            batch_size=8, micro_batches=2, seq_len=512, tokens_per_step=8192
        ),
    )

    assert block["tokenizer"] is None
    assert block["tokenizer_reason"], (
        "the tokenizer is absent and the row says nothing about why"
    )


def test_the_identity_block_is_plain_row_data():
    corpus = digest_file(_write(b"tokens"))
    block = data_identity_block(
        corpus=corpus,
        tokenizer=corpus,
        vocabulary_size=26_112,
        geometry=BatchGeometry(
            batch_size=8, micro_batches=2, seq_len=512, tokens_per_step=8192
        ),
        pair_sets={"makulluk_tr": corpus},
    )
    assert json.loads(json.dumps(block)) == block
    assert block["geometry"]["tokens_per_step"] == 8192
    assert block["pair_sets"]["makulluk_tr"]["digest"] == corpus.digest


def test_key_order_does_not_change_an_artifacts_identity():
    """One artifact, one identity -- regardless of how it was written out."""
    assert digest_json({"a": 1, "b": 2}) == digest_json({"b": 2, "a": 1})
    assert digest_json({"a": 1}) != digest_json({"a": 2})
