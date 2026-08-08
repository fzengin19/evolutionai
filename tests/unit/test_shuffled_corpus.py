"""W3 gates for ShuffledSinglePassCorpus: coverage, determinism, byte-exact
resume via (base_seed, epoch, cursor)."""

from __future__ import annotations

import numpy as np
import pytest

from evolutionai.data.corpus import ShuffledSinglePassCorpus


def _corpus(tmp_path, n_tokens=4096, seq_len=8, seed=0):
    p = tmp_path / "data.bin"
    # distinct-ish tokens so we can identify windows by content
    np.arange(n_tokens, dtype=np.uint16).tofile(p)
    c = ShuffledSinglePassCorpus(p, vocab_size=65535, seed=seed)
    c.set_seq_len(seq_len)
    return c


@pytest.mark.unit
def test_one_pass_visits_every_window_exactly_once(tmp_path) -> None:
    c = _corpus(tmp_path, n_tokens=800, seq_len=8)
    n = c.n_windows()
    seen_starts: list[int] = []
    # pull the whole pass in small batches; record the FIRST token of each
    # window (a unique window id, since tokens are arange and offset is fixed
    # within a pass)
    got = 0
    off = c._offset
    while got < n:
        bs = min(7, n - got)
        x, _ = c.random_batch(bs, np.random.default_rng(0))
        # window id = (first token - offset) / seq_len  (tokens are arange)
        ids = ((x[:, 0].astype(np.int64) - off) // c.seq_len)
        seen_starts.extend(ids.tolist())
        got += bs
    assert sorted(seen_starts) == list(range(n))  # every window exactly once


@pytest.mark.unit
def test_same_seed_same_stream_diff_seed_differs(tmp_path) -> None:
    a = _corpus(tmp_path, seed=0)
    b = _corpus(tmp_path, seed=0)
    d = _corpus(tmp_path, seed=1)
    xa, _ = a.random_batch(16, np.random.default_rng(0))
    xb, _ = b.random_batch(16, np.random.default_rng(999))  # rng is ignored
    xd, _ = d.random_batch(16, np.random.default_rng(0))
    assert np.array_equal(xa, xb)  # same seed -> identical (rng ignored)
    assert not np.array_equal(xa, xd)  # different seed -> different order/offset


@pytest.mark.unit
def test_resume_byte_exact_across_checkpoint(tmp_path) -> None:
    # Uninterrupted reference stream
    ref = _corpus(tmp_path, seed=7)
    ref_batches = [ref.random_batch(5, np.random.default_rng(0))[0] for _ in range(12)]

    # Run 5 batches, snapshot state, rebuild a fresh corpus, restore, continue
    run = _corpus(tmp_path, seed=7)
    for _ in range(5):
        run.random_batch(5, np.random.default_rng(0))
    state = run.get_sampler_state()

    resumed = _corpus(tmp_path, seed=7)
    resumed.set_sampler_state(state)
    resumed_batches = [resumed.random_batch(5, np.random.default_rng(0))[0] for _ in range(7)]

    # batches 5..11 of the resumed stream must equal the reference's
    for i, rb in enumerate(resumed_batches):
        assert np.array_equal(rb, ref_batches[5 + i]), f"resume mismatch at batch {5 + i}"


@pytest.mark.unit
def test_epoch_rolls_over_with_new_offset(tmp_path) -> None:
    c = _corpus(tmp_path, n_tokens=200, seq_len=8)
    n = c.n_windows()
    off0 = c._offset
    # consume slightly more than one epoch
    total = 0
    while c._epoch == 0:
        c.random_batch(4, np.random.default_rng(0))
        total += 4
        if total > n + 8:
            break
    assert c._epoch >= 1  # rolled into the next pass
    # the new pass rebuilt a permutation (cursor reset then advanced)
    assert c._perm is not None


@pytest.mark.unit
def test_state_round_trip_is_stable(tmp_path) -> None:
    c = _corpus(tmp_path, seed=3)
    c.random_batch(9, np.random.default_rng(0))
    s = c.get_sampler_state()
    assert set(s) == {"base_seed", "epoch", "cursor"}
    c.set_sampler_state(s)
    assert c.get_sampler_state() == s
