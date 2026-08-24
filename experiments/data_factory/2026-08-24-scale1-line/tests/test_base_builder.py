"""Per-tour base variants: identical weights, different text.

Protocol phase B requires that a base variant yields distinct corpus positions
with byte-identical weights. Both halves are tested, and the weights half is
tested against the REAL sampler-state contract on the real corpus, because the
position triple is a property of the library's corpus, not of this line's
arithmetic.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from scale1_line.base_builder import (
    BaseVariant,
    RegionOrderingError,
    SamplerPosition,
    pass_cap_exceeded,
    regions_are_disjoint,
    tour_seeds,
    variant_for_tour,
    weights_fingerprint,
)
from scale1_line.preregistration import TOURS_PER_BASE

BASE = SamplerPosition(base_seed=20_260_824, epoch=0, cursor=700_000)
WINDOWS_PER_TOUR = 3_000 * 128  # rounds x windows per round, the planning shape
WINDOWS_PER_EPOCH = 78_050_000


def _variant(tour_index: int, **overrides):
    kwargs = dict(
        tour_index=tour_index,
        base_position=BASE,
        weights_sha256="deadbeef",
        windows_per_tour=WINDOWS_PER_TOUR,
        windows_per_epoch=WINDOWS_PER_EPOCH,
    )
    kwargs.update(overrides)
    return variant_for_tour(**kwargs)


def test_every_tour_starts_at_a_different_position():
    positions = {
        _variant(index).sampler_position.as_dict()["cursor"]
        for index in range(TOURS_PER_BASE)
    }
    assert len(positions) == TOURS_PER_BASE


def test_the_permutation_seed_never_changes_so_region_is_literally_true():
    for index in range(TOURS_PER_BASE):
        assert _variant(index).sampler_position.base_seed == BASE.base_seed


def test_cursors_only_ever_advance():
    """A tour that re-read the base's training text would measure
    memorization, not learning."""
    previous = BASE.cursor
    for index in range(TOURS_PER_BASE):
        cursor = _variant(index).sampler_position.cursor
        assert cursor >= previous
        previous = cursor


def test_a_snapshot_paired_with_the_wrong_geometry_is_refused():
    """The case actually worth guarding. A base cursor outside its epoch means
    the snapshot was paired with a different seq_len or a different corpus, and
    every tour region derived from it would land in the base's training text."""
    with pytest.raises(RegionOrderingError, match="different corpus geometry"):
        variant_for_tour(
            tour_index=1,
            base_position=SamplerPosition(base_seed=1, epoch=0, cursor=5_000),
            weights_sha256="x",
            windows_per_tour=100,
            windows_per_epoch=1_000,
        )


def test_the_advance_is_monotone_across_the_whole_tour_range():
    """Asserted here rather than by a runtime branch: `tour_index *
    windows_per_tour` is non-negative, so a forward advance cannot go
    backwards, and a guard for it would be dead code pretending to be a check."""
    previous = (BASE.epoch, BASE.cursor)
    for index in range(TOURS_PER_BASE * 3):
        position = _variant(index).sampler_position
        current = (position.epoch, position.cursor)
        assert current >= previous
        previous = current


def test_the_tours_of_one_base_read_disjoint_regions():
    """Protocol H8, checked rather than trusted."""
    variants = [_variant(index) for index in range(TOURS_PER_BASE)]
    ok, why = regions_are_disjoint(variants)
    assert ok, why


def test_overlapping_regions_are_detected():
    """Two tours whose spans overlap inside one pass read the same text, which
    is the situation the per-tour variant scheme exists to prevent."""
    overlapping = [
        BaseVariant(
            tour_index=0,
            sampler_position=SamplerPosition(base_seed=1, epoch=0, cursor=0),
            weights_sha256="x",
            seeds={},
            windows_per_tour=1_000,
            crossed_into_second_pass=False,
            pass_index=0,
        ),
        BaseVariant(
            tour_index=1,
            sampler_position=SamplerPosition(base_seed=1, epoch=0, cursor=400),
            weights_sha256="x",
            seeds={},
            windows_per_tour=1_000,
            crossed_into_second_pass=False,
            pass_index=0,
        ),
    ]
    ok, why = regions_are_disjoint(overlapping)
    assert not ok
    assert "overlap" in why


def test_adjacent_regions_are_not_reported_as_overlapping():
    adjacent = [
        BaseVariant(
            tour_index=index,
            sampler_position=SamplerPosition(
                base_seed=1, epoch=0, cursor=index * 1_000
            ),
            weights_sha256="x",
            seeds={},
            windows_per_tour=1_000,
            crossed_into_second_pass=False,
            pass_index=0,
        )
        for index in range(4)
    ]
    assert regions_are_disjoint(adjacent)[0]


def test_crossing_into_a_second_pass_is_recorded_not_hidden():
    """Not an error -- the underlying text is text earlier tours trained on,
    which is neither an identical-data replicate nor fresh text."""
    tiny_epoch = 1_000
    variant = variant_for_tour(
        tour_index=3,
        base_position=SamplerPosition(base_seed=7, epoch=0, cursor=0),
        weights_sha256="x",
        windows_per_tour=400,
        windows_per_epoch=tiny_epoch,
    )
    assert variant.crossed_into_second_pass is True
    assert variant.pass_index == 1
    assert variant.as_tour_block()["crossed_into_second_pass"] is True


def test_the_pass_cap_is_four_tours_per_base():
    for index in range(TOURS_PER_BASE):
        assert not pass_cap_exceeded(index)
    assert pass_cap_exceeded(TOURS_PER_BASE)


def test_every_tour_gets_its_own_seed_matrix_never_one_shared_seed():
    first = tour_seeds(tour_index=0)
    second = tour_seeds(tour_index=1)
    assert set(first) == {
        "candidate_generator",
        "common_random_numbers",
        "corpus_shuffle",
        "torch",
        "fold_assignment",
        "permutation_null",
        "bootstrap",
        "extreme_horizon_event",
    }
    assert len(set(first.values())) == len(first), "seeds within a tour must differ"
    assert not set(first.values()) & set(second.values()), "tours must not share seeds"


def test_invalid_geometry_is_refused():
    with pytest.raises(ValueError, match="windows per epoch"):
        _variant(0, windows_per_epoch=0)
    with pytest.raises(ValueError, match="windows per tour"):
        _variant(0, windows_per_tour=0)
    with pytest.raises(ValueError, match="tour index"):
        _variant(-1)


# --------------------------------------------------------------------------
# The real corpus contract
# --------------------------------------------------------------------------

torch = pytest.importorskip("torch")


def test_the_weight_fingerprint_detects_any_change():
    a = {"w": torch.ones(4, 4), "b": torch.zeros(4)}
    same = {"w": torch.ones(4, 4), "b": torch.zeros(4)}
    different = {"w": torch.ones(4, 4), "b": torch.zeros(4).add_(1e-6)}
    assert weights_fingerprint(a) == weights_fingerprint(same)
    assert weights_fingerprint(a) != weights_fingerprint(different)


def test_key_order_does_not_change_the_fingerprint():
    a = {"w": torch.ones(2), "b": torch.zeros(2)}
    b = {"b": torch.zeros(2), "w": torch.ones(2)}
    assert weights_fingerprint(a) == weights_fingerprint(b)


def test_the_variant_position_round_trips_through_the_real_sampler():
    """The triple this line rewrites is the library's own resume contract, so
    it is exercised against the real corpus rather than a stand-in."""
    from evolutionai.data.corpus import ShuffledSinglePassCorpus

    dev_tokens = Path(__file__).resolve().parents[4] / "data" / "dev.bin"
    if not dev_tokens.exists():
        pytest.skip(f"real token corpus not present at {dev_tokens}")

    corpus = ShuffledSinglePassCorpus(dev_tokens, vocab_size=26_112, seed=20_260_824)
    corpus.set_seq_len(256)
    corpus.set_batch_size(4)
    try:
        base_state = SamplerPosition.from_state(corpus.get_sampler_state())
        windows = corpus.n_windows()

        first = variant_for_tour(
            tour_index=0,
            base_position=base_state,
            weights_sha256="x",
            windows_per_tour=windows // 8,
            windows_per_epoch=windows,
        )
        second = variant_for_tour(
            tour_index=1,
            base_position=base_state,
            weights_sha256="x",
            windows_per_tour=windows // 8,
            windows_per_epoch=windows,
        )
        assert first.sampler_position.cursor != second.sampler_position.cursor

        # Both positions must be accepted by the real sampler, and each must
        # produce different text.
        import numpy as np

        corpus.set_sampler_state(first.sampler_position.as_dict())
        first_batch, _ = corpus.random_batch(4, np.random.default_rng(0))
        corpus.set_sampler_state(second.sampler_position.as_dict())
        second_batch, _ = corpus.random_batch(4, np.random.default_rng(0))
        assert not np.array_equal(first_batch, second_batch), (
            "two tours drew identical text; the per-tour region scheme is not "
            "doing anything"
        )

        # And restoring the first position again must reproduce its text
        # exactly -- the property the whole resume story rests on.
        corpus.set_sampler_state(first.sampler_position.as_dict())
        again, _ = corpus.random_batch(4, np.random.default_rng(0))
        assert np.array_equal(first_batch, again)
    finally:
        corpus.close()
