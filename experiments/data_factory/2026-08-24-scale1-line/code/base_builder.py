"""One base, many tours -- each reading a different region of the corpus.

Protocol sections 3.3 and 8.4. The base is trained ONCE and snapshotted. Every
tour then receives a VARIANT of that snapshot: weights byte-identical, corpus
position rewritten so each tour reads different text.

Why the weights must be byte-identical and the position must not be:

* identical weights make the tours comparable -- a difference between tours is
  then a difference in data and seeds, not in where the chain started;
* a different region is mandatory (protocol H8). A tour that repeated another
  tour's exact data would measure this system's response to one slice of text
  and say nothing about generalization.

Two boundaries are asserted rather than assumed:

* **A tour never reads backwards into the base's own training region.** The
  base consumed tokens before the growth phase began; a tour that re-read them
  would measure memorization, not learning. Cursors only ever advance.
* **A base is capped at four tours.** At fifteen commits a tour consumes
  roughly 2,300-3,000 rounds, so about four fit in one pass. Beyond that a
  tour enters a SECOND pass: the tiling offset and permutation differ, so the
  windows are not the previous tours' windows -- but the underlying TEXT is
  text earlier tours trained on. That is not an identical-data replicate, and
  it is also not fresh text, so the crossing is recorded and every downstream
  analysis treats pre- and post-crossing tours as different strata.

Accepted confound, recorded rather than engineered away: every tour differs in
BOTH its corpus region and its seed matrix, so the two cannot be separated
after the fact. The alternative spends a whole tour on a question nobody has
asked.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from typing import Any, Mapping

from .preregistration import BASE_SEED, TOURS_PER_BASE


class RegionOrderingError(RuntimeError):
    """A tour variant would read text the base already trained on."""


@dataclass(frozen=True)
class SamplerPosition:
    """The `(base_seed, epoch, cursor)` triple a byte-exact resume needs."""

    base_seed: int
    epoch: int
    cursor: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "SamplerPosition":
        return cls(
            base_seed=int(state["base_seed"]),
            epoch=int(state["epoch"]),
            cursor=int(state["cursor"]),
        )


@dataclass(frozen=True)
class BaseVariant:
    """One tour's starting point."""

    tour_index: int
    sampler_position: SamplerPosition
    weights_sha256: str
    seeds: Mapping[str, int]
    windows_per_tour: int
    crossed_into_second_pass: bool
    pass_index: int

    def as_tour_block(self) -> dict[str, Any]:
        return {
            "tour_index": self.tour_index,
            "sampler_position": self.sampler_position.as_dict(),
            "weights_sha256": self.weights_sha256,
            "seeds": dict(self.seeds),
            "windows_per_tour": self.windows_per_tour,
            "crossed_into_second_pass": self.crossed_into_second_pass,
            "pass_index": self.pass_index,
        }


def weights_fingerprint(state_dict: Mapping[str, Any]) -> str:
    """A content hash of the weights, so 'byte-identical' is checkable.

    Hashes the raw bytes of each tensor in sorted key order. Two variants of
    one base must produce the same digest; if they do not, something rewrote
    weights while only the corpus position was supposed to move.
    """
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key]
        digest.update(key.encode("utf-8"))
        raw = getattr(tensor, "detach", None)
        if callable(raw):
            tensor = tensor.detach().cpu().contiguous()
            digest.update(bytes(tensor.numpy().tobytes()))
        else:
            digest.update(repr(tensor).encode("utf-8"))
    return digest.hexdigest()


def tour_seeds(*, tour_index: int, base_seed: int = BASE_SEED) -> dict[str, int]:
    """The per-tour seed matrix. Never one shared seed (protocol section 8.3)."""
    offset = 1_000 * int(tour_index)
    return {
        "candidate_generator": base_seed + offset,
        "common_random_numbers": base_seed + offset + 1,
        "corpus_shuffle": base_seed + offset + 2,
        "torch": base_seed + offset + 3,
        "fold_assignment": base_seed + offset + 4,
        "permutation_null": base_seed + offset + 5,
        "bootstrap": base_seed + offset + 6,
        "extreme_horizon_event": base_seed + offset + 7,
    }


def variant_for_tour(
    *,
    tour_index: int,
    base_position: SamplerPosition,
    weights_sha256: str,
    windows_per_tour: int,
    windows_per_epoch: int,
    base_seed: int = BASE_SEED,
) -> BaseVariant:
    """Derive one tour's starting position from the base snapshot's.

    The cursor advances FORWARD by `tour_index * windows_per_tour` from where
    the base checkpoint left it, keeping the SAME permutation seed -- so
    "region" is literally true rather than a figure of speech. An advance that
    runs past the end of the epoch wraps into the next one explicitly, against
    the real window count, rather than silently overflowing.
    """
    if windows_per_epoch < 1:
        raise ValueError(f"windows per epoch must be positive, got {windows_per_epoch}")
    if windows_per_tour < 1:
        raise ValueError(f"windows per tour must be positive, got {windows_per_tour}")
    if tour_index < 0:
        raise ValueError(f"tour index must be non-negative, got {tour_index}")

    # The base's own cursor must lie inside the epoch it claims. A cursor past
    # the end means the caller paired a snapshot with the wrong geometry -- a
    # different seq_len, or a different corpus -- and the region arithmetic
    # below would then silently place tours inside the base's training text.
    # This is the case worth guarding: the forward advance itself cannot go
    # backwards, so guarding THAT would be dead code pretending to be a check.
    if not 0 <= base_position.cursor <= int(windows_per_epoch):
        raise RegionOrderingError(
            f"the base snapshot's cursor {base_position.cursor} lies outside "
            f"its epoch of {windows_per_epoch} windows; the snapshot has been "
            "paired with a different corpus geometry, and every tour region "
            "derived from it would be wrong"
        )

    absolute = base_position.cursor + int(tour_index) * int(windows_per_tour)
    epochs_crossed, cursor = divmod(absolute, int(windows_per_epoch))
    position = SamplerPosition(
        base_seed=base_position.base_seed,
        epoch=base_position.epoch + epochs_crossed,
        cursor=cursor,
    )

    # Tours only ever advance FORWARD from where the base checkpoint left off,
    # which is what keeps a tour out of the base's own training text: it would
    # measure memorization, not learning. The advance is monotone by
    # construction -- `tour_index * windows_per_tour` is non-negative -- so the
    # property holds without a runtime branch, and the test suite asserts it
    # across the tour range rather than a guard asserting it can happen.

    return BaseVariant(
        tour_index=int(tour_index),
        sampler_position=position,
        weights_sha256=str(weights_sha256),
        seeds=tour_seeds(tour_index=tour_index, base_seed=base_seed),
        windows_per_tour=int(windows_per_tour),
        crossed_into_second_pass=epochs_crossed > 0,
        pass_index=base_position.epoch + epochs_crossed,
    )


def pass_cap_exceeded(tour_index: int) -> bool:
    """Whether this tour pushes a base past its single-pass capacity.

    Not an error: the crossing is recorded and downstream analysis strata on
    it. It becomes a decision -- train a second base, or accept re-read text
    knowingly.
    """
    return int(tour_index) >= TOURS_PER_BASE


def regions_are_disjoint(variants: list[BaseVariant]) -> tuple[bool, str]:
    """Do these tours read genuinely different windows?

    Protocol H8, checked rather than trusted. Two tours whose window spans
    overlap inside one pass are reading the same text, which is the situation
    the whole per-tour variant scheme exists to prevent.
    """
    spans: list[tuple[int, int, int]] = []
    for variant in variants:
        start = (
            variant.sampler_position.epoch,
            variant.sampler_position.cursor,
        )
        spans.append((start[0], start[1], variant.windows_per_tour))
    spans.sort()
    for (epoch_a, cursor_a, span_a), (epoch_b, cursor_b, _) in zip(spans, spans[1:]):
        if epoch_a == epoch_b and cursor_a + span_a > cursor_b:
            return False, (
                f"tours starting at cursor {cursor_a} and {cursor_b} in epoch "
                f"{epoch_a} overlap: the first spans {span_a} windows"
            )
    return True, ""
