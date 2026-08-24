"""Where in the chain's life was this measured?

Protocol section 7. This module exists because of one specific, measured
failure: in an earlier driver the event context was resolved ONCE, when the
campaign object was constructed at session setup, and stored as a VALUE.
Every event of a fresh run then reused the context of event zero, so 300
collected rows all reported step 0, one layer and a frozen parameter count
after six committed blocks. The data looked complete and was silently
constant.

The fix is structural, not a bug fix: this module holds no snapshot at all.
`ChainContextResolver` keeps REFERENCES to the live objects and reads them
when `resolve()` is called, which the row builder does at row-build time. A
stale reading is therefore not something to remember to avoid -- there is
nowhere for it to be stored.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class ChainContext:
    """One resolved reading. Immutable, and never cached by the resolver."""

    tour_index: int
    chain_index: int
    event_index: int
    segment_index: int
    committed_block_count: int
    live_parameter_count: int
    layer_count: int
    round_index: int
    global_step: int
    tokens_consumed: int
    last_validation_loss: float | None
    corpus_consumed_fraction: float | None
    rollback_count: int
    seeds: Mapping[str, int]

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["seeds"] = dict(self.seeds)
        return payload


#: The fields that MUST differ between two consecutive rounds of a live run.
#: The B-0 gate asserts exactly this set moves and the identity fields do not.
ROUND_VARYING_FIELDS: tuple[str, ...] = (
    "round_index",
    "global_step",
    "tokens_consumed",
)

#: The fields that must NOT change from one round to the next within a tour
#: while no growth has committed. If one of these moves without a commit, the
#: resolver is reading the wrong object.
ROUND_INVARIANT_FIELDS: tuple[str, ...] = (
    "tour_index",
    "chain_index",
    "committed_block_count",
    "live_parameter_count",
    "layer_count",
)


class ChainContextResolver:
    """Resolves the live chain context on demand.

    Every argument is either a live object or a zero-argument callable. None
    of them is read at construction time; they are read inside `resolve()`.
    That is the whole point of the class, so the constructor deliberately does
    no work beyond storing the references.

    Args:
        net: the live network. Its block count and parameter count are read
            fresh on every call, so a committed growth is visible immediately.
        tour_index: which tour this is (constant for the tour's lifetime).
        seeds: the per-tour and per-event seed matrix (protocol section 8.3).
        event_index_fn: the event counter -- how many growth events have been
            ATTEMPTED. Distinct from the commit count on purpose: the engine's
            own counter counts attempts, and conflating the two is what let an
            earlier run stop at the wrong place (protocol section 8.2).
        committed_count_fn: how many growths have COMMITTED. This is the
            counter a tour's target of 15 is measured against.
        round_index_fn: the round counter.
        global_step_fn: the true global optimizer step.
        tokens_consumed_fn: tokens consumed by training so far.
        validation_loss_fn: the last validation loss, or None before the first
            evaluation. Never imputed.
        corpus_fraction_fn: how much of the corpus pass has been consumed --
            the recorded covariate of protocol section 8.7. Optional.
        rollback_count_fn: how many commits the gate has rejected.
    """

    def __init__(
        self,
        *,
        net: Any,
        tour_index: int,
        seeds: Mapping[str, int],
        event_index_fn: Callable[[], int],
        committed_count_fn: Callable[[], int],
        round_index_fn: Callable[[], int],
        global_step_fn: Callable[[], int],
        tokens_consumed_fn: Callable[[], int],
        validation_loss_fn: Callable[[], float | None],
        corpus_fraction_fn: Callable[[], float | None] | None = None,
        rollback_count_fn: Callable[[], int] | None = None,
    ) -> None:
        self._net = net
        self._tour_index = int(tour_index)
        self._seeds = dict(seeds)
        self._event_index_fn = event_index_fn
        self._committed_count_fn = committed_count_fn
        self._round_index_fn = round_index_fn
        self._global_step_fn = global_step_fn
        self._tokens_consumed_fn = tokens_consumed_fn
        self._validation_loss_fn = validation_loss_fn
        self._corpus_fraction_fn = corpus_fraction_fn
        self._rollback_count_fn = rollback_count_fn

    def resolve(self) -> ChainContext:
        """Read every field from the live objects, right now."""
        committed = int(self._committed_count_fn())
        return ChainContext(
            tour_index=self._tour_index,
            # The chain index is the depth of the chain, which is exactly the
            # number of committed growths. Deriving it rather than tracking it
            # separately removes the possibility of the two disagreeing.
            chain_index=committed,
            event_index=int(self._event_index_fn()),
            segment_index=committed,
            committed_block_count=committed,
            live_parameter_count=self._live_parameter_count(),
            layer_count=self._layer_count(),
            round_index=int(self._round_index_fn()),
            global_step=int(self._global_step_fn()),
            tokens_consumed=int(self._tokens_consumed_fn()),
            last_validation_loss=self._optional_float(self._validation_loss_fn),
            corpus_consumed_fraction=(
                self._optional_float(self._corpus_fraction_fn)
                if self._corpus_fraction_fn is not None
                else None
            ),
            rollback_count=(
                int(self._rollback_count_fn())
                if self._rollback_count_fn is not None
                else 0
            ),
            seeds=dict(self._seeds),
        )

    def _live_parameter_count(self) -> int:
        num_params = getattr(self._net, "num_params", None)
        if callable(num_params):
            return int(num_params())
        return int(sum(p.numel() for p in self._net.parameters()))

    def _layer_count(self) -> int:
        blocks = getattr(self._net, "blocks", None)
        if blocks is None:
            raise AttributeError(
                "ChainContextResolver needs a network exposing `blocks`; "
                f"got {type(self._net).__name__}"
            )
        return int(len(blocks))

    @staticmethod
    def _optional_float(fn: Callable[[], float | None]) -> float | None:
        value = fn()
        return None if value is None else float(value)


def context_delta(before: ChainContext, after: ChainContext) -> tuple[str, ...]:
    """Which fields changed between two readings.

    The B-0 gate uses this to assert that two consecutive rounds differ in
    exactly the fields they should. A module-level test would pass while a
    pipeline stayed frozen -- which is precisely how the original failure went
    unnoticed -- so this comparison is made on rows produced by the real loop.
    """
    left, right = before.as_dict(), after.as_dict()
    return tuple(key for key in left if left[key] != right[key])
