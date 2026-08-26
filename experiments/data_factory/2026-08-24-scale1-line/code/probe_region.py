"""Probe batches come from ONE fixed region of the corpus, for every event.

Protocol section 8.7. The default corpus handle draws window starts uniformly
over the ENTIRE file, and that has a drift this line must not inherit: as
tours consume more of the pass, an ever-larger share of probe text is text the
model has already trained on, so the absolute loss level of every probe shifts
systematically from the first tour to the last.

Two pre-registered measures, and one honest limitation:

* the region is FIXED, so probe text stops being a source of between-event
  variance. The common-random-number seed still varies per event and per rung,
  so the batches differ; what no longer varies is where they come from.
* the consumed fraction of the corpus pass is recorded as a covariate.
* the training stream is a GLOBAL permutation over the whole file, so no
  region can be truly disjoint from training without changing the training
  corpus, which is out of scope. What the measures buy is that the probe text
  is CONSTANT and the residual is measured, not that it is absent.

On what memorization does to the metric, precisely: the drop is
`base_loss - grown_loss` on IDENTICAL batches, so any level shift common to
both arms cancels EXACTLY. What does not cancel is an interaction -- if
already-seen text leaves less headroom for the added capacity to exploit, the
drop shrinks; if more, it grows. The direction is not asserted here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .preregistration import PROBE_REGION_TOKEN_END, PROBE_REGION_TOKEN_START


@dataclass(frozen=True)
class DrawnBatch:
    """One batch, plus the evidence of where it came from.

    Iterable as a `(inputs, targets)` pair so a caller that only wants the
    tokens reads naturally; the identity fields are there for the row.
    """

    inputs: Any
    targets: Any
    #: The window start of every sequence in the batch, in token offsets.
    starts: tuple[int, ...]
    seed: int
    seq_len: int

    def __iter__(self):
        yield self.inputs
        yield self.targets

    def as_row_value(self) -> dict[str, Any]:
        """What the row records about this draw.

        Recorded once per `(horizon, seed)` rather than once per arm: both
        arms draw with the same seed, so a second copy would assert the
        invariant instead of evidencing it.
        """
        return {
            "starts": list(self.starts),
            "seed": int(self.seed),
            "seq_len": int(self.seq_len),
            "batch_size": len(self.starts),
        }


@dataclass(frozen=True)
class RegionBounds:
    """The window-start range the region admits, in window indices."""

    first_start: int
    last_start: int
    token_start: int
    token_end: int
    seq_len: int

    @property
    def window_count(self) -> int:
        return self.last_start - self.first_start + 1

    def as_dict(self) -> dict[str, int]:
        return {
            "token_start": self.token_start,
            "token_end": self.token_end,
            "first_window_start": self.first_start,
            "last_window_start": self.last_start,
            "window_count": self.window_count,
            "seq_len": self.seq_len,
        }


class ProbeRegion:
    """A bounded-window view over an existing corpus.

    A thin wrapper, deliberately: it does not copy the corpus, does not
    re-tokenize anything, and does not touch the library. It restricts WHICH
    window starts a probe may draw and leaves everything else alone.
    """

    def __init__(
        self,
        corpus: Any,
        *,
        token_start: int = PROBE_REGION_TOKEN_START,
        token_end: int = PROBE_REGION_TOKEN_END,
    ) -> None:
        if token_end <= token_start:
            raise ValueError(
                f"probe region must be non-empty, got [{token_start}, {token_end})"
            )
        self._corpus = corpus
        self._token_start = int(token_start)
        self._token_end = int(token_end)
        self._bounds = self._compute_bounds()

    @property
    def corpus(self) -> Any:
        return self._corpus

    @property
    def bounds(self) -> RegionBounds:
        return self._bounds

    def _compute_bounds(self) -> RegionBounds:
        seq_len = int(self._corpus.seq_len)
        corpus_last_start = int(self._corpus.max_window_start())
        # A window starting at `s` reads tokens [s, s + seq_len]. The last
        # admissible start is therefore one full window before the region end,
        # so no probe window ever reads past the region it declares.
        first = max(0, self._token_start)
        last = min(corpus_last_start, self._token_end - seq_len - 1)
        if last < first:
            raise ValueError(
                f"probe region [{self._token_start}, {self._token_end}) holds no "
                f"complete window at seq_len={seq_len}; the corpus admits window "
                f"starts up to {corpus_last_start}"
            )
        return RegionBounds(
            first_start=first,
            last_start=last,
            token_start=self._token_start,
            token_end=self._token_end,
            seq_len=seq_len,
        )

    def batch(self, *, batch_size: int, seed: int) -> "DrawnBatch":
        """One common-random-number batch drawn from inside the region.

        A pure function of `(seed, batch_size, region)`: the same seed returns
        byte-identical windows, which is what makes the base and grown arms
        comparable. The base arm and the candidate arm MUST be called with the
        same seed, and the drop is only meaningful because they are.

        The STARTS come back with the tokens (protocol section 9.7 of the
        pre-registration). They used to be drawn, used and dropped, which left
        a seed as the only record of what was read -- and a seed is a promise
        about a computation, not evidence about data. It stops being sufficient
        the moment the RNG path, the region arithmetic or the corpus file
        changes, and nothing stored would reveal that it had. With the starts
        recorded, an auditor can confirm the two arms actually saw identical
        windows instead of trusting that they did.
        """
        if batch_size < 1:
            raise ValueError(f"batch size must be positive, got {batch_size}")
        rng = np.random.default_rng(int(seed))
        starts = rng.integers(
            self._bounds.first_start,
            self._bounds.last_start + 1,
            size=int(batch_size),
        )
        inputs, targets = self._corpus.batch_from_starts(starts)
        return DrawnBatch(
            inputs=inputs,
            targets=targets,
            starts=tuple(int(value) for value in starts),
            seed=int(seed),
            seq_len=int(self._bounds.seq_len),
        )

    def consumed_fraction(self, *, tokens_consumed: int, corpus_tokens: int) -> float:
        """How much of the corpus pass training has consumed so far.

        Recorded as a covariate on every event row so the residual
        seen-versus-unseen effect stays an explicit variable rather than a
        hidden trend.
        """
        if corpus_tokens <= 0:
            raise ValueError(f"corpus token count must be positive, got {corpus_tokens}")
        return min(1.0, max(0.0, float(tokens_consumed) / float(corpus_tokens)))
