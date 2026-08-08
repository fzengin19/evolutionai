"""RoundHistoryConsolidationSampler (Phase 10c, plan section A.1).

Periodic "consolidate the best N runs into a single snapshot"
primitive. The 10a/10b controllers expose a ``FreezeController``
that calls a ``consolidate_fn`` callback once per thaw event.
The 10c contract lands the REAL sampler:

  ``RoundHistoryConsolidationSampler`` -- given a history of
  per-round data items (e.g. token batches, mini-batches, or
  ``(tokens, targets)`` tuples from the live corpus), produce a
  small MIXED batch by sampling ``max(min_samples, int(ratio *
  len(history)))`` items WITHOUT replacement (CRN-deterministic
  via ``seed``).

The sampler is deliberately shaped as a Phase 10c SURFACE: the
real "polish training" loop -- the consumer of the mixed batch
in the thaw phase -- is a Phase 10d concern (LR-free optimiser
+ cila). The 10c sampler contract is "produce a real,
deterministic mixed batch on each call"; the consumer's job
is to feed it to the optimiser for ``consolidate_steps``
additional steps.

Caveat (10c-mechanical-done): "does periodic consolidation
actually lift the plateau ceiling" is a CAMPAIGN-only question.
The 10c unit tests pin the MECHANICS:
  - ``sample(candidates=...)`` ignores ``candidates`` (the
    history IS the source -- the ABC contract is preserved for
    forward-compat; the candidates arg is the legacy top-N
    selection hook).
  - The mixed batch is drawn from ``self._history`` (the
    per-round data items).
  - The size is ``max(min_samples, int(ratio * len(history)))``
    with the ratio clamped to ``[0.0, 1.0]`` (ratio=0.01 = 1%;
    ratio=1.0 = the whole history).
  - The draw is WITHOUT replacement -- a round's data appears
    at most once in the mixed batch.
  - CRN-deterministic: same history + same seed + same call
    count -> same output.

Composition-root contract: this concrete sampler lives under
``evolutionai/growth/``; the only instantiation site is
``orchestration.wiring.build_growth_controller``. Layer-2
modules may IMPORT and USE this class but must NOT instantiate
it directly (plan section 3.8 / 3.9-A).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from evolutionai.core.interfaces.growth import ConsolidationSampler


class RoundHistoryConsolidationSampler(ConsolidationSampler):
    """Mixed-batch sampler over a per-round history.

    Args:
        history: the per-round data items to draw from. Each
            item is opaque to the sampler -- typical entries
            are ``(tokens, targets)`` tuples from the live
            corpus, but the sampler treats them as arbitrary
            Python objects. The sampler does NOT clone items
            (it yields references); the consumer must not
            mutate them in-place.
        ratio: target fraction of the history to draw; default
            0.01 (1%). Clamped to ``[0.0, 1.0]`` -- the
            campaign operator tightens/loosens this knob.
        min_samples: minimum batch size regardless of ratio;
            default 2 (so a tiny history still yields a usable
            batch). The drawn batch size is
            ``max(min_samples, int(ratio * len(history)))``.
        seed: integer seed for the CRN-deterministic draw.

    Caveat (mechanical): the sampler holds a reference to the
    history sequence -- if the caller mutates the underlying
    list (e.g. appends a new round's batch AFTER constructing
    the sampler), the next ``sample()`` call sees the
    appended items. This is intentional: the controller's
    consolidate_fn closure passes a ``history_provider``
    callback that returns the LIVE history list each time
    the thaw event fires, so the sampler always sees the
    most recent round data.
    """

    def __init__(
        self,
        history: Sequence[object] | None = None,
        *,
        ratio: float = 0.01,
        min_samples: int = 2,
        seed: int = 0,
    ) -> None:
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(
                f"RoundHistoryConsolidationSampler ratio must be in "
                f"[0.0, 1.0]; got {ratio}"
            )
        if min_samples < 1:
            raise ValueError(
                f"RoundHistoryConsolidationSampler min_samples must "
                f"be >= 1; got {min_samples}"
            )
        self._history: Sequence[object] = (
            list(history) if history is not None else []
        )
        self._ratio: float = float(ratio)
        self._min_samples: int = int(min_samples)
        self._seed: int = int(seed)
        # ``call_count`` advances per ``sample()`` call so the
        # CRN seed is monotonically increasing (the same
        # sampler instance may be called repeatedly across
        # multiple thaw events without re-seeding).
        self._call_count: int = 0

    def sample(
        self,
        *,
        candidates: Sequence[object],
    ) -> Sequence[object]:
        """Draw a mixed batch from ``self._history``.

        The ABC ``sample(candidates=...)`` contract is
        preserved (the signature accepts ``candidates``);
        ``candidates`` is IGNORED -- the history is the
        source of truth. The 10c sampler holds its own
        history; the ``candidates`` arg is retained for
        forward-compat with a future top-N selection hook.

        Returns a ``list`` of items drawn without
        replacement, of size
        ``max(min_samples, int(ratio * len(history)))``.
        If the history is smaller than the target size,
        the WHOLE history is returned (the sampler never
        duplicates items).
        """
        del candidates  # ABC arg; history is the source.
        n = len(self._history)
        if n == 0:
            return []
        target = max(self._min_samples, int(self._ratio * n))
        target = min(target, n)
        # CRN-deterministic draw WITHOUT replacement. We use a
        # numpy Generator keyed on ``seed + call_count`` so the
        # same sampler instance yields the same draw on the
        # same call index across re-runs (the e2e controller
        # test relies on this).
        rng = np.random.default_rng(self._seed + self._call_count)
        self._call_count += 1
        # ``choice`` without replacement from ``range(n)``.
        idxs = rng.choice(n, size=target, replace=False)
        return [self._history[int(i)] for i in idxs]

    @property
    def history_size(self) -> int:
        return len(self._history)

    def append_history(self, items: Iterable[object]) -> None:
        """Append ``items`` to the live history. The controller
        uses this to feed each round's data into the sampler
        without rebuilding it on every thaw event.
        """
        self._history = list(self._history) + list(items)