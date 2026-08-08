from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from evolutionai.core.interfaces.evaluator import Evaluator

if TYPE_CHECKING:
    from evolutionai.core.interfaces.corpus import Corpus
    from evolutionai.core.interfaces.model import Network


class _DefaultValCorpus:
    """Fallback val-corpus for ``EvalDriver`` when neither the
    constructor nor the ``evaluate`` call supplied one.

    Returns a deterministic shape-(4, 8) integer tensor pair
    (tokens, targets). The val-loss value is a function of the
    network's forward pass on this input; for the controller's
    e2e we only care about the SHAPE of the loss trajectory
    (constant / plateau), not the exact numeric value.
    """

    def random_batch(self, batch_size: int, rng):
        # LOCAL generator, not torch.manual_seed(0): the global reseed used to reset
        # torch's process-wide RNG on every eval batch, silently perturbing any other
        # torch randomness (dropout, sampling, the train loop's own draws). A local
        # Generator keeps this deterministic batch reproducible without the global
        # side effect.
        gen = torch.Generator().manual_seed(0)
        tokens = torch.randint(0, 64, (batch_size, 8), generator=gen)
        targets = torch.randint(0, 64, (batch_size, 8), generator=gen)
        return tokens, targets


class EvalDriver(Evaluator):
    def __init__(
        self,
        seed: int = 0,
        corpus: Corpus | None = None,
    ) -> None:
        self._seed: int = int(seed)
        self._call_count: int = 0
        self._corpus: Corpus | None = corpus

    def _reset_rng(self, seed: int) -> None:
        self._seed = int(seed)
        self._call_count = 0

    def evaluate(
        self,
        net: Network,
        corpus: Corpus | None = None,
        *,
        steps: int = 1,
    ) -> float:
        was_training = bool(getattr(net, "training", False))
        net.eval()
        try:
            with torch.no_grad():
                # Advance the RNG per call so validation monitors see different
                # batches across calls (CRN invariant #3 is preserved: same seed
                # + same call_count yields the same loss).
                call_seed = self._seed + self._call_count
                rng = np.random.default_rng(call_seed)
                self._call_count += 1
                losses: list[float] = []
                for _ in range(int(steps)):
                    # The constructor's ``corpus`` is the default;
                    # an explicit ``corpus`` arg on ``evaluate`` is
                    # allowed for tests / fixtures. If BOTH are
                    # None, we fall back to a built-in
                    # ``_DefaultValCorpus`` (a deterministic integer
                    # tensor) so the controller's val-loss signal
                    # has a real ``Evaluator.evaluate`` source.
                    active_corpus = (
                        corpus if corpus is not None else self._corpus
                    )
                    if active_corpus is None:
                        from evolutionai.training.evaluator import (
                            _DefaultValCorpus,
                        )
                        active_corpus = _DefaultValCorpus()
                    tokens_np, targets_np = active_corpus.random_batch(4, rng)
                    # Place the eval batch on the net's own device -- the net may
                    # live on CUDA while the corpus yields host arrays; without
                    # this the forward raises a device-mismatch on GPU runs.
                    try:
                        net_device = next(net.parameters()).device
                    except StopIteration:
                        net_device = torch.device("cpu")
                    tokens = torch.as_tensor(tokens_np, dtype=torch.long, device=net_device)
                    targets = torch.as_tensor(targets_np, dtype=torch.long, device=net_device)
                    logits = net(tokens)
                    flat_logits = logits.reshape(-1, logits.size(-1))
                    flat_targets = targets.reshape(-1)
                    loss = torch.nn.functional.cross_entropy(flat_logits, flat_targets)
                    losses.append(float(loss.detach().item()))
            if not losses:
                return 0.0
            return float(sum(losses) / len(losses))
        finally:
            if was_training:
                net.train()
            else:
                net.eval()
