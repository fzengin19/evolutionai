"""Domain exception hierarchy. Single source of truth for evolutionai errors."""

from __future__ import annotations


class EvolutionAIError(Exception):
    """Root of all evolutionai domain exceptions."""


class ContractViolation(EvolutionAIError):
    """An implementation violated its ABC contract."""


class WiringError(EvolutionAIError):
    """Composition root (wiring.py) failed to assemble the object graph."""


class SnapshotError(EvolutionAIError):
    """Snapshot capture or restore failed (e.g., architecture mismatch)."""


class CheckpointError(EvolutionAIError):
    """Atomic checkpoint write or load failed."""


class IntegrationError(EvolutionAIError):
    """IntegrationStrategy could not commit a mutation cleanly."""


class SelectionError(EvolutionAIError):
    """Selection (gate, scorer, paired-CI) failed to reach a verdict."""


class DataError(EvolutionAIError):
    """Corpus, tokenizer, or batch preparation failure."""


class CorpusError(EvolutionAIError):
    """Raised on corpus-construction or batch-fetch failures."""


class PrefetchError(EvolutionAIError):
    """Raised on prefetcher worker failure or timeout."""


class BucketError(EvolutionAIError):
    """Raised on invalid bucket configuration or unknown bucket names."""


class TokenizerError(EvolutionAIError):
    """Raised on tokenizer load / use failures."""


class RawFileFramingError(TokenizerError):
    """Raised when raw-file byte framing is malformed.

    The raw-file encoding contract wraps an arbitrary byte payload between
    ``<|file_raw|>`` and ``<|/file_raw|>`` sentinel tokens, with only ``<0xNN>``
    byte tokens in the interior. This error fires when a non-byte token
    appears inside a framed region, when a closing sentinel is missing, or
    when the framing tokens themselves are absent.
    """


class TrainingError(EvolutionAIError):
    """TrainLoop fatal error (NaN propagation, divergent loss, etc.)."""


class InsufficientTrainingStepsError(TrainingError):
    """A requested ``TrainLoop.run_segment`` returned fewer steps than asked.

    The strict-success contract for a live or warm training segment is
    ``steps_used == requested_steps``. The ``GrowthControllerImpl`` direct
    pre-detector segment and the ``EngineSM`` warm-step call must both
    honour that contract: a partial segment (most commonly ``steps_used=0``
    after a caught ``RuntimeError`` / CUDA OOM) is an INVALID run, not a
    no-grow round. Without this check the run silently advances the
    state machine and the tournament, fabricates a committed event, and
    reports success against zero real training steps.

    Carries ``requested_steps`` and ``actual_steps`` so a downstream
    counter / log can distinguish "zero-progress OOM" from "partial
    budget exhaustion" without parsing the message.
    """

    def __init__(
        self,
        message: str,
        *,
        requested_steps: int,
        actual_steps: int,
    ) -> None:
        super().__init__(message)
        self.requested_steps = int(requested_steps)
        self.actual_steps = int(actual_steps)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"InsufficientTrainingStepsError(requested={self.requested_steps}, "
            f"actual={self.actual_steps}, message={str(self)!r})"
        )


class ConfigError(EvolutionAIError):
    """Invalid or missing configuration."""


class IndexError(EvolutionAIError):
    """Raised on invalid DataIndex operations (range, dup-mark, missing-file)."""
