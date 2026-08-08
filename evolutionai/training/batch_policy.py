"""Plan §B1 -- batch policy helpers.

Two layers in this module:

- **Pure math kernel** (``effective_tokens``, ``derive_accum_steps``,
  ``build_batch_plan``): deterministic, no side effects, no imports of
  ``torch`` / CUDA / ``scripts.*``. Safe to call from any layer.
- **Composition-root helper** (``apply_batch_plan``, plan §B1 s.207-222):
  the single sanctioned entry point for propagating a ``BatchPlan`` to
  the four live consumers (``train_loop``, ``train_corpus``,
  ``val_corpus``, ``growth_controller``). Touches instance state but
  performs NO concrete instantiation -- callers (the composition root)
  pass in already-built objects. Partial-rollback semantics on failure
  so a half-applied plan never leaks into the live loop.
"""

from __future__ import annotations

import math
from typing import Any

# Sentinel for "no previous token_batch_fn captured" (distinct from a
# legitimately-bound ``None``), used by ``apply_batch_plan``'s rollback.
_MISSING = object()

from evolutionai.core.types.records import BatchPlan


def effective_tokens(micro_batch: int, accum_steps: int, seq_len: int) -> int:
    """Return ``micro_batch * accum_steps * seq_len``.

    Each input must be a positive integer. ``0`` or negative values
    signal a caller bug (the corpus / schedule / seq-len must be wired
    before this point) and raise ``ValueError`` immediately rather than
    silently returning ``0`` and producing a divide-by-zero in the
    gradient scaler.
    """
    if micro_batch <= 0:
        raise ValueError(
            f"effective_tokens: micro_batch must be positive, got {micro_batch}"
        )
    if accum_steps <= 0:
        raise ValueError(
            f"effective_tokens: accum_steps must be positive, got {accum_steps}"
        )
    if seq_len <= 0:
        raise ValueError(
            f"effective_tokens: seq_len must be positive, got {seq_len}"
        )
    return micro_batch * accum_steps * seq_len


def derive_accum_steps(target_tokens: int, micro_batch: int, seq_len: int) -> int:
    """Return the minimum ``accum_steps >= 1`` such that
    ``micro_batch * accum_steps * seq_len >= target_tokens``.

    Uses ``math.ceil`` so the effective batch never falls below the
    campaign target. When the target is smaller than a single
    micro-batch's tokens, ``accum_steps`` floors to ``1`` (the existing
    step-0 behaviour is preserved: callers passing
    ``target_tokens = batch_size * seq_len`` get the no-accumulation
    shape they had before this plan).
    """
    if target_tokens <= 0:
        raise ValueError(
            f"derive_accum_steps: target_tokens must be positive, got {target_tokens}"
        )
    if micro_batch <= 0:
        raise ValueError(
            f"derive_accum_steps: micro_batch must be positive, got {micro_batch}"
        )
    if seq_len <= 0:
        raise ValueError(
            f"derive_accum_steps: seq_len must be positive, got {seq_len}"
        )
    per_micro = micro_batch * seq_len
    return max(1, math.ceil(target_tokens / per_micro))


def build_batch_plan(
    target_tokens: int, micro_batch: int, seq_len: int
) -> BatchPlan:
    """Resolve a fully-populated ``BatchPlan`` from campaign policy.

    Delegates construction to ``BatchPlan.build`` (value-object layer,
    allowed by the architecture gate ``test_layering.py``). Every
    consumer (``apply_batch_plan``, checkpoint extras, run-state
    pickle, growth hook) reads a complete ``BatchPlan`` and never
    half-populates.
    """
    accum_steps = derive_accum_steps(target_tokens, micro_batch, seq_len)
    return BatchPlan.build(
        target_tokens=target_tokens,
        micro_batch=micro_batch,
        seq_len=seq_len,
        accum_steps=accum_steps,
    )


def apply_batch_plan(
    *,
    plan: BatchPlan,
    train_loop: Any,
    train_corpus: Any,
    val_corpus: Any,
    growth_controller: Any,
) -> BatchPlan:
    """Propagate ``plan`` to the four live consumers in lock-step (plan §B1).

    Single entry point. Order is fixed and meaningful:

      1. ``train_loop.set_accum_steps(plan.accum_steps)`` -- the gradient
         accumulation cadence must be in place before any batch runs.
      2. ``train_corpus.set_batch_size(plan.micro_batch)`` -- the corpus
         that feeds the trainer must match the per-micro-batch count.
      3. ``val_corpus.set_batch_size(plan.micro_batch)`` -- same, but only
         when the val corpus is a distinct object from the train corpus.
      4. ``growth_controller.bind_token_batch_fn(new_closure)`` -- the
         identity-check inside ``GrowthController._identity_check`` must
         see a closure whose batch matches the live corpus, otherwise the
         next grow-commit would raise or silently roll back.

    Partial-rollback on failure: if any consumer raises mid-flight, the
    helper rolls back every update it already applied (by calling the
    same setter with the previously-captured value) so the live state
    matches the pre-call configuration. The exception then propagates to
    the caller.

    Duck-typed: callers must provide objects that expose ``set_accum_steps``
    (``train_loop``), ``set_batch_size`` (corpora), and
    ``bind_token_batch_fn`` (``growth_controller``). The composition root
    is the only sanctioned caller.
    """

    prev_accum = train_loop.accum_steps
    prev_train_size = train_corpus.batch_size
    prev_val_size = val_corpus.batch_size
    # §10.b round-4 QA (B-2): capture the previously-bound token batch
    # closure so the partial rollback is ORDER-INDEPENDENT -- if a future
    # reorder moves bind_token_batch_fn off the last step, a later-step
    # failure still restores the prior closure instead of leaking the new
    # one. ``_MISSING`` keeps the helper duck-typed (fakes without the
    # private field just skip this restore).
    prev_token_batch_fn = getattr(growth_controller, "_token_batch_fn", _MISSING)
    distinct_val = val_corpus is not train_corpus

    try:
        train_loop.set_accum_steps(plan.accum_steps)
        train_corpus.set_batch_size(plan.micro_batch)
        if distinct_val:
            val_corpus.set_batch_size(plan.micro_batch)

        def _token_batch_fn(seed: int):  # pragma: no cover - shape contract
            x, _y = train_corpus.random_batch(
                plan.micro_batch, _default_rng(seed),
            )
            return x

        growth_controller.bind_token_batch_fn(_token_batch_fn)
        # §10.b round-4 QA (Invariant #2): apply_batch_plan OWNS the
        # ``_active_batch_plan`` bookkeeping for an APPLIED plan, so callers
        # do not write it directly after a successful apply. (The pre-apply
        # initial seed is the one justified exception -- it never calls
        # this helper.) Written last, only on the success path.
        growth_controller._active_batch_plan = plan  # noqa: SLF001
    except BaseException:
        if prev_token_batch_fn is not _MISSING:
            try:
                growth_controller.bind_token_batch_fn(prev_token_batch_fn)
            except BaseException:
                pass
        if distinct_val:
            try:
                val_corpus.set_batch_size(prev_val_size)
            except BaseException:
                pass
        try:
            train_corpus.set_batch_size(prev_train_size)
        except BaseException:
            pass
        try:
            train_loop.set_accum_steps(prev_accum)
        except BaseException:
            pass
        raise

    return plan


def _default_rng(seed: int):  # pragma: no cover - tiny shim
    import numpy as np

    return np.random.default_rng(int(seed))


__all__ = [
    "effective_tokens",
    "derive_accum_steps",
    "build_batch_plan",
    "apply_batch_plan",
]
