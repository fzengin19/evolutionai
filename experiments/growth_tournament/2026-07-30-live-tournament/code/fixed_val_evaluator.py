"""A deterministic ``Evaluator`` backed by the base phase's fixed val stream.

`[G8 2026-08-02]` The growth phase's default validation source
(``EvalDriver``) draws **4 random windows per call** and advances its
RNG on every call, so two consecutive evaluations score DIFFERENT text.
Three consumers read that number:

* the regression rollback gate (``post_val > pre_val`` -- decides
  whether a docked lego survives),
* the saturation detector (decides when to grow),
* the driver's observed predicate (the run's ``natural`` / ``backstop``
  tagging).

Measured against the real dev corpus on the scale_5 checkpoint:

======================================  ==========
raw per-window loss spread              0.5135
sigma of one 4-window random evaluation 0.2321
paired per-window spread of a REAL change 0.0083
======================================  ==========

Two separate effects, and the big one is not the size:

1. **Scoring the same windows** (pairing) removes the intrinsic
   difficulty of the text, which is what makes windows differ. Worth
   ~62x on its own (0.5135 -> 0.0083).
2. **Averaging more windows** only helps as ``1/sqrt(n)``: at the base
   phase's 320-window stream the uncertainty of a measured change is
   +/- 0.0005, and a 1024-window stream would only take it to
   +/- 0.0003 -- a difference that changes no decision here, since the
   real change between two consecutive base checkpoints was +0.0030.

So this adapter reuses the base phase's ``FixedValStream`` verbatim
rather than inventing a wider one: the SAME windows the base run
scored, restored from the base checkpoint's own ``extra["val_stream"]``
definition. The growth phase's val curve then continues the base
phase's curve on one ruler -- the validation-side counterpart of
inheriting ``sampler_state`` for the training stream.

``steps`` is deliberately IGNORED: the evaluation set is the stream's
definition, not a per-call batch count. Averaging "more steps" of a
fixed stream would just re-score the same windows.
"""
from __future__ import annotations

from typing import Any

from evolutionai.core.interfaces.evaluator import Evaluator


class FixedValStreamEvaluator(Evaluator):
    """``Evaluator`` over a ``FixedValStream`` -- same windows every call.

    Two back-to-back calls on an unchanged net return the SAME number,
    bit for bit. That is the whole contract, and
    ``is_deterministic_evaluator`` below is what the driver checks
    before it agrees to start a run.
    """

    def __init__(
        self,
        stream: Any,
        *,
        loss_fn: Any,
        device: str,
        autocast_dtype: Any = None,
        perf_fast: bool = False,
    ) -> None:
        self._stream = stream
        self._loss_fn = loss_fn
        self._device = str(device)
        self._autocast_dtype = autocast_dtype
        self._perf_fast = bool(perf_fast)
        self._call_count = 0

    @property
    def stream(self) -> Any:
        return self._stream

    @property
    def call_count(self) -> int:
        return self._call_count

    def window_count(self) -> int:
        """Total windows scored per evaluation (n_batches x batch_size)."""
        payload = self._stream.payload()
        return int(payload["n_batches"]) * int(payload["batch_size"])

    def evaluate(
        self,
        net: Any,
        corpus: Any = None,
        *,
        steps: int = 1,
    ) -> float:
        """Token-weighted loss over the fixed windows.

        ``corpus`` and ``steps`` are accepted for the ``Evaluator``
        contract and deliberately unused: the stream already names the
        exact windows, and re-running it ``steps`` times would return
        the identical number.
        """
        self._call_count += 1
        return float(
            self._stream.evaluate(
                net,
                loss_fn=self._loss_fn,
                device=self._device,
                autocast_dtype=self._autocast_dtype,
                perf_fast=self._perf_fast,
            )
        )


def is_deterministic_evaluator(evaluator: Any) -> bool:
    """Whether ``evaluator`` scores the same text on every call.

    A run whose rollback gate and growth trigger read a re-sampled
    signal produces random verdicts, so the driver refuses to start on
    one. This is a TYPE check on purpose: probing an unknown evaluator
    by calling it twice would need a live net, and a false 'looks
    stable' from two lucky draws is exactly the failure being guarded
    against.
    """
    return isinstance(evaluator, FixedValStreamEvaluator)


def build_fixed_val_evaluator(
    val_corpus: Any,
    base_spec: Any,
    *,
    inherited_payload: dict | None = None,
    device: str = "cuda",
) -> FixedValStreamEvaluator:
    """Build the growth phase's evaluator, inheriting the base's stream.

    ``inherited_payload`` is the base checkpoint's
    ``extra["val_stream"]``. When present the SAME windows the base run
    scored are restored, so the growth phase's val curve continues the
    base phase's on one ruler. When absent (a fresh run with no base
    checkpoint, or a test fixture) an equivalent stream is created from
    the base spec's own val geometry -- the same constants
    ``train_base.py`` would have used, never an ad-hoc size.
    """
    import torch

    from evolutionai.training.fixed_val_stream import FixedValStream
    from evolutionai.training.losses import CrossEntropyLoss

    if inherited_payload is not None:
        stream = FixedValStream.from_payload(val_corpus, inherited_payload)
    else:
        stream = FixedValStream.create(
            val_corpus,
            n_batches=int(base_spec.val_batches),
            batch_size=int(base_spec.val_batch_size),
            seed=int(base_spec.val_stream_seed),
        )
    return FixedValStreamEvaluator(
        stream,
        loss_fn=CrossEntropyLoss(),
        device=device,
        autocast_dtype=torch.bfloat16 if str(device).startswith("cuda") else None,
        perf_fast=bool(base_spec.perf_fast),
    )
