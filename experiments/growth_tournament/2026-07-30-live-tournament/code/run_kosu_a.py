"""Kosu A run driver -- Lego progressive-growth end-to-end.

This module is the SINGLE entrypoint for the Kosu A run (RUN_SPEC.md).
It trains a Lego-composed base from scratch, then grows it through the
canonical deterministic Lego sequence, recording per-event data throughout.

Composition with the engine:
  - Base phase: ``train_base.main(argv, spec=RUN_A_BASE_SPEC)`` -- the
    frozen seam at ``scripts/train_base.py:288`` accepts the injected
    spec; the strict param guard at line 333 ensures the built
    network matches ``RUN_A_BASE_SPEC.expected_param_count``.
  - Growth phase: ``evolutionai.orchestration.wiring.build_graph`` with
    an injected curated ``LegoRecipe`` and an injected ``ObservedPredicate``
    (a non-gating ``SlopeSaturationDetector`` subclass that records its
    verdict on every eval). The production recipe never runs a live
    tournament or predictor.
  - Resume: replay recorded ``LegoSpec`` values from the event log,
    cross-check the reconstructed network's architecture fingerprint and
    parameter count against the checkpoint, then continue the same curated
    sequence.

This module writes to ``<run_dir>/results/`` and leaves everything
else in the engine untouched. Engine changes are LIMITED to the edits
permitted in RUN_SPEC.md §4.0:
  1. ``build_graph`` accepts ``recipe=...`` and
     ``build_growth_controller`` accepts ``LegoRecipe | None``
     (R1-FIX-1) -- the seam that injects the curated recipe and
     ``RecordedReplayLegoRecipe`` (resume).
  2. ``build_graph`` accepts ``net=...`` (R16-FIX-1) -- the seam that
     injects the network the base phase actually trained. Without it
     the wiring builds its own net from ``config["model"]``, which
     cannot express a hybrid base.
Both default to ``None`` and preserve the prior behaviour exactly.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

# ---------------------------------------------------------------------------
# Path bootstrap: the experiment code dir is importable as a flat module
# (it has hyphen-ancestors under experiments/). The repo root is also
# needed for the ``evolutionai`` package and ``scripts/``.
# ---------------------------------------------------------------------------
_THIS = Path(__file__).resolve().parent
_REPO = _THIS.parents[3]
for _p in (str(_REPO), str(_THIS), str(_THIS.parents[2] / "growth_surrogate" / "2026-07-06-probe-discrimination" / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Engine seams imported here. The driver does NOT re-implement step
# loops; it drives the engine through its documented seams.
# ---------------------------------------------------------------------------
from relative_slowdown_detector import (  # noqa: E402
    DEFAULT_GRAD_CV_MAX,
    GateAwareNaturalTrigger,
    NaturalOrBackstopTrigger,
    RelativeSlowdownDetector,
    grad_balance,
    grad_balance_cv,
)
from round_logger import RoundLogger  # noqa: E402
from recorder import _json_safe  # noqa: E402

from fixed_val_evaluator import (  # noqa: E402
    build_fixed_val_evaluator,
    is_deterministic_evaluator,
)

from evolutionai.config.base_run import BaseRunSpec  # noqa: E402
from evolutionai.core.errors import (  # noqa: E402
    InsufficientTrainingStepsError,
    WiringError,
)
from evolutionai.core.interfaces.lego import LegoSpec  # noqa: E402
from evolutionai.core.interfaces.lego_recipe import LegoRecipe  # noqa: E402
from evolutionai.growth.saturation_detector import (  # noqa: E402
    SlopeSaturationDetector,
)
from evolutionai.growth.snapshot import StateStoreImpl  # noqa: E402
from evolutionai.growth.trainable_window import (  # noqa: E402
    apply_trainable_window,
)
from evolutionai.model.wrappers.masked_block import MaskedBlock  # noqa: E402


# ---------------------------------------------------------------------------
# RUN_A_SPEC: the single frozen, deliberate-commit-only spec for the
# Kosu A run. Every parameter here is a deliberate design choice; the
# CLI exposes only --run-dir (No Knob Creep, CLAUDE.md §2.4).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _KosuASpec:
    """Frozen spec for the Kosu A end-to-end growth run.

    All numerical defaults are the values the SPEC commits to
    (RUN_SPEC.md §4.7). A test that needs a smaller configuration
    (``tests/test_run_kosu_a.py``) calls ``run(..., spec=TINY_SPEC)``
    to drive the SAME code path with a tiny CPU-sized config.
    """

    # ---- base architecture (RUN_SPEC.md §4.7) ----
    # `[SCALE 2026-08-03]` When set, the base architecture is RESOLVED
    # from the project's numeric scale dial instead of being hand-derived
    # here, and the base is COMPOSED OF Lego blocks -- the same unit the
    # tournament docks. ``None`` keeps the historical hand-derived
    # 10-layer plain stack, so every existing test path is unchanged.
    #
    # Why: ``build_run_a_base_spec`` used to re-derive dim/heads/rank by
    # hand and pin ``base_expected_param_count`` to a literal, while
    # ``resolve_scale`` already resolves-and-COUNTS an architecture for
    # any scale. Two sizing systems in one repo is how the 2026-08-03 run
    # ended up with a base that did not fit its own growth phase.
    # `[HOTFIX 2026-08-03]` The PRODUCTION entry is now scale 4, with two
    # Lego blocks and eight inner layers -- the geometry
    # ``experiments/growth_surrogate/2026-07-06-probe-discrimination``
    # measured end-to-end. The previous ``None``-default left production
    # on the hand-derived 10-layer plain stack, which is incompatible with
    # the Lego-composed growth phase and the tournament's variable-depth
    # winners. Tests pin these fields to a CPU-safe seam (see the
    # ``base_device`` / ``base_autofit`` note below) so the production
    # values stay frozen and the test path drives the SAME code.
    base_scale: float | None = 4.0
    base_n_legos: int = 2
    base_inner_layers: int = 8
    base_n_layers: int = 10
    base_tokens_target: int = 150_000_000  # short budget; goal is observation
    base_phase_ceiling_seconds: float = 4 * 3600.0  # 4 h
    # This is the production growth-envelope cap, not a second batch
    # policy. Autofit still measures the real model, but tournament probes
    # temporarily hold the base plus a candidate Lego, so the base-only
    # fill point is not a safe upper bound. The host RTX 5060 Ti measured
    # 128 as base-only fit but OOM at the largest candidate probe; 64 with
    # accum=2 preserves the 32,768-token effective batch. ``None`` keeps
    # the frozen fill point for the tiny/plain test path.
    base_micro_batch: int | None = 64
    base_seq_len: int = 256
    # `[HOTFIX 2026-08-03]` Narrow internal test seam on the base
    # build: ``base_device`` and ``base_autofit`` exist ONLY so the
    # CPU test path can pin ``base_device="cpu", base_autofit=False``
    # without pretending to probe GPU VRAM or using fake
    # measurements. Production is frozen at the values below; the
    # CLI does NOT expose either field, and adding a broad CLI knob
    # is forbidden (No Knob Creep, CLAUDE.md §2.4). The returned
    # ``BaseRunSpec`` remains the owning object for the autofit
    # knobs (``autofit_target_vram_gb``, ``autofit_micro_batch_high``,
    # ``micro_batch``, ``accum_steps``).
    base_device: str = "cuda"
    base_autofit: bool = True
    # Legacy plain-stack defaults retained for the non-scale test seam.
    # Production is on the Lego-composed scale-4 base --
    # ``expected_param_count`` is measured FROM THE BUILT NETWORK by
    # ``build_scaled_lego_base_spec`` and propagated here. The tiny test
    # path overrides this with the BUILT tiny count.
    base_expected_param_count: int = 38_448_255

    # ---- growth (RUN_SPEC.md §4.7) ----
    growth_events: int = 7
    # The canonical first run uses a fixed, pre-registered Lego order.
    # Selection by predictor or live tournament is a later research arm;
    # it must not be able to change the mechanical growth proof here.
    curated_lego_cycle: tuple[str, ...] = ("cold", "warm")
    # `[G6 2026-08-02]` ``tokens_between_events`` USED to live here. It
    # was declared and never read -- and the design it encoded (a fixed
    # token budget between growth events) is the one the user
    # explicitly rejected: growth is triggered by loss drop + gradient
    # flow, not by a token counter. Wiring it would have been wrong;
    # leaving it declared made a reader believe the cadence was
    # configured. Deleted rather than wired.
    growth_interval_seconds: float = 2.5 * 3600.0  # 2.5 h per event
    total_ceiling_seconds: float = 24.0 * 3600.0  # 24 h total

    # ---- later research arm: live tournament (not used by canonical run) ----
    # These fields remain only for the separately testable tournament lane.
    # Production Scale 4 never reads them.
    tournament_rung_plan: tuple[tuple[int, int], ...] = ((50, 50), (10, 125), (3, 400))
    tournament_budget_seconds: float = 30 * 60.0  # 30 min/event hard cap
    tournament_candidate_seed: int = 0
    tournament_candidate_pool_size: int = 50

    # ---- base optimizer / data knobs ----
    base_lr: float = 0.01
    base_warmup_steps: int = 200
    base_seed: int = 42

    # ---- observed-predicate (non-gating) ----
    # Calibrated to a token-window the spec considers "would have
    # fired by 1.57B tokens" -- past the Kosu A budget. The
    # observed predicate is non-gating: it may annotate an event, but it
    # cannot add capacity or force a production growth decision.
    observed_window_tokens: int = 200_000_000
    observed_sma_threshold: float = 0.003

    # ---- driver tunables (test-only overrides) ----
    checkpoint_dir_name: str = "checkpoints"
    event_log_name: str = "event_log.jsonl"
    run_state_name: str = "run_state.pt"
    base_ckpt_name: str = "base_closing.pt"
    # ---- intermediate debug checkpointing (round-loop, opt-in) ----
    # 0 (default) disables periodic mid-round checkpointing entirely --
    # byte-identical to today's behavior. N > 0 saves a resumable
    # checkpoint every N rounds via _on_round_end, REGARDLESS of outcome
    # (no-grow rounds included), reusing save_run_state's exact writer.
    # Deliberately NOT a rotation/keep_last pair -- see the SPEC's §2 for
    # why periodic-checkpoint deletion is unsafe under the current
    # hash-chained manifest. Pick N so the expected checkpoint COUNT for
    # a bounded debug run stays small; a scale_1 checkpoint (net + SF-
    # NorMuon optimizer state: m/v/x/z per tracked param) is roughly
    # 150-200 MB, so N=10 over a ~200-round stuck-gate window is ~20
    # checkpoints, ~3-4 GB -- acceptable for a background debug run.
    debug_ckpt_round_interval: int = 0

    # ---- eval cadence (controller side) ----
    # `[G4-FIX 2026-08-02]` This was 1: the controller trained ONE
    # step per round, and since the old detector fired every round the
    # whole run amounted to 7 training steps. It is now the LOOK
    # CADENCE -- how often the trigger gets to see a fresh validation
    # point -- not a budget between events; the trigger decides when to
    # grow. 50 is chosen from cost: one evaluation is 320 windows
    # forward-only against 50 x 128 windows forward+backward, so the
    # measurement overhead is ~1.7% of the round. At the production
    # geometry a round consumes 50 x 128 x 256 = 1.64M tokens, roughly
    # 20x finer than the base phase's 32.8M-token eval cadence, which
    # is what gives the trigger enough points to see a trend.
    train_steps_per_round: int = 50
    # `[G6/G8 2026-08-02]` ``val_steps_per_eval`` USED to live here.
    # Declared, never read -- and wiring it would not have helped: the
    # engine hardcodes ``val_steps=1`` inside ``build_graph``
    # (``wiring.py:533``), and the evaluation set is now the injected
    # fixed stream's own definition, so a per-call step count has
    # nothing left to mean. Re-running a fixed stream N times returns
    # the identical number. Deleted rather than wired.
    seed: int = 0
    # `[G4/G6-FIX 2026-08-02]` Now WIRED as the controller's
    # ``max_rounds`` (it was declared and never read). 32 was sized for
    # the old "1 round == 1 event" world; under a saturation trigger a
    # round is a look, so a segment spans hundreds of rounds. Derived
    # rather than guessed: the 24 h ceiling at the measured ~106k tok/s
    # is ~9.2B tokens, and a round consumes 1.64M, so no real run
    # exceeds ~5,600 rounds. 20,000 is comfortably above that while
    # still stopping a runaway loop. The REAL limit is the time
    # ceiling; this is only a backstop against an infinite loop.
    max_rounds_cap: int = 20_000

    # ---- regression rollback (RUN_SPEC.md §4.55) ----
    # §4.55 USER DECISION: regression rollback stays ENABLED. The
    # driver's intent reaches the engine via the config dict (the
    # dict.get() default that previously hid the driver's intent is
    # now explicit). Tests override these to force a specific
    # outcome for R13 (commit) / R14 (rollback).
    regression_rollback_enabled: bool = True
    # `[G8-FIX 2026-08-02]` This was 0.0 -- roll back on ANY measured
    # increase. That is indefensible on a re-sampled signal (it was a
    # coin flip) and still wrong on a deterministic one: a
    # function-preserving dock is expected to land at post == pre, so a
    # zero margin turns the unavoidable uncertainty of the val estimate
    # into a rejection. The margin is DERIVED, not chosen: scoring two
    # consecutive base checkpoints on the same 4,096 windows gave a
    # per-window spread of the CHANGE of 0.0083, so a 320-window fixed
    # stream measures a change to +/- 0.0005 (0.0083/sqrt(320)). 0.002
    # is ~4x that -- a regression has to exceed what the val set itself
    # could produce before a lego is thrown away. For reference the
    # real change between those two checkpoints (109M tokens apart) was
    # 0.0030, so a genuinely harmful lego stays far above the margin.
    # The engine's own documented default is 0.05, which is 25x looser
    # than this; the gate stays STRICT, it just stops rejecting noise.
    regression_margin: float = 0.002
    val_regression_eps: float = 1.0


# RUN_A_SPEC is the SINGLE production instance. Tests use TINY_SPEC.
RUN_A_SPEC = _KosuASpec()

# TINY_SPEC: a CPU-sized config the test suite drives end-to-end.
# 2 base layers, 2 growth events, 2 candidates x 2 probe steps, real
# growth-controller flow. Every assertion in test_run_kosu_a.py runs
# against this spec on CPU. The small dim/heads/vocab are chosen to
# keep the network at <30K params so the test suite runs in <2s
# per test on a developer laptop.
TINY_SPEC = dataclasses.replace(
    RUN_A_SPEC,
    # Explicit CPU test seam: this configuration must never probe CUDA or
    # pretend that a CPU result is VRAM evidence. Production remains frozen
    # in RUN_A_SPEC at base_device="cuda", base_autofit=True.
    # Keep the tiny architecture on the legacy plain-stack branch. The
    # scale-resolved production base intentionally enables the fused Liger
    # loss path, which requires the CUDA/Triton runtime; the tiny CPU seam
    # must exercise eager PyTorch loss and the same driver state machine.
    base_scale=None,
    base_device="cpu",
    base_autofit=False,
    base_n_layers=2,
    base_tokens_target=64,
    base_phase_ceiling_seconds=60.0,
    base_micro_batch=2,
    base_seq_len=4,
    base_expected_param_count=None,  # set by _resolve_base_spec after build
    growth_events=2,
    # The tiny spec drives the growth flow end to end on CPU, so the
    # BACKSTOP is set to fire immediately: every round grows, which is
    # the behaviour the flow tests were written against. The natural
    # rule is exercised directly by its own unit tests, where a curve
    # can be handed to it instead of waiting for one to develop.
    growth_interval_seconds=0.0,
    total_ceiling_seconds=120.0,
    tournament_rung_plan=((2, 1), (1, 1)),
    tournament_budget_seconds=15.0,
    tournament_candidate_pool_size=2,
    base_lr=1e-3,
    base_warmup_steps=0,
    base_seed=7,
    observed_window_tokens=8,
    observed_sma_threshold=1.0,
    train_steps_per_round=1,
    max_rounds_cap=4,
)


# ---------------------------------------------------------------------------
# RUN_A_BASE_SPEC: the BaseRunSpec used by the base-phase launcher.
#
# The scale-resolved production base is a two-Lego, eight-inner-layer
# composition. The strict param guard at ``scripts/train_base.py:333``
# enforces the built count: a net with a different param count fails loud.
#
# For the TINY_SPEC the test path builds a fresh BaseRunSpec with the
# small dimensions; the driver resolves the expected_param_count
# AFTER building the network (the spec only knows the architecture
# by construction, not the exact built count -- it is a frozen
# forward-compat invariant, the test asserts the BUILT count).
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# `[G1-FIX 2026-08-02]` Real training data for the growth phase.
# ---------------------------------------------------------------------------
# The growth phase used to build ``_TinyMemCorpus`` UNCONDITIONALLY -- an
# in-memory source whose ``x`` and ``y`` are INDEPENDENT random integers,
# i.e. input and target carry no relationship at all. Every growth step,
# every tournament candidate and every regression-gate val loss was
# therefore computed on pure noise, and the tournament ranked its 50
# candidates by how well they fit that noise. ``MemmapCorpus`` was
# imported and never used.
#
# USER DECISION (2026-08-02): "asla sabit token limiti ozel parca
# olmicak hazir data bin den sirayla alinacak surekli" -- no fixed token
# slice, no special piece: read sequentially and continuously from the
# existing data.bin. So the growth phase continues the SAME shuffled
# single pass the base phase was walking, from where it left off.
DATA_DIR = Path("data")
TRAIN_BIN_NAME = "data.bin"
DEV_BIN_NAME = "dev.bin"


def build_production_corpora(base_spec: "BaseRunSpec") -> tuple[Any, Any]:
    """Build the REAL train/val corpora, mirroring the base phase.

    Train is a ``ShuffledSinglePassCorpus`` over ``data/data.bin`` --
    the same class and the same file ``train_base.py:355-357`` uses, so
    the growth phase can resume the base phase's sampler position and
    keep reading sequentially. Val is a ``MemmapCorpus`` over
    ``data/dev.bin`` (i.i.d. draws, as validation wants).

    ``seq_len`` / ``batch_size`` come from the base spec so the growth
    phase consumes tokens at exactly the base phase's rate.
    """
    from evolutionai.data.corpus import MemmapCorpus, ShuffledSinglePassCorpus

    train = ShuffledSinglePassCorpus(
        DATA_DIR / TRAIN_BIN_NAME,
        vocab_size=int(base_spec.vocab_size),
        seed=int(base_spec.torch_seed),
    )
    train.set_seq_len(int(base_spec.seq_len))
    train.batch_size = int(base_spec.micro_batch)
    val = MemmapCorpus(DATA_DIR / DEV_BIN_NAME, vocab_size=int(base_spec.vocab_size))
    val.set_seq_len(int(base_spec.seq_len))
    val.batch_size = int(base_spec.micro_batch)
    return train, val


def build_probe_corpus(base_spec: "BaseRunSpec") -> Any:
    """A SEPARATE corpus handle for the tournament probe.

    ``SharedCRNSource.from_corpus`` draws real batches
    (``crn_source.py:110``) and its docstring promises it "does not
    advance the TrainLoop sampler". That holds for ``MemmapCorpus``
    (stateless draws) but NOT for ``ShuffledSinglePassCorpus``, whose
    ``random_batch`` advances ``self._cursor`` (``corpus.py:191``).
    Sharing one handle would let 50 candidates per event eat windows
    out of the training stream.

    So the probe gets its own file-backed handle. It sees REAL data --
    which is the whole point of G1 -- while the training stream keeps
    its own position.
    """
    from evolutionai.data.corpus import MemmapCorpus

    probe = MemmapCorpus(
        DATA_DIR / TRAIN_BIN_NAME, vocab_size=int(base_spec.vocab_size)
    )
    probe.set_seq_len(int(base_spec.seq_len))
    probe.batch_size = int(base_spec.micro_batch)
    return probe


def assert_real_corpus(corpus: Any, *, role: str) -> None:
    """Refuse to run on a synthetic corpus.

    The G1 defect was silent: the driver built a fake source and every
    downstream number looked plausible. This is the third silent-default
    failure in this driver (config drift, skipped checkpoint restore),
    so the corpus is now checked rather than assumed.
    """
    from evolutionai.data.corpus import MemmapCorpus

    if not isinstance(corpus, MemmapCorpus):
        raise RuntimeError(
            f"KosuADriver: the {role} corpus is "
            f"{type(corpus).__name__}, not a file-backed corpus. A "
            f"production run must read the real corpus under "
            f"{DATA_DIR}/; an in-memory source makes every loss, every "
            f"tournament ranking and every regression-gate decision "
            f"meaningless. Inject a corpus_factory only from tests."
        )


def resolve_base_micro_batch(spec: "_KosuASpec") -> int:
    """The ONE place that resolves the base micro-batch.

    ``spec.base_micro_batch is None`` means "use the frozen
    ``BaseRunSpec`` fill point". Production pins a lower growth-envelope
    cap here after the host CUDA canary; the scale builder still performs
    the real autofit measurement before this resolved value is propagated.
    Only the tiny CPU test path pins its own value.

    `[G7-FIX 2026-08-02]` This lived inline in two places with different
    rules; the observed predicate read ``spec.base_micro_batch`` raw and
    crashed on ``None``. One resolver, two callers.
    """
    from evolutionai.config.base_run import BaseRunSpec

    if spec.base_micro_batch is None:
        return int(BaseRunSpec().micro_batch)
    return int(spec.base_micro_batch)


def resolve_base_tokens_per_step(spec: "_KosuASpec") -> int:
    """Tokens consumed per optimiser step, matching the base phase.

    ``train_base.py:415`` computes ``micro_batch * accum_steps *
    seq_len``. The observed predicate previously omitted
    ``accum_steps``, so its token window was scaled wrong whenever
    accumulation was in play.
    """
    if spec.base_scale is not None:
        from scale_profile import anchor_for_scale

        anchor = anchor_for_scale(float(spec.base_scale))
        if anchor is not None:
            _lr, anchor_mb, anchor_accum, anchor_seq = anchor
            return max(1, int(anchor_mb) * int(anchor_accum) * int(anchor_seq))
        from evolutionai.config.base_run import BaseRunSpec

        frozen = BaseRunSpec()
        return max(
            1,
            int(frozen.micro_batch)
            * int(frozen.accum_steps)
            * int(spec.base_seq_len),
        )
    from evolutionai.config.base_run import BaseRunSpec

    accum = int(BaseRunSpec().accum_steps)
    return max(1, resolve_base_micro_batch(spec) * accum * int(spec.base_seq_len))


def build_run_a_base_spec(spec: _KosuASpec) -> BaseRunSpec:
    """Build the BaseRunSpec for the base phase of a run.

    The returned spec uses the GENESIS hybrid block list at
    ``spec.base_n_layers`` depth when ``spec.base_scale is None``
    (the legacy plain-stack path) or the Lego-composed, scale-resolved
    base via :func:`scaled_lego_base.build_scaled_lego_base_spec`
    otherwise. The ``expected_param_count`` is set to
    ``spec.base_expected_param_count`` when the caller provided one
    (production); the test path passes ``None`` and the driver fills
    it in from the BUILT network (so the strict guard at
    ``train_base.py:333`` passes by construction).

    For the tiny test path, the spec carries tiny dim/heads/vocab
    so the BUILT network stays under 30K params. Production uses
    the scale-4 Lego-composed values resolved by the frozen production
    ``RUN_A_SPEC``.

    `[HOTFIX 2026-08-03]` ``spec.base_device`` and ``spec.base_autofit``
    are the narrow internal test seam: production is frozen at
    ``base_device="cuda", base_autofit=True``, and the seam lets CPU
    tests pin ``base_device="cpu", base_autofit=False`` to skip the
    CUDA-only autofit branch. The returned ``BaseRunSpec`` remains the
    owning object for ``micro_batch`` / ``accum_steps`` /
    ``autofit_target_vram_gb`` / ``autofit_micro_batch_high``.

    CUDA/autofit failures raised by the lower-level
    :func:`build_scaled_lego_base_spec` are wrapped as
    :class:`evolutionai.core.errors.WiringError` here at the
    experiment-lane caller -- ``wiring.py`` is consumed downstream
    and does not import the experiment lane.
    """
    # `[SCALE 2026-08-03]` Scale-resolved, Lego-composed path. Delegates
    # to the module that wires resolve_scale + base_lego_specs + autofit,
    # so this driver stops being a SECOND sizing system. The returned
    # spec already carries: the resolved arch, ``expected_param_count``
    # measured from the BUILT network, the training budget, the autofit
    # batch plan (effective batch held constant), and the LR rescaled to
    # that plan. Nothing below needs to re-derive any of it.
    if spec.base_scale is not None:
        from evolutionai.core.errors import WiringError
        from scaled_lego_base import build_scaled_lego_base_spec

        try:
            _profile, scaled, _plan = build_scaled_lego_base_spec(
                float(spec.base_scale),
                n_legos=int(spec.base_n_legos),
                inner_layers=int(spec.base_inner_layers),
                device=str(spec.base_device),
                autofit=bool(spec.base_autofit),
                target_vram_gb=(
                    float(BaseRunSpec().autofit_target_vram_gb)
                    if bool(spec.base_autofit)
                    else None
                ),
                micro_batch_high=(
                    min(
                        int(BaseRunSpec().autofit_micro_batch_high),
                        int(spec.base_micro_batch),
                    )
                    if bool(spec.base_autofit)
                    and spec.base_micro_batch is not None
                    else int(BaseRunSpec().autofit_micro_batch_high)
                    if bool(spec.base_autofit)
                    else None
                ),
            )
        except (RuntimeError, ValueError) as exc:
            # The scale builder raises RuntimeError on missing CUDA /
            # unfit configurations (including CUDA OOM), or ValueError
            # for an invalid scale/configuration. Wrap those expected
            # production-readiness failures as the
            # single ``WiringError`` contract the production caller
            # (``KosuADriver.run``) catches -- this layer is the
            # boundary that decides "production is ready" vs "abort",
            # and the bare RuntimeError would otherwise masquerade as
            # a generic exception.
            raise WiringError(
                f"build_run_a_base_spec: scale {spec.base_scale!r} on "
                f"device={spec.base_device!r}, autofit={spec.base_autofit!r} "
                f"failed to resolve a usable base spec ({exc!r}). "
                "A production run requires CUDA + autofit; the CPU "
                "test seam is base_device='cpu', base_autofit=False."
            ) from exc
        return dataclasses.replace(
            scaled,
            target_tokens=int(spec.base_tokens_target),
            # Same DELIBERATE base-side saturation disable as the plain
            # path below: the frozen rule needs 8B tokens and Kosu A's
            # base budget is far smaller, so the rule cannot fire and
            # would only add a dead branch. The base phase ends at
            # ``target_tokens`` by design.
            min_tokens_before_freeze=0,
            saturation_window_tokens=max(1, int(spec.base_tokens_target // 2)),
            saturation_improvement=1.0,
            warmup_steps=int(spec.base_warmup_steps),
            torch_seed=int(spec.base_seed),
        )

    base = BaseRunSpec()  # frozen defaults used by the plain-stack seam
    # The depth used by the plain-stack seam (legacy production default,
    # tiny test override). The scale path resolves its own Lego depth.
    n_layers = int(spec.base_n_layers)
    # Compute the per-layer block list at the right depth. The default
    # spec builds ``genesis_hybrid_block_specs(16)``; we re-derive at
    # the Kosu A depth. The driver is the SOLE place that knows the
    # Kosu A depth (RUN_SPEC.md §4.7).
    from evolutionai.config.growth import genesis_hybrid_block_specs

    block_list = genesis_hybrid_block_specs(n_layers)
    # Re-derive the dim448 production values. The default spec carries
    # the prod 57M reference; we keep the same dim/heads/rank/qk_norm
    # / ffn_mult so the per-layer block list is the right shape.
    is_tiny = spec.base_expected_param_count is None
    expected = 0 if is_tiny else int(spec.base_expected_param_count)
    # The tiny test path uses small dim/vocab to keep the network
    # sub-30K. The driver sets these when TINY_SPEC is detected
    # (TINY_SPEC.base_expected_param_count is None). Production
    # leaves the dim448 defaults alone.
    dim = int(base.dim)
    n_heads = int(base.n_heads)
    head_dim = int(base.head_dim)
    vocab_size = int(base.vocab_size)
    ffn_mult = int(base.ffn_mult)
    factorized_emb_rank = int(base.factorized_emb_rank)
    qk_norm = bool(base.qk_norm)
    micro_batch = resolve_base_micro_batch(spec)
    # ---- perf + batch plan ----
    # `[G3/G7-FIX 2026-08-02]` The FROZEN ``BaseRunSpec`` is the single
    # source of truth for production. These three used to be forced to
    # test values UNCONDITIONALLY -- outside the ``is_tiny`` branch --
    # while the comment beside them claimed "production ... stays True".
    # The comment described the intent; the code did the opposite:
    #   * ``perf_fast`` / ``compile_model`` False costs a measured 2.34x
    #     throughput (compile + no-recompute), which on a 24 h ceiling
    #     decides whether the run finishes at all.
    #   * ``micro_batch`` 64 is HALF the frozen spec's 128. It is the
    #     measured growth-envelope cap: the base-only fill point at 128
    #     did not cover the temporary base-plus-candidate probe peak.
    #     Autofit still measures the real model and preserves the same
    #     effective token batch; this cap bounds the live tournament peak.
    # Only the tiny CPU test path overrides them now.
    perf_fast = bool(base.perf_fast)
    compile_model = bool(base.compile_model)
    if is_tiny:
        # Tiny test values: dim=32, n_heads=2, head_dim=16, vocab=64,
        # rank=0, qk_norm=False, ffn_mult=2.
        dim = 32
        n_heads = 2
        head_dim = 16
        vocab_size = 64
        ffn_mult = 2
        factorized_emb_rank = 0
        qk_norm = False
        # A tiny CPU test must not compile or chase VRAM fill.
        perf_fast = False
        compile_model = False
    return dataclasses.replace(
        base,
        dim=dim,
        n_heads=n_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        ffn_mult=ffn_mult,
        factorized_emb_rank=factorized_emb_rank,
        qk_norm=qk_norm,
        n_layers=n_layers,
        base_blocks=block_list,
        expected_param_count=int(expected),
        target_tokens=int(spec.base_tokens_target),
        # `[G3-FIX 2026-08-02]` These two disable the BASE-side saturation
        # rule, and that is DELIBERATE for Kosu A -- not a leftover test
        # value. The frozen rule needs 8B tokens before it may fire and a
        # 2B-token window; Kosu A's base budget is 150M, so the rule
        # cannot fire and would only add a dead branch. The base phase
        # ends at ``target_tokens`` by design. (The old comments said
        # "test path", which misdescribed a production-affecting choice.)
        min_tokens_before_freeze=0,
        saturation_window_tokens=max(1, int(spec.base_tokens_target // 2)),
        saturation_improvement=1.0,
        micro_batch=micro_batch,
        seq_len=int(spec.base_seq_len),
        # Read from the frozen spec rather than hard-coding 1, so a future
        # change to the production batch plan cannot silently diverge here.
        accum_steps=int(base.accum_steps),
        lr=float(spec.base_lr),
        warmup_steps=int(spec.base_warmup_steps),
        torch_seed=int(spec.base_seed),
        perf_fast=perf_fast,
        compile_model=compile_model,
    )


# ---------------------------------------------------------------------------
# Event log: durable, append-only JSONL. Each line is a JSON object
# describing ONE completed growth event:
#
#   {
#     "kind": "growth_event",
#     "event_index": int,
#     "winner_spec": {...},   # full LegoSpec dict
#     "trigger": "backstop" | "natural",
#     "observed_predicate": {
#       "sma_improvement": float|None,
#       "tokens": int,
#       "window_tokens": int,
#       "fired": bool,
#     },
#     "tournament_log_path": str,  # relative path to the per-event JSONL
#     "wall_clock_seconds": float,
#   }
#
# The log is APPENDED before the growth commit (the recipe records
# the tournament's per-event JSONL inside ``TournamentLegoRecipe.next()``
# -- which returns the winner -- so the log is naturally at or ahead
# of the checkpoint). See RUN_SPEC.md §4.4.
#
# The format is JSONL (one event per line) so a partial run leaves a
# usable file and a corruption in one line doesn't take down the rest.
# ---------------------------------------------------------------------------
def _event_log_path(run_dir: Path, spec: _KosuASpec) -> Path:
    return run_dir / spec.event_log_name


def _append_event(run_dir: Path, spec: _KosuASpec, record: dict) -> None:
    """Append one event record to the durable event log; flush+fsync.

    The write is BEFORE the commit (the growth commit is the
    controller's `_append_lego` + `integrate` step, which runs AFTER
    ``recipe.next()`` returns; the recipe's per-event JSONL
    recorder already fsynced the tournament data inside ``next()``;
    this function fsyncs the cross-event summary).

    A crash here means the tournament's per-event JSONL exists but
    the cross-event summary does not. The resume path reads the
    cross-event summary: when it lags behind the tournament JSONL
    by one event, it discards the trailing tournament JSONL entry
    and re-runs that event (RUN_SPEC.md §4.3).
    """
    path = _event_log_path(run_dir, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _read_event_log(run_dir: Path, spec: _KosuASpec) -> list[dict]:
    """Read the event log; returns the parsed records in order.

    Returns an empty list when the log does not exist (fresh run).
    A trailing partial line is dropped (defensive: a crash mid-write
    would leave one half-written line).
    """
    path = _event_log_path(run_dir, spec)
    if not path.exists():
        return []
    records: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            # Defensive: drop a trailing partial line.
            continue
    return records


# ---------------------------------------------------------------------------
# Winner replay: a LegoRecipe that, instead of running a tournament,
# replays the recorded winner specs in order. This is the resume
# path: when the event log has K records, the driver needs to
# rebuild the network through K growth events BEFORE it can grow
# the (K+1)th. The replay recipe plays back the recorded winners
# verbatim, then on (K+1)th ``.next()`` raises (the driver catches
# this and swaps in the live tournament recipe).
# ---------------------------------------------------------------------------
class _StopIteration_(Exception):
    """Sentinel raised by ``RecordedReplayLegoRecipe.next()`` after
    all recorded entries have been consumed. The driver catches it
    and switches to the LIVE tournament recipe for further events.
    """


@dataclass
class RecordedReplayLegoRecipe(LegoRecipe):
    """Replay the recorded winner specs from the event log.

    Holds a reference to the event log records; ``next()`` pops one
    spec at a time and returns it. When the queue is exhausted,
    raises ``_StopIteration_`` so the driver knows to swap in the
    live tournament recipe.

    Each returned spec is a fully-built ``LegoSpec`` reconstructed
    from the recorded JSON dict (the JSON dump uses the
    ``LegoSpec.__init__`` shape -- see ``recorder._serialise_spec``).
    """

    recorded_specs: list[LegoSpec] = field(default_factory=list)

    def __post_init__(self) -> None:
        # The base ABC may be tested with ``__init_subclass__``;
        # we don't override anything but we set a clean state.
        self._index = 0

    def next(self) -> LegoSpec:  # type: ignore[override]
        if self._index >= len(self.recorded_specs):
            raise _StopIteration_("replay exhausted")
        spec = self.recorded_specs[self._index]
        self._index += 1
        return spec

    def remaining(self) -> int:
        return max(0, len(self.recorded_specs) - self._index)

    def consumed(self) -> int:
        return int(self._index)


def _replay_live_recipe(
    recorded_specs: list[LegoSpec],
    *,
    live_recipe_factory: Callable[[int], LegoRecipe],
    event_index: int = 0,
) -> LegoRecipe:
    """A recipe wrapper that REPLAYS recorded specs, then falls
    back to the live tournament recipe.

    The wrapper is transparent: it IS-A ``LegoRecipe`` (subclass).
    The driver installs the wrapper as the controller's recipe; the
    controller calls ``.next()`` without knowing the difference.
    """
    replay = RecordedReplayLegoRecipe(recorded_specs=recorded_specs)

    class _ReplayThenLive(LegoRecipe):
        def next(self) -> LegoSpec:  # type: ignore[override]
            if replay.remaining() > 0:
                return replay.next()
            return live_recipe_factory(event_index + replay.consumed()).next()

    return _ReplayThenLive()


# ---------------------------------------------------------------------------
# Observed predicate: a non-gating ``SlopeSaturationDetector`` subclass
# that records its verdict on every ``should_grow(history=...)`` call.
# The driver reads the latest verdict and tags the NEXT growth event
# accordingly. This is the SPEC's "non-gating observed predicate"
# (RUN_SPEC.md §4.2). It NEVER blocks or forces anything.
# ---------------------------------------------------------------------------
class ObservedPredicate(SlopeSaturationDetector):
    """A budget-scaled ``SlopeSaturationDetector`` that records its
    verdict on every call.

    The base rule (RUN_SPEC.md §4.2):
      - SMA improvement over a trailing window of ``window_tokens``
        compared to the immediately-preceding window of the same size,
        BOTH fully covered.
      - Gate: ``sma_improvement < saturation_improvement``.

    The Kosu A implementation scales the window to the run's token
    budget (the spec calibrates ``window_tokens=observed_window_tokens``)
    so the verdict reflects the same rule the spec documents. It is
    deliberately non-gating: a false or true observation never adds a
    Lego and never substitutes for the canonical loss/gate admission rule.
    """

    def __init__(
        self,
        *,
        window_tokens: int,
        sma_threshold: float,
        tokens_per_step: int,
    ) -> None:
        # The detector's own EMA machinery is irrelevant -- the
        # driver calls the specialised ``observe`` method below.
        # Initialise the parent with a permissive threshold so the
        # inherited ``should_grow`` never accidentally fires the
        # controller's growth loop.
        super().__init__(
            window=2,
            ema_alpha=0.5,
            slope_threshold=math.inf,
            min_history=1,
        )
        self._window_tokens = int(window_tokens)
        self._sma_threshold = float(sma_threshold)
        self._tokens_per_step = max(1, int(tokens_per_step))
        # The latest verdict (default: never fired).
        self._latest: dict[str, Any] = {
            "fired": False,
            "sma_improvement": None,
            "tokens": 0,
            "window_tokens": int(self._window_tokens),
            "windows_covered": False,
        }

    @property
    def latest(self) -> dict[str, Any]:
        return dict(self._latest)

    def observe(self, val_history: list[tuple[int, float]]) -> dict[str, Any]:
        """Evaluate the base rule against the val history; record verdict.

        ``val_history`` is a list of ``(step, val_loss)`` pairs. The
        function slices it into two non-overlapping trailing windows
        (each ``window_tokens`` wide in TOKENS) and computes the SMA
        improvement. When either window is short of full coverage, the
        verdict is ``False`` and ``windows_covered=False``.
        """
        tokens_per_step = self._tokens_per_step
        window = int(self._window_tokens)
        # Convert (step, val_loss) -> (tokens, val_loss) and sort.
        points = [
            (int(step) * tokens_per_step, float(v))
            for step, v in val_history
        ]
        if not points:
            verdict = {
                "fired": False,
                "sma_improvement": None,
                "tokens": 0,
                "window_tokens": window,
                "windows_covered": False,
            }
            self._latest = verdict
            return verdict
        points.sort(key=lambda p: p[0])
        latest_tokens = points[-1][0]
        recent = [v for tok, v in points if tok > latest_tokens - window]
        earlier = [
            v for tok, v in points
            if latest_tokens - 2 * window < tok <= latest_tokens - window
        ]
        windows_covered = len(recent) > 0 and len(earlier) > 0
        sma_improvement: float | None = None
        fired = False
        if windows_covered:
            sma_now = sum(recent) / len(recent)
            sma_prev = sum(earlier) / len(earlier)
            sma_improvement = (sma_prev - sma_now) / max(sma_prev, 1e-12)
            fired = bool(sma_improvement < self._sma_threshold)
        verdict = {
            "fired": fired,
            "sma_improvement": sma_improvement,
            "tokens": int(latest_tokens),
            "window_tokens": window,
            "windows_covered": windows_covered,
        }
        self._latest = verdict
        return verdict


# ---------------------------------------------------------------------------
# Tournament wrapper that records the winner spec to the event log
# BEFORE returning. This is the spec's §4.4 contract ("event log
# is written BEFORE the commit"). The wrapper REPLACES the live
# tournament recipe for events the driver is recording.
#
# The wrapper does NOT modify ``TournamentLegoRecipe`` (which lives
# in the experiment lane and is therefore in-scope for our edits).
# We can subclass it directly -- the spec permits this.
# ---------------------------------------------------------------------------
class _LoggingTournamentLegoRecipe(LegoRecipe):
    """A tournament recipe that writes the winner to the event log
    BEFORE returning the spec.

    The wrapper delegates to ``TournamentLegoRecipe.next()`` for the
    actual tournament work. After the tournament picks a winner, we
    serialise the winner to JSON, append the event record to the
    event log, and fsync -- so a crash between the log-write and
    the controller's commit is impossible (the log is at-or-ahead of
    the checkpoint; the spec's §4.3 cross-check accepts this
    invariant).

    The trigger tag is read from ``trigger_provider()`` at every
    ``next()`` call so the driver can update the observed-predicate
    verdict BETWEEN rounds and the next event picks up the fresh
    tag (RUN_SPEC.md §4.2 -- the observed predicate tags the NEXT
    event).
    """

    def __init__(
        self,
        *,
        live: Any,  # TournamentLegoRecipe
        run_dir: Path,
        spec: _KosuASpec,
        trigger_provider: Callable[[], str],
        observed_predicate_inputs: dict[str, Any],
        event_index_box: list[int],
        tournament_log_path_provider: Callable[[int], Path],
        observed_inputs_provider: Callable[[], dict[str, Any]] | None = None,
        gating_trigger_provider: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._live = live
        self._run_dir = Path(run_dir)
        self._spec = spec
        self._trigger_provider = trigger_provider
        self._gating_trigger_provider = (
            gating_trigger_provider
            if gating_trigger_provider is not None
            else (lambda: {})
        )
        self._observed_inputs_provider = (
            observed_inputs_provider
            if observed_inputs_provider is not None
            else (lambda: dict(observed_predicate_inputs))
        )
        # The recipe reads the current event index from
        # ``event_index_box[0]`` and increments it AFTER the log
        # write. The box is a shared mutable cell the driver uses to
        # seed the next free index; the recipe's increment keeps it
        # monotonic across multiple ``next()`` calls in the same run.
        self._event_index_box = event_index_box
        self._tournament_log_path_provider = tournament_log_path_provider

    def next(self) -> LegoSpec:
        wall_start = time.perf_counter()
        # Delegate the tournament work to the live recipe. It runs the
        # probe, picks a winner, and writes the per-event JSONL itself
        # (the TournamentRecorder inside next()).
        winner = self._live.next()
        # Serialise the winner. Use a stable dict shape so the resume
        # path can re-hydrate a LegoSpec verbatim.
        winner_dict = {
            "name": str(winner.name),
            "layers": [dict(layer) for layer in winner.layers],
            "hyper_ports": [int(p) for p in winner.hyper_ports],
            "gate_type": str(winner.gate_type),
            "exit_gate": bool(winner.exit_gate),
            "exit_gate_max_iters": int(winner.exit_gate_max_iters),
            "extras": {str(k): winner.extras[k] for k in winner.extras},
        }
        # READ the current counter value, then increment AFTER the
        # write -- so concurrent reads see a stable index for this
        # record.
        event_index = int(self._event_index_box[0])
        # Tournament per-event JSONL is at
        # ``<run_dir>/results/tournament_event_NNNN.jsonl`` -- the
        # live recipe was constructed with out_dir pointing here.
        tournament_log = self._tournament_log_path_provider(event_index)
        record = {
            "kind": "growth_event",
            "event_index": int(event_index),
            "winner_spec": winner_dict,
            "trigger": str(self._trigger_provider()),
            # `[G4 2026-08-02]` Two DIFFERENT questions, both recorded.
            # ``observed_predicate`` answers "would the PRODUCTION base
            # rule have fired here?" -- it gates nothing (RUN_SPEC
            # §4.2). ``gating_trigger`` is the rule that actually
            # decided, with the numbers behind the decision, so a
            # backstop-forced event can never be mistaken for a natural
            # one when the results are read back.
            "observed_predicate": dict(self._observed_inputs_provider()),
            "gating_trigger": dict(self._gating_trigger_provider()),
            "tournament_log_path": str(tournament_log.name),
            "wall_clock_seconds": float(time.perf_counter() - wall_start),
        }
        _append_event(self._run_dir, self._spec, record)
        self._event_index_box[0] = event_index + 1
        return winner


# ---------------------------------------------------------------------------
# Per-event checkpoint: state_store capture + minimal run metadata.
# This is the cross-event "checkpoint" the resume path reads. We
# keep it separate from the engine's RunStateCheckpoint because:
#   (a) the engine's recipe_call_count is meaningless for a
#       tournament (RUN_SPEC.md §2.1 blocker A), and
#   (b) we need a SIDE-FILE format the resume path can mutate
#       atomically (the spec's §4.3 crash-window rule depends on
#       "log AHEAD of checkpoint" being a simple comparison).
# ---------------------------------------------------------------------------
def _run_state_path(run_dir: Path, spec: _KosuASpec) -> Path:
    return run_dir / spec.run_state_name


def save_run_state(
    run_dir: Path,
    spec: _KosuASpec,
    *,
    net: Any,
    optim: Any,
    state_store: StateStoreImpl,
    event_index: int,
    catalog_hash: str,
    checkpoint_kind: str = "growth_boundary",
) -> None:
    """Save the (net + optim) byte-exact + run metadata atomically.

    The engine's ``StateStoreImpl`` already does the net+optim capture;
    we wrap it with a fresh dict of run-level metadata and write
    atomically (tmp -> fsync -> replace) so a crash mid-write does
    not corrupt the previous good state.
    """
    alias_path = _run_state_path(run_dir, spec)
    alias_path.parent.mkdir(parents=True, exist_ok=True)
    snap = state_store.capture(net, optim)
    payload = {
        "snapshot": snap,
        "event_index": int(event_index),
        "catalog_hash": str(catalog_hash),
        "architecture_fingerprint": _architecture_fingerprint(net),
        "param_count": int(sum(parameter.numel() for parameter in net.parameters())),
        "spec_fingerprint": _resume_spec_fingerprint(spec),
    }
    serialized = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    checkpoint_path = _next_versioned_checkpoint_path(run_dir, spec)
    tmp = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(serialized)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(str(tmp), str(checkpoint_path))
    # fsync the parent directory so the replace itself is durable
    # on POSIX. Use os.open with O_RDONLY | O_DIRECTORY to get a
    # directory fd (Path.open('rb') on a directory raises on
    # Python 3.14).
    try:
        dir_fd = os.open(
            str(checkpoint_path.parent),
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
        )
    except (OSError, AttributeError):
        dir_fd = -1
    if dir_fd >= 0:
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    try:
        _append_checkpoint_manifest(
            run_dir,
            spec,
            path=checkpoint_path,
            kind=str(checkpoint_kind),
            event_index=int(event_index),
            payload_sha256=hashlib.sha256(serialized).hexdigest(),
            net=net,
            optim=optim,
        )
    except Exception:
        # A corrupt/unreadable manifest means this payload cannot become part
        # of a trusted lineage. Remove the newly published version before
        # propagating the error; otherwise the next run sees an orphan .pt
        # that looks like a checkpoint but has no authoritative manifest row.
        checkpoint_path.unlink(missing_ok=True)
        raise
    # Keep the historical run_state.pt operator alias, but publish it only
    # AFTER the versioned payload and manifest are durable. Resume trusts the
    # manifest's versioned path, so a crash in this alias update cannot make a
    # fully written checkpoint unrecoverable.
    _publish_checkpoint_alias(checkpoint_path, alias_path)


def _next_versioned_checkpoint_path(run_dir: Path, spec: _KosuASpec) -> Path:
    """Choose a checkpoint filename not exposed until its manifest entry."""
    manifest_path = Path(run_dir) / "checkpoint_manifest.json"
    sequence = 0
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            sequence = len(list(manifest.get("entries", [])))
        except (OSError, TypeError, ValueError):
            sequence = 0
    while True:
        candidate = Path(run_dir) / f"run_state_{sequence:08d}.pt"
        if not candidate.exists():
            return candidate
        sequence += 1


def _publish_checkpoint_alias(checkpoint_path: Path, alias_path: Path) -> None:
    """Atomically refresh the stable ``run_state.pt`` compatibility alias."""
    tmp = alias_path.with_suffix(alias_path.suffix + ".alias.tmp")
    try:
        tmp.unlink(missing_ok=True)
        try:
            os.link(str(checkpoint_path), str(tmp))
        except OSError:
            # Filesystems without hard-link support still get a durable copy;
            # the manifest remains authoritative for resume.
            import shutil

            shutil.copyfile(str(checkpoint_path), str(tmp))
            with tmp.open("ab") as fh:
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(str(tmp), str(alias_path))
        fd = os.open(
            str(alias_path.parent),
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
        )
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    """Write canonical JSON and publish it atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(
            _json_safe(payload),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp), str(path))
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        fd = os.open(str(path.parent), flags)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def _parameter_identity(net: Any) -> dict[str, Any]:
    """Return stable parameter names and tied-storage groups."""
    names: list[dict[str, Any]] = []
    by_storage: dict[tuple[int, int], list[str]] = {}
    for name, parameter in net.named_parameters(remove_duplicate=False):
        tensor = parameter.detach()
        storage = tensor.untyped_storage()
        key = (int(storage.data_ptr()), int(storage.nbytes()))
        names.append({
            "name": str(name),
            "id": int(id(parameter)),
            "shape": [int(size) for size in parameter.shape],
            "requires_grad": bool(parameter.requires_grad),
        })
        by_storage.setdefault(key, []).append(str(name))
    tied = [sorted(group) for group in by_storage.values() if len(group) > 1]
    return {"parameters": names, "tied_groups": sorted(tied)}


def _optimizer_parameter_names(net: Any, optim: Any) -> list[list[str]]:
    """Return optimizer groups by stable parameter name, not Python id."""
    names_by_id = {
        int(id(parameter)): str(name)
        for name, parameter in net.named_parameters()
    }
    return [
        [names_by_id.get(int(id(parameter)), "<unknown>")
         for parameter in group.get("params", [])]
        for group in getattr(optim, "param_groups", [])
    ]


def _append_checkpoint_manifest(
    run_dir: Path,
    spec: _KosuASpec,
    *,
    path: Path,
    kind: str,
    event_index: int,
    payload_sha256: str,
    net: Any | None,
    optim: Any | None,
) -> None:
    """Append a hash-chained, machine-readable run-state checkpoint entry."""
    manifest_path = Path(run_dir) / "checkpoint_manifest.json"
    if manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as fh:
                manifest = json.load(fh)
        except (OSError, TypeError, ValueError) as exc:
            raise WiringError(
                "checkpoint manifest is corrupt; refusing to append a new "
                "checkpoint over an unverifiable lineage"
            ) from exc
        entries = list(manifest.get("entries", []))
    else:
        entries = []
    previous_hash = (
        str(entries[-1].get("entry_hash", "")) if entries else "GENESIS"
    )
    entry: dict[str, Any] = {
        "sequence": len(entries),
        "kind": str(kind),
        "path": str(Path(path).relative_to(run_dir)),
        "event_index": int(event_index),
        "payload_sha256": str(payload_sha256),
        "previous_entry_hash": previous_hash,
        "spec_fingerprint": _resume_spec_fingerprint(spec),
        "architecture_fingerprint": (
            _architecture_fingerprint(net) if net is not None else ""
        ),
        "parameter_identity": (
            _parameter_identity(net) if net is not None else {"parameters": [], "tied_groups": []}
        ),
        "optimizer_param_groups": [
            [int(id(parameter)) for parameter in group.get("params", [])]
            for group in getattr(optim, "param_groups", [])
        ],
        "optimizer_param_names": (
            _optimizer_parameter_names(net, optim)
            if net is not None and optim is not None
            else []
        ),
    }
    entry_material = json.dumps(
        entry, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    entry["entry_hash"] = hashlib.sha256(entry_material).hexdigest()
    manifest = {
        "schema_version": 1,
        "run_spec_fingerprint": _resume_spec_fingerprint(spec),
        "entries": entries + [entry],
    }
    _atomic_json_write(manifest_path, manifest)


def load_run_state(
    run_dir: Path, spec: _KosuASpec,
) -> dict | None:
    """Load the run state, or None when the file does not exist.

    The returned dict carries the engine ``Snapshot`` + run-level
    metadata. Callers restore ``net`` + ``optim`` via
    ``StateStoreImpl.restore``.
    """
    path = _run_state_path(run_dir, spec)
    manifest_path = Path(run_dir) / "checkpoint_manifest.json"
    legacy_compatibility = False
    if manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as fh:
                manifest = json.load(fh)
        except (OSError, TypeError, ValueError) as exc:
            raise WiringError(
                "checkpoint manifest is corrupt; refusing to resume"
            ) from exc
        if not isinstance(manifest, dict):
            raise WiringError("checkpoint manifest root must be an object")
        entries_value = manifest.get("entries")
        if not isinstance(entries_value, list):
            raise WiringError("checkpoint manifest entries must be a list")
        entries = list(entries_value)
        if not entries:
            raise WiringError(
                "checkpoint manifest exists but contains no durable entries"
            )
        run_root = Path(run_dir).resolve()
        expected_spec_fingerprint = _resume_spec_fingerprint(spec)
        if str(manifest.get("run_spec_fingerprint", "")) != expected_spec_fingerprint:
            raise WiringError(
                "checkpoint manifest run spec fingerprint is invalid"
            )
        previous_hash = "GENESIS"
        for entry in entries:
            if not isinstance(entry, dict):
                raise WiringError("checkpoint manifest entry must be an object")
            if str(entry.get("previous_entry_hash", "")) != previous_hash:
                raise WiringError(
                    "checkpoint manifest hash chain has a broken predecessor"
                )
            material = dict(entry)
            recorded_hash = str(material.pop("entry_hash", ""))
            calculated_hash = hashlib.sha256(
                json.dumps(
                    material,
                    sort_keys=True,
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if recorded_hash != calculated_hash:
                raise WiringError("checkpoint manifest entry hash is invalid")
            previous_hash = recorded_hash
            entry_name = Path(str(entry.get("path", "")))
            if entry_name.is_absolute():
                raise WiringError(
                    "checkpoint manifest payload path must be relative to run_dir"
                )
            entry_path = (run_root / entry_name).resolve()
            try:
                entry_path.relative_to(run_root)
            except ValueError as exc:
                raise WiringError(
                    "checkpoint manifest payload path escapes run_dir"
                ) from exc
            if not entry_path.is_file():
                raise WiringError(
                    "checkpoint manifest contains a missing or non-file payload"
                )
            entry_hash = hashlib.sha256(entry_path.read_bytes()).hexdigest()
            if entry_hash != str(entry.get("payload_sha256", "")):
                raise WiringError(
                    "checkpoint manifest contains a payload hash mismatch"
                )
        latest = entries[-1]
        if str(latest.get("spec_fingerprint", "")) != expected_spec_fingerprint:
            raise WiringError(
                "checkpoint manifest spec fingerprint does not match the requested run spec"
            )
        # The manifest is a trusted lineage record only after its payload
        # path is proven to remain inside this run directory. Without this
        # confinement, a tampered-but-hash-consistent manifest could make
        # resume unpickle an arbitrary local file.
        manifest_name = Path(str(latest.get("path", "")))
        if manifest_name.is_absolute():
            raise WiringError(
                "checkpoint manifest payload path must be relative to run_dir"
            )
        expected_path = (run_root / manifest_name).resolve()
        try:
            expected_path.relative_to(run_root)
        except ValueError as exc:
            raise WiringError(
                "checkpoint manifest payload path escapes run_dir"
            ) from exc
        if not expected_path.exists():
            raise WiringError(
                "checkpoint manifest latest entry points to a missing payload"
            )
        if not expected_path.is_file():
            raise WiringError(
                "checkpoint manifest latest entry does not point to a file"
            )
        path = expected_path
    elif path.exists():
        if spec.base_scale is not None:
            raise WiringError(
                "checkpoint manifest is missing; refusing to resume from the "
                "legacy run_state alias without durable lineage"
            )
        # TINY_SPEC is an isolated CPU compatibility seam. It retains the
        # old alias fixture for deterministic controller tests; production
        # scale specs never accept this unverified path.
        legacy_compatibility = True
    else:
        return None
    with path.open("rb") as fh:
        payload = pickle.load(fh)
    if legacy_compatibility and isinstance(payload, dict):
        payload = dict(payload)
        payload["_legacy_lineage_unverified"] = True
    return payload


def _save_marker_run_state(
    run_dir: Path,
    spec: _KosuASpec,
    *,
    event_index: int,
    kind: str,
) -> None:
    """Persist a resumable marker through the same manifest protocol."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "snapshot": None,
        "event_index": int(event_index),
        "catalog_hash": "",
        "architecture_fingerprint": "",
        "param_count": None,
        "spec_fingerprint": _resume_spec_fingerprint(spec),
    }
    serialized = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    checkpoint_path = _next_versioned_checkpoint_path(run_dir, spec)
    tmp = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(serialized)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(str(tmp), str(checkpoint_path))
    try:
        _append_checkpoint_manifest(
            run_dir,
            spec,
            path=checkpoint_path,
            kind=str(kind),
            event_index=int(event_index),
            payload_sha256=hashlib.sha256(serialized).hexdigest(),
            net=None,
            optim=None,
        )
    except Exception:
        checkpoint_path.unlink(missing_ok=True)
        raise
    _publish_checkpoint_alias(checkpoint_path, _run_state_path(run_dir, spec))


def _spec_fingerprint(spec: _KosuASpec) -> str:
    """Stable fingerprint of the run spec (for resume conflict detection).

    The fingerprint is a sorted-JSON of the spec's every field; a
    resume against a different spec fails loud.
    """
    return json.dumps(dataclasses.asdict(spec), sort_keys=True, allow_nan=False)


def _resume_spec_fingerprint(spec: _KosuASpec) -> str:
    """Fingerprint the immutable training contract, not stop ceilings.

    An operator may resume with a larger wall-clock allowance after a clean
    ceiling stop. Architecture, data, optimizer, trainability, and growth
    policy remain part of the identity; operational ceilings and the legacy
    test-only interval are deliberately excluded.
    """
    values = dataclasses.asdict(spec)
    for field_name in (
        "base_phase_ceiling_seconds",
        "event_ceiling_seconds",
        "total_ceiling_seconds",
        "growth_interval_seconds",
        "growth_events",
        "max_rounds_cap",
    ):
        values.pop(field_name, None)
    return json.dumps(values, sort_keys=True, allow_nan=False)


def _architecture_fingerprint(net: Any) -> str:
    """Return a deterministic fingerprint of the network architecture."""
    signature = [
        (name, tuple(int(size) for size in parameter.shape))
        for name, parameter in net.named_parameters()
    ]
    encoded = json.dumps(
        signature, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# Param-ladder JSON for the cross-check (R7 -- the GPU test asserts
# the BUILT param count matches the measured ladder within tolerance).
# We embed the ladder table verbatim from
# ``experiments/lego_docking/2026-07-30-product-preflight/results/grown_param_ladder.json``
# so the test can cross-check without a filesystem dependency. The
# production path reads the file directly.
# ---------------------------------------------------------------------------
_EMBEDDED_PARAM_LADDER: list[dict[str, int]] = [
    {"event": 0, "n_blocks": 10, "param_count": 38_448_255},
    {"event": 1, "n_blocks": 11, "param_count": 44_679_936},
    {"event": 2, "n_blocks": 12, "param_count": 51_304_065},
    {"event": 3, "n_blocks": 13, "param_count": 57_535_746},
    {"event": 4, "n_blocks": 14, "param_count": 64_159_875},
    {"event": 5, "n_blocks": 15, "param_count": 70_391_556},
    {"event": 6, "n_blocks": 16, "param_count": 77_015_685},
    {"event": 7, "n_blocks": 17, "param_count": 83_247_366},
]


def expected_param_count(event_index: int) -> int:
    """Return the measured param count for ``event_index`` from the
    Kosu A ladder.

    `[SCALE 2026-08-03]` SCOPE: this ladder describes the 10-layer PLAIN
    stack only. It does NOT apply to a scale-resolved, Lego-composed base
    (``_KosuASpec.base_scale is not None``) for two independent reasons:

      * event 0 differs -- a 2-Lego / 8-inner-layer base at scale 4 is
        22,202,607 parameters, not 38,448,255;
      * events 1..7 are NOT PREDICTABLE AT ALL. The ladder was measured
        with FIXED 2-inner-layer Legos, while the tournament draws
        VARIABLE depth (1-4 inner layers at scale 4). An observed winner
        was 4 layers / 16.6M params against a ladder predicting 6.2M --
        2.7x. This is PARK item P-14 and it is a property of the
        tournament, not a gap to be filled in with better arithmetic.

    So the ladder stays as the plain-stack record, and the scale path
    must NOT consult it: ``build_run_a_base_spec`` gets its
    ``expected_param_count`` from the BUILT network instead (measured, so
    ``train_base.py``'s strict guard passes by construction), and the
    per-event count is whatever the run actually produces -- RECORDED,
    never predicted.

    Callers on the scale path that reach here are asking a question with
    no answer, so this raises rather than returning a plausible number.
    """
    for entry in _EMBEDDED_PARAM_LADDER:
        if int(entry["event"]) == int(event_index):
            return int(entry["param_count"])
    raise KeyError(f"no ladder entry for event_index={event_index}")


def expected_param_count_for(spec: "_KosuASpec", event_index: int) -> int | None:
    """Ladder lookup that KNOWS about the scale path.

    Returns ``None`` on the scale path -- "not predictable", which is the
    honest answer (see :func:`expected_param_count`). Returns the plain
    10-layer ladder value otherwise, so every existing caller keeps its
    behaviour.
    """
    if spec.base_scale is not None:
        return None
    return expected_param_count(event_index)


# ---------------------------------------------------------------------------
# Config plumbing audit (RUN_SPEC.md §4.55 deliverable #1).
#
# The driver builds a ``GrowthRunConfig`` with the user's intent; the
# wiring (``build_graph``) builds its OWN ``GrowthRunConfig`` from a
# ``dict``, reading each field via ``dict.get(key, default)``. Any
# field the driver sets on its local ``growth_config`` but DOES NOT
# carry into the dict is silently dropped -- the engine falls back
# to the docstring default and the driver never sees the mismatch.
#
# The audit returns a dict keyed by the field name whose value is
# ``{"intended": ..., "engine_received": ...}`` for every field that
# DIFFERS, plus ``{"intended": ..., "engine_received": ..., "match": True}``
# for every field the audit ran. The driver keeps the audit on
# ``self._config_field_audit`` and surfaces it in the run status
# record so the operator can see whether the plumbing is honest.
# ---------------------------------------------------------------------------
# Field keys the engine reads from the ``growth`` dict (mirrored
# from ``evolutionai/orchestration/wiring.py:462-481``). Any new
# field added to the wiring's ``growth_config`` constructor MUST be
# added here, otherwise the audit will silently skip it.
#
# ``min_history`` / ``window`` / ``slope_threshold`` are deliberately
# omitted: the wiring consults them only when ``detector=None`` (the
# default ``SlopeSaturationDetector`` constructor), but the driver
# injects ``backstop_detector`` (a ``StepBudgetSaturationDetector``)
# via ``detector=backstop_detector``, so these knobs are inert and
# reporting them as drift would be misleading.
_ENGINE_GROWTH_CONFIG_FIELDS: tuple[str, ...] = (
    "max_rounds",
    "train_steps_per_round",
    "integrate_max_steps",
    "lr",
    "weight_decay",
    "seed",
    "regression_rollback_enabled",
    "regression_margin",
    "val_regression_eps",
    "recipe_cycle",
    "dock_cross_kind",
    "trainable_window_blocks",
    "trainable_top_level",
)


def _audit_config_plumbing(
    intended: Any,
    delivered: dict[str, Any],
    engine_config: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Compare the driver's intended ``GrowthRunConfig`` to the
    ``dict`` handed to ``build_graph``.

    Returns a dict keyed by field name. Every entry has:
      - ``intended``: the value the driver set on ``growth_config``.
      - ``engine_received``: the value the engine will read via
        ``dict.get(key, default)``.
      - ``match``: ``True`` iff the two are equal.

    When ``engine_config`` is supplied, ``engine_received`` comes from
    the actual ``GrowthRunConfig`` constructed by the composition root.
    Otherwise the engine's defaults (the fallbacks wiring.py applies when
    a key is missing) are used as a pre-build audit. The driver can then
    identify silently dropped fields without having to guess from status
    counters.
    """
    audit: dict[str, dict[str, Any]] = {}
    for field_name in _ENGINE_GROWTH_CONFIG_FIELDS:
        intended_value = getattr(intended, field_name, None)
        if engine_config is not None and hasattr(engine_config, field_name):
            engine_received = getattr(engine_config, field_name)
        elif field_name in delivered:
            engine_received = delivered[field_name]
        else:
            # Engine default from wiring.py:462-481. Inline
            # duplicates so the audit is self-contained.
            engine_defaults = {
                "max_rounds": 2,
                "train_steps_per_round": 1,
                "integrate_max_steps": 1,
                "lr": 1e-3,
                "weight_decay": 0.0,
                "seed": 0,
                "regression_rollback_enabled": True,
                "regression_margin": 0.05,
                "val_regression_eps": 1.0,
                "recipe_cycle": None,
                "dock_cross_kind": "none",
                "trainable_window_blocks": 2,
                "trainable_top_level": True,
                "min_history": 2,
                "window": 2,
                "slope_threshold": 1.0,
            }
            engine_received = engine_defaults[field_name]
        match = intended_value == engine_received
        audit[field_name] = {
            "intended": intended_value,
            "engine_received": engine_received,
            "in_dict": field_name in delivered,
            "match": bool(match),
        }
    return audit


# ---------------------------------------------------------------------------
# The driver.
# ---------------------------------------------------------------------------
class KosuADriver:
    """Orchestrate one Kosu A run.

    Lifecycle (CLI entrypoint ``run(run_dir, spec=RUN_A_SPEC)``):
      1. Resolve base spec (build + measure expected_param_count).
      2. Run base phase via ``train_base.main`` (seam at line 288).
      3. Open the event log; rebuild architecture from the recorded
         events when resuming (R1, R2).
      4. Build the growth controller via ``build_graph`` with the
         injected recipe (R1-FIX-1) + observed predicate.
      5. Loop: for each remaining event, run a tournament, dock the
         winner, save the cross-event log + checkpoint.
      6. Honour wall-clock ceilings (RUN_SPEC.md §4.7) as a STOPPING
         RULE -- exit 0 with a status record, never a silent overrun.
    """

    def __init__(
        self,
        run_dir: Path,
        spec: _KosuASpec,
        *,
        observed_predicate: ObservedPredicate | None = None,
        device: str = "cpu",
        seed: int = 0,
        base_runner: Callable[[], None] | None = None,
        restore_base: Callable[[Any], None] | None = None,
        corpus_factory: Callable[[Any], tuple[Any, Any]] | None = None,
        probe_corpus_factory: Callable[[Any], Any] | None = None,
        batch_plan_apply_fn: Callable[..., Any] | None = None,
        masked_block_factory: Callable[..., MaskedBlock] | None = None,
        wrap_natural_detector: Callable[[RelativeSlowdownDetector], Any] | None = None,
        shadow_metrics_fn: Callable[[], dict[str, Any]] | None = None,
        # SS1b (2026-08-14 full-feature campaign): callback invoked by
        # ``TournamentLegoRecipe.next()`` whenever the event is degraded OR
        # a fallback preset was used. The campaign driver passes a callback
        # that raises after the FIRST such occurrence (so a repeat of the
        # silent-rotation bug is impossible to miss). ``None`` (default)
        # keeps every existing arm A/B caller byte-identical.
        on_degraded_tournament: Callable[[dict], None] | None = None,
        # SS3 (2026-08-14 full-feature campaign): the 136-field row builder,
        # invoked once per probed candidate with the SAME inputs the
        # ``record_candidate`` path already carries. ``None`` (default)
        # keeps every existing caller byte-identical.
        full_feature_builder: Callable[..., dict] | None = None,
        # SS3 (per-event provenance for the full-feature row): the event-
        # level dict (base_context / nuisance / anchor_observation). When
        # ``None``, the full-feature path is treated as disabled (same as
        # ``full_feature_builder is None``).
        run_ctx_provider: Callable[[int], dict] | None = None,
        # [F5 2026-08-15] Per-candidate full-feature error handler. When
        # ``None`` (every existing arm A/B caller), the recipe's own
        # permissive default applies -- silently skip the row. The
        # full-feature campaign driver wires a real callback here so a
        # per-candidate failure is at minimum logged (NOT silently
        # swallowed); the driver decides whether to raise.
        on_full_feature_error: Callable[[Exception, dict], None] | None = None,
        # `[R3 2026-08-15]` Additive, ``None``-default trainable-window
        # size. ``None`` (every existing arm A/B caller, including this
        # session's prior gateless scripts) preserves the prior
        # hardcoded ``trainable_window_blocks=1`` at the call site --
        # byte-identical for every existing caller. The full-feature
        # campaign driver passes ``trainable_window_blocks=2`` (the
        # 2-Lego sliding window the user specified). The construction
        # site (``_build_growth_session``) resolves ``None`` to the
        # literal ``1`` BEFORE the ``GrowthRunConfig`` is built so a
        # naive pass-through cannot silently give every existing caller
        # ``trainable_window_blocks=2`` (the wiring's engine default,
        # ``wiring.py:530-531``, would otherwise win).
        trainable_window_blocks: int | None = None,
        # `[2026-08-16 fix]` Tournament candidate-generation param-budget
        # bounds. ``None`` (every existing arm A/B caller) preserves
        # ``TournamentLegoRecipe``'s prior behaviour of leaving these
        # ``None``, which falls through to ``GeneratorConfig``'s
        # hardcoded defaults (2M-18M) -- calibrated for a scale_1-sized
        # (~9M param) base, byte-identical for every existing caller.
        # MEASURED to be silently, catastrophically wrong at smaller
        # scales: at scale=0.5 (dim=64), real candidate constructions
        # land at 41K-260K trainable params -- ALL 50 target candidates
        # were rejected on ``param_budget`` every single growth event
        # (0 accepted, 0 constructed -- not a construction bug, a
        # budget-bounds bug), which the tournament's existing
        # degraded/fallback machinery correctly detected and reported
        # as ``degraded=True`` but which was going UNNOTICED because
        # (separately fixed) the fail-loud callback wasn't propagating.
        # A campaign at a non-scale_1 scale MUST pass scale-appropriate
        # bounds explicitly; there is no way to derive them from
        # ``spec`` alone (they depend on the generator's depth/width
        # knobs too), so this seam requires an explicit value, not an
        # auto-derived one.
        tournament_min_total_trainable_params: int | None = None,
        tournament_max_total_trainable_params: int | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.spec = spec
        # `[F4 2026-08-15]` Eager wiring-contract validation: wiring
        # ``full_feature_builder`` WITHOUT a ``run_ctx_provider`` would
        # silently produce a run that LOOKS complete but never writes a
        # single ``full_features`` row (the recipe's per-candidate
        # ``run_ctx=None`` would ``AttributeError`` inside the builder,
        # be caught by the broad ``except Exception``, and the row would
        # be skipped). This contradicts SS1b's "fail loud on
        # misconfiguration" theme. Reject the misconfiguration at the
        # actual wiring boundary (``KosuADriver.__init__``) so a
        # campaign driver that forgot ``run_ctx_provider`` cannot launch.
        # Both parameters default to ``None`` (arms A/B callers are
        # unaffected).
        if full_feature_builder is not None and run_ctx_provider is None:
            raise ValueError(
                "KosuADriver: full_feature_builder is wired but "
                "run_ctx_provider is None. The full-feature row needs an "
                "event-level provenance dict; without it the per-candidate "
                "builder raises AttributeError, the row is silently "
                "skipped, and the run LOOKS complete while writing zero "
                "full_features rows. Wire run_ctx_provider (or pass "
                "full_feature_builder=None) and re-launch."
            )
        # `[SHADOW 2026-08-13]` Observation-only per-round side channel,
        # threaded verbatim into ``RoundLogger`` (see its constructor
        # docstring for the full rationale). It is consulted AFTER each
        # round's admission decision and can never influence it. ``None``
        # (every existing caller) is byte-identical to today.
        self._shadow_metrics_fn = shadow_metrics_fn
        # SS1b / SS3 (2026-08-14 full-feature campaign): tournament-level
        # wiring -- the campaign driver sets these to fail-loud on
        # silent-fallback AND to log a 136-field row per candidate. Stored
        # verbatim, forwarded into ``_make_live_recipe_for_event`` below.
        self._on_degraded_tournament = on_degraded_tournament
        self._full_feature_builder = full_feature_builder
        self._run_ctx_provider = run_ctx_provider
        # [F5] per-candidate full-feature error handler (campaign
        # driver wires a real callback; default None = library's
        # permissive swallow).
        self._on_full_feature_error = on_full_feature_error
        # `[R3 2026-08-15]` Stored verbatim -- the construction site
        # (``_build_growth_session``) resolves ``None`` to the literal
        # ``1`` BEFORE the ``GrowthRunConfig`` is built so a naive
        # pass-through cannot silently give every existing caller
        # ``trainable_window_blocks=2`` (the wiring's engine default,
        # ``wiring.py:530-531``, would otherwise win -- see test
        # ``test_trainable_window_blocks_none_preserves_literal_one``).
        self._trainable_window_blocks_requested = trainable_window_blocks
        # `[2026-08-16 fix]` Stored verbatim -- forwarded to
        # ``TournamentLegoRecipe`` at construction (see
        # ``_build_growth_session`` below). ``None`` for every existing
        # caller preserves today's ``GeneratorConfig``-default behaviour.
        self._tournament_min_total_trainable_params = (
            tournament_min_total_trainable_params
        )
        self._tournament_max_total_trainable_params = (
            tournament_max_total_trainable_params
        )
        # DI seam for the docked block's wrapper class -- threaded
        # verbatim into ``build_graph`` (below). ``None`` (production)
        # resolves inside ``GrowthControllerImpl`` to the real
        # ``MaskedBlock``, byte-identical to today. Experiments (e.g.
        # this folder's sibling ``growth_selection`` experiment,
        # testing whether decoupling the gate's output-blend role from
        # its gradient-scaling role on the docked block changes the
        # stuck-gate trajectory) inject a ``MaskedBlock`` subclass here.
        self._masked_block_factory = masked_block_factory
        # DI seam for the natural-detector WRAPPER (the trigger the
        # growth session actually consults to decide admission). The
        # production wrap is ``GateAwareNaturalTrigger`` (a gate-Open
        # barrier that prevents admitting a docked block whose
        # learnable gate has not crossed a confirmation threshold);
        # gateless experiments (e.g. the ``growth_selection`` arm-C
        # sibling) pass an identity wrap
        # (``lambda natural: natural``) to use the underlying
        # ``RelativeSlowdownDetector`` directly, since their block has
        # no scalar gate to confirm open. ``None`` (every existing
        # caller, including arms A and B) keeps the production wrap
        # byte-identical to today -- this is purely an additive seam.
        self._wrap_natural_detector = wrap_natural_detector
        # Graceful-stop channel (faz11-12 plan D-B, reused): the same
        # ``<run_dir>/STOP`` sentinel ``train_base.py`` and ``grow.py``
        # honour. ``_run_impl`` clears a stale file at launch and the
        # round-loop ``stop_flag`` consults ``.requested()``; the new
        # ``stopped_by_operator`` exit branch writes a resumable
        # checkpoint with kind="stopped_by_operator". This is the
        # DOCUMENTED stop path for this driver; ``Ctrl-C`` is only a
        # best-effort safety net (see ``run()``'s ``except
        # KeyboardInterrupt`` handler and ``_emergency_save_on_interrupt``).
        from evolutionai.runtime.stop_sentinel import StopSentinel

        self._stop_sentinel = StopSentinel(self.run_dir)
        # The non-gating observed predicate; injected for tests.
        # ``None`` builds the default for the spec.
        self._observed = observed_predicate or ObservedPredicate(
            window_tokens=int(spec.observed_window_tokens),
            sma_threshold=float(spec.observed_sma_threshold),
            tokens_per_step=resolve_base_tokens_per_step(spec),
        )
        self._device = str(device)
        self._seed = int(seed)
        # `[G1-FIX 2026-08-02]` Corpus seams. ``None`` = PRODUCTION: read
        # the real corpus under ``data/``. Only tests inject; the driver
        # never builds a synthetic source on its own any more.
        self._corpus_factory: Callable[[Any], tuple[Any, Any]] = (
            corpus_factory if corpus_factory is not None
            else build_production_corpora
        )
        self._probe_corpus_factory: Callable[[Any], Any] = (
            probe_corpus_factory if probe_corpus_factory is not None
            else build_probe_corpus
        )
        self._started_at: float = time.perf_counter()
        # Track the val history we've observed so we can refresh the
        # observed-predicate verdict BETWEEN rounds (RUN_SPEC.md §4.2
        # -- the observed predicate tags the NEXT event).
        self._observed_history: list[tuple[int, float]] = []
        # Mutable counter the recipe reads to write ``event_index``
        # in its record. Starts at 0; each ``next()`` call increments
        # it. We seed it from the event-log size in ``run()`` so a
        # resumed run continues numbering after the recorded events.
        self._recipe_counter_box: list[int] = [0]
        # Per-event checkpointing gate. ``False`` while the replay
        # path is rebuilding the architecture from recorded winners
        # (RUN_SPEC §4.3 -- restoring from the snapshot BEFORE the
        # architecture is complete lets later-added blocks overwrite
        # the restored values); flipped to ``True`` after replay
        # completes so the ``on_round_end`` callback only persists
        # checkpoints for LIVE commits, not replay commits.
        self._checkpointing_active: bool = False
        # Number of event records already represented by the durable
        # run-state snapshot. The cursor is event-granular, not commit-
        # granular: a rolled-back event also needs a checkpoint so resume
        # does not mistake its resolved record for a crash-window record.
        self._checkpointed_events: int = 0
        # §4.55 outcome tracking. The driver's ``_on_round_end`` hook
        # reads the controller's commit/rollback counters and tracks
        # the LAST observed values; the diff between previous and
        # current values gives the outcome of THIS round. The
        # ``_last_known_rollbacks`` is reset to the controller's
        # current value at the start of every round path so a resume
        # mid-run picks up the correct baseline.
        self._last_known_commits: int = 0
        self._last_known_rollbacks: int = 0
        # Evidence for the newest Lego admission barrier. These fields are
        # intentionally driver-owned: the detector must not infer optimizer
        # or parameter identity from a scalar loss history.
        self._newest_gate_param_id: int | None = None
        self._newest_gate_initial_value: float | None = None
        self._newest_gate_moved = False
        self._newest_gate_seen_gradient = False
        self._newest_gate_seen_optimizer_state = False
        # The driver's authoritative ``GrowthRunConfig`` (the dict
        # the engine actually receives is derived from this). Stashed
        # so the rollback-reason classifier can read
        # ``regression_rollback_enabled`` / ``val_regression_eps``
        # / ``regression_margin`` without re-deriving them. ``None``
        # until ``_build_growth_session`` runs.
        self._growth_config: Any = None
        # Per-run bookkeeping fields that the run's status record
        # reports. The driver populates these throughout the run.
        self._config_field_audit: dict[str, dict[str, Any]] = {}
        # Lazy state: set up by ``_run_base_phase``.
        self.base_spec: BaseRunSpec | None = None
        self.results_dir: Path = self.run_dir / "results"
        # Track the live tournament recipe; tests may inspect it.
        self._live_recipe: Any = None
        # The wiring-built controller; tests may inspect it.
        self._session: Any = None
        # Test-only injection seams. ``base_runner`` defaults to the
        # GPU-required ``_run_base_phase``; tests that pre-place a
        # base checkpoint (or run CPU-sized TINY_SPEC) pass a no-op.
        # ``restore_base`` defaults to ``_restore_base_into_session``;
        # tests that build the session's net fresh (no ckpt restore)
        # pass a no-op so the ckpt's strict load doesn't trip.
        self._base_runner: Callable[[], None] = (
            base_runner if base_runner is not None else self._run_base_phase
        )
        self._restore_base: Callable[[Any], None] = (
            restore_base if restore_base is not None else self._restore_base_into_session
        )
        self._base_status = "unknown"
        # `[HOTFIX 2026-08-03]` Private ``batch_plan_apply_fn`` dependency
        # for the first-growth plan-application test. The default
        # delegates to ``evolutionai.training.batch_policy.apply_batch_plan``
        # (the existing C-injected composition-root path); tests inject a
        # recorder through this seam so they can assert the apply marker
        # PRECEDES the first live growth segment. NOT a CLI knob.
        if batch_plan_apply_fn is None:
            from evolutionai.training.batch_policy import (
                apply_batch_plan as _apply_batch_plan_default,
            )
            self._batch_plan_apply_fn: Callable[..., Any] = _apply_batch_plan_default
        else:
            self._batch_plan_apply_fn = batch_plan_apply_fn

    def _write_run_status(self, state: str, reason_code: str = "none") -> None:
        """Publish a durable, self-describing operator status sidecar."""
        manifest_path = self.run_dir / "checkpoint_manifest.json"
        last_checkpoint = None
        last_checkpoint_kind = None
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                entries = list(manifest.get("entries", []))
                if entries:
                    last_checkpoint = str(entries[-1].get("path"))
                    last_checkpoint_kind = str(entries[-1].get("kind"))
            except (OSError, ValueError, TypeError):
                # The status write itself remains the source of truth; a
                # malformed optional manifest is exposed as a missing last
                # checkpoint rather than copied into status.
                pass
        event_count = self._event_log_size() if self.run_dir.exists() else 0
        round_log_count = self._round_log_size()
        controller = getattr(self._session, "growth_controller", None)
        controller_round = getattr(controller, "_round", None)
        status = {
            "schema_version": 1,
            "state": str(state),
            "phase": "growth" if self._session is not None else "base",
            "round": int(
                controller_round
                if controller_round is not None
                else round_log_count
            ),
            "event_records": int(event_count),
            "round_log_rows": int(round_log_count),
            "step": None,
            "tokens": None,
            "last_checkpoint": last_checkpoint,
            "last_checkpoint_kind": last_checkpoint_kind,
            "last_log_sequence": max(-1, int(round_log_count) - 1),
            "reason_code": str(reason_code),
            "updated_at_monotonic_ns": int(time.monotonic_ns()),
        }
        _atomic_json_write(self.run_dir / "run_status.json", status)

    def _round_log_size(self) -> int:
        """Count durable detector rows without confusing them with events."""
        path = self.run_dir / "round_log.jsonl"
        if not path.exists():
            return 0
        try:
            with path.open("r", encoding="utf-8") as fh:
                return sum(1 for line in fh if line.strip())
        except OSError:
            return 0

    # ---- phase 0: base ----
    def _run_base_phase(self) -> None:
        """Build the base, run ``train_base.main`` in-process.

        The base phase writes ``<run_dir>/checkpoints/ckpt.pt`` via the
        runner's automatic ckpt flow. After it returns, we resolve the
        ``BaseRunSpec.expected_param_count`` to the BUILT count when
        the caller did not pre-set it (test path). Production keeps
        the spec's frozen 38,448,255.
        """
        from scripts import train_base

        self.base_spec = build_run_a_base_spec(self.spec)
        if self.spec.base_expected_param_count is None:
            # Test path: build once to measure, then set the spec's
            # expected count, then run. The runner's strict guard
            # accepts the built count.
            from evolutionai.orchestration.wiring import build_base_network

            net = build_base_network(self.base_spec)
            built = int(sum(p.numel() for p in net.parameters()))
            self.base_spec = dataclasses.replace(
                self.base_spec, expected_param_count=built,
            )
        # Run the base launcher. ``train_base.main`` takes
        # ``argv=["--run-dir", run_dir]`` and the injected spec via
        # the keyword-only ``spec=`` argument.
        ckpt_dir = self.run_dir / self.spec.checkpoint_dir_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        rc = train_base.main(
            argv=["--run-dir", str(self.run_dir)], spec=self.base_spec,
        )
        if rc != 0:
            raise RuntimeError(
                f"base phase failed with exit code {rc}; "
                f"check {self.run_dir}/telemetry.jsonl for details"
            )
        # Copy the base closing ckpt under a stable name. The runner
        # writes ``checkpoints/ckpt.pt``; we mirror it as
        # ``base_closing.pt`` for the resume path's hand-off.
        closing_src = ckpt_dir / "ckpt.pt"
        closing_dst = self.run_dir / self.spec.base_ckpt_name
        if closing_src.exists() and not closing_dst.exists():
            import shutil

            shutil.copyfile(closing_src, closing_dst)

    def _newest_lego_gate_snapshot(self) -> dict[str, Any]:
        """Evidence snapshot behind the newest-gate admission predicate.

        ``_newest_lego_gates_open()`` is a one-line wrapper over this
        helper's ``open`` field: the guards, their order, and the final
        composite condition are UNCHANGED. Every early return of the
        historical predicate now also names itself through ``reason`` and
        reports whatever evidence it had already gathered, so a gate that
        refuses to open is diagnosable from ``round_log.jsonl`` alone --
        no external process inspector required.

        The sticky evidence flags this maintains (``_newest_gate_moved``
        and friends) are monotone latches, so the per-round diagnostics
        read that follows ``gate_open_fn()`` re-latches exactly the same
        values: calling this twice in a round is identical to calling it
        once. Only ``_capture_newest_gate_baseline()`` resets them.
        """
        snapshot: dict[str, Any] = {
            "open": False,
            "reason": "",
            "raw_value": None,
            "value": None,
            "moved": False,
            "seen_gradient": False,
            "in_optimizer": False,
            "seen_optimizer_state": False,
            "step": None,
            "m_norm": None,
            "v_norm": None,
            "x_norm": None,
            "z_norm": None,
        }
        session = self._session
        net = getattr(session, "net", None)
        if net is None:
            snapshot["reason"] = "no_net"
            return snapshot
        blocks = getattr(net, "blocks", None)
        if not blocks:
            snapshot["reason"] = "no_blocks"
            return snapshot
        module = blocks[-1]
        if not bool(getattr(module, "_learnable_gate", False)):
            snapshot["reason"] = "not_learnable_gate"
            return snapshot
        raw_getter = getattr(module, "gate_raw_value", None)
        getter = getattr(module, "gate_effective_value", None)
        parameter = getattr(module, "mask", None)
        if not callable(raw_getter) or not callable(getter) or parameter is None:
            snapshot["reason"] = "missing_accessors"
            return snapshot
        try:
            raw_value = float(raw_getter())
            value = float(getter())
        except (TypeError, ValueError, RuntimeError):
            snapshot["reason"] = "value_extraction_error"
            return snapshot
        snapshot["raw_value"] = raw_value
        snapshot["value"] = value
        # The effective accessor clamps to [0, 1]. Check the raw scalar too,
        # otherwise +Inf could be presented as a valid terminal 1.0 gate.
        if not math.isfinite(raw_value) or not math.isfinite(value):
            snapshot["reason"] = "nonfinite_value"
            return snapshot
        parameter_id = int(id(parameter))
        if self._newest_gate_param_id != parameter_id:
            snapshot["reason"] = "different_gate_param"
            return snapshot
        initial = self._newest_gate_initial_value
        if initial is None:
            snapshot["reason"] = "no_baseline"
            return snapshot
        if value > float(initial) + 1e-6:
            self._newest_gate_moved = True
        gradient = getattr(parameter, "grad", None)
        if gradient is not None and bool(torch.isfinite(gradient).all()):
            if bool(torch.any(torch.abs(gradient) > 0)):
                self._newest_gate_seen_gradient = True
        optimizer = getattr(session, "optimizer", None)
        in_optimizer = False
        if optimizer is not None:
            for group in getattr(optimizer, "param_groups", []):
                if any(parameter is candidate for candidate in group.get("params", [])):
                    in_optimizer = True
                    break
            try:
                state_entry = optimizer.state.get(parameter)
            except (AttributeError, TypeError):
                state_entry = None
            if isinstance(state_entry, dict) and bool(state_entry):
                self._newest_gate_seen_optimizer_state = True
            # Per-parameter optimizer telemetry (SF outer iterate + the
            # 1-D inner moments + the gate's own step counter). Diagnostics
            # only: a failure here leaves the fields unknown and must never
            # touch the admission decision below.
            try:
                snapshot.update(optimizer.param_diagnostics(parameter))
            except Exception:  # noqa: BLE001 -- telemetry must not gate admission
                pass
        snapshot["reason"] = "evaluated"
        snapshot["moved"] = bool(self._newest_gate_moved)
        snapshot["seen_gradient"] = bool(self._newest_gate_seen_gradient)
        snapshot["in_optimizer"] = bool(in_optimizer)
        snapshot["seen_optimizer_state"] = bool(
            self._newest_gate_seen_optimizer_state
        )
        snapshot["open"] = bool(
            value >= 1.0
            and self._newest_gate_moved
            and self._newest_gate_seen_gradient
            and in_optimizer
            and self._newest_gate_seen_optimizer_state
        )
        return snapshot

    def _newest_lego_gate_diagnostics(self) -> dict[str, Any]:
        """Public read of the newest-gate evidence, for round telemetry.

        Recomputed per call (no cache): the guards are attribute lookups,
        one optimizer dict lookup and a few (1,)-tensor norms, which is
        cheaper than the statefulness a cache would add on a per-round
        path.
        """
        return self._newest_lego_gate_snapshot()

    def _newest_lego_gates_open(self) -> bool:
        """Return true only when the newest learnable MSG gate is proven open.

        The initial Lego-composed base has no newly-added candidate, so the
        first saturation decision is allowed. After a commit the
        ``GateAwareNaturalTrigger`` calls this predicate before it can admit
        another Lego. A missing gate is treated as not proven, never as open.
        In addition to the terminal value, this requires evidence that the
        gate moved from its dock value, received a finite live gradient, and
        belongs to an optimizer state entry. This prevents a clamp or a
        detached parameter from masquerading as a trained gate.

        The evidence itself lives in ``_newest_lego_gate_snapshot()``; this
        predicate is exactly its ``open`` field, unchanged.
        """
        return bool(self._newest_lego_gate_snapshot()["open"])

    def _capture_newest_gate_baseline(self) -> None:
        """Start a fresh evidence record after a committed Lego or resume."""
        session = self._session
        net = getattr(session, "net", None)
        blocks = getattr(net, "blocks", None)
        if not blocks:
            self._newest_gate_param_id = None
            self._newest_gate_initial_value = None
            return
        module = blocks[-1]
        parameter = getattr(module, "mask", None)
        raw_getter = getattr(module, "gate_raw_value", None)
        getter = getattr(module, "gate_effective_value", None)
        if (
            parameter is None
            or not callable(raw_getter)
            or not callable(getter)
        ):
            self._newest_gate_param_id = None
            self._newest_gate_initial_value = None
            return
        try:
            raw_value = float(raw_getter())
            value = float(getter())
        except (TypeError, ValueError, RuntimeError):
            self._newest_gate_param_id = None
            self._newest_gate_initial_value = None
            return
        if not math.isfinite(raw_value) or not math.isfinite(value):
            self._newest_gate_param_id = None
            self._newest_gate_initial_value = None
            return
        self._newest_gate_param_id = int(id(parameter))
        # The checkpoint's effective value is the only stable baseline
        # available after reconstruction. A resumed gate at its dock value
        # will still need to move before reaching terminal-open; a resumed
        # gate already beyond that value carries its movement evidence.
        self._newest_gate_initial_value = value
        # A gate docked at the terminal effective value is already open;
        # requiring a strictly larger scalar movement would make admission
        # impossible for a clamp-bounded implementation. Gradient and
        # optimizer-state evidence remain mandatory below.
        # Resume does not waive movement evidence for a gate still below its
        # terminal value. A restored gate already at 1.0 is terminal by
        # definition; otherwise the live value must exceed this baseline.
        self._newest_gate_moved = bool(value >= 1.0)
        self._newest_gate_seen_gradient = False
        self._newest_gate_seen_optimizer_state = False

    def _growth_health_failed(self) -> bool:
        """HOLD requires K consecutive stall windows AND an unhealthy
        gradient -- loss alone stalling is not proof of a broken run.

        `[2026-08-21 fix]` Previously this method read only
        ``nonpositive_streak`` from the natural (loss-only) detector,
        completely bypassing the gradient signal. A real v9 campaign
        HOLD (round 623, grad_cv=0.45, grad_live_blocks=2 --
        gradients demonstrably alive) exposed the gap.

        `[2026-08-22 rev2]` When the admission wrapper publishes its
        own verdict (``StallGrowTrigger``, PLAN_STALL_GROW_TRIGGER.md),
        this method reads the wrapper's SYMMETRIC hold evidence:
        ``hold_streak >= stall_k`` (K consecutive stall windows with a
        dead/unbalanced gradient). Same K discipline as GROW, so the
        old race -- HOLD at streak 2 killing the run before GROW ever
        reached 3 while grad_cv oscillated near its 0.5 threshold --
        cannot recur. ``grad_cv=None`` during those windows counts as
        unhealthy: a break cannot be ruled out without the signal.
        Wrappers without ``hold_streak`` (bare detectors in tests,
        legacy composite) fall back to the original two-window +
        gradient-health check below, unchanged.
        """
        trigger = getattr(self, "_trigger", None)
        wrapped = getattr(trigger, "_wrapped", None)
        latest = getattr(wrapped, "latest", None)
        if callable(latest):
            latest = latest()
        if isinstance(latest, dict) and "hold_streak" in latest:
            k = getattr(wrapped, "stall_k", 3)
            try:
                return int(latest.get("hold_streak", 0)) >= int(k)
            except (TypeError, ValueError):
                return True
        natural = getattr(trigger, "natural", trigger)
        latest = getattr(natural, "latest", {})
        if callable(latest):
            latest = latest()
        try:
            latest_dict = dict(latest)
        except (TypeError, ValueError):
            return False
        if int(latest_dict.get("nonpositive_streak", 0)) < 2:
            return False
        grad_cv = latest_dict.get("grad_cv")
        if grad_cv is None:
            return True
        try:
            grad_cv_value = float(grad_cv)
        except (TypeError, ValueError):
            return True
        return not (
            math.isfinite(grad_cv_value) and grad_cv_value < DEFAULT_GRAD_CV_MAX
        )

    # ---- phase 1: growth ----
    def _build_growth_session(
        self,
        *,
        replay_specs: list[LegoSpec] | None,
    ) -> Any:
        """Build the growth graph.

        When ``replay_specs`` is non-empty, the recipe is a replay
        wrapper that returns the recorded specs in order, then falls
        back to the live tournament recipe.

        The graph is built via ``build_graph`` with:
          - ``recipe=`` (R1-FIX-1, the new injection seam);
          - a natural relative-slowdown detector with a terminal-gate
            admission barrier on the canonical scale-resolved path;
            the historical backstop exists only in the isolated TINY CPU
            compatibility seam;
          - the wired ``TrainLoop`` rebuilt from the base closing
            checkpoint (the spec's §4.1 hand-off).
        """
        from evolutionai.config.growth import resolve_lego_preset
        from evolutionai.config.presets import resolve_train
        from evolutionai.core.interfaces.lego import LegoSpec as _LegoSpec
        from evolutionai.data.corpus import MemmapCorpus
        from evolutionai.growth.saturation_detector import (
            StepBudgetSaturationDetector,
        )
        from evolutionai.model.lego.spec import build_lego_spec
        from evolutionai.orchestration.wiring import (
            build_graph,
            build_growth_controller,
            build_train_loop,
        )
        from evolutionai.training.grad_guard import NaNGuard
        from evolutionai.training.losses import CrossEntropyLoss
        from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
        from evolutionai.growth.lego_recipe import AlternatingLegoRecipe

        # ---- net: rebuild from the base spec (we already built it
        # in the base phase; rebuilding here keeps the driver
        # self-contained -- the base ckpt restore is handled by the
        # state-store restore in the resume path). ----
        from evolutionai.orchestration.wiring import build_base_network

        if self.base_spec is None:
            raise WiringError(
                "growth session requires a resolved BaseRunSpec; "
                "base resume wiring did not initialize it"
            )
        net = build_base_network(self.base_spec).to(self._device)
        # Apply the fresh-build init policy (mirrors build_base_network).

        # ---- loss / guard ----
        loss_fn = CrossEntropyLoss()
        grad_guard = NaNGuard()

        # ---- corpora ----
        # `[G1-FIX 2026-08-02]` The REAL corpus, via the injectable
        # factory. This block used to construct an in-memory
        # ``_TinyMemCorpus`` unconditionally, whose x and y were
        # INDEPENDENT random integers -- so the growth phase, the
        # tournament ranking and the regression gate all ran on pure
        # noise. See ``build_production_corpora``.
        train_corpus, val_corpus = self._corpus_factory(self.base_spec)
        assert_real_corpus(train_corpus, role="training")
        assert_real_corpus(val_corpus, role="validation")

        # `[G8-FIX 2026-08-02]` The validation signal must be
        # DETERMINISTIC: the same windows at every evaluation. The
        # engine's default ``EvalDriver`` draws 4 fresh random windows
        # per call (``evaluator.py:88``), which was measured at
        # sigma=0.2321 per evaluation on the real dev corpus -- larger
        # than every real val change inside this run's budget. Three
        # consumers read this number (rollback gate, saturation
        # trigger, observed predicate), so all three would have been
        # deciding on noise; the rollback gate in particular reduces to
        # a ~50/50 coin flip on a function-preserving dock.
        #
        # The stream DEFINITION is inherited from the base checkpoint
        # when there is one, so the growth phase scores exactly the
        # windows the base phase scored and the val curve continues on
        # ONE ruler -- the validation-side counterpart of inheriting
        # ``sampler_state`` for the training stream.
        evaluator = build_fixed_val_evaluator(
            val_corpus,
            self.base_spec,
            inherited_payload=self._inherited_val_stream_payload(),
            device=self._device,
        )

        # ---- optimizer ----
        # `[G2-FIX 2026-08-02]` The base phase trains with
        # ``SFNorMuonFactory`` (``train_base.py:341-345``); this used to
        # build ``AdamWFactory()``. ``_restore_base_into_session`` then
        # fed the base checkpoint's ``optim_state`` into the mismatched
        # optimiser and the run DIED at the hand-off:
        #   ValueError: loaded state dict has a different number of
        #   parameter groups     (SFNorMuon 2 groups vs AdamW 1)
        # It also made ``schedule=None`` wrong -- that choice is correct
        # only because sf_normuon is schedule-FREE; AdamW is not.
        #
        # ``warmup`` is left at the factory default (``None``) ON
        # PURPOSE. Per the factory's own standard policy (No Knob
        # Creep): a FULL-NET build gets no eta ramp, an ISLAND build --
        # a freshly docked block, which is every growth commit -- gets
        # ``NEW_BLOCK_WARMUP_STEPS``. Passing the base's explicit
        # ``warmup_steps`` would override that designed island ramp.
        # Measured: NEW_BLOCK_WARMUP_STEPS == 200 == the base's own
        # warmup, and a base checkpoint written with warmup=200 loads
        # cleanly into a warmup=None build (same 2 param groups).
        optim_factory = SFNorMuonFactory()
        # The growth controller builds its OWN optimizer; we feed the
        # session's ``optimizer`` ref through ``build_graph`` so
        # ``train_loop.optimizer`` and ``session.optimizer`` are
        # the SAME Python object.
        optim = optim_factory.build(
            net, lr=float(self.base_spec.lr), new_params=None,
            weight_decay=float(self.base_spec.weight_decay),
        )

        # ---- train loop (real TrainLoopImpl, NOT a stub). The
        # wiring factory builds the full object graph. ----
        train_loop = build_train_loop(
            net=net,
            corpus=train_corpus,
            optimizer=optim,
            schedule=None,
            loss_fn=loss_fn,
            grad_guard=grad_guard,
            device=self._device,
            eval_every=0,
            val_corpus=val_corpus,
            # `[G3-FIX 2026-08-02]` Mirror the base phase exactly
            # (``train_base.py:459-462``). These were hard-coded to
            # False / 1 / False, so the growth phase ran in a different
            # performance regime than the base it continues -- and the
            # measured micro_batch fill point assumes compile +
            # no-recompute. ``checkpoint_blocks = not compile_model``
            # is the base's own rule: activation recompute is what
            # compile replaces, so enabling both wastes the speedup.
            perf_fast=bool(self.base_spec.perf_fast),
            accum_steps=int(self.base_spec.accum_steps),
            checkpoint_blocks=not bool(self.base_spec.compile_model),
        )

        # ---- growth config: this is the AUTHORITATIVE config the
        # driver intends. The wiring (``build_graph``) builds its
        # OWN ``GrowthRunConfig`` from the ``config`` dict at
        # ``wiring.py:462-471``; every field the driver wants to
        # set MUST appear in the dict (the wiring reads it via
        # ``growth_cfg.get(key, default)`` and silently defaults
        # when the key is absent -- the §4.55 defect: the prior
        # code built a ``GrowthRunConfig`` here but never copied
        # ``regression_rollback_enabled`` into the dict, so the
        # engine's default of ``True`` silently won). The driver
        # uses the dict to also report the field diff (see
        # ``_audit_config_plumbing``). ----
        from evolutionai.core.types.records_growth import GrowthRunConfig

        # `[G4/G6-FIX 2026-08-02]` ``max_rounds`` was
        # ``growth_events`` because the old backstop fired every round,
        # so one round == one event. Under the canonical saturation + gate
        # trigger a round is a LOOK, not an event: most rounds train and
        # evaluate without growing. ``max_rounds`` is therefore the round
        # ceiling and "stop after N event records" is enforced by the
        # driver stop flag plus the explicit round-ceiling result.
        max_rounds = int(self.spec.max_rounds_cap)
        growth_config = GrowthRunConfig(
            max_rounds=max_rounds,
            # The actual event count is bounded by
            # ``self.spec.growth_events``; ``max_rounds_cap`` is a
            # SAFETY CEILING above it (the controller's loop checks
            # ``self._round < max_rounds`` so we must set max_rounds
            # to the configured safety ceiling; the detector decides whether
            # a round becomes an event.
            train_steps_per_round=int(self.spec.train_steps_per_round),
            integrate_max_steps=1,
            lr=float(self.base_spec.lr),
            weight_decay=float(self.base_spec.weight_decay),
            seed=int(self.spec.seed),
            # §4.55 USER DECISION: regression rollback STAYS ENABLED.
            # A rollback firing is evidence that the growth method is
            # wrong, and seeing that is the purpose of this run.
            # The driver's intent REACHES the engine via the config
            # dict (the prior code passed the wiring its own
            # GrowthRunConfig and never copied
            # ``regression_rollback_enabled`` into the dict, so the
            # engine silently defaulted to ``True`` -- the §4.55
            # defect). The spec-level knobs below let the test
            # surface override these for R13 (commit) / R14
            # (rollback).
            regression_rollback_enabled=bool(
                self.spec.regression_rollback_enabled
            ),
            regression_margin=float(self.spec.regression_margin),
            val_regression_eps=float(self.spec.val_regression_eps),
            # The wiring's historical ``None`` means the same default
            # cycle, but it cannot safely consume an explicit None key.
            # Carry the equivalent default tuple so this field is not
            # silently omitted from the driver's growth configuration.
            recipe_cycle=tuple(
                str(item) for item in self.spec.curated_lego_cycle
            ),
            # One-block trainable island post-commit. Keep the top-level
            # embedding/tail frozen too: the scale-1/5 data collection
            # measured a new-Lego-only island, and candidate probes already
            # use this same frozen-base regime. Without this field the live
            # post-commit optimizer would silently train embed/lm_head while
            # probes ranked candidates with them frozen.
            #
            # `[VERIFIED 2026-08-03]` This is CORRECT for a Lego-composed
            # base and does not need to scale with the base's block count.
            # ``apply_trainable_window`` freezes ``blocks[0 : len-n]``, so
            # ``n=1`` means "freeze everything except the newest Lego" --
            # identical intent whether the base is 10 plain blocks or 2
            # Legos. MEASURED on a 3-block net (2 base Legos + 1 grown):
            # frozen_count=2, per-block requires_grad [False, False, True].
            # (An audit read this as "freezes 1/2 of the base instead of
            # 1/10"; the whole base is frozen in BOTH forms.)
            #
            # The scale-1/5 measurement also exposed that the old helper only
            # touched ``net.blocks`` and left the tied embedding/head tail
            # trainable. ``trainable_top_level=False`` below closes that
            # mismatch: candidate probes and live post-commit training now
            # both freeze the inherited embedding, final norm and tied head.
            #
            # `[R3 2026-08-15]` Resolved HERE (BEFORE the
            # ``GrowthRunConfig`` is constructed) so the call site does
            # not rely on the wiring's engine-level default
            # (``wiring.py:530-531`` is ``2``, NOT ``1``). ``None`` ->
            # literal ``1`` preserves byte-identical behaviour for every
            # existing arm A/B caller; the full-feature campaign driver
            # passes ``trainable_window_blocks=2`` (R3's 2-Lego sliding
            # window). Resolution happens at the wiring boundary so the
            # audit / `_audit_config_plumbing` reports the EXACT value
            # the engine receives -- not ``None`` or a stale literal.
            trainable_window_blocks=(
                int(self._trainable_window_blocks_requested)
                if self._trainable_window_blocks_requested is not None
                else 1
            ),
            trainable_top_level=False,
            # The wiring computes the real catalog_hash via
            # ``compute_catalog_hash()`` at base-build time and
            # threads it into the engine's ``GrowthRunConfig``. We
            # pass an empty string here as a "not yet computed"
            # marker; the engine overrides it.
            catalog_hash="",
        )
        # The real catalog hash is captured at base-build time inside
        # ``build_graph``; we don't need to thread it manually.
        # Stash the authoritative config so the runner can reason
        # about rollback reasons (see ``_on_round_end``).
        self._growth_config = growth_config

        # ---- detector: natural saturation plus a hard gate barrier ----
        # The observed predicate is recorded separately; it does not grant
        # admission. No wall-clock backstop is allowed to add capacity.
        natural_detector = RelativeSlowdownDetector(
            # The gradient clause reads the LIVE net, so it is bound
            # after the session exists (below). Until then the rule
            # cannot see gradients and correctly refuses to fire.
            grad_cv_fn=lambda: grad_balance_cv(
                self._session.net if self._session is not None else None
            ),
            grad_live_fn=lambda: grad_balance(
                self._session.net if self._session is not None else None
            )[1],
        )
        if self.spec.base_scale is None:
            # Isolated CPU/TINY test seam only. The historical backstop is
            # never reachable from the canonical scale-resolved production
            # spec, but retaining it here keeps old controller plumbing tests
            # deterministic without making a production growth decision.
            trigger_detector = NaturalOrBackstopTrigger(
                natural_detector,
                interval_seconds=float(self.spec.growth_interval_seconds),
                clock=time.perf_counter,
            )
        else:
            # Gateless experiments (e.g. growth_selection arm C) inject
            # ``wrap_natural_detector`` to skip the ``GateAwareNaturalTrigger``
            # barrier entirely (their block carries no scalar gate, so the
            # gate-open barrier would deadlock the run, per
            # ``SPEC_gateless_residual_growth_block.md`` §1's verified
            # finding). ``None`` (every other caller, including arms A
            # and B) preserves the production wrap byte-for-byte.
            if self._wrap_natural_detector is not None:
                trigger_detector = self._wrap_natural_detector(natural_detector)
            else:
                trigger_detector = GateAwareNaturalTrigger(
                    natural_detector,
                    gate_open_fn=self._newest_lego_gates_open,
                    clock=time.perf_counter,
                    gate_confirmation_windows=3,
                    gate_diagnostics_fn=self._newest_lego_gate_diagnostics,
                )
        self._trigger = trigger_detector

        # ---- the wiring: build_graph. We pass ``recipe=None`` and
        # build the real recipe AFTER ``self._session`` is set --
        # the recipe factory dereferences ``self._session.net`` /
        # ``self._session.optimizer`` so the session must exist first
        # (RUN_SPEC.md §4.2 -- the live recipe is wired to the
        # live net+optim so the tournament probes the live state). ----
        # DEFECT FIX (§4.55): every field that ``growth_config`` SETS
        # explicitly MUST appear in the dict. ``dict.get`` defaults
        # silently drop the driver's intent otherwise. We carry
        # ``growth_config`` as the source of truth and project it
        # into the dict explicitly.
        growth_dict: dict[str, Any] = {
            "max_rounds": int(growth_config.max_rounds),
            "train_steps_per_round": int(growth_config.train_steps_per_round),
            "integrate_max_steps": int(growth_config.integrate_max_steps),
            "lr": float(growth_config.lr),
            "weight_decay": float(growth_config.weight_decay),
            "seed": int(growth_config.seed),
            "regression_rollback_enabled": bool(
                growth_config.regression_rollback_enabled
            ),
            "regression_margin": float(growth_config.regression_margin),
            "val_regression_eps": float(growth_config.val_regression_eps),
            "recipe_cycle": (
                None
                if growth_config.recipe_cycle is None
                else tuple(str(item) for item in growth_config.recipe_cycle)
            ),
            "trainable_window_blocks": int(growth_config.trainable_window_blocks),
            "trainable_top_level": bool(growth_config.trainable_top_level),
            "dock_cross_kind": str(growth_config.dock_cross_kind),
            # The SlopeSaturationDetector is the wiring's default
            # detector when ``detector=None``; the driver's BACKSTOP
            # detector is injected via ``detector=backstop_detector``
            # below, so the dict's min_history/window/slope_threshold
            # are inert (they are only consulted when no detector is
            # passed). We keep them for an honest audit: the engine
            # COULD read them if the driver ever drops the override.
            "min_history": 1,
            "window": 2,
            "slope_threshold": math.inf,
        }
        # Stash the audited diff so the run status record can report
        # which fields the driver intended vs. what reached the engine
        # (RUN_SPEC.md §4.55 deliverable #1).
        self._config_field_audit = _audit_config_plumbing(
            growth_config, growth_dict,
        )
        config = {
            "model": {
                "dim": int(self.base_spec.dim),
                "vocab_size": int(self.base_spec.vocab_size),
                "max_seq_len": int(self.base_spec.seq_len),
                "n_blocks": int(self.base_spec.n_layers),
                "n_heads": int(self.base_spec.n_heads),
                "head_dim": int(self.base_spec.head_dim),
                "batch_size": int(self.base_spec.micro_batch),
            },
            "growth": growth_dict,
            "freeze": {"thaw_steps": 2},
            "consolidation": {"ratio": 0.0, "min_samples": 1, "seed": 0},
            "warm_steps": 0,
        }
        session = build_graph(
            config=config,
            train_loop=train_loop,
            corpus=train_corpus,
            val_corpus=val_corpus,
            optimizer_factory=optim_factory,
            detector=trigger_detector,
            # `[G5-ROOT-FIX 2026-08-03]` Re-fit the batch plan after every
            # commit. The engine already exposes this hook
            # (``growth_controller.py:625`` calls it right after
            # ``_commits += 1``); this driver simply never passed one, so
            # the plan chosen for the 2-block base stayed pinned as the
            # model grew.
            #
            # That omission is the ROOT CAUSE of the 2026-08-03 run: the
            # growth phase wanted 14.72 GB of a 15.51 GB card, OOMed on
            # every step, and -- because nothing checks ``steps_used`` --
            # spun 7,140 rounds over 3.4 hours taking ZERO training
            # steps. See ``findings_2026-08-03_g5_first_run.md``.
            batch_plan_fn=self._refit_batch_plan,
            # The callback refreshes the observed-predicate verdict and
            # checkpoints after a successful commit. The engine invokes
            # it after incrementing ``_commits``; replay is ignored while
            # ``_checkpointing_active`` is false.
            on_round_end=self._on_round_end,
            recipe=None,  # injected below after self._session is set
            # ``net=`` seam (§4.0, the SECOND permitted engine edit). The
            # driver already built the trained hybrid base above.
            # ``config["model"]`` carries only dim / vocab_size /
            # max_seq_len / n_blocks / n_heads / head_dim, so letting the
            # wiring build its own net silently drops ffn_mult,
            # factorized_emb_rank, qk_norm and the cross-connection specs
            # -- the growth phase would then grow a DIFFERENT model than
            # the base phase trained. Measured before the fix at
            # production scale: 38,448,255 -> 43,815,744 params,
            # ffn_mult 3->4, rank 320->0, qk_norm on->off, cross 6-9->none.
            net=net,
            # ``evaluator=`` seam (§4.0, the THIRD permitted engine edit).
            # See the G8 note at the corpora block above: a real dev
            # corpus is necessary but not sufficient, because the
            # engine's default evaluator re-samples 4 windows on every
            # call.
            evaluator=evaluator,
            masked_block_factory=self._masked_block_factory,
        )
        # Production wiring: the round logger is part of the real driver,
        # not a G5-only monkeypatch. It is decision-transparent, but strict
        # about durability: a growth verdict without a synced row is not a
        # trustworthy verdict. The G5 harness reuses this wrapper when it is
        # already present, preventing accidental double logging.
        round_logger = RoundLogger(
            trigger_detector,
            run_dir=self.run_dir,
            log_filename="round_log.jsonl",
            strict_io=True,
            shadow_metrics_fn=self._shadow_metrics_fn,
        )
        session.growth_controller._detector = round_logger
        self._trigger = round_logger
        self._round_logger = round_logger
        if session.net is not net:
            raise RuntimeError(
                "build_graph did not honour the ``net=`` seam: session.net "
                "must be the SAME object built by build_base_network(). "
                "The growth phase would otherwise grow a different model "
                "than the base phase trained (RUN_SPEC.md §4.0 / R16)."
            )
        # `[G8-FIX 2026-08-02]` The evaluator the CONTROLLER ended up
        # holding must be the deterministic one. Checking the local
        # variable would prove nothing -- the defect being guarded
        # against is precisely the wiring building its own
        # ``EvalDriver`` and the driver's intent never arriving, which
        # is the same silent-default class as the §4.55 config drift.
        live_evaluator = getattr(session.growth_controller, "_evaluator", None)
        if not is_deterministic_evaluator(live_evaluator):
            raise RuntimeError(
                f"KosuADriver: the growth controller's validation source is "
                f"{type(live_evaluator).__name__}, which re-samples its "
                f"windows on every call. Measured on the real dev corpus: "
                f"sigma=0.2321 per evaluation, against real val changes of "
                f"0.0030-0.4056 inside this run's budget. The rollback gate "
                f"would then decide by coin flip and the growth trigger "
                f"would read noise -- the run's central data (which lego "
                f"survived) would be random. Refusing to start."
            )
        # Audit the object the composition root actually constructed, not
        # only the dict that was handed to it. This keeps the report honest
        # if wiring defaults or coercion change independently of this driver.
        self._config_field_audit = _audit_config_plumbing(
            growth_config,
            growth_dict,
            engine_config=session.growth_controller.config,
        )
        # The session's net/optim are the LIVE ones the growth
        # controller will mutate. Re-point the train loop to them so
        # step() and grow() share one object (mirrors grow.py:1349-1352).
        session.net.to(self._device)
        train_loop.net = session.net
        train_loop.optimizer = session.optimizer
        # Assign self._session BEFORE building the recipe so the
        # recipe factory can read the live net+optim.
        self._session = session
        # Load the base closing checkpoint into the session. The
        # spec's §4.1 hand-off: base phase writes ``base_closing.pt``;
        # we restore that into the wired net+optim here.
        self._restore_base(session)
        # Now install the real recipe: replay (with live fallback) or
        # pure live. The recipe factory ``self._make_live_recipe_for_event``
        # dereferences ``self._session.net`` etc, so the assignment
        # above MUST precede this call.
        if replay_specs is not None and len(replay_specs) > 0:
            recipe = _replay_live_recipe(
                list(replay_specs),
                live_recipe_factory=self._make_live_recipe_for_event,
                event_index=0,  # the factory receives the correct index
            )
        else:
            recipe = self._make_live_recipe_for_event(0)
        session.growth_controller._recipe = recipe
        session.recipe = recipe
        return session

    def _refit_batch_plan(self, net: Any) -> Any:
        """Re-fit the batch plan against the GROWN network. Post-commit hook.

        `[G5-ROOT-FIX 2026-08-03]` Two ready-made parts, no new machinery:

          * ``wiring.autofit_batch_plan`` -- THE central VRAM autofit.
            Passing the CURRENT plan's ``target_tokens_per_step`` keeps the
            effective batch (and therefore the swept LR) unchanged while
            ``micro_batch`` falls and ``accum_steps`` rises.
          * ``batch_policy.apply_batch_plan`` -- propagates the new plan to
            the train loop, both corpora and the growth controller in
            lock-step. The controller ignores this hook's return value, so
            the side effect must happen HERE.

        `[HOTFIX 2026-08-03]` The contract is split by surface:

          * **Replay path (live-vs-replay gate ``_checkpointing_active=False``)**:
            the hook is a NO-OP. Replaying commits through the same
            controller would otherwise resize the corpora mid-replay and
            drop a recorded spec -- the ``_checkpointing_active`` guard is
            the explicit ``on_round_end`` / ``batch_plan_fn`` checkpoint.

          * **CPU / no-CUDA path (``base_device="cpu"`` OR CUDA unavailable)**:
            also a no-op. The probe is VRAM-shaped and cannot measure
            anything on CPU; silently shrinking the batch is precisely the
            "cost a growth event" defect the autofit itself was built to
            replace.

          * **Production path (``base_device="cuda", base_autofit=True``)**:
            NO SILENT FALLBACK. No feasible plan, any CUDA / autofit
            error, or an atomic-apply failure must raise
            :class:`evolutionai.core.errors.WiringError` from THIS
            experiment-lane caller (the engine-side controller will
            re-raise it unchanged). The next segment cannot be trained
            on an unpinned batch plan, so the run aborts rather than
            continuing blind.

        ``target_vram_gb`` is read from ``BaseRunSpec.autofit_target_vram_gb``
        (the default is 14.0 GiB), the probe upper bound from
        ``BaseRunSpec.autofit_micro_batch_high``, and the effective-token
        target is the scale anchor (``anchor_mb * anchor_accum * anchor_seq``).
        Atomic ``apply_batch_plan`` restores every consumer on a partial
        failure; the exception then propagates to the controller and aborts
        the run.
        """
        session = self._session
        if session is None:
            return None
        # REPLAY MUST NOT RE-FIT. Resume replays committed Legos through
        # the same controller, so this hook fires there too -- and
        # ``apply_batch_plan`` would resize the corpora mid-replay,
        # changing the very state the replay is supposed to reproduce.
        # (Measured: it dropped a replayed spec and turned
        # ``test_public_resume_with_corrupted_winner_is_a_hard_stop``
        # red.) ``_checkpointing_active`` is the driver's existing
        # live-vs-replay flag; ``_on_round_end`` gates on the same one.
        if not self._checkpointing_active:
            return None
        import torch as _torch

        # The seam lives on ``_KosuASpec`` (the experiment entry spec),
        # not on ``BaseRunSpec``. The latter owns the numeric batch/VRAM
        # policy, while this narrow device/autofit seam must remain visible
        # to the driver so CPU tests cannot accidentally enter the CUDA
        # refit path.
        base_device_value = str(getattr(self.spec, "base_device", "") or "")
        base_autofit_value = bool(getattr(self.spec, "base_autofit", False))
        if base_device_value == "cpu":
            # Explicit CPU test seam -- a no-op is the documented behaviour
            # and matches the legacy CPU test path. A production run that
            # lands here is a deliberate spec drift; raise so it cannot be
            # confused with autofit success.
            if base_autofit_value:
                from evolutionai.core.errors import WiringError
                raise WiringError(
                    "_refit_batch_plan: production seam requested cuda + "
                    "autofit but the spec carries base_device='cpu'; "
                    "refusing to silently swallow a CUDA/autofit miss."
                )
            return None
        if not _torch.cuda.is_available():
            from evolutionai.core.errors import WiringError
            raise WiringError(
                "_refit_batch_plan: production seam requested cuda + "
                "autofit but torch.cuda.is_available() is False; a no-op "
                "would silently shrink the batch and the run would OOM."
            )
        # ---- derive the effective-token target from the scale anchor ----
        # Use the SAME anchor resolution ``scaled_lego_base`` uses; never
        # duplicate a numeric literal here. ``BaseRunSpec`` owns the
        # autofit upper bound / target VRAM (the in-spec knobs the
        # production policy reads).
        from evolutionai.core.errors import WiringError

        from scale_profile import (  # noqa: PLC0415 -- lazy, experiment-only import
            anchor_for_scale,
        )

        current = getattr(session.growth_controller, "_active_batch_plan", None)
        anchor = anchor_for_scale(float(self.spec.base_scale))
        if anchor is not None:
            _anchor_lr, anchor_mb, anchor_accum, anchor_seq = anchor
            anchor_target = int(anchor_mb) * int(anchor_accum) * int(anchor_seq)
        else:
            # Fall back to the spec's measured fill point when the scale
            # is not on the measured anchor ladder (e.g. the tiny test
            # path's own scale, where the anchor resolver returns None).
            anchor_target = (
                int(current.target_tokens_per_step)
                if current is not None
                else int(self.base_spec.micro_batch)
                * int(self.base_spec.accum_steps)
                * int(self.base_spec.seq_len)
            )
        target_tokens = int(anchor_target)
        seq_len = int(self.base_spec.seq_len)
        effective_cap = max(1, target_tokens // seq_len)
        try:
            from evolutionai.orchestration import wiring as _wiring
            from evolutionai.training.batch_policy import apply_batch_plan
            from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory

            plan = _wiring.autofit_batch_plan(
                net,
                optimizer_factory=SFNorMuonFactory(
                    warmup=int(self.base_spec.warmup_steps)
                ),
                seq_len=seq_len,
                perf_fast=bool(self.base_spec.perf_fast),
                device=str(self._device),
                target_vram_gb=float(self.base_spec.autofit_target_vram_gb),
                target_tokens=target_tokens,
                micro_batch_high=min(
                    int(self.base_spec.autofit_micro_batch_high),
                    effective_cap,
                    int(self.base_spec.micro_batch),
                ),
                # Re-probe the same activation policy the live loop uses.
                # ``compile_model=True`` means checkpointing is disabled in
                # ``build_train_loop``; measuring the default checkpointed
                # path would understate the real growth peak.
                checkpoint_blocks=not bool(self.base_spec.compile_model),
            )
            chosen = int(plan.micro_batch)
            snapped = max(
                d
                for d in range(1, effective_cap + 1)
                if effective_cap % d == 0 and d <= chosen
            )
            plan = dataclasses.replace(
                plan,
                micro_batch=snapped,
                accum_steps=effective_cap // snapped,
                effective_tokens=snapped * (effective_cap // snapped) * seq_len,
            )
            apply_batch_plan(
                plan=plan,
                train_loop=session.train_loop,
                train_corpus=session.train_corpus,
                val_corpus=session.val_corpus,
                growth_controller=session.growth_controller,
            )
            print(
                f"[batch-refit] micro_batch={plan.micro_batch} "
                f"accum={plan.accum_steps} effective={plan.effective_tokens} tok/step",
                file=sys.stderr,
            )
            return plan
        except WiringError:
            # Already typed -- propagate unchanged.
            raise
        except Exception as exc:
            # The lower-level autofit / apply-batch-plan failure is NOT
            # safe to swallow on the production path: a re-fit that
            # cannot fit anything must NOT let the run continue blind.
            # ``GrowthControllerImpl.run`` catches the generic
            # ``Exception`` for rollback; we raise ``WiringError``
            # BEFORE that catch so the run aborts loudly.
            raise WiringError(
                f"_refit_batch_plan: required post-commit re-fit failed "
                f"on the production path ({exc!r}). The run cannot "
                "continue on a stale or unfit batch plan."
            ) from exc

    def _on_round_end(self, _round_idx: int) -> None:
        """Refresh observation, record outcome, and checkpoint each round.

        ``GrowthControllerImpl`` calls this hook from ``_end_round``
        after EVERY round (no-grow, rollback, AND commit). The hook
        has three responsibilities:

        1. **Outcome attribution (§4.55).** The tournament recipe
           writes the event record BEFORE the commit (RUN_SPEC.md
           §4.4 -- log-before-commit). After the controller decides
           commit/rollback, this hook MUTATES the trailing event
           record in-place: it appends ``outcome`` (committed or
           rolled_back) and, on rollback, ``rollback_reason``. The
           log stays at-or-ahead of the checkpoint; the record is
           fsynced on append and the rewrite is itself fsynced.

        2. **Per-event checkpointing (Defect 2 fix).** On a commit
           we save a fresh run-state snapshot; rollback rounds do
           NOT overwrite the last good checkpoint.

        3. **Observed-predicate refresh (§4.2).** The predicate's
           verdict is updated so the NEXT event's ``trigger`` tag
           reflects the latest controller history.

        4. **Intermediate debug checkpointing (§3.1, opt-in).** When
           ``spec.debug_ckpt_round_interval`` is non-zero, a
           ``periodic_debug``-kind snapshot fires every N rounds via
           the SAME ``save_run_state`` writer used for commit /
           ceiling saves. It is independent of the round's OUTCOME
           (fires on no-grow rounds too -- that is the entire point,
           per SPEC §3.1), but it is NOT independent of the replay
           flag: it only runs once ``_checkpointing_active`` is
           ``True`` (live round loop), exactly like the commit-only
           path below it. [ALIGN-FIX 2026-08-11] A later pipeline
           round moved this call BEFORE the ``_checkpointing_active``
           guard, reintroducing the exact CRITICAL defect the SPEC's
           first spec-critic pass caught (writing a checkpoint of a
           partially-reconstructed replay topology into the manifest,
           corrupting the next resume's fingerprint cross-check).
           Restored to the SPEC-mandated placement: after the guard,
           before outcome-gating.
        """
        self._observe_history()
        if not self._checkpointing_active or self._session is None:
            # The base phase has no growth session to snapshot, and a
            # replay round (rebuilding the architecture from recorded
            # winners on resume) must NEVER be checkpointed -- neither
            # the commit-only path below NOR the periodic debug path
            # can run against a partially-reconstructed net/optimizer.
            return
        # Outcome annotation runs FIRST (HIGH defect #1 fix): on a
        # commit round it mutates the trailing event-log record with
        # outcome="committed" BEFORE the periodic save below captures
        # a snapshot. The opposite order leaves a window where an
        # interrupt strands a checkpoint whose trailing record is
        # still unset -- resume's replay excludes that event, and the
        # next fingerprint cross-check hard-stops on the topology
        # mismatch. This holds for no-grow rounds too (outcome=None
        # still resolves first, harmlessly).
        outcome = self._record_round_outcome()
        # Fires on EVERY live round regardless of outcome (no-grow
        # rounds included -- SPEC §3.1's entire point), but only
        # reaches here once the guard above has already proven this
        # is a live, non-replay round with a real session, and only
        # after the outcome annotation above has landed.
        self._maybe_save_periodic_debug_checkpoint(_round_idx)
        if outcome is None:
            return
        # `[G4 2026-08-02]` A COMMIT starts a new segment: the fresh
        # capacity produces a fresh fast drop, and the next trigger has
        # to be judged against THAT drop. Without the reset the ratio
        # -- which decays monotonically inside a segment -- stays below
        # threshold forever and the trigger fires every round, i.e. the
        # "grow every step" defect wearing a measured-looking number.
        #
        # A ROLLBACK must NOT reset. The log is written BEFORE the
        # commit (§4.4 log-before-commit), so a rolled-back event still
        # lands in the event log and still reaches the checkpoint write
        # below -- deliberately, since a rollback snapshot is the
        # restored pre-grow state. But nothing was added to the model,
        # so the segment continues and its reference must stand.
        # Re-baselining here would compare the next rounds against a
        # drop that no capacity change produced.
        if outcome == "committed":
            self._capture_newest_gate_baseline()
            trigger = getattr(self, "_trigger", None)
            if trigger is not None:
                history = getattr(
                    self._session.growth_controller, "_history", None
                )
                if history is None:
                    raise WiringError(
                        "committed growth event has no validation history; "
                        "cannot re-arm the gate admission barrier"
                    )
                trigger.note_growth_event(len(history))
        n_done = self._event_log_size()
        if n_done <= self._checkpointed_events:
            return
        self._save_run_state_after_commit()
        self._checkpointed_events = n_done

    def _record_round_outcome(self) -> str | None:
        """Compare the controller's commit/rollback counters before
        and after the just-completed round; update the trailing event
        record with the outcome + rollback reason.

        Called from ``_on_round_end`` after every round. The recipe
        wrote the event record with ``outcome`` unset (the record
        commits before the controller decides). This hook mutates
        the trailing record to reflect the controller's verdict.

        Edge cases:
          - No session yet (constructor / unit test stub): no-op.
          - No growth event in this round (no-grow): no outcome to
            record because the recipe never wrote a record.
          - Rollback: the record update carries
            ``outcome="rolled_back"`` and a best-effort
            ``rollback_reason`` (see ``_classify_rollback_reason``).
        """
        if self._session is None:
            return None
        controller = self._session.growth_controller
        commits = int(getattr(controller, "_commits", 0))
        rollbacks = int(getattr(controller, "_rollbacks", 0))
        prev_commits = int(self._last_known_commits)
        prev_rollbacks = int(self._last_known_rollbacks)
        # Detect deltas. The controller increments these counters
        # INSIDE the round (before ``_end_round``), so the diff at
        # this point is the outcome of THIS round.
        if commits > prev_commits:
            outcome = "committed"
            reason: str | None = None
        elif rollbacks > prev_rollbacks:
            outcome = "rolled_back"
            reason = self._classify_rollback_reason()
        else:
            # No-grow round (detector said no); the recipe never
            # wrote a record, so there is nothing to mutate.
            self._last_known_commits = commits
            self._last_known_rollbacks = rollbacks
            return None
        self._last_known_commits = commits
        self._last_known_rollbacks = rollbacks
        self._update_event_outcome(outcome, reason)
        return outcome

    def _classify_rollback_reason(self) -> str:
        """Best-effort rollback reason classifier.

        The engine's ``GrowthControllerImpl`` currently exposes no
        rollback-reason value -- the four rollback paths (identity check,
        integrate failure, regression, swallowed exception) all call
        ``_on_rollback()`` with the same effect. Prefer a reason exposed by
        a newer engine if present, then classify deterministically from the
        controller's configuration:

        - ``regression`` when the controller's regression check
          is enabled (the engine's default rollback path on a
          post-integrate val-loss regression).
        - ``engine_rollback`` when the regression check is disabled
          (the rollback must be identity_check / integrate_fail /
          exception -- the engine groups them under one bucket).
        - ``identity_check`` / ``integrate_fail`` / ``exception``
          are returned when the controller's post-round state lets
          us distinguish them (the controller restores the net on
          ALL rollback paths, so the net state alone is not
          discriminating; we use the controller's config knobs
          instead).

        The classifier is intentionally conservative: a wrong
        classification is worse than the placeholder
        ``engine_rollback``, because findings.md may be cited
        downstream. The ``regression`` classification is the one
        the §4.55 task targets and is achievable deterministically
        from the config.
        """
        controller = self._session.growth_controller if self._session is not None else None
        for attribute in ("last_rollback_reason", "_last_rollback_reason"):
            reason = getattr(controller, attribute, None)
            if reason:
                return str(reason)
        cfg = self._growth_config
        if cfg is None:
            return "engine_rollback"
        if bool(getattr(cfg, "regression_rollback_enabled", False)):
            return "regression"
        return "engine_rollback"

    def _update_event_outcome(
        self, outcome: str, rollback_reason: str | None,
    ) -> None:
        """Rewrite the trailing event record with ``outcome`` (and
        ``rollback_reason`` when rolling back).

        The event log is JSONL; we read all records, mutate the
        last one, and rewrite the file atomically (tmp -> fsync ->
        replace). The record's ``event_index`` is unchanged so the
        resume path's cross-check still works.

        A trailing record that already carries the same outcome is
        treated as a no-op (idempotent; replay path may re-enter
        this hook). A missing trailing record is silently skipped
        (the recipe hasn't written yet -- the caller patches it on
        the next ``_record_round_outcome`` invocation).
        """
        path = _event_log_path(self.run_dir, self.spec)
        if not path.exists():
            return
        records = _read_event_log(self.run_dir, self.spec)
        if not records:
            return
        last = records[-1]
        if str(last.get("outcome", "")) == outcome:
            return  # already annotated; idempotent
        last = dict(last)
        last["outcome"] = str(outcome)
        if outcome == "rolled_back":
            last["rollback_reason"] = (
                str(rollback_reason) if rollback_reason else "engine_rollback"
            )
        elif "rollback_reason" in last:
            # Belt-and-suspenders: a committed record must not
            # carry a stale rollback_reason.
            last.pop("rollback_reason", None)
        records[-1] = last
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp), str(path))
        try:
            dir_fd = os.open(
                str(path.parent),
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
            )
        except (OSError, AttributeError):
            dir_fd = -1
        if dir_fd >= 0:
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)

    def _save_run_state_after_commit(self) -> None:
        """Defect 2 fix: persist a checkpoint AFTER a committed event.

        Called by ``_on_round_end`` after the controller has resolved the
        event as either a commit or rollback. The event log entry was
        written by ``recipe.next()`` BEFORE the controller's decision; this
        write happens AFTER the decision, so the record and checkpoint are
        aligned for both outcomes. A rollback snapshot is the restored
        pre-grow state, which lets resume keep the event as data without
        replaying its winner as a dock. If publication fails after a committed
        record is written, the resume crash-window check hard-stops rather than
        silently discarding and re-deciding that committed event.
        """
        from evolutionai.model.catalog import compute_catalog_hash

        n_done = self._event_log_size()
        if n_done <= 0:
            return
        try:
            save_run_state(
                self.run_dir,
                self.spec,
                net=self._session.net,
                optim=self._session.optimizer,
                state_store=self._session.state_store,
                event_index=int(n_done) - 1,
                catalog_hash=compute_catalog_hash(),
            )
        except Exception as exc:
            # This hook runs after the controller has committed. Let the
            # RoundEndHookError boundary abort the run; never let the
            # controller reinterpret a durable-publication failure as a
            # model rollback or continue with an uncheckpointed commit.
            raise WiringError(
                "post-commit checkpoint publication failed; the run is "
                "stopped before another growth decision"
            ) from exc
        self._assert_frozen_base(self._session.net)

    def _maybe_save_periodic_debug_checkpoint(self, round_idx: int) -> None:
        """Opt-in intermediate checkpoint, independent of growth outcome.

        No-op when the feature is off (default) or no session exists yet
        (base phase). When on, fires every ``debug_ckpt_round_interval``
        rounds via the SAME save_run_state writer _save_run_state_after_
        commit/_save_resumable_checkpoint_for_ceiling already use, tagged
        checkpoint_kind="periodic_debug" so it is distinguishable in the
        manifest from growth-boundary/ceiling checkpoints. A write failure
        here must NOT abort the run (unlike the post-commit save, which
        intentionally is fatal) -- a debug convenience missing one sample
        is not worth stopping an otherwise-healthy run over.
        """
        interval = int(self.spec.debug_ckpt_round_interval)
        if interval <= 0 or self._session is None:
            return
        # ``_on_round_end`` is invoked with the controller's 1-based
        # ``_round_idx`` (the first round of a segment is round 1 -- the
        # per-round hook runs AFTER the round, so the index is the
        # just-completed round). The SPEC promises a checkpoint at round
        # N, 2N, 3N, ... -- the exact multiples of N, no off-by-one.
        if int(round_idx) % interval != 0:
            return
        from evolutionai.model.catalog import compute_catalog_hash

        n_done = self._event_log_size()
        try:
            save_run_state(
                self.run_dir,
                self.spec,
                net=self._session.net,
                optim=self._session.optimizer,
                state_store=self._session.state_store,
                event_index=int(n_done) - 1,
                catalog_hash=compute_catalog_hash(),
                checkpoint_kind="periodic_debug",
            )
        except Exception as exc:
            print(
                f"[run_kosu_a] WARNING: periodic debug checkpoint at round "
                f"{round_idx} failed (non-fatal): {exc!r}",
                file=sys.stderr,
            )

    def _emergency_save_on_interrupt(self) -> None:
        """Best-effort checkpoint on Ctrl-C; no-op before a session exists.

        Documented stop path is the STOP sentinel (§3.2). Ctrl-C is only
        a safety net: it can land mid-step, so this method saves
        whatever the session's LAST completed state is -- it does not
        guarantee zero additional lost work, only that this interrupt
        does not lose MORE than that. A write failure here does NOT
        mask the original ``KeyboardInterrupt`` -- the caller in
        ``run()`` re-raises unconditionally.
        """
        if self._session is None:
            return
        from evolutionai.model.catalog import compute_catalog_hash

        n_done = self._event_log_size()
        save_run_state(
            self.run_dir,
            self.spec,
            net=self._session.net,
            optim=self._session.optimizer,
            state_store=self._session.state_store,
            event_index=int(n_done) - 1,
            catalog_hash=compute_catalog_hash(),
            checkpoint_kind="interrupt_emergency",
        )

    def _inherited_val_stream_payload(self) -> dict | None:
        """The base checkpoint's fixed-val-stream DEFINITION, if any.

        `[G8 2026-08-02]` ``train_base.py:478`` persists the stream as
        ``extra["val_stream"]`` -- the seed plus the window start
        indices, a few KB, never the tensors. Reusing it makes the
        growth phase score exactly the windows the base phase scored,
        so the two val curves are one continuous series.

        Returns ``None`` when there is no base checkpoint yet (a test
        fixture, or the growth session being built before the base
        phase has run); the caller then creates an equivalent stream
        from the base spec's own val geometry. A checkpoint that
        exists but carries no ``val_stream`` also returns ``None``
        rather than raising: older checkpoints predate the field, and
        an equivalent stream is still deterministic -- only the
        continuity with the base curve is lost.
        """
        base_ckpt = self.run_dir / self.spec.base_ckpt_name
        if not base_ckpt.exists():
            return None
        import torch as _torch

        payload = _torch.load(
            base_ckpt, map_location="cpu", weights_only=True, mmap=True
        )
        stream = (payload.get("extra") or {}).get("val_stream")
        return dict(stream) if stream else None

    def _restore_base_into_session(self, session: Any) -> None:
        """Restore the base closing checkpoint into the session's net+optim.

        The state_store.restore path mirrors ``scripts/grow.py:_restore_run_state_checkpoint``
        at the byte-exact level. The snapshot was captured in
        ``save_run_state`` AFTER the base phase, so it carries the
        pre-growth state.

        Missing-checkpoint discipline (RUN_SPEC.md §4.3): this used to
        ``return`` silently, so an absent base checkpoint -- the base
        phase died, was interrupted, or its write failed -- meant the
        growth phase trained a randomly-initialised network and
        reported success. That is a hard stop now. It is the same
        silent-default failure class as the config-drift defect: the
        driver's intent never reaches the engine and nothing says so.
        """
        from evolutionai.training.checkpoint import AtomicCheckpointStore

        base_ckpt = self.run_dir / self.spec.base_ckpt_name
        if not base_ckpt.exists():
            raise FileNotFoundError(
                f"KosuADriver._restore_base_into_session: the base phase's "
                f"closing checkpoint is missing at {base_ckpt}. The base "
                f"phase (RUN_SPEC.md §4.1) must have written it before the "
                f"growth phase can run; growing from a randomly-initialised "
                f"network would silently invalidate the whole run."
            )
        # `[G2-FIX 2026-08-02]` Optimiser-shape cross-check BEFORE the
        # load. ``AtomicCheckpointStore.load`` calls
        # ``optim.load_state_dict`` directly (``checkpoint.py:120``), so a
        # base/growth optimiser mismatch surfaces as a bare
        # ``ValueError: loaded state dict has a different number of
        # parameter groups`` from deep inside torch -- true, but it names
        # neither optimiser nor the phase boundary it broke. Check it
        # here and say what actually happened.
        import torch as _torch

        payload = _torch.load(base_ckpt, map_location="cpu", weights_only=True)
        saved_groups = payload.get("optim_state", {}).get("param_groups")
        if saved_groups is not None:
            live_groups = session.optimizer.param_groups
            if len(saved_groups) != len(live_groups):
                raise RuntimeError(
                    f"KosuADriver: the base checkpoint at {base_ckpt} was "
                    f"written by an optimiser with {len(saved_groups)} "
                    f"parameter groups, but the growth phase built "
                    f"{type(session.optimizer).__name__} with "
                    f"{len(live_groups)}. The two phases MUST use the same "
                    f"optimiser -- the growth phase continues the base "
                    f"phase's training, not a fresh one. The base phase "
                    f"uses SFNorMuonFactory (train_base.py:341-345)."
                )
        del payload
        store = AtomicCheckpointStore()
        loaded = store.load(
            path=base_ckpt, net=session.net, optim=session.optimizer, scaler=None,
        )
        # `[G1-FIX 2026-08-02]` Continue the base phase's data stream
        # from where it stopped -- USER DECISION: read sequentially and
        # continuously from data.bin, no separate slice. The base phase
        # saves its shuffled-sampler position (base_seed, epoch, cursor)
        # into the checkpoint's ``extra`` (``train_base.py:481``); the
        # growth corpus restores it. Without this the growth phase would
        # silently restart the pass at window 0 and re-train on tokens
        # the base already consumed.
        sampler_state = (loaded or {}).get("extra", {}).get("sampler_state")
        # ``session`` may be a lightweight stand-in (R12 drives the
        # restore against a bare namespace), so reach for the loop
        # defensively rather than assuming the full graph.
        corpus = getattr(getattr(session, "train_loop", None), "corpus", None)
        setter = getattr(corpus, "set_sampler_state", None)
        if sampler_state is not None and callable(setter):
            setter(sampler_state)
        elif sampler_state is not None:
            raise RuntimeError(
                f"KosuADriver: the base checkpoint carries a sampler "
                f"position but the growth corpus "
                f"({type(corpus).__name__}) cannot accept one. The "
                f"growth phase must continue the base phase's single "
                f"pass, not restart it."
            )

    def _make_live_recipe_for_event(self, event_index: int) -> Any:
        """Build a TournamentLegoRecipe for ``event_index`` wrapped in
        ``_LoggingTournamentLegoRecipe`` (which writes the event
        record to the durable log BEFORE returning the winner).

        The factory is called by ``_replay_live_recipe`` for fresh
        events (post-replay). The recipe itself lives in the
        experiment lane; we instantiate it with the run's
        dimensions + the configured ladder.
        """
        from tournament_recipe import TournamentConfig, TournamentLegoRecipe

        # The recipe's generator needs a base_spec for dim/heads/etc.
        # We thread a minimal shim carrying the live net's dimensions.
        from dataclasses import dataclass as _dc

        @_dc(frozen=True)
        class _Shim:
            dim: int = 0
            n_heads: int = 0
            head_dim: int = 0
            vocab_size: int = 0
            seq_len: int = 0
            n_layers: int = 0
            base_blocks: tuple = ()

        shim = _Shim(
            dim=int(self.base_spec.dim),
            n_heads=int(self.base_spec.n_heads),
            head_dim=int(self.base_spec.head_dim),
            vocab_size=int(self.base_spec.vocab_size),
            seq_len=int(self.base_spec.seq_len),
            n_layers=int(self.base_spec.n_layers),
            base_blocks=tuple(self.base_spec.base_blocks),
        )
        # Need a few more deps to instantiate TournamentLegoRecipe.
        # We borrow a tiny state_store + train_loop + factory.
        from evolutionai.growth.snapshot import StateStoreImpl
        from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory
        from torch.optim import Adam

        net = self._session.net
        train_loop = self._session.train_loop
        optim = self._session.optimizer
        # The tournament's probe-restore cycle can hit an
        # architecture-changed rebuild (Path B) mid-round -- the
        # rebuilt shell must use the SAME docked-block wrapper the
        # live net was actually grown with, or the rebuild's
        # state_dict keys disagree with the captured snapshot's
        # (missing/unexpected keys, mask-shape mismatch). See
        # StateStoreImpl's masked_block_factory docstring.
        state_store = StateStoreImpl(
            step=int(event_index),
            masked_block_factory=self._masked_block_factory,
        )
        # `[G2-FIX 2026-08-02]` The tournament builds ISLAND optimisers
        # for its candidates. They must use the run's optimiser, not
        # AdamW -- otherwise every candidate is ranked under a different
        # update rule than the one that will actually train the winner.
        optim_factory = SFNorMuonFactory()
        live = TournamentLegoRecipe(
            net=net,
            optim=optim,
            train_loop=train_loop,
            state_store=state_store,
            optim_factory=optim_factory,
            rung_plan=self.spec.tournament_rung_plan,
            n_candidates_initial=self.spec.tournament_candidate_pool_size,
            budget_seconds=self.spec.tournament_budget_seconds,
            candidate_seed=int(self.spec.tournament_candidate_seed + event_index),
            # `[G1-FIX 2026-08-02]` A SEPARATE cursor for the probe, so
            # ranking candidates does not consume the training stream.
            probe_corpus=self._probe_corpus_factory(self.base_spec),
            candidate_pool_size=self.spec.tournament_candidate_pool_size,
            out_dir=self.results_dir,
            event_index=int(event_index),
            base_spec=shim,
            # SS1b / SS3 (2026-08-14 full-feature campaign): threaded in
            # from the KosuADriver ctor. ``None`` for every existing caller
            # (arms A/B, prior gateless scripts) -- byte-identical to today.
            on_degraded_tournament=self._on_degraded_tournament,
            full_feature_builder=self._full_feature_builder,
            # [F5] per-candidate full-feature error handler -- campaign
            # driver wires a real callback; default None = library's
            # permissive swallow.
            on_full_feature_error=self._on_full_feature_error,
            run_ctx=(
                self._run_ctx_provider(int(event_index))
                if self._run_ctx_provider is not None
                else None
            ),
            # `[2026-08-16 fix]` ``None`` for every existing caller
            # preserves ``GeneratorConfig``'s hardcoded 2M-18M default.
            min_total_trainable_params=self._tournament_min_total_trainable_params,
            max_total_trainable_params=self._tournament_max_total_trainable_params,
        )
        # Wrap with the LOGGING recipe so the event record is appended
        # BEFORE the controller's commit (RUN_SPEC.md §4.4). The
        # trigger tag is read from ``self._current_trigger()`` at every
        # ``next()`` so the driver can refresh it between rounds.
        # The event index and tournament log path come from
        # providers so the SAME recipe instance can record multiple
        # events with monotonically-increasing indices (the controller
        # may call ``next()`` several times per ``controller.run()``).
        return _LoggingTournamentLegoRecipe(
            live=live,
            run_dir=self.run_dir,
            spec=self.spec,
            trigger_provider=self._current_trigger,
            gating_trigger_provider=self._gating_trigger_snapshot,
            observed_predicate_inputs=self._current_observed_inputs(),
            observed_inputs_provider=self._current_observed_inputs,
            event_index_box=self._recipe_counter_box,
            tournament_log_path_provider=lambda ei: (
                self.results_dir / f"tournament_event_{int(ei):04d}.jsonl"
            ),
        )

    # ---- observed-predicate helpers ----
    def _gating_trigger_snapshot(self) -> dict[str, Any]:
        """The gating rule's own numbers at the moment of this event.

        Recorded so the run's data can answer WHY each event fired --
        the drop ratio it saw, the reference it compared against, and
        the gradient balance -- rather than only the one-word tag.
        """
        trigger = getattr(self, "_trigger", None)
        if trigger is None:
            return {}
        snapshot = dict(trigger.natural.latest)
        snapshot["mechanism"] = trigger.last_trigger
        snapshot["seconds_since_segment_start"] = float(trigger.elapsed())
        return snapshot

    def _current_trigger(self) -> str:
        """Return ``"natural"`` if the observed predicate's latest
        verdict fired, else ``"backstop"``.

        The driver refreshes ``self._observed`` via ``_observe_history``
        between rounds so the next event picks up the freshest verdict
        (RUN_SPEC.md §4.2 -- the observed predicate tags the NEXT event).
        """
        latest = self._observed.latest
        # `[G4-FIX 2026-08-02]` The tag names the mechanism that
        # ACTUALLY produced this event, read from the gating trigger.
        # It used to be read from the observed predicate, which never
        # gates anything -- so a run in which the backstop forced every
        # event could still have been tagged ``natural``, and vice
        # versa. The observed predicate remains recorded separately
        # (RUN_SPEC §4.2): it answers "would the PRODUCTION rule have
        # fired here?", which is a different question and worth keeping.
        trigger = getattr(self, "_trigger", None)
        if trigger is not None and trigger.last_trigger is not None:
            return str(trigger.last_trigger)
        return "natural" if bool(latest.get("fired", False)) else "backstop"

    def _current_observed_inputs(self) -> dict[str, Any]:
        """Snapshot of the observed-predicate verdict for the event record."""
        latest = self._observed.latest
        return {
            "fired": bool(latest.get("fired", False)),
            "sma_improvement": latest.get("sma_improvement"),
            "tokens": int(latest.get("tokens", 0)),
            "window_tokens": int(latest.get("window_tokens", 0)),
            "windows_covered": bool(latest.get("windows_covered", False)),
        }

    def _observe_history(self) -> None:
        """Refresh the observed predicate's verdict from the live val-loss
        history the controller has accumulated.

        Called once per round boundary (inside the growth loop, after
        ``_end_round()``). The history is keyed by step number (one
        entry per controller round, starting at 1).
        """
        if self._session is None:
            return
        history = getattr(self._session.growth_controller, "_history", None)
        if history is None:
            return
        # Convert to (step, val_loss) -- one entry per round, step is
        # the round index (1-indexed for readability).
        val_history = [(i + 1, float(v)) for i, v in enumerate(history)]
        # Keep the history growing; the observed predicate takes a
        # full snapshot of the cumulative history.
        self._observed_history = list(val_history)
        self._observed.observe(self._observed_history)

    # ---- orchestration ----
    def run(self) -> dict:
        """Thin wrapper around :meth:`_run_impl`.

        `[HOTFIX 2026-08-03]` The ``try`` boundary here includes
        ``_run_impl`` (therefore ``_base_runner()``,
        ``_build_growth_session()``, replay, initial-plan preparation,
        and final live growth). It catches ONLY
        :class:`evolutionai.core.errors.InsufficientTrainingStepsError`
        and :class:`evolutionai.core.errors.WiringError`, then flushes
        the event log and returns a status record of
        ``status="invalid"`` with the typed error in the reason. The
        CLI maps ``"invalid"`` to a non-zero exit code.

        Wall-clock ceiling stops (``base_ceiling``, ``event_ceiling``,
        ``total_ceiling``) and the ``"complete"`` path are normal
        ``_run_impl`` returns and remain unchanged. A record whose
        status is anything except the typed errors flows out verbatim.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self._started_at = time.perf_counter()
        self._write_run_status("running", "none")
        try:
            return self._run_impl()
        except KeyboardInterrupt:
            # Safety net only -- the documented way to stop this driver
            # gracefully is the STOP sentinel file (§3.2), which produces a
            # correctly-labeled "stopped_by_operator" status at a clean round
            # boundary. Ctrl-C can land mid-step, so this handler saves
            # whatever the session's LAST completed state is -- it does not
            # guarantee zero additional lost work, only that this interrupt
            # does not lose MORE than that.
            try:
                self._emergency_save_on_interrupt()
            except Exception as save_exc:
                print(
                    f"[run_kosu_a] WARNING: emergency save on KeyboardInterrupt "
                    f"failed: {save_exc!r}",
                    file=sys.stderr,
                )
            raise
        except (
            InsufficientTrainingStepsError,
            WiringError,
        ) as exc:
            # Flush whatever landed in the event log before the abort
            # so a downstream reader cannot mistake an invalid run for
            # an empty fresh one (``event_log_size`` would still be
            # non-zero if ``recipe.next()`` already wrote the record).
            self._flush_event_log()
            return self._build_status(
                status="invalid",
                reason=f"{type(exc).__name__}: {exc}",
                events=self._event_log_size(),
                base_status=self._known_base_status(),
            )
        except Exception:
            # Anything else is a programmer / wiring defect -- the run
            # never reached the strict-success check, so leaving it to
            # the test surface as a bare exception is the honest
            # answer. ``_run_impl`` is responsible for its own
            # ceiling / state checks.
            self._write_run_status("failed", "exception")
            raise
        finally:
            logger = getattr(self, "_round_logger", None)
            if isinstance(logger, RoundLogger):
                try:
                    logger.close()
                except Exception as close_exc:
                    # Preserve the primary training/wiring exception. If the
                    # run otherwise returned normally, strict logger failure
                    # remains fatal because an unobservable decision is not a
                    # valid production result.
                    if sys.exc_info()[0] is not None:
                        print(
                            f"[run_kosu_a] WARNING: logger close failed while "
                            f"preserving the primary failure: {close_exc!r}",
                            file=sys.stderr,
                        )
                    else:
                        try:
                            self._write_run_status(
                                "failed", "round_logger_close_failure"
                            )
                        except Exception as status_exc:
                            print(
                                f"[run_kosu_a] WARNING: could not publish logger "
                                f"close failure status: {status_exc!r}",
                                file=sys.stderr,
                            )
                        raise

    def _known_base_status(self) -> str:
        """Best-effort known base status for the invalid-run record.

        ``"unknown"`` when no base phase ran on this instance
        (the invalid-run abort fires after the growth phase begins, by
        definition, so we cannot know whether the base would have
        succeeded); ``"resumed"`` when a base checkpoint is already on
        disk. A new run without a base checkpoint that aborts before
        the growth phase can ever start must NOT report ``"ok"`` --
        the base never ran to completion.
        """
        status = str(getattr(self, "_base_status", "unknown"))
        if status in {"ok", "resumed"}:
            return status
        if (self.run_dir / self.spec.base_ckpt_name).exists():
            return "resumed"
        return "unknown"

    def _run_impl(self) -> dict:
        """Drive the full run; return a status record.

        The driver honours wall-clock ceilings (RUN_SPEC.md §4.7):
        on hitting a ceiling it stops cleanly, flushes the event
        log, writes a resumable checkpoint, and returns a record
        whose ``status`` field names the reason.

        The status record (§4.55 counting discipline) reports
        ``commits`` and ``rollbacks`` SEPARATELY so a rolled-back
        event is NEVER counted as a docked Lego. The ``events``
        field is the count of durable LOG entries (one per
        tournament run), which is the union of commits + rollbacks.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        # Clear a leftover ``STOP`` from a prior run before the round
        # loop starts; mirrors ``train_base.py:551-553`` and
        # ``scripts/grow.py:1466-1472`` so a stale sentinel cannot
        # brick a fresh relaunch. ``clear_stale()`` resets the latch
        # so this instance is reusable for the current run.
        if self._stop_sentinel.clear_stale():
            print(
                f"[run_kosu_a] stale STOP sentinel cleared at "
                f"{self._stop_sentinel.path}",
                file=sys.stderr,
            )
        self._started_at = time.perf_counter()
        self._checkpointing_active = False
        self._checkpointed_events = 0
        # §4.55: track the controller's counters across rounds so
        # the per-round outcome classifier can compute the diff.
        self._last_known_commits = 0
        self._last_known_rollbacks = 0
        self._newest_gate_param_id = None
        self._newest_gate_initial_value = None
        self._newest_gate_moved = False
        self._newest_gate_seen_gradient = False
        self._newest_gate_seen_optimizer_state = False

        # ---- phase 0: base ----
        base_status = "ok"
        if (self.run_dir / self.spec.base_ckpt_name).exists():
            base_status = "resumed"
        else:
            if self._ceiling_reached(self.spec.base_phase_ceiling_seconds):
                self._save_resumable_checkpoint_for_ceiling(
                    event_index=-1, kind="base_ceiling"
                )
                return self._stop("base_ceiling", "base phase ceiling reached before launch")
            self._base_runner()
        if self.base_spec is None:
            # A resumed base skips ``_run_base_phase``; resolve the exact
            # canonical base spec before rebuilding the growth graph.
            self.base_spec = build_run_a_base_spec(self.spec)
        self._base_status = base_status

        # ---- phase 1: growth ----
        # Read the event log to determine resume point.
        records = _read_event_log(self.run_dir, self.spec)
        n_done = len(records)
        if n_done > int(self.spec.growth_events):
            return self._stop(
                "overrun",
                f"event log has {n_done} entries; spec expects {self.spec.growth_events}",
            )

        # Cross-check log ahead of checkpoint: if the run state is
        # at event_index == n_done - 1, the run is consistent; if
        # the run state is at n_done - 2 and the log has n_done
        # entries, the log is ahead by one -- resolve via
        # _resolve_resume_crash_window (hard-stop if the trailing
        # entry is committed, discard otherwise; RUN_SPEC.md §4.3).
        run_state = load_run_state(self.run_dir, self.spec)
        if run_state is not None:
            ckpt_event = int(run_state.get("event_index", -1))
            if ckpt_event == n_done - 1:
                # consistent: log matches checkpoint.
                pass
            elif ckpt_event == n_done - 2 and n_done > 0:
                n_done, crash_stop = self._resolve_resume_crash_window(
                    records, n_done, ckpt_event
                )
                if crash_stop is not None:
                    return crash_stop
            elif ckpt_event < n_done - 2:
                return self._stop(
                    "inconsistent_state",
                    f"checkpoint event_index={ckpt_event} lags log by "
                    f"{n_done - 1 - ckpt_event} entries -- hard stop "
                    f"(RUN_SPEC.md §4.3 forbids silent adoption)",
                )
            # Replay only winners that actually committed. A rolled-back
            # record is a completed experiment outcome, not a docked Lego;
            # replaying its winner would fabricate architecture on resume.
            replay_specs = [
                _spec_from_dict(rec["winner_spec"])
                for rec in records[:n_done]
                if str(rec.get("outcome", "")) == "committed"
            ]
        else:
            replay_specs = []

        # Build the growth session with the replay specs (may be
        # empty for a fresh start). Build it before checking the total
        # ceiling so a zero-event ceiling stop still has a live net and
        # optimiser from which to write a resumable snapshot.
        # Seed the recipe counter to ``n_done`` so the first live event
        # is numbered ``n_done`` (matches the cross-check below).
        self._recipe_counter_box[0] = int(n_done)
        self._checkpointed_events = int(n_done)
        self._session = self._build_growth_session(replay_specs=replay_specs)

        # Replay the architecture: drive the controller through
        # ``max_rounds = n_done`` so it grows ``n_done`` times
        # using the recorded winners. This rebuilds the network
        # in-memory.
        if n_done > 0:
            self._replay_architecture(n_done)
            # The replay path consumed only committed recorded events but
            # did NOT write to the event log (those events are already
            # recorded). The event cursor stays at ``n_done`` for the next
            # live event; rolled-back records remain data, not topology.
        # Cross-check BEFORE restore. The cross-check compares the
        # reconstructed live net against the saved fingerprint +
        # param count; if a recorded winner spec is corrupted, the
        # replay rebuilds a network with the corrupted topology and
        # the check MUST see that mismatch and raise. The restore below
        # would otherwise re-set the live net from the snapshot's
        # ``ArchitectureRecord`` and MASK the corruption (the saved
        # snapshot was captured against the original, uncorrupted
        # spec). RUN_SPEC §4.3 requires the hard stop on mismatch --
        # RUN_SPEC §4.7 forbids silent re-grow -- so the check runs
        # BEFORE restore and the restore is unreachable on a hard stop.
        # For a zero-event ceiling checkpoint there is no replay, but
        # the same cross-check still applies to the complete base
        # architecture before restoring its saved state.
        has_snapshot = (
            run_state is not None
            and run_state.get("snapshot") is not None
        )
        if run_state is not None and (n_done > 0 or has_snapshot):
            self._cross_check_resume(run_state, n_done)
        # DEFECT 1 FIX: restore byte-exact weights from the saved
        # snapshot through the engine StateStoreImpl. This MUST happen
        # AFTER replay (so restored values are not overwritten while
        # later-added blocks are still being replayed) AND AFTER the
        # cross-check above (so a corrupted winner cannot be masked by
        # the snapshot's architecture record). Pre-fix, no code path
        # ever read ``run_state["snapshot"]``; a resumed run kept
        # freshly-initialised weights and silently discarded every
        # optimisation done before interruption -- verified on CUDA via
        # sha256 over the resumed state_dict.
        if has_snapshot:
            snap = run_state["snapshot"]
            self._session.state_store.restore(
                self._session.net,
                self._session.optimizer,
                snap,
                optim_factory=self._session.optimizer_factory,
            )
        if n_done > 0:
            # Resume conservatively: the latest committed Lego must prove
            # its gate again on the resumed live validation windows. The
            # restored checkpoint may already hold a moved/open value, so
            # movement is inherited, but a fresh gradient + optimizer-state
            # observation is still mandatory before admission.
            self._capture_newest_gate_baseline()

        # Per-event checkpointing is now safe to enable. The replay
        # path above leaves ``_commits`` at ``n_done`` but does not save;
        # the callback will persist only when a subsequent LIVE commit
        # increments that counter. The flag is set explicitly for
        # clarity + for tests that inspect it.
        self._checkpointing_active = True

        # `[HOTFIX 2026-08-03]` First-growth batch-plan ordering:
        # propagate the autofit-time batch plan (already pinned into
        # ``BaseRunSpec.micro_batch / accum_steps / seq_len`` by the
        # scale builder when ``base_autofit=True``) to the live loop,
        # corpora, and growth controller BEFORE the first live
        # ``controller.run`` segment. Done AFTER ``_build_growth_session``
        # (so all four consumers are wired) and AFTER the resume path
        # (so replay does not re-apply mid-replay). Production
        # delegates to ``apply_batch_plan`` (the existing
        # composition-root hook); tests inject a recorder through
        # ``self._batch_plan_apply_fn`` to assert the marker precedes
        # the first segment marker.
        self._apply_initial_batch_plan()

        # ---- grow the remaining events ----
        # The growth controller runs with the explicit round ceiling and
        # the stop flag exits only on a durable event target, a health HOLD,
        # or the total wall-clock ceiling. The per-round hook refreshes
        # observation, logging, lineage, and checkpoints.
        if self._ceiling_reached(self.spec.total_ceiling_seconds):
            # DEFECT 3 FIX: ceiling hit before any growth event ran.
            # The session is built (so a snapshot can be captured), but
            # no growth event will complete -- write a RESUMABLE
            # checkpoint with the freshly-built state. The event index
            # remains the last completed event, or -1 when none exists.
            # RUN_SPEC §4.7 requires this even when no growth event
            # completed.
            self._save_resumable_checkpoint_for_ceiling(
                event_index=int(n_done) - 1,
                kind="total_ceiling",
            )
            return self._stop("total_ceiling", "total ceiling reached before growth call")
        last_event_at = time.perf_counter()
        self._observe_history()
        # `[G4-FIX 2026-08-02]` ``growth_interval_seconds`` used to
        # appear here as a STOP condition: an event that took longer
        # than the interval ended the run. The canonical trigger has no
        # production time backstop; a segment takes as long as the loss and
        # gate evidence require. What stops the run is the total ceiling,
        # the health HOLD, the round ceiling, or reaching the event target.
        self._session.growth_controller.run(
            stop_flag=lambda: self._ceiling_reached(
                self.spec.total_ceiling_seconds,
            )
            or self._event_log_size() >= int(self.spec.growth_events)
            or self._growth_health_failed()
            or self._stop_sentinel.requested(),
        )
        n_done = self._event_log_size()
        target_events = int(self.spec.growth_events)
        # ``n_done >= target_events`` is the definitive natural-
        # completion signal: the growth_controller's stop_flag short-
        # circuits at the event-target check before any later clause
        # can fire, so when the event count reaches the target, the
        # run stopped because the target was met -- NOT because of a
        # ceiling, health HOLD, or operator stop landing in the same
        # instant. Guarding the operator branch on ``n_done <
        # target_events`` keeps a coincidental STOP sentinel near
        # natural completion (e.g. an operator touching the file at
        # the moment the run was about to finish, or a leftover from a
        # previous run that the launch ``clear_stale`` did not see)
        # from mislabeling a COMPLETE run as ``stopped_by_operator``.
        # The intent of ``stopped_by_operator`` is "the operator halted
        # the run before it could finish"; a run that actually finished
        # is complete regardless of any incidental sentinel.
        # [ALIGN-FIX] Health HOLD checked BEFORE the operator-stop branch
        # below -- the code previously checked them in the opposite order
        # from what the operator-stop branch's own comment documented (a
        # HOLD is the more urgent/diagnostic signal). Reordered so the
        # code matches the documented intent: a round that is BOTH
        # health-failed AND has a STOP sentinel present reports "hold",
        # not "stopped_by_operator".
        if self._growth_health_failed():
            hold_reason = (
                "two consecutive validation windows had non-positive or non-finite loss drop"
            )
            # Publish the diagnostic before attempting the checkpoint. If the
            # checkpoint filesystem is unavailable, the operator still gets
            # the exact HOLD evidence and prescribed next checks.
            self._write_hold_diagnostic(
                reason=hold_reason,
                events=int(n_done),
                base_status=str(base_status),
            )
            self._save_resumable_checkpoint_for_ceiling(
                event_index=int(n_done) - 1,
                kind="hold",
            )
            return self._build_status(
                status="hold",
                reason=hold_reason,
                events=n_done,
                base_status=base_status,
            )
        if (n_done < target_events
                and self._stop_sentinel.requested()):
            # Operator-requested graceful stop. Checked AFTER the health
            # HOLD above and BEFORE the ceiling fallbacks below (an
            # operator stop is not a ceiling). The checkpoint uses the
            # SAME ``_save_resumable_checkpoint_for_ceiling`` helper the
            # other stop paths use -- only the ``kind`` tag is new -- so
            # the run is genuinely resumable via the existing manifest
            # path, no new checkpoint mechanism.
            self._save_resumable_checkpoint_for_ceiling(
                event_index=int(n_done) - 1,
                kind="stopped_by_operator",
            )
            return self._build_status(
                status="stopped_by_operator",
                reason="graceful stop requested via STOP sentinel file",
                events=int(n_done),
                base_status=base_status,
            )
        # Determine which (if any) ceiling stopped the controller.
        # Per-event checkpointing (Defect 2 fix) already saved a
        # checkpoint after every LIVE commit in ``_on_round_end``, so
        # a completed event is persisted at commit granularity.
        # ``n_done == 0`` means no commit landed -- the callback never
        # fired -- so we MUST write a checkpoint here when a ceiling
        # stopped the run (Defect 3 fix).
        # The interval no longer stops the run (see above); it only
        # forces a backstop-tagged event. Nothing here can report an
        # "event ceiling" any more.
        event_ceiling_hit = False
        total_ceiling_hit = self._ceiling_reached(self.spec.total_ceiling_seconds)
        if n_done == 0 and (event_ceiling_hit or total_ceiling_hit):
            self._save_resumable_checkpoint_for_ceiling(
                event_index=-1,
                kind=("event_ceiling" if event_ceiling_hit else "total_ceiling"),
            )
        # Stop cleanly when a ceiling tripped mid-run. We surface the
        # ceiling as a non-complete status so the operator knows the
        # run is incomplete (RUN_SPEC §4.7).
        if event_ceiling_hit:
            return self._build_status(
                status="event_ceiling",
                reason=f"per-event ceiling reached after {n_done} events",
                events=int(n_done),
                base_status=base_status,
            )
        if total_ceiling_hit:
            return self._build_status(
                status="total_ceiling",
                reason=f"total ceiling reached after {n_done} events",
                events=int(n_done),
                base_status=base_status,
            )
        target_events = int(self.spec.growth_events)
        if n_done < target_events:
            # The controller exhausted max_rounds_cap without producing the
            # requested number of durable event attempts. This is an
            # incomplete, resumable stop -- never report it as complete and
            # never add a Lego merely to satisfy the count.
            self._save_resumable_checkpoint_for_ceiling(
                event_index=int(n_done) - 1,
                kind="round_ceiling",
            )
            return self._build_status(
                status="round_ceiling",
                reason=(
                    f"max_rounds_cap exhausted after {n_done} of "
                    f"{target_events} growth events"
                ),
                events=int(n_done),
                base_status=base_status,
            )
        return self._build_status(
            status="complete",
            reason="",
            events=int(n_done),
            base_status=base_status,
        )

    def _apply_initial_batch_plan(self) -> None:
        """Propagate the autofit-time batch plan to the live consumers.

        `[HOTFIX 2026-08-03]` The first live growth segment cannot run
        against a stale plan: the scale builder's construction-time
        autofit has already written ``micro_batch / accum_steps`` into
        ``BaseRunSpec`` (when the seam requested it), but those values
        have not been threaded to the live ``train_loop``, corpora, and
        growth controller. This method bridges the autofit result to
        the runtime -- called ONCE, after ``_build_growth_session`` and
        before the first ``controller.run`` segment.

        The explicit CPU test seam (``base_device="cpu", base_autofit=False``)
        is a no-op: no autofit produced any plan to apply. Otherwise
        delegates to :func:`evolutionai.training.batch_policy.apply_batch_plan`
        through ``self._batch_plan_apply_fn`` (tests inject a recorder).
        The atomic-rollback contract (``apply_batch_plan`` restores
        every consumer on partial failure) lives in the helper; a
        consumer failure propagates and aborts the run.
        """
        if self._session is None:
            return
        base = self.base_spec
        if base is None:
            return
        # Build the BatchPlan from the autofit-time values. The
        # ``micro_batch * accum_steps * seq_len`` target is the scale
        # anchor (resolved inside ``scaled_lego_base``); we use the
        # SPEC's stored values verbatim so no numeric literal is
        # duplicated here.
        from evolutionai.training.batch_policy import (
            build_batch_plan,
        )

        target_tokens = (
            int(base.micro_batch)
            * int(base.accum_steps)
            * int(base.seq_len)
        )
        plan_obj = build_batch_plan(
            target_tokens=target_tokens,
            micro_batch=int(base.micro_batch),
            seq_len=int(base.seq_len),
        )
        self._batch_plan_apply_fn(
            plan=plan_obj,
            train_loop=self._session.train_loop,
            train_corpus=self._session.train_corpus,
            val_corpus=self._session.val_corpus,
            growth_controller=self._session.growth_controller,
        )

    def _admission_policy(self) -> str:
        """Label of the admission rule that governed this run.

        Read from the wired trigger chain (the campaign's wrapper
        declares ``ADMISSION_POLICY``); ``None`` anywhere yields the
        honest legacy label rather than a guessed modern one.
        """
        trigger = getattr(self, "_trigger", None)
        for source in (getattr(trigger, "_wrapped", None), trigger):
            policy = getattr(source, "ADMISSION_POLICY", None)
            if policy:
                return str(policy)
        return "legacy_natural_or_composite"

    def _build_status(
        self,
        *,
        status: str,
        reason: str,
        events: int,
        base_status: str,
    ) -> dict:
        """Build the run status record.

        §4.55 honest counting: ``commits`` and ``rollbacks`` are
        reported separately, sourced from the controller's
        authoritative counters (not derived from the log, which
        conflates record-write with commit). The ``events`` field
        is the durable log entry count.

        The status record also surfaces the §4.55 deliverable #1:
        ``config_field_audit`` lists every ``GrowthRunConfig`` field
        whose value the driver intended vs. what the engine
        received -- a flat list of mismatches is in ``config_drift``.
        """
        commits = 0
        rollbacks = 0
        if self._session is not None:
            controller = self._session.growth_controller
            commits = int(getattr(controller, "_commits", 0))
            rollbacks = int(getattr(controller, "_rollbacks", 0))
        records = _read_event_log(self.run_dir, self.spec)
        committed_records = sum(
            1 for record in records
            if str(record.get("outcome", "")) == "committed"
        )
        rolled_back_records = sum(
            1 for record in records
            if str(record.get("outcome", "")) == "rolled_back"
        )
        # Compute the list of fields the driver intended but the
        # engine received differently (or not at all). This is the
        # REPORTABLE deliverable from §4.55 -- the operator can see
        # at a glance which fields were silently dropped. We
        # include both:
        #   - ``match=False``: the value actually differs
        #     (driver intent vs. engine's value).
        #   - ``in_dict=False``: the SILENT-DROP case (the driver
        #     set the field on its local ``growth_config`` but
        #     never copied it into the dict; the engine fell back
        #     to its default). The match may STAY True here
        #     because the engine's default happens to equal the
        #     driver's intent -- the audit must still surface the
        #     silent-drop so the next field change is caught.
        config_drift: list[dict[str, Any]] = []
        for field_name, audit in self._config_field_audit.items():
            if not bool(audit.get("match", False)) or not bool(
                audit.get("in_dict", False)
            ):
                config_drift.append({
                    "field": str(field_name),
                    "intended": audit.get("intended"),
                    "engine_received": audit.get("engine_received"),
                    "in_dict": bool(audit.get("in_dict", False)),
                    "silent_drop": not bool(audit.get("in_dict", False)),
                })
        record: dict[str, Any] = {
            "status": str(status),
            "events": int(events),
            # ``events`` is the number of durable tournament attempts;
            # these explicit fields prevent it from being mistaken for
            # the number of docked Legos. A rollback contributes only to
            # ``rolled_back_events`` and never to ``docked_legos``.
            "event_records": int(len(records)),
            "committed_events": int(committed_records),
            "rolled_back_events": int(rolled_back_records),
            "docked_legos": int(committed_records),
            "commits": int(commits),
            "rollbacks": int(rollbacks),
            # `[2026-08-22 rev2]` Which admission rule governed this
            # run. A campaign that resumes under a different trigger is
            # no longer a single-policy arm; the regime change must be
            # part of the run's own identity data, not session lore.
            "admission_policy": self._admission_policy(),
            "wall_clock_seconds": float(time.perf_counter() - self._started_at),
            "base_status": str(base_status),
            # §4.55 deliverable #1: the audit is reportable so the
            # operator can see whether the plumbing is honest.
            "config_field_audit": dict(self._config_field_audit),
            "config_drift": config_drift,
        }
        if reason:
            record["reason"] = str(reason)
        if str(status) == "hold":
            self._write_hold_diagnostic(
                reason=str(reason),
                events=int(events),
                base_status=str(base_status),
            )
        state = {
            "complete": "completed",
            "invalid": "failed",
            "event_ceiling": "stopped",
            "total_ceiling": "stopped",
            "round_ceiling": "stopped",
            "base_ceiling": "stopped",
            "inconsistent_state": "failed",
            "overrun": "failed",
            "stopped_by_operator": "stopped",
        }.get(str(status), "held")
        self._write_run_status(state, str(status) if reason else "none")
        return record

    def _write_hold_diagnostic(
        self,
        *,
        reason: str,
        events: int,
        base_status: str,
    ) -> None:
        """Persist the evidence and next checks for a non-growth HOLD.

        A HOLD is an intentional safety state, not a silent early exit.  The
        diagnostic is deliberately small and scalar-only; raw evaluator
        streams and semantic checkpoints remain separate artifacts.  The
        operator can therefore resume only after inspecting the evidence,
        without guessing whether a bad loss window, a closed gate, or a
        missing gradient stream caused the stop.
        """
        trigger = getattr(self, "_trigger", None)
        natural = getattr(trigger, "natural", trigger)
        latest = getattr(natural, "latest", {})
        if callable(latest):
            latest = latest()
        if not isinstance(latest, dict):
            latest = {}
        diagnostic = {
            "schema_version": 1,
            "status": "HOLD_DIAGNOSTIC",
            "reason": str(reason),
            "reason_code": (
                "nonpositive_loss_drop"
                if "non-positive" in str(reason)
                else "health_guard"
            ),
            "events": int(events),
            "base_status": str(base_status),
            "trigger": {
                "fired": bool(latest.get("fired", False)),
                "reference_drop": latest.get("reference_drop"),
                "current_drop": latest.get("current_drop"),
                "ratio": latest.get("ratio"),
                "grad_cv": latest.get("grad_cv"),
                "grad_live_blocks": latest.get("grad_live_blocks"),
                "nonpositive_streak": latest.get("nonpositive_streak"),
                "gate_ready": latest.get("gate_ready"),
                "gate_open_streak": latest.get("gate_open_streak"),
                "gate_confirmation_windows": latest.get(
                    "gate_confirmation_windows"
                ),
            },
            "last_checkpoint": self._latest_checkpoint_manifest_entry(),
            "required_next_actions": [
                "do_not_add_another_lego",
                "replay_live_vs_gate_zero_on_the_same_validation_stream",
                "verify_frozen_parameter_ids_and_tied_embedding_head",
                "compare_train_loss_against_fixed_validation_loss",
                "only_then_test_a_new_lr_or_island_warmup_ablation",
            ],
            "updated_at_monotonic_ns": int(time.monotonic_ns()),
        }
        _atomic_json_write(self.run_dir / "hold_diagnostic.json", diagnostic)

    def _latest_checkpoint_manifest_entry(self) -> dict[str, Any] | None:
        """Return the latest checkpoint lineage entry, if available."""
        path = self.run_dir / "checkpoint_manifest.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            entries = payload.get("entries", [])
            if isinstance(entries, list) and entries:
                latest = entries[-1]
                return dict(latest) if isinstance(latest, dict) else None
        except (OSError, TypeError, ValueError):
            return None
        return None

    # ---- helpers ----
    def _ceiling_reached(self, ceiling_seconds: float) -> bool:
        return (time.perf_counter() - self._started_at) > float(ceiling_seconds)

    def _save_resumable_checkpoint_for_ceiling(
        self, *, event_index: int, kind: str = "ceiling"
    ) -> None:
        """Defect 3 fix: write a RESUMABLE checkpoint on ceiling stop.

        RUN_SPEC §4.7: hitting a wall-clock ceiling must stop cleanly
        -- flush the event log (every ``_append_event`` already fsyncs
        on append), write a RESUMABLE checkpoint, log which phase ran
        out. This must hold even when no growth event completed.

        ``event_index`` is ``-1`` when zero events completed (no
        per-event checkpoint callback fired yet) and ``n_done - 1``
        otherwise. The snapshot captures the LIVE session's net +
        optim; on resume, the driver reads ``run_state["snapshot"]``
        via ``StateStoreImpl.restore`` (Defect 1 fix) and continues
        from the next free event index.

        The function is defensive about a write failure: the run is
        being terminated by a ceiling anyway, so a checkpoint-write
        error is logged but does NOT mask the ceiling stop.
        """
        self._flush_event_log()
        if self._session is None:
            # A base-phase ceiling can occur before the growth graph is
            # constructed. Persist a resumable marker so the next run
            # re-enters the base phase instead of treating the run as
            # fresh. There is no model snapshot to capture yet; the
            # growth-phase path always has a live session and stores a
            # full StateStore snapshot below.
            try:
                _save_marker_run_state(
                    self.run_dir,
                    self.spec,
                    event_index=int(event_index),
                    kind=str(kind),
                )
            except Exception as exc:
                raise WiringError(
                    "ceiling/hold marker checkpoint could not be persisted"
                ) from exc
            return
        from evolutionai.model.catalog import compute_catalog_hash

        try:
            save_run_state(
                self.run_dir,
                self.spec,
                net=self._session.net,
                optim=self._session.optimizer,
                state_store=self._session.state_store,
                event_index=int(event_index),
                catalog_hash=compute_catalog_hash(),
                checkpoint_kind=str(kind),
            )
        except Exception as exc:
            raise WiringError(
                "ceiling/hold checkpoint could not be persisted"
            ) from exc

    def _resolve_resume_crash_window(
        self, records: list[dict], n_done: int, ckpt_event: int
    ) -> tuple[int, dict | None]:
        """Resolve a log that is exactly one event ahead of its checkpoint."""
        trailing_outcome = str(records[n_done - 1].get("outcome", ""))
        if trailing_outcome == "committed":
            return n_done, self._stop(
                "inconsistent_state",
                f"event log's trailing entry (event {n_done - 1}) is "
                f"'committed' but its checkpoint was never published "
                f"(checkpoint is one behind at event_index={ckpt_event}) "
                f"-- refusing to silently re-decide a committed growth "
                f"event on resume (RUN_SPEC.md §4.3).",
            )
        self._discard_trailing_log_entry(records, n_done - 1)
        return n_done - 1, None

    def _stop(self, status: str, reason: str) -> dict:
        record = {
            "status": str(status),
            "reason": str(reason),
            "wall_clock_seconds": float(time.perf_counter() - self._started_at),
        }
        self._write_run_status("stopped", str(status))
        return record

    def _event_log_size(self) -> int:
        return len(_read_event_log(self.run_dir, self.spec))

    def _flush_event_log(self) -> None:
        """Durably flush the event log, including the zero-event case."""
        path = _event_log_path(self.run_dir, self.spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.flush()
            os.fsync(fh.fileno())

    def _discard_trailing_log_entry(
        self, records: list[dict], discard_index: int,
    ) -> None:
        """Drop the trailing log entry at ``discard_index`` (the
        crash-window rule, RUN_SPEC.md §4.3).

        Re-writes the event log without that entry. The discard is
        LOGGED to stdout so the operator can see it happened.
        """
        kept = records[:discard_index]
        path = _event_log_path(self.run_dir, self.spec)
        # Truncate + rewrite.
        with path.open("w", encoding="utf-8") as fh:
            for rec in kept:
                fh.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        print(
            f"[run_kosu_a] crash window detected: discarded event "
            f"{discard_index} from {path} (RUN_SPEC.md §4.3)",
            file=sys.stderr,
        )

    def _cross_check_resume(self, run_state: dict, n_done: int) -> None:
        """Cross-check the reconstructed network against the run
        state checkpoint (RUN_SPEC.md §4.3 R2-FIX-1).

        Mismatch is a HARD STOP with non-zero exit. We assert:
          1. The architecture fingerprint of the LIVE network equals
             the fingerprint saved in the run state. A corrupted
             winner spec changes the reconstructed architecture.
          2. The live parameter count equals the count saved in the
             run state checkpoint.
        """
        saved_fingerprint = str(run_state.get("architecture_fingerprint", ""))
        saved_count = run_state.get("param_count")
        if not saved_fingerprint or saved_count is None:
            raise WiringError(
                "[run_kosu_a] R1 cross-check FAIL: checkpoint architecture "
                "fingerprint or param count is missing; catalog_hash is "
                "retained for other consumers but is not this resume "
                "cross-check. RUN_SPEC.md §4.3 forbids silent re-grow."
            )
        try:
            checkpoint_count = int(saved_count)
        except (TypeError, ValueError):
            raise WiringError(
                f"[run_kosu_a] R1 cross-check FAIL: invalid checkpoint "
                f"param count {saved_count!r}. RUN_SPEC.md §4.3 forbids "
                f"silent re-grow."
            ) from None

        live_fingerprint = _architecture_fingerprint(self._session.net)
        if live_fingerprint != saved_fingerprint:
            raise WiringError(
                f"[run_kosu_a] R1 cross-check FAIL: architecture fingerprint "
                f"mismatch (saved={saved_fingerprint!r}, "
                f"live={live_fingerprint!r}); the reconstructed network "
                f"does not match the checkpoint (param count check also "
                f"required). RUN_SPEC.md §4.3 forbids silent re-grow."
            )
        live_count = int(sum(p.numel() for p in self._session.net.parameters()))
        if live_count != checkpoint_count:
            raise WiringError(
                f"[run_kosu_a] R1 cross-check FAIL: live param count "
                f"{live_count} != checkpoint param count {checkpoint_count}; "
                f"RUN_SPEC.md §4.3 forbids silent re-grow."
            )
        manifest_path = self.run_dir / "checkpoint_manifest.json"
        if not manifest_path.exists() and self.spec.base_scale is None:
            # The CPU-only TINY compatibility seam predates the durable
            # manifest. Production-scale resume must always reach the stable
            # identity checks below.
            return
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            latest_entry = manifest["entries"][-1]
        except (OSError, TypeError, ValueError, KeyError, IndexError) as exc:
            raise WiringError(
                "[run_kosu_a] R1 cross-check FAIL: checkpoint manifest "
                "identity record is unreadable; RUN_SPEC.md §4.3 forbids "
                "silent re-grow."
            ) from exc
        manifest_architecture = str(
            latest_entry.get("architecture_fingerprint", "")
        )
        if manifest_architecture != live_fingerprint:
            raise WiringError(
                "[run_kosu_a] R1 cross-check FAIL: manifest architecture "
                "fingerprint differs from the reconstructed network."
            )

        def stable_identity(identity: dict[str, Any]) -> dict[str, Any]:
            return {
                "parameters": [
                    {
                        key: value
                        for key, value in parameter.items()
                        if key != "id"
                    }
                    for parameter in identity.get("parameters", [])
                ],
                "tied_groups": identity.get("tied_groups", []),
            }

        saved_identity = latest_entry.get("parameter_identity")
        if not isinstance(saved_identity, dict):
            raise WiringError(
                "[run_kosu_a] R1 cross-check FAIL: checkpoint parameter "
                "identity is missing."
            )
        live_identity = _parameter_identity(self._session.net)
        if stable_identity(saved_identity) != stable_identity(live_identity):
            raise WiringError(
                "[run_kosu_a] R1 cross-check FAIL: parameter/tied-storage "
                "identity differs from the checkpoint manifest."
            )
        saved_optimizer_names = latest_entry.get("optimizer_param_names")
        if not isinstance(saved_optimizer_names, list):
            raise WiringError(
                "[run_kosu_a] R1 cross-check FAIL: optimizer parameter "
                "identity is missing."
            )
        live_optimizer_names = _optimizer_parameter_names(
            self._session.net, self._session.optimizer
        )
        if saved_optimizer_names != live_optimizer_names:
            raise WiringError(
                "[run_kosu_a] R1 cross-check FAIL: optimizer parameter "
                "groups differ from the checkpoint manifest."
            )

    def _replay_architecture(self, n_done: int) -> None:
        """Drive the controller through ``n_done`` growth events using
        the recorded winner specs.

        After this, the live network's topology matches the
        recorded event log + checkpoint. The controller's ``_round``
        counter is restored to ``n_done`` so the next ``run()`` call
        continues from the next event.
        """
        gc = self._session.growth_controller
        # The growth_controller's loop is bounded by ``max_rounds``
        # and grows when the detector says so. We run exactly the
        # number of COMMITTED records with a temporary StepBudget
        # detector (always fire) and a replay recipe. Rolled-back
        # records are intentionally not replayed: they never changed
        # the architecture. After reconstruction, the controller's
        # event cursor is advanced over all recorded outcomes and the
        # live tournament recipe is re-injected for subsequent events.
        # We drive ``controller.run()`` once and rely on the
        # controller's own ``_round`` counter against
        # ``config.max_rounds`` to bound the loop at exactly
        # ``n_done`` rounds.
        from evolutionai.growth.saturation_detector import (
            StepBudgetSaturationDetector,
        )

        # Temporarily swap the detector and the recipe.
        prev_detector = gc._detector
        prev_max_rounds = gc._config.max_rounds
        # MEASURED DEFECT (2026-08-01): replay re-ran the engine's
        # regression gate and ROLLED BACK an event the log records as
        # ``committed``. The gate evaluates val loss on the replayed
        # network, whose weights have NOT been restored yet (the
        # state_store restore runs AFTER replay, by design -- §4.3
        # cross-checks the reconstruction first). Judged on untrained
        # weights, the recorded dock looks like a regression, so the
        # architecture came back one block short and the §4.3
        # fingerprint cross-check hard-stopped the resume.
        #
        # REPLAY IS NOT A DECISION POINT. The outcome was decided during
        # the original run and is recorded in the event log; the log is
        # authoritative. Disable the gate for the duration of replay and
        # restore it below, alongside the detector / max_rounds swaps
        # that were already here.
        #
        # Measured both ways: with the gate active a committed event
        # replays to 2 blocks (wrong); with it disabled, to 3 (right).
        # The defect stayed hidden because the outcome is
        # nondeterministic across processes -- the GPU smoke happened to
        # roll back, and a rolled-back run has nothing to replay.
        prev_rollback_enabled = bool(
            getattr(gc._config, "regression_rollback_enabled", False)
        )
        gc._config.regression_rollback_enabled = False
        gc._detector = StepBudgetSaturationDetector(every_n_steps=1)
        records = _read_event_log(self.run_dir, self.spec)[:n_done]
        committed_records = [
            record
            for record in records
            if str(record.get("outcome", "")) == "committed"
        ]
        rollback_count = sum(
            1 for record in records
            if str(record.get("outcome", "")) == "rolled_back"
        )
        # Bump max_rounds DOWN to the number of committed records so
        # the controller does not fabricate docks for rollback records.
        # The previous value is restored below.
        gc._config.max_rounds = len(committed_records)
        # Replay recipe: it returns the recorded specs in order,
        # then falls back to the LIVE tournament recipe (which we
        # install as ``prev_recipe`` below).
        gc._recipe = _replay_live_recipe(
            [
                _spec_from_dict(record["winner_spec"])
                for record in committed_records
            ],
            live_recipe_factory=self._make_live_recipe_for_event,
            event_index=0,
        )
        # Drive exactly the number of committed rounds. ``stop_flag``
        # is checked at the top of each iteration; we never set it,
        # so the loop exits when all committed specs are consumed.
        gc.run(stop_flag=lambda: False)
        # Restore max_rounds so subsequent fresh events have the
        # original growth-event budget.
        gc._config.max_rounds = int(prev_max_rounds)
        # The controller's round cursor represents event attempts, not
        # only successful topology changes. Restore the historical
        # rollback count as data so the final status remains cumulative.
        gc._round = int(n_done)
        gc._rollbacks += int(rollback_count)
        self._last_known_commits = int(getattr(gc, "_commits", 0))
        self._last_known_rollbacks = int(getattr(gc, "_rollbacks", 0))
        # Re-inject the LIVE (logging-wrapped) recipe for subsequent
        # fresh events; this is the same wiring the fresh-start
        # path uses.
        gc._recipe = self._make_live_recipe_for_event(n_done)
        # Restore the BACKSTOP detector and the regression gate. Fresh
        # events after the replay ARE decision points and must be judged
        # under the run's configured policy (§4.55).
        gc._detector = prev_detector
        gc._config.regression_rollback_enabled = prev_rollback_enabled
        if committed_records:
            # Replay uses a temporary detector and therefore cannot carry
            # the production detector's segment cursor or gate barrier. The
            # next live round starts a fresh post-commit segment and must
            # re-confirm the newest gate before another admission.
            replay_history = getattr(gc, "_history", None)
            if replay_history is None:
                raise WiringError(
                    "resume replay has no validation history; cannot re-arm "
                    "the gate admission barrier"
                )
            # Use the driver's authoritative trigger reference explicitly;
            # this prevents a wrapper/controller detector swap during replay
            # from leaving the live GateAware trigger in its initial state.
            live_detector = getattr(self, "_trigger", prev_detector)
            # The temporary replay detector does not own the durable round
            # logger. Re-arm once per committed topology change so the
            # logger's segment index and in-segment cursor represent the
            # replayed history rather than only the final event.
            for _ in committed_records:
                live_detector.note_growth_event(len(replay_history))

    def _assert_frozen_base(self, net: Any) -> None:
        """R6 -- assert frozen-base discipline after every commit.

        After a commit, the prefix ``[0 : len(blocks) - N]`` must
        have ``requires_grad=False`` on every parameter, and the
        live ``TrainLoop`` must have ``island_start_idx`` set to
        ``len(blocks) - N``. A failure means a wiring change
        silently disabled the split forward and a future event
        would OOM.
        """
        controller = self._session.growth_controller
        # A failed first growth leaves the base phase fully trainable. The
        # topology can still contain more than N base blocks, so block count
        # alone cannot distinguish that state from a successful commit.
        commits = getattr(controller, "_commits", None)
        if commits is not None and int(commits) <= 0:
            return
        n = int(getattr(controller, "_trainable_window_blocks", 1))
        n_blocks = len(net.blocks)
        if n_blocks <= n:
            return  # pre-first-commit
        frozen_count = n_blocks - n
        for i in range(frozen_count):
            for p in net.blocks[i].parameters():
                if p.requires_grad:
                    raise AssertionError(
                        f"frozen-base discipline violated: block {i} has "
                        f"a parameter with requires_grad=True (R6)."
                    )
        if hasattr(net, "cross_connections") and net.cross_connections:
            for i in range(frozen_count):
                for p in net.cross_connections[i].parameters():
                    if p.requires_grad:
                        raise AssertionError(
                            "frozen-base discipline violated: "
                            f"cross_connections[{i}] has a parameter with "
                            "requires_grad=True (R6)."
                        )
        top_level_trainable = bool(
            getattr(controller, "_trainable_top_level", True)
        )
        for name in ("embed", "final_norm", "lm_head"):
            module = getattr(net, name, None)
            if module is None:
                continue
            for p in module.parameters():
                if top_level_trainable and not p.requires_grad:
                    raise AssertionError(
                        f"frozen-base discipline violated: {name} should be "
                        "trainable (include_top_level policy) but "
                        "requires_grad=False (R6)."
                    )
                if not top_level_trainable and p.requires_grad:
                    raise AssertionError(
                        f"frozen-base discipline violated: {name} should be "
                        "frozen (include_top_level=False policy) but "
                        "requires_grad=True (R6)."
                    )
        loop = self._session.train_loop
        if hasattr(loop, "_island_start_idx"):
            actual = int(getattr(loop, "_island_start_idx", -1))
            if actual != frozen_count:
                raise AssertionError(
                    f"frozen-base discipline violated: train loop "
                    f"island_start_idx={actual}, expected {frozen_count} (R6)."
                )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _spec_from_dict(d: dict) -> LegoSpec:
    """Rebuild a ``LegoSpec`` from its serialised dict form."""
    return LegoSpec(
        name=str(d["name"]),
        layers=tuple(dict(layer) for layer in d.get("layers", [])),
        hyper_ports=tuple(int(p) for p in d.get("hyper_ports", ())),
        gate_type=str(d.get("gate_type", "plastic")),
        exit_gate=bool(d.get("exit_gate", False)),
        exit_gate_max_iters=int(d.get("exit_gate_max_iters", 2)),
        extras={str(k): d["extras"][k] for k in d.get("extras", {})},
    )


# ---------------------------------------------------------------------------
# CLI entrypoint. ONE flag (--run-dir) per the SPEC.
# ---------------------------------------------------------------------------
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Kosu A end-to-end growth run. The only flag is the run "
            "directory; every other parameter lives in RUN_A_SPEC."
        )
    )
    p.add_argument(
        "--run-dir", type=Path, required=True,
        help="Run directory (base + growth checkpoints, event log, results/).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    driver = KosuADriver(
        run_dir=args.run_dir,
        spec=RUN_A_SPEC,
        device="cuda",
    )
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    return 0 if record.get("status") in (
        "complete", "hold", "stopped", "base_ceiling", "event_ceiling", "total_ceiling",
        "round_ceiling", "stopped_by_operator",
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
