from __future__ import annotations

import copy
import math
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from evolutionai.core.interfaces.telemetry import TelemetrySink
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.progress import ProgressSnapshot
from evolutionai.core.types.progress import ProgressSnapshot as _ProgressSnapshot
from evolutionai.core.types.records import PrecisionContext, SegmentResult
from evolutionai.core.types.records import SegmentResult as _SegmentResult
from evolutionai.runtime.watchdog import SlownessWatchdog
from evolutionai.training.precision import autocast_dtype

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.optim import Optimizer

    from evolutionai.telemetry.profiler import Profiler


_DEFAULT_CLIP_NORM = 1.0
_DEFAULT_EVAL_STEPS = 4

# Base-run spec constant (plan F0-6): per-block gradient telemetry runs
# every N global steps -- NOT per step (each emission costs one GPU
# sync). Changes only via a deliberate spec commit.
GRAD_TELEMETRY_EVERY = 100

# Narrow exception scopes for "duck-typed guard" fallbacks. These cover the
# contract-mismatch shapes we expect from a misbehaving guard implementation
# (wrong signature, wrong return type, missing attributes). Anything else is
# a programmer error and is re-raised so it surfaces in the test suite.
_GUARD_CONTRACT_ERRORS = (AttributeError, TypeError, ValueError)

# Narrow exception scopes for user-supplied callbacks. A user callback that
# raises TypeError / ValueError is the user's bug, but it must not kill the
# training loop — log and continue.
_CALLBACK_ERRORS = (TypeError, ValueError)


def _warn(message: str) -> None:
    """Best-effort stderr warning used inside narrow except blocks."""
    print(f"[TrainLoop] {message}", file=sys.stderr)


def per_block_grad_rms(blocks: Any) -> tuple[list[float | None], list[int]]:
    """Param-normalized grad RMS per block: ``grad_l2 / sqrt(param_count)``.

    Base plan F0-6: the hybrid blocks are heterogeneous (softmax /
    mamba2 / sparse / hyper have very different param counts), so raw
    grad norms are meaningless for the balance criterion -- the RMS is
    normalised by the square root of the number of parameters that
    carried a gradient. Blocks with no gradients report ``None``.

    Sync budget: the per-block squared sums accumulate ON-DEVICE and a
    single stacked ``.tolist()`` materialises them (one host sync for
    the whole net).
    """
    sq_sums: list[torch.Tensor | None] = []
    counts: list[int] = []
    for blk in blocks:
        total: torch.Tensor | None = None
        n = 0
        for p in blk.parameters():
            if p.grad is None:
                continue
            gsq = p.grad.detach().float().pow(2).sum()
            total = gsq if total is None else total + gsq
            n += p.numel()
        sq_sums.append(total)
        counts.append(n)
    live = [(i, s) for i, s in enumerate(sq_sums) if s is not None and counts[i] > 0]
    rms: list[float | None] = [None] * len(counts)
    if live:
        l2s = torch.stack([s for _, s in live]).sqrt().tolist()
        for (i, _), l2 in zip(live, l2s):
            rms[i] = float(l2) / math.sqrt(float(counts[i]))
    return rms, counts


def forward_and_loss(
    net: Any,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    perf_fast: bool,
    loss_fn: Any,
    autocast_dtype: "torch.dtype | None",
    device: str,
    island_start_idx: int = -1,
    checkpoint_blocks: bool = True,
) -> tuple[Any, torch.Tensor]:
    """Production forward + loss for ONE batch.

    Returns ``(loss_output, logits_or_hidden)`` -- the SAME path the live
    ``TrainLoopImpl`` step takes. This is the single source of truth so
    the §10.b VRAM probe (``scripts/grow.py:_probe_candidate_vram``) and
    the train loop cannot drift: same autocast scope (forward under
    autocast, loss outside), same ``perf_fast`` fused-CE +
    activation-checkpointing branch, same reshape/flatten.

    ``loss_output`` is a ``LossOutput``; callers run
    ``loss_output.scalar_tensor.backward()``.

    ``island_start_idx`` is the Phase 10 §2.5 "efficient frozen-base
    backward" hook (plan §2.5). ``-1`` (default) keeps the pre-§2.5
    behaviour: full autograd forward (``net(x)``). Any
    ``island_start_idx >= 0`` switches the call to
    ``net.forward_split_for_backward(...)`` so the base forward runs
    under ``no_grad`` + ``detach`` and only the island block loop
    carries an autograd graph. The default path is the ZERO-OVERHEAD
    one for optimisers that already need the full autograd (sf_normuon,
    AdamW, Normuon -- pre-growth, before the island-seam contract
    pins the freshly-docked Lego's ``trainable_island``).
    """
    flat_targets = y.reshape(-1)
    use_split = int(island_start_idx) >= 0

    def _forward() -> tuple[torch.Tensor, "torch.Tensor | None"]:
        # Split (frozen-base) path. ``perf_fast`` asks
        # ``forward_split_for_backward`` for the post-norm HIDDEN
        # (``return_hidden=True``) and routes it through the SAME fused
        # lm_head+CE as the non-split path -- the full ``(tokens x vocab)``
        # logits tensor is never materialised (tens of GB at 26k vocab / large
        # batch, which OOM'd the dock forward and silently rolled back every
        # dock). Passing ``lm_head_weight`` makes fused-CE apply the head, so
        # the split tail must NOT (hence ``return_hidden``); doing both would
        # double-apply lm_head. The non-perf_fast branch keeps the plain
        # logits + CE path (eval / no fused kernel).
        if use_split:
            if perf_fast:
                hidden = net.forward_split_for_backward(
                    x, island_start_idx, checkpoint_blocks=checkpoint_blocks,
                    return_hidden=True,
                )
                weight = getattr(getattr(net, "lm_head", None), "weight", None)
                return hidden, weight
            return net.forward_split_for_backward(
                x, island_start_idx, checkpoint_blocks=False,
            ), None
        if perf_fast:
            hidden = net(x, return_hidden=True, checkpoint_blocks=checkpoint_blocks)
            weight = getattr(getattr(net, "lm_head", None), "weight", None)
            return hidden, weight
        return net(x), None

    if autocast_dtype is not None:
        with torch.autocast(device_type=device, dtype=autocast_dtype):
            logits_or_hidden, loss_input = _forward()
    else:
        logits_or_hidden, loss_input = _forward()

    if loss_input is None:
        head = logits_or_hidden
        if head.dim() == 3:
            head = head.reshape(-1, head.size(-1))
        out = loss_fn(head, flat_targets)
    else:
        out = loss_fn(
            logits_or_hidden.reshape(-1, logits_or_hidden.size(-1)),
            flat_targets,
            lm_head_weight=loss_input,
        )
    return out, logits_or_hidden


class TrainLoopImpl(TrainLoop):
    def __init__(
        self,
        *,
        net: torch.nn.Module,
        corpus: Any,
        optimizer: Optimizer,
        schedule: Any,
        loss_fn: Any,
        grad_guard: Any,
        checkpoint_store: Any = None,
        device: str = "cpu",
        eval_every: int = 0,
        evaluator: Any = None,
        val_corpus: Any = None,
        max_norm: float = _DEFAULT_CLIP_NORM,
        precision_ctx: PrecisionContext | None = None,
        profiler: Profiler | None = None,
        slowness_watchdog: SlownessWatchdog | None = None,
        telemetry_sink: TelemetrySink | None = None,
        perf_fast: bool = False,
        profile_sample_every: int = 1,
        accum_steps: int = 1,
        island_start_idx: int = -1,
        checkpoint_blocks: bool = True,
    ) -> None:
        self.net = net
        self.corpus = corpus
        self.optimizer = optimizer
        self.schedule = schedule
        self.loss_fn = loss_fn
        self.grad_guard = grad_guard
        self.checkpoint_store = checkpoint_store
        self.device = device
        self.evaluator = evaluator
        self.val_corpus = val_corpus
        self.eval_every = int(eval_every)
        self.max_norm = float(max_norm)
        self.precision_ctx = precision_ctx
        self.profiler = profiler
        self.slowness_watchdog = slowness_watchdog
        self.telemetry_sink = telemetry_sink
        self.perf_fast = bool(perf_fast)
        # Phase 10 §2.5 efficient frozen-base backward: stored here
        # so _compute_loss can route the forward through
        # ``net.forward_split_for_backward(...)`` when the controller
        # has promoted ``net.blocks[-1]`` to the live island.
        # ``-1`` (default) preserves the pre-§2.5 full-autograd path --
        # the zero-overhead behaviour for optimisers that already
        # need full back-prop (sf_normuon / AdamW / Normuon).
        self._island_start_idx = int(island_start_idx)
        # perf (2026-07-03): activation-recompute is ON by default (VRAM),
        # but the compiled base run turns it OFF -- recompute inserts a HOP
        # boundary that blocks inductor from fusing across blocks (measured:
        # compile+recompute = +0.6%, compile+no-recompute = 2.23x). Set False
        # ONLY together with a compiled net (no-recompute eager OOMs).
        self._checkpoint_blocks = bool(checkpoint_blocks)
        # Profiling cadence (perf): the profiler's per-step
        # ``torch.cuda.synchronize`` serializes the step AFTER
        # backward+optimizer, blocking the next iteration's data prep from
        # overlapping. Sampling the profiler every Nth step removes that sync
        # on the other N-1 steps; the slowness watchdog still gets a sample
        # every N steps, which is enough for gross-regression detection. The
        # default 1 preserves measure-every-step behaviour (tests, eval-
        # sensitive paths); the production wiring opts into a larger interval.
        self._profile_sample_every = max(1, int(profile_sample_every))
        self._accum_steps = 1
        self.set_accum_steps(accum_steps)
        self._autocast_dtype = autocast_dtype(precision_ctx)
        if hasattr(self.grad_guard, "attach"):
            try:
                self.grad_guard.attach(self.net)
            except _GUARD_CONTRACT_ERRORS as exc:
                _warn(f"grad_guard.attach failed ({exc!r}); continuing without guard hook")
        #: What the last effective step actually did. Rebuilt from scratch on
        #: every step, so a path that measures nothing leaves nothing behind.
        #: Observation only -- nothing in this loop reads it to decide.
        self._last_step_observation: dict[str, float | str] = {}
        #: Optional callable invoked immediately BEFORE learnable gates are
        #: projected back into range, so an observer can see what the
        #: optimizer wanted before the projection hid it. Left unset in
        #: production: no observer, no call, no host sync, and the window's
        #: single-sync budget is untouched.
        self.pre_projection_observer: Callable[[int], None] | None = None
        self._rng = np.random.default_rng(0)
        # Global-step offset for schedule queries (plan F0-3): the
        # periodic-checkpoint driver splits one logical run into
        # wall-clock slices; the LR schedule must still see the GLOBAL
        # step, not the segment-relative one.
        self._step_offset = 0

    def rng_state(self) -> dict:
        """Snapshot the batch-sampler RNG (byte-exact resume; plan F0-3)."""
        return copy.deepcopy(self._rng.bit_generator.state)

    def set_rng_state(self, state: dict) -> None:
        """Restore the batch-sampler RNG captured by :meth:`rng_state`."""
        self._rng.bit_generator.state = state

    def set_step_offset(self, offset: int) -> None:
        """Set the global-step offset added to schedule queries (plan F0-3)."""
        coerced = int(offset)
        if coerced < 0:
            raise ValueError(f"step offset must be >= 0, got {coerced}")
        self._step_offset = coerced

    @property
    def accum_steps(self) -> int:
        return self._accum_steps

    def set_accum_steps(self, value: int) -> None:
        """Set ``accum_steps`` (plan §A). Must be a positive int; ``1``
        preserves the pre-§A single-step behaviour.
        """
        coerced = int(value)
        if coerced < 1:
            raise ValueError(
                f"accum_steps must be >= 1, got {coerced}"
            )
        self._accum_steps = coerced

    def set_island_start_idx(self, idx: int) -> None:
        """Phase 10 §2.5: activate the frozen-base/island split forward.

        The growth controller calls this after each commit + freeze so the
        next ``run_segment`` routes ``_compute_loss`` through
        ``net.forward_split_for_backward(x, idx)`` -- the frozen base (+
        embed) runs under ``no_grad`` and only the island block
        ``[idx .. n_layers-1]`` builds an autograd graph. ``-1`` restores
        the plain full-autograd forward (the warm phase / pre-first-dock
        rounds).
        """
        self._island_start_idx = int(idx)

    def _apply_scheduled_lrs(self, base_lr: float, step: int) -> None:
        """Set each param group's LR to ``base_lr * group_scale(group_tag, step)``.

        Uses the ``LRSchedule.group_scale`` contract (plan §3.6) so per-group intent
        is PRESERVED, not clobbered: an untagged group defaults to ``"old"`` (scale
        1.0), while an integration's ``"new"`` group follows the schedule's ramp
        instead of being flattened to a uniform ``base_lr`` (which silently broke the
        AsymmetricOptim / FrozenWarmup asymmetric ramp on the scheduled path). Only
        reached when ``self.schedule is not None`` -- the sf_normuon (schedule=None)
        path never calls this, so its LRs stay byte-identical.
        """
        scale_fn = getattr(self.schedule, "group_scale", None)
        for param_group in self.optimizer.param_groups:
            scale = 1.0
            if callable(scale_fn):
                tag = param_group.get("group_tag", "old")
                try:
                    scale = float(scale_fn(tag, int(step)))
                except (AttributeError, TypeError, ValueError) as exc:
                    _warn(
                        f"schedule.group_scale({tag!r}, {step}) failed ({exc!r}); using 1.0"
                    )
                    scale = 1.0
            param_group["lr"] = base_lr * scale

    def _compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> tuple[Any, torch.Tensor]:
        """Forward + loss under autocast. Returns ``(out, logits_for_guard)``.

        Delegates to the module-level :func:`forward_and_loss` so the
        §10.b VRAM probe and the live step share ONE code path.
        ``island_start_idx`` is passed through verbatim -- the
        controller's ``__init__`` is the only legitimate source of
        this value (composition-root rule).
        """
        return forward_and_loss(
            self.net,
            x,
            y,
            perf_fast=self.perf_fast,
            loss_fn=self.loss_fn,
            autocast_dtype=self._autocast_dtype,
            device=self.device,
            island_start_idx=self._island_start_idx,
            checkpoint_blocks=self._checkpoint_blocks,
        )

    def _batch_iter(self, steps: int) -> Any:
        getter = getattr(self.corpus, "random_batch", None)
        if not callable(getter):
            raise TypeError("TrainLoopImpl requires a corpus with a random_batch method")
        for _ in range(steps):
            x, y = getter(
                self.corpus.batch_size if hasattr(self.corpus, "batch_size") else 2, self._rng
            )
            yield x, y

    def _micro_step(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One micro-step: forward + loss + token-weighted backward.

        Returns ``(per_token_scalar_t, token_count_t, finite_flag)`` —
        ALL 0-dim device-side tensors. Nothing here materializes a host
        value: the loss scalar, the token count, and the finite flag
        stay on-device so the caller can fold the whole window into ONE
        host sync per effective step (plan §A sync budget). A host read
        between forward and backward would stall the CPU every
        micro-step and serialize kernel launches with execution.
        """
        x_np, y_np = batch
        x = torch.as_tensor(np.asarray(x_np), device=self.device, dtype=torch.long)
        y = torch.as_tensor(np.asarray(y_np), device=self.device, dtype=torch.long)
        out, logits_for_guard = self._compute_loss(x, y)
        scalar_tensor = getattr(out, "scalar_tensor", None)
        if scalar_tensor is None:
            scalar_tensor = torch.as_tensor(out.scalar, dtype=torch.float32, device=self.device)
        elif not isinstance(scalar_tensor, torch.Tensor):
            scalar_tensor = torch.as_tensor(scalar_tensor, dtype=torch.float32, device=self.device)
        token_count_t = getattr(out, "token_count_tensor", None)
        if token_count_t is None or not isinstance(token_count_t, torch.Tensor):
            # Eager LossOutput: ``token_count`` is already a host int —
            # reading it costs no device sync.
            token_count_t = torch.as_tensor(
                float(getattr(out, "token_count", 1)),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            token_count_t = token_count_t.to(torch.float32)
        # ``weighted`` is exactly 0 when the batch is fully ignored
        # (token count 0), so an unconditional backward matches the old
        # ``if token_count > 0`` guard: it contributes zero gradient.
        weighted = scalar_tensor * token_count_t
        weighted.backward()
        finite_flag = torch.isfinite(scalar_tensor.detach()).all().to(torch.float32)
        del logits_for_guard
        return scalar_tensor.detach().to(torch.float32), token_count_t, finite_flag

    def _effective_step(self, step_idx: int) -> float:
        """One effective step: zero_grad → N micro-steps → clip → step.

        Token-weighted math: each micro multiplies its loss by its
        ``token_count`` before backward so summed gradients already
        carry the right weighting; we divide by ``total_tokens`` once
        after the micro loop and before clip. Naive ``/= accum_steps``
        would break when micro-steps have asymmetric ``token_count``
        (some micro with all-ignore targets, others dense).

        Sync budget: no per-micro ``.item()``; one sync at the end via
        ``finite_flag.item()`` to decide whether to commit or discard
        the window.
        """
        # Cleared FIRST. Every exit below records what happened, so a reader
        # can tell a discarded step from a genuine zero loss -- which is the
        # whole reason this dict exists. Before it, all four abort paths
        # returned a bare ``0.0`` and a poisoned candidate was indistinguishable
        # from a perfect one.
        self._last_step_observation = {}
        self.optimizer.zero_grad(set_to_none=True)
        # Schedule-free swap: call optimizer hooks if present. Non-sf
        # optimizers (AdamW, Normuon) lack these methods -- the duck-typed
        # guard narrows to the sf-only path with zero overhead for others.
        # ``eval_point`` swaps p.data from X (averaged) to Y (eval point)
        # so the next forward computes the gradient at Y.
        if hasattr(self.optimizer, "eval_point") and callable(self.optimizer.eval_point):
            self.optimizer.eval_point()
        # Schedule-free MUST be symmetric: ``eval_point`` left ``p.data`` at
        # the eval point Y, so EVERY exit from this effective step -- the
        # commit path AND all discard paths -- must restore ``p.data`` to the
        # averaged iterate X. Otherwise a checkpoint save or fixed-stream eval
        # that lands right after a discarded (non-finite) window would persist
        # Y = 0.1*Z + 0.9*X as the model weights instead of X. Over ~60k steps
        # at bf16 a non-finite micro-batch is expected, so the discard paths
        # are not hypothetical. ``train_point`` is a pure, idempotent data-swap
        # (no step/counter advance), safe to call on every path including the
        # very first step (it no-ops before X/Y state exists).
        def _restore_train_point() -> None:
            hook = getattr(self.optimizer, "train_point", None)
            if callable(hook):
                hook()

        weighted_loss_sum_t: torch.Tensor | None = None
        total_tokens_t: torch.Tensor | None = None
        finite_flags: list[torch.Tensor] = []
        for _ in range(self._accum_steps):
            batch = next(self._batch_iter(1), None)
            if batch is None:
                break
            per_token_scalar_t, token_count_t, finite_flag = self._micro_step(batch)
            weighted = per_token_scalar_t * token_count_t
            weighted_loss_sum_t = (
                weighted if weighted_loss_sum_t is None else weighted_loss_sum_t + weighted
            )
            total_tokens_t = (
                token_count_t if total_tokens_t is None else total_tokens_t + token_count_t
            )
            finite_flags.append(finite_flag)
        if not finite_flags or weighted_loss_sum_t is None or total_tokens_t is None:
            self._last_step_observation = {
                "step_committed": 0.0,
                "step_abort_reason": "no micro-batch was produced",
            }
            self.optimizer.zero_grad(set_to_none=True)
            _restore_train_point()
            return 0.0
        window_finite = finite_flags[0]
        for flag in finite_flags[1:]:
            window_finite = window_finite * flag
        # THE single host sync of the window: finite flag + loss sum +
        # token count materialize together in one transfer (plan §A).
        window_flag, weighted_loss_sum, total_tokens = torch.stack(
            [window_finite, weighted_loss_sum_t, total_tokens_t]
        ).tolist()
        if total_tokens <= 0:
            self._last_step_observation = {
                "step_committed": 0.0,
                "window_tokens": float(total_tokens),
                "step_abort_reason": "the window carried no target tokens",
            }
            self.optimizer.zero_grad(set_to_none=True)
            _restore_train_point()
            return 0.0
        if window_flag == 0.0:
            self._last_step_observation = {
                "step_committed": 0.0,
                "window_tokens": float(total_tokens),
                "window_loss_finite": 0.0,
                "step_abort_reason": "the window loss was non-finite",
            }
            self.optimizer.zero_grad(set_to_none=True)
            _warn(
                f"non-finite loss detected at step {step_idx}; discarding effective step"
            )
            _restore_train_point()
            return 0.0
        params = [p for group in self.optimizer.param_groups for p in group["params"]]
        # Token-weighted grad normalization: divide every grad by the window's total
        # token count. Batched via torch._foreach_div_ (ONE fused kernel over all
        # grads) with a per-param fallback if the foreach path is unavailable.
        grads = [p.grad for p in params if p.grad is not None]
        if grads:
            foreach = getattr(torch, "_foreach_div_", None)
            if callable(foreach):
                foreach(grads, total_tokens)
            else:
                for g in grads:
                    g.div_(total_tokens)
        clip_method = getattr(self.grad_guard, "clip", None)
        clip_return: float = 0.0
        # Two of the three branches below never reach the guard at all, so the
        # guard's observation would be from an EARLIER step. Each records its
        # own absence instead: a missing measurement is a fact, a stale one is
        # a lie that reads like a fact.
        if callable(clip_method):
            try:
                clip_return = float(clip_method(params, self.max_norm))
                self._record_clip_observation()
            except _GUARD_CONTRACT_ERRORS as exc:
                _warn(f"grad_guard.clip failed ({exc!r}); falling back to torch utility")
                torch.nn.utils.clip_grad_norm_(params, self.max_norm)
                clip_return = 0.0
                self._last_step_observation["grad_observation_reason"] = (
                    "the guard raised; the fallback clip does not measure"
                )
        else:
            torch.nn.utils.clip_grad_norm_(params, self.max_norm)
            self._last_step_observation["grad_observation_reason"] = (
                "no guard exposes clip; the fallback clip does not measure"
            )
        # Plan §A poisoned-window hard gate: ``NaNGuardImpl.clip`` returns
        # a negative sentinel (``-1.0``) when the accumulated grad is
        # non-finite. We must NOT call ``optimizer.step()`` in that case --
        # the previous implementation zeroed the grad but still stepped,
        # which silently drifted the param schedule and broke the
        # "optimizer.step count == effective steps" invariant.
        if clip_return < 0.0:
            self._last_step_observation.update(
                {
                    "step_committed": 0.0,
                    "window_tokens": float(total_tokens),
                    "window_loss_finite": 1.0,
                    "step_abort_reason": "the accumulated gradient was non-finite",
                }
            )
            self.optimizer.zero_grad(set_to_none=True)
            _warn(
                f"non-finite gradient detected at step {step_idx}; "
                "discarding effective step (no optimizer.step)"
            )
            _restore_train_point()
            return 0.0
        self._last_step_observation.update(
            {
                "step_committed": 1.0,
                "window_tokens": float(total_tokens),
                "window_loss_finite": 1.0,
            }
        )
        self.optimizer.step()
        # Schedule-free swap: restore p.data from Y back to X after
        # ``step()`` (same helper the discard paths use -- symmetric with the
        # ``eval_point`` hook above; a no-op for non-sf optimizers).
        _restore_train_point()
        # E4: the last moment the gate still holds what the optimizer pushed it
        # to. ``project_learnable_gates_`` clamps it back into range on the very
        # next line, and every later reader -- the progress hook included --
        # sees only the clamped value, so a block straining against its own
        # admission boundary is invisible after this point. The observer knows
        # how to find gates; this loop only knows when to ask, which keeps
        # model internals out of the step loop.
        if self.pre_projection_observer is not None:
            try:
                self.pre_projection_observer(step_idx)
            except _CALLBACK_ERRORS as exc:
                _warn(f"pre_projection_observer raised ({exc!r}); ignoring")
        project_gates = getattr(self.net, "project_learnable_gates_", None)
        if callable(project_gates):
            project_gates(self.optimizer)
        return weighted_loss_sum / float(total_tokens)

    def _record_clip_observation(self) -> None:
        """Copy the guard's last measurement into this step's observation.

        Duck-typed rather than isinstance-checked: a guard that exposes no
        observation is not an error, it is a guard that does not measure, and
        that is recorded as such.
        """
        observation = getattr(self.grad_guard, "last_clip_observation", None)
        if observation is None:
            self._last_step_observation["grad_observation_reason"] = (
                "the guard exposes no observation"
            )
            return
        if not getattr(observation, "measured", False):
            self._last_step_observation["grad_observation_reason"] = str(
                getattr(observation, "reason", "") or "the guard measured nothing"
            )
            return
        norm = getattr(observation, "pre_clip_norm", None)
        if norm is not None:
            self._last_step_observation["grad_pre_clip_norm"] = float(norm)
        else:
            self._last_step_observation["grad_observation_reason"] = (
                "the accumulated norm was itself non-finite"
            )
        clipped = getattr(observation, "clipped", None)
        if clipped is not None:
            self._last_step_observation["grad_clipped"] = 1.0 if clipped else 0.0
        finite = getattr(observation, "finite", None)
        if finite is not None:
            self._last_step_observation["grad_finite"] = 1.0 if finite else 0.0

    def _observe_step_telemetry(self, step_idx: int) -> None:
        """Feed the latest profiler sample into the watchdog and emit a warning.

        Called once per step when a profiler is injected. Reads the
        last recorded ``"step"`` sample from ``self.profiler.stats``
        and, if a watchdog is also injected, asks it to compare the
        measurement against its rolling baseline. A tripped decision
        is forwarded to the telemetry sink (when supplied) as a
        structured ``"watchdog_warning"`` event.

        Sink emission is wrapped in a narrow ``except`` so a broken
        sink cannot kill the training loop -- mirroring the
        defensive pattern in :class:`Profiler.step`.
        """
        if self.profiler is None:
            return
        bucket = self.profiler.stats.get("step")
        if bucket is None or not bucket.last_recorded:
            return
        elapsed_ms = bucket.timings_ms[-1]
        peak_mb = bucket.peak_delta_mb[-1] if bucket.peak_delta_mb else 0.0
        if self.slowness_watchdog is None:
            return
        decision = self.slowness_watchdog.observe(
            elapsed_ms=float(elapsed_ms),
            peak_vram_mb=float(peak_mb),
        )
        if not decision.tripped or self.telemetry_sink is None:
            return
        try:
            self.telemetry_sink.emit(
                {
                    "event": "watchdog_warning",
                    "kind": decision.kind,
                    "step": int(step_idx),
                    "elapsed_ms": decision.elapsed_ms,
                    "elapsed_baseline_ms": decision.elapsed_baseline_ms,
                    "elapsed_ratio": decision.elapsed_ratio,
                    "vram_mb": decision.vram_mb,
                    "vram_baseline_mb": decision.vram_baseline_mb,
                    "vram_ratio": decision.vram_ratio,
                }
            )
        except _CALLBACK_ERRORS as exc:
            _warn(f"telemetry_sink.emit raised ({exc!r}); dropping watchdog event")

    def _emit_grad_telemetry(self, global_step: int) -> None:
        """Emit per-block grad RMS + optimizer state metrics (plan F0-6).

        Called on the GRAD_TELEMETRY_EVERY cadence only (one GPU sync
        per emission). Reads the gradients left on the params by the
        effective step that just finished; the optimizer convergence
        metrics come exclusively through ``state_metrics()`` (plan F0-5
        API rule -- no digging into ``optimizer.state``).
        """
        if self.telemetry_sink is None:
            return
        blocks = getattr(self.net, "blocks", None)
        if blocks is None:
            return
        rms, counts = per_block_grad_rms(blocks)
        if not any(v is not None for v in rms):
            return
        event: dict[str, Any] = {
            "event": "grad_rms_per_block",
            "step": int(global_step),
            "block_grad_rms": rms,
            "block_param_counts": counts,
        }
        metrics = getattr(self.optimizer, "state_metrics", None)
        if callable(metrics):
            try:
                event["optimizer"] = metrics()
            except _GUARD_CONTRACT_ERRORS as exc:
                _warn(f"optimizer.state_metrics raised ({exc!r}); omitting")
        try:
            self.telemetry_sink.emit(event)
        except _CALLBACK_ERRORS as exc:
            _warn(f"telemetry_sink.emit raised ({exc!r}); dropping grad telemetry")

    def _eval_loss(self, steps: int) -> float:
        eval_corpus = self.val_corpus if self.val_corpus is not None else self.corpus
        if self.evaluator is not None:
            try:
                value = self.evaluator.evaluate(self.net, eval_corpus, steps=steps)
                return float(value)
            except (AttributeError, TypeError, ValueError) as exc:
                _warn(
                    f"evaluator.evaluate failed ({exc!r}); "
                    "returning 0.0 corrupts CRN invariant #3 — investigate the guard"
                )
                return 0.0
        getter = getattr(eval_corpus, "random_batch", None)
        if not callable(getter):
            return 0.0
        self.net.eval()
        try:
            with torch.no_grad():
                total = 0.0
                count = 0
                for _ in range(steps):
                    x_np, y_np = getter(
                        eval_corpus.batch_size
                        if hasattr(eval_corpus, "batch_size")
                        else 2,
                        self._rng,
                    )
                    x = torch.as_tensor(np.asarray(x_np), device=self.device, dtype=torch.long)
                    y = torch.as_tensor(np.asarray(y_np), device=self.device, dtype=torch.long)
                    out, _ = self._compute_loss(x, y)
                    total += float(out.scalar)
                    count += 1
                return total / count if count else 0.0
        finally:
            self.net.train()

    def run_segment(
        self,
        *,
        steps: int,
        on_progress: Callable[[ProgressSnapshot], None] | None = None,
        on_val: Callable[[float], None] | None = None,
        stop_flag: Callable[[], bool] | None = None,
    ) -> SegmentResult:
        steps = int(steps)
        loss_curve: list[float] = []
        base_lr = 0.0
        # Schedule-free optimizer path: skip LR clobber entirely. For
        # sf_normuon the factory default ``lr=eta`` is the constant the
        # optimizer reads on every ``step()``; leaving ``param_group["lr"]``
        # alone preserves that. For non-schedule-free optimizers the
        # schedule is always non-None, so this guard never trips there.
        if self.schedule is not None:
            try:
                base_lr = float(self.schedule.lr_at(self._step_offset))
            except (AttributeError, TypeError, ValueError) as exc:
                _warn(f"schedule.lr_at(0) failed ({exc!r}); using base_lr=0.0")
                base_lr = 0.0
            self._apply_scheduled_lrs(base_lr, self._step_offset)
        eval_every = self.eval_every if self.eval_every > 0 else max(1, steps // 2)
        self.net.train()
        actual_steps = 0
        for step_idx in range(steps):
            measure = self.profiler is not None and (
                step_idx % self._profile_sample_every == 0
            )
            try:
                if measure:
                    loss_value = self.profiler.step(
                        self._effective_step, step_idx, label="step"
                    )
                else:
                    loss_value = self._effective_step(step_idx)
            except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                _warn(f"_effective_step raised ({exc!r}); terminating run_segment early")
                break
            # The watchdog reads the latest profiler sample; only feed it on a
            # measured step (a non-measured step recorded no fresh sample).
            if measure:
                self._observe_step_telemetry(actual_steps + 1)
            step_observation: dict[str, float | str] = dict(
                self._last_step_observation
            )
            if not math.isfinite(loss_value):
                # The substitution stays -- callers downstream depend on a
                # finite curve -- but it stops being SILENT. Without this flag
                # a substituted zero and a real zero are the same byte, and
                # the whole point of the exception is that they must not be.
                step_observation["reported_loss_nonfinite"] = 1.0
                loss_value = 0.0
            loss_curve.append(loss_value)
            actual_steps += 1
            # Per-block grad telemetry on the GLOBAL-step cadence (the
            # step offset makes the cadence survive wall-clock slicing).
            if (
                self.telemetry_sink is not None
                and (self._step_offset + actual_steps) % GRAD_TELEMETRY_EVERY == 0
            ):
                self._emit_grad_telemetry(self._step_offset + actual_steps)
            step_lr = base_lr
            # Schedule-free optimizer path: when schedule is None, leave
            # ``param_group["lr"]`` alone (sf_normuon reads its constant
            # ``eta`` from the factory default each step).
            if self.schedule is not None:
                try:
                    step_lr = float(self.schedule.lr_at(self._step_offset + actual_steps))
                except (AttributeError, TypeError, ValueError) as exc:
                    _warn(
                        f"schedule.lr_at({actual_steps}) failed ({exc!r}); keeping base_lr"
                    )
                    step_lr = base_lr
                self._apply_scheduled_lrs(step_lr, self._step_offset + actual_steps)
            if on_progress is not None:
                try:
                    on_progress(
                        _ProgressSnapshot(
                            step=actual_steps,
                            loss=loss_value,
                            val_loss=None,
                            lr=step_lr,
                            extras=step_observation,
                        )
                    )
                except _CALLBACK_ERRORS as exc:
                    _warn(f"on_progress callback raised ({exc!r}); ignoring")
            if on_val is not None and (actual_steps % eval_every == 0 or actual_steps == steps):
                try:
                    val_loss = self._eval_loss(_DEFAULT_EVAL_STEPS)
                    on_val(val_loss)
                except _CALLBACK_ERRORS as exc:
                    _warn(f"on_val callback raised ({exc!r}); ignoring")
            if stop_flag is not None:
                try:
                    if stop_flag():
                        break
                except _CALLBACK_ERRORS as exc:
                    _warn(f"stop_flag raised ({exc!r}); ignoring")
        if not loss_curve:
            try:
                seed = getattr(self.corpus, "batch_size", 2)
                x_np, y_np = self.corpus.random_batch(seed, self._rng)
                x = torch.as_tensor(np.asarray(x_np), device=self.device, dtype=torch.long)
                y = torch.as_tensor(np.asarray(y_np), device=self.device, dtype=torch.long)
                with torch.no_grad():
                    out, _ = self._compute_loss(x, y)
                    closing = float(out.scalar)
            except (AttributeError, TypeError, ValueError) as exc:
                _warn(f"closing-loss fallback failed ({exc!r}); reporting 0.0")
                closing = 0.0
        else:
            closing = loss_curve[-1]
        self.net.train()
        final_lr = base_lr
        # Schedule-free optimizer path: when schedule is None, ``final_lr``
        # is meaningless (the optimizer owns its own LR). Report 0.0 so
        # downstream telemetry reflects "no schedule attached".
        if self.schedule is not None:
            try:
                final_lr = float(self.schedule.lr_at(self._step_offset + actual_steps))
            except (AttributeError, TypeError, ValueError) as exc:
                _warn(
                    f"schedule.lr_at({actual_steps}) at segment end failed ({exc!r}); keeping base_lr"
                )
                final_lr = base_lr
        else:
            final_lr = 0.0
        # Global-step monotonicity (plan F0-3): advance the schedule offset by the
        # steps this segment actually ran, so a caller that drives repeated
        # ``run_segment(steps=1)`` WITHOUT re-setting the offset (the integration
        # strategies) sees the schedule progress instead of querying step 0/1
        # forever. The periodic-checkpoint driver re-sets an ABSOLUTE offset before
        # each segment (``global_done = start_step + done``), which equals
        # ``old_offset + actual_steps`` here -- so this advance is overwritten with
        # the identical value and never double-counts.
        self._step_offset += actual_steps
        return _SegmentResult(
            closing_loss=closing,
            steps_used=actual_steps,
            loss_curve=tuple(loss_curve),
            extras={"lr_final": final_lr, "lr": final_lr, "step": float(actual_steps)},
        )
