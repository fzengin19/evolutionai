"""Live tournament Lego recipe for the growth-engine recipe seam."""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

from evolutionai.core.interfaces.lego import LegoSpec
from evolutionai.core.interfaces.lego_recipe import LegoRecipe


def _load_surrogate_path() -> None:
    """Expose the two experiment code directories as import roots."""
    import sys

    here = Path(__file__).resolve().parent
    surrogate = (
        here.parents[2]
        / "growth_surrogate"
        / "2026-07-06-probe-discrimination"
        / "code"
    )
    for path in (surrogate, here):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)


_load_surrogate_path()

from crn_source import SharedCRNSource  # noqa: E402
from live_probe import LiveProbeRunner  # noqa: E402
from metrics import (  # noqa: E402
    RuleThresholds,
    classify_broken,
    objective_broken,
)
from probe_state_guard import ProbeStateGuard  # noqa: E402
from raw_drop_ranker import rank_by_raw_drop, raw_drop  # noqa: E402
from recorder import TournamentRecorder  # noqa: E402
from random_legos import GeneratorConfig, generate as generate_candidates  # noqa: E402


def _default_rung_plan() -> tuple[tuple[int, int], ...]:
    """Return the documented successive-halving ladder."""
    return ((50, 50), (10, 125), (3, 400))


@dataclass
class TournamentConfig:
    """Configuration read by one tournament event."""

    n_candidates_initial: int = 50
    rung_plan: tuple[tuple[int, int], ...] = field(default_factory=_default_rung_plan)
    threshold: RuleThresholds = field(default_factory=RuleThresholds)
    budget_seconds: float = float("inf")
    candidate_seed: int = 0
    candidate_pool_size: int = 50
    trailing_window: int | None = None
    min_total_trainable_params: int | None = None
    max_total_trainable_params: int | None = None
    d_model_min: int | None = None
    d_model_max: int | None = None
    n_base_blocks: int | None = None
    fallback_on_budget: bool = True
    fallback_preset: str = "rotation"
    dock_cross_kind: str = "none"
    out_dir: Path | None = None
    event_index: int = 0
    base_spec: Any = None

    def planned_counts(self) -> list[int]:
        return [int(keep) for keep, _steps in self.rung_plan]

    def normalised_rung_plan(
        self, total_candidates: int
    ) -> tuple[tuple[int, int], ...]:
        """Apply the no-duplication shortfall rule to the configured ladder."""
        if total_candidates <= 0:
            return ()
        if not self.rung_plan:
            return ()
        first_keep = min(int(self.rung_plan[0][0]), int(total_candidates))
        return tuple(
            (min(int(keep), first_keep), int(steps))
            for keep, steps in self.rung_plan
        )


@dataclass(frozen=True)
class _LiveGeneratorSpec:
    """Minimal shape value object required by ``random_legos.generate``."""

    dim: int
    n_heads: int
    head_dim: int
    vocab_size: int
    seq_len: int
    n_layers: int
    base_blocks: tuple[dict[str, str], ...]


def _coerce_spec(value: Any) -> LegoSpec:
    """Convert a generator record or plain mapping to a LegoSpec."""
    if isinstance(value, LegoSpec):
        return value
    nested = getattr(value, "spec", None)
    if nested is not None:
        return _coerce_spec(nested)
    if isinstance(value, dict):
        payload = value.get("spec", value)
        if not isinstance(payload, dict):
            raise TypeError(f"candidate spec payload must be a dict, got {type(payload)}")
        return LegoSpec(
            name=str(payload["name"]),
            layers=tuple(dict(layer) for layer in payload["layers"]),
            hyper_ports=tuple(int(port) for port in payload.get("hyper_ports", ())),
            gate_type=str(payload.get("gate_type", "plastic")),
            exit_gate=bool(payload.get("exit_gate", False)),
            exit_gate_max_iters=int(payload.get("exit_gate_max_iters", 2)),
            extras=dict(payload.get("extras", {})),
        )
    raise TypeError(f"candidate does not expose a LegoSpec: {type(value)!r}")


class TournamentLegoRecipe(LegoRecipe):
    """Select the next Lego by probing candidates on the live network."""

    def __init__(
        self,
        *,
        net: Any,
        optim: torch.optim.Optimizer,
        train_loop: Any,
        state_store: Any,
        optim_factory: Any,
        threshold: RuleThresholds | None = None,
        rung_plan: tuple[tuple[int, int], ...] | None = None,
        n_candidates_initial: int | None = None,
        budget_seconds: float | None = None,
        candidate_seed: int = 0,
        candidate_pool_size: int | None = None,
        trailing_window: int | None = None,
        min_total_trainable_params: int | None = None,
        max_total_trainable_params: int | None = None,
        d_model_min: int | None = None,
        d_model_max: int | None = None,
        n_base_blocks: int | None = None,
        fallback_on_budget: bool | None = None,
        fallback_preset: str | None = None,
        dock_cross_kind: str = "none",
        schedule: Any | None = None,
        scaler: Any | None = None,
        out_dir: Path | None = None,
        event_index: int = 0,
        base_spec: Any = None,
        tel_override: dict[Any, dict] | None = None,
        candidate_specs: list[Any] | None = None,
        probe_corpus: Any | None = None,
        # SS1b (2026-08-14 full-feature campaign): when provided, invoked with
        # the event's summary dict whenever the event is ``degraded`` OR a
        # ``fallback`` preset is used -- the campaign driver passes a
        # callback that raises after the first such occurrence so a repeat
        # of the silent-rotation bug (5 commits of zero probed candidates)
        # is IMPOSSIBLE to miss. ``None`` (the default) keeps every existing
        # caller behaviour-identical.
        on_degraded_tournament: Callable[[dict], None] | None = None,
        # SS3 (2026-08-14 full-feature campaign): the 136-field row
        # builder, called once per probed candidate with the same inputs
        # ``record_candidate`` already carries. When None (existing arms
        # A/B callers) the ``record_full_features`` call is a no-op --
        # byte-identical to today. The campaign driver wires a closure
        # that delegates to ``full_feature_row.build_full_feature_row``.
        full_feature_builder: Callable[..., dict] | None = None,
        # SS3 (optional companion to ``full_feature_builder``): invoked
        # when ``full_feature_builder`` raises so a campaign driver can
        # choose to fail loud (raise) or swallow the row. ``None`` =
        # swallow (the row is skipped, the existing ``record_candidate``
        # path is unaffected).
        on_full_feature_error: Callable[[Exception, dict], None] | None = None,
        # SS3 (per-event provenance for the full-feature row): the
        # event-level dict (base_context / nuisance / anchor_observation).
        # When None, the full-feature path is also disabled (treated
        # identically to ``full_feature_builder is None``).
        run_ctx: dict | None = None,
    ) -> None:
        if full_feature_builder is not None and run_ctx is None:
            raise ValueError(
                "TournamentLegoRecipe: full_feature_builder is wired but "
                "run_ctx is None. The full-feature row requires an "
                "event-level provenance dict; wire run_ctx before creating "
                "the recipe."
            )
        plan = tuple(rung_plan) if rung_plan is not None else _default_rung_plan()
        initial = (
            int(n_candidates_initial)
            if n_candidates_initial is not None
            else (int(plan[0][0]) if plan else 0)
        )
        pool_size = (
            int(candidate_pool_size)
            if candidate_pool_size is not None
            else initial
        )
        self._net = net
        self._optim = optim
        self._train_loop = train_loop
        self._optim_factory = optim_factory
        self._state_store = state_store
        self._scaler = (
            scaler if scaler is not None else getattr(train_loop, "scaler", None)
        )
        self._schedule = (
            schedule if schedule is not None else getattr(train_loop, "schedule", None)
        )
        self._cfg = TournamentConfig(
            n_candidates_initial=initial,
            rung_plan=plan,
            threshold=threshold or RuleThresholds(),
            budget_seconds=(
                float(budget_seconds)
                if budget_seconds is not None
                else float("inf")
            ),
            candidate_seed=int(candidate_seed),
            candidate_pool_size=max(0, pool_size),
            trailing_window=(
                int(trailing_window) if trailing_window is not None else None
            ),
            min_total_trainable_params=min_total_trainable_params,
            max_total_trainable_params=max_total_trainable_params,
            d_model_min=d_model_min,
            d_model_max=d_model_max,
            n_base_blocks=n_base_blocks,
            fallback_on_budget=(
                bool(fallback_on_budget)
                if fallback_on_budget is not None
                else True
            ),
            fallback_preset=str(fallback_preset or "rotation"),
            dock_cross_kind=str(dock_cross_kind),
            out_dir=out_dir,
            event_index=int(event_index),
            base_spec=base_spec,
        )
        self._guard = ProbeStateGuard(
            state_store,
            train_loop,
            schedule=self._schedule,
            scaler=self._scaler,
        )
        try:
            device = str(next(net.parameters()).device)
        except StopIteration:
            device = "cpu"
        self._runner = LiveProbeRunner(
            net,
            optim,
            train_loop,
            # `[G1-FIX 2026-08-02]` The probe draws REAL batches via
            # ``SharedCRNSource.from_corpus``. When the training corpus
            # is a ``ShuffledSinglePassCorpus`` its ``random_batch``
            # ADVANCES the shared cursor (``corpus.py:191``), so probing
            # 50 candidates per event would eat windows out of the
            # training stream -- despite the CRN docstring's promise
            # that it "does not advance the TrainLoop sampler" (true
            # only for the stateless ``MemmapCorpus``). The caller
            # passes a SEPARATE file-backed handle here. Falling back to
            # ``train_loop.corpus`` keeps every existing caller
            # behaviour-identical.
            corpus=(
                probe_corpus if probe_corpus is not None
                else getattr(train_loop, "corpus", None)
            ),
            optim_factory=optim_factory,
            device=device,
        )
        self._tel_override = tel_override
        self._candidate_specs_override = candidate_specs
        self._event_index = int(event_index)
        self._last_event_summary: dict | None = None
        self._on_degraded_tournament = on_degraded_tournament
        # SS3: full-feature row plumbing. When BOTH the builder and the
        # ``run_ctx`` are supplied, ``record_candidate`` also emits a
        # ``full_features`` row to the same jsonl file. None (default)
        # keeps the legacy code path byte-identical.
        self._full_feature_builder = full_feature_builder
        self._on_full_feature_error = on_full_feature_error
        self._run_ctx = run_ctx

    @property
    def last_event_summary(self) -> dict | None:
        return self._last_event_summary

    def _live_base_spec(self) -> Any:
        """Build generator metadata matching the live network dimensions."""
        if self._cfg.base_spec is not None:
            return self._cfg.base_spec
        block_specs = tuple(
            {
                "position": str(kinds[0]),
                "attention": str(kinds[1]),
                "ffn": str(kinds[2]),
                "norm": str(kinds[3]),
                "cross": str(kinds[4]),
            }
            for kinds in getattr(self._net, "_per_block_kinds", ())
        )
        n_blocks = len(getattr(self._net, "blocks", ()))
        if not block_specs:
            block_specs = tuple(
                {
                    "position": str(getattr(self._net, "position_kind", "rope")),
                    "attention": str(getattr(self._net, "attention_kind", "softmax")),
                    "ffn": str(getattr(self._net, "ffn_kind", "swiglu")),
                    "norm": str(getattr(self._net, "norm_kind", "pre_rms")),
                    "cross": str(getattr(self._net, "cross_kind", "none")),
                }
                for _ in range(max(1, n_blocks))
            )
        return _LiveGeneratorSpec(
            dim=int(self._net.dim),
            n_heads=int(self._net.n_heads),
            head_dim=int(self._net.head_dim),
            vocab_size=int(self._net.vocab_size),
            seq_len=int(self._net.max_seq_len),
            n_layers=len(block_specs),
            base_blocks=block_specs,
        )

    def _candidate_pool(self) -> list[Any]:
        target = max(0, int(self._cfg.candidate_pool_size))
        if self._candidate_specs_override is not None:
            return list(self._candidate_specs_override)[:target]
        if target == 0:
            return []
        kwargs: dict[str, Any] = {
            "target_candidates": target,
            "max_attempts": max(target * 4, 200),
            "seed": int(self._cfg.candidate_seed),
        }
        for name in (
            "min_total_trainable_params",
            "max_total_trainable_params",
            "d_model_min",
            "d_model_max",
            "n_base_blocks",
        ):
            value = getattr(self._cfg, name)
            if value is not None:
                kwargs[name] = int(value)
        # Hyper-port validity is relative to the current live depth.
        # Keep the generator's default production depth only when a
        # caller explicitly supplies it; otherwise derive the bound
        # from the injected network.
        kwargs.setdefault(
            "n_base_blocks",
            max(1, len(getattr(self._net, "blocks", ()))),
        )
        kwargs.setdefault("d_model_min", int(self._net.dim))
        kwargs.setdefault("d_model_max", int(self._net.dim))
        generated = generate_candidates(
            GeneratorConfig(**kwargs),
            base_spec=self._live_base_spec(),
            count_fn=None,
        )
        return list(generated.get("accepted", ()))[:target]

    def _fallback_preset_spec(self, event_index: int | None = None) -> LegoSpec:
        if self._cfg.fallback_preset == "rotation":
            from evolutionai.growth.lego_recipe import AlternatingLegoRecipe

            step = self._event_index if event_index is None else int(event_index)
            return AlternatingLegoRecipe().preset_for_step(step)
        from evolutionai.config.growth import resolve_lego_preset
        from evolutionai.model.lego.spec import build_lego_spec

        return build_lego_spec(resolve_lego_preset(self._cfg.fallback_preset))

    def _dock_spec(self, spec: LegoSpec) -> None:
        """Dock exactly the structure used by GrowthControllerImpl."""
        from evolutionai.model.lego.block import LegoBlockImpl
        from evolutionai.model.registry import AxisRegistry
        from evolutionai.model.wrappers.identity_block import IdentityBlock
        from evolutionai.model.wrappers.masked_block import MaskedBlock
        from evolutionai.model.wrappers.masked_cross import MaskedCross

        dim = int(self._net.dim)
        new_block = LegoBlockImpl(
            spec,
            dim=dim,
            n_heads=int(self._net.n_heads),
            head_dim=int(self._net.head_dim),
        )
        wrapped = MaskedBlock(
            base=IdentityBlock(dim=dim),
            new=new_block,
            learnable_gate=True,
        )
        registry = getattr(self._net, "_registry", AxisRegistry.default())
        cross_kind = self._cfg.dock_cross_kind
        new_cross = MaskedCross(
            base=registry.build_cross("none", dim=dim),
            new=registry.build_cross(cross_kind, dim=dim),
        )
        new_cross.set_mask(1.0)
        self._net.blocks.append(wrapped)
        self._net.cross_connections.append(new_cross)
        active = getattr(self._net, "_per_cross_kinds", ())
        base = getattr(self._net, "_per_cross_base_kinds", active)
        new = getattr(self._net, "_per_cross_new_kinds", active)
        self._net._per_cross_kinds = tuple(active) + (cross_kind,)
        self._net._per_cross_base_kinds = tuple(base) + ("none",)
        self._net._per_cross_new_kinds = tuple(new) + (cross_kind,)
        live_device = next(self._net.parameters()).device
        wrapped.to(live_device)
        new_cross.to(live_device)
        if hasattr(self._net, "_resync_cached_topology"):
            self._net._resync_cached_topology()

    @staticmethod
    def _failure_tel(message: str) -> dict:
        return {
            "construct_error": str(message),
            "identity_pass": False,
            "gate_delta": None,
            "crn_base_loss_series": [],
            "crn_grown_loss_series": [],
            "crn_delta_series": [],
            "island_grad_rms_series": [],
            "island_grad_alive_ratio": 0.0,
            "max_loss_spike": None,
            "island_param_count": 0,
            "steps": 0,
            "steps_completed": 0,
            "steps_run": 0,
            "base_loss": None,
            "attached_loss": None,
            "optimizer_island_warmup_steps": 0,
            "optimizer_island_warmup_applied": False,
        }

    def _health(self, tel: dict) -> tuple[bool, bool, dict, str]:
        required = (
            "construct_error",
            "identity_pass",
            "gate_delta",
            "crn_base_loss_series",
            "crn_grown_loss_series",
            "island_grad_rms_series",
            "island_grad_alive_ratio",
            "max_loss_spike",
            "island_param_count",
            "steps_run",
        )
        missing = [key for key in required if key not in tel]
        if missing:
            tel["construct_error"] = (
                "missing telemetry fields: " + ", ".join(sorted(missing))
            )
        _broken, flags, reason = objective_broken(tel, self._cfg.threshold)
        hard, quarantined = classify_broken(flags)
        return hard, quarantined, flags, reason

    @staticmethod
    def _measure_cost() -> dict[str, Any]:
        """[F-cost-fix 2026-08-15] Real, guarded VRAM measurement -- does
        NOT call ``time.perf_counter()``, so it cannot disturb
        ``test_budget_ranks_partial_rung_without_rotation_fallback``'s
        mocked-clock call-count contract (an earlier round's
        ``_annotate_cost`` + ``started = time.perf_counter()`` DID call it,
        which is exactly why that test broke and had to be reverted).
        ``step_time`` is left as an honest documented gap (``None``) --
        measuring it without an extra clock read would need reusing an
        ALREADY-captured timestamp from the surrounding deadline-check
        loop, which is a real future improvement, not done here.
        """
        cost: dict[str, Any] = {"step_time": None}
        try:
            if torch.cuda.is_available():
                cost["peak_reserved_memory_bytes"] = int(
                    torch.cuda.max_memory_reserved()
                )
                cost["peak_vram"] = int(torch.cuda.max_memory_allocated())
            else:
                cost["peak_reserved_memory_bytes"] = None
                cost["peak_vram"] = None
        except Exception:  # noqa: BLE001 -- cost telemetry must never break a probe
            cost["peak_reserved_memory_bytes"] = None
            cost["peak_vram"] = None
        return cost

    def _evaluate_candidate(
        self,
        candidate: Any,
        rung_steps: int,
        crn: SharedCRNSource,
        base_loss_series: list[float],
        tel_override: dict | None,
    ) -> tuple[dict, float | None]:
        candidate_snap = self._guard.capture(
            self._net, self._optim, scaler=self._scaler
        )
        try:
            if tel_override is not None:
                tel = dict(tel_override)
                tel.setdefault(
                    "optimizer_island_warmup_steps",
                    int(self._runner.island_warmup_steps),
                )
                tel.setdefault(
                    "optimizer_island_warmup_applied",
                    bool(self._runner.island_warmup_steps),
                )
                drop = raw_drop(tel, self._cfg.trailing_window)
                tel["loss_drop_vs_base_last_window"] = drop
                return tel, drop
            spec = _coerce_spec(candidate)
            self._dock_spec(spec)
            tel = self._runner.probe(
                crn=crn,
                base_loss_series=base_loss_series,
                train_steps=int(rung_steps),
            )
            drop = raw_drop(tel, self._cfg.trailing_window)
            tel["loss_drop_vs_base_last_window"] = drop
            return tel, drop
        except Exception as exc:
            tel = self._failure_tel(f"{type(exc).__name__}: {exc}")
            tel["loss_drop_vs_base_last_window"] = None
            return tel, None
        finally:
            try:
                self._guard.restore(
                    self._net,
                    self._optim,
                    candidate_snap,
                    scaler=self._scaler,
                    optim_factory=self._optim_factory,
                )
            finally:
                # StateStore restores the captured architecture by
                # rebuilding module children. Release the discarded
                # candidate shell and its CUDA allocator blocks before
                # candidate n+1; otherwise a sequential halving rung can
                # OOM despite each individual candidate fitting.
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def _candidate_id(self, candidate: Any, index: int) -> str:
        value = getattr(candidate, "candidate_id", None)
        if value is None:
            value = getattr(candidate, "name", None)
        if value is None and isinstance(candidate, dict):
            value = candidate.get("candidate_id") or candidate.get("name")
        return str(value if value is not None else f"candidate_{index}")

    def _make_crn(self, rung_index: int, steps: int) -> SharedCRNSource:
        corpus = self._runner.corpus
        if corpus is None:
            return SharedCRNSource(
                seed=int(self._cfg.candidate_seed) + rung_index,
                batch_size=2,
                seq_len=2,
                n_batches=max(1, int(steps)),
                vocab_size=int(getattr(self._net, "vocab_size", 64)),
            )
        return SharedCRNSource.from_corpus(
            corpus,
            seed=int(self._cfg.candidate_seed) + rung_index,
            n_batches=max(1, int(steps)),
        )

    def next(self) -> LegoSpec:
        """Run one live tournament event and return a LegoSpec."""
        cfg = self._cfg
        event_index = int(self._event_index)
        cfg.event_index = event_index
        event_start = time.perf_counter()
        deadline = (
            event_start + float(cfg.budget_seconds)
            if cfg.budget_seconds != float("inf")
            else None
        )
        recorder = TournamentRecorder(
            out_dir=cfg.out_dir or Path("results"),
            event_index=event_index,
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        # `[REVERTED 2026-08-15]` SS1b's first draft deferred this capture
        # until AFTER ``_candidate_pool()`` (to let a duck-typed test
        # ``state_store`` skip the zero-candidate case without an
        # AttributeError). That changed what a REAL tournament captures:
        # ``_candidate_pool()`` -> ``random_legos.generate()`` constructs a
        # temporary ``LegoBlockImpl`` per attempted candidate just to count
        # its params, which advances the GLOBAL torch RNG. Capturing AFTER
        # that no longer round-trips the RNG state consumed during
        # candidate generation, breaking
        # ``test_state_hash_identical_after_tournament`` (confirmed: passes
        # on unmodified main, fails with the deferred-capture draft,
        # verified via ``git stash`` on this exact test this session).
        # Restored to the ORIGINAL unconditional position/semantics --
        # capture always happens before candidate generation, exactly as
        # every caller before this SPEC relied on. The unit tests that
        # needed a capture-free path instead get a real (trivially cheap)
        # ``StateStoreImpl(step=0)`` fixture -- see
        # ``test_on_degraded_callback.py``.
        guard_snap = self._guard.capture(
            self._net, self._optim, scaler=self._scaler
        )
        candidates: list[Any] = []
        rows: list[dict] = []
        planned = cfg.planned_counts()
        actual = [0 for _ in planned]
        degraded = False
        fallback: str | None = None
        winner_spec: LegoSpec | None = None
        final_records: list[dict] = []
        try:
            try:
                candidates = self._candidate_pool()
            except Exception as exc:
                candidates = []
                degraded = True
                generator_error = f"{type(exc).__name__}: {exc}"
            else:
                generator_error = None

            rung_plan = cfg.normalised_rung_plan(len(candidates))
            per_candidate: list[dict] = []
            for index, candidate in enumerate(candidates):
                try:
                    spec = _coerce_spec(candidate)
                    spec_error = None
                except Exception as exc:
                    spec = None
                    spec_error = f"{type(exc).__name__}: {exc}"
                per_candidate.append(
                    {
                        "candidate_idx": index,
                        "candidate_id": self._candidate_id(candidate, index),
                        "spec": spec,
                        # SS3 (2026-08-14 full-feature campaign): the
                        # ORIGINAL candidate object (random_legos.GeneratedCandidate
                        # for the live path; a raw ``LegoSpec`` for the
                        # injected-``candidate_specs`` path; ``None`` for
                        # the no-candidate fallback) so the full-feature
                        # builder can read ``.metadata`` when present.
                        "candidate": candidate,
                        "drops": [None for _ in planned],
                        "tels": [],
                        "verdicts": [],
                        "probed": False,
                        "spec_error": spec_error,
                    }
                )

            active_indices = list(
                range(min(len(candidates), rung_plan[0][0] if rung_plan else 0))
            )
            for rung_index, (keep, steps) in enumerate(rung_plan):
                if not active_indices:
                    break
                if deadline is not None and time.perf_counter() >= deadline:
                    degraded = True
                    break
                try:
                    crn = self._make_crn(rung_index, steps)
                    base_loss_series = self._runner.frozen_base_series(crn, steps)
                    # CRN creation and baseline evaluation are setup work.
                    # Restore the exact pre-probe state before candidate one.
                    self._guard.restore(
                        self._net,
                        self._optim,
                        guard_snap,
                        scaler=self._scaler,
                        optim_factory=self._optim_factory,
                    )
                except Exception:
                    raise

                rung_survivors: list[dict] = []
                probed_here = 0
                for candidate_index in active_indices:
                    if deadline is not None and time.perf_counter() >= deadline:
                        degraded = True
                        break
                    item = per_candidate[candidate_index]
                    override = None
                    if self._tel_override is not None:
                        override = self._tel_override.get(item["candidate_id"])
                        if override is None:
                            override = self._tel_override.get(candidate_index)
                        if override is None:
                            override = self._tel_override.get(rung_index)
                        if isinstance(override, dict) and not any(
                            key in override
                            for key in (
                                "construct_error",
                                "crn_base_loss_series",
                                "crn_grown_loss_series",
                                "loss_drop_vs_base_last_window",
                            )
                        ):
                            nested = override.get(rung_index, override.get(str(rung_index)))
                            if isinstance(nested, dict):
                                override = nested
                    if item["spec"] is None:
                        tel = self._failure_tel(item["spec_error"] or "invalid candidate")
                        drop = None
                    else:
                        tel, drop = self._evaluate_candidate(
                            item["spec"],
                            steps,
                            crn,
                            base_loss_series,
                            override,
                        )
                    item["probed"] = True
                    item["drops"][rung_index] = (
                        float(drop) if drop is not None else None
                    )
                    item["tels"].append(tel)
                    hard, quarantined, flags, reason = self._health(tel)
                    item["verdicts"].append(
                        {
                            "rung": rung_index,
                            "hard_broken": hard,
                            "quarantined": quarantined,
                            "flags": dict(flags),
                            "reason": reason,
                        }
                    )
                    probed_here += 1
                    if not hard and drop is not None:
                        rung_survivors.append(
                            {
                                "candidate_idx": candidate_index,
                                "candidate_id": item["candidate_id"],
                                "loss_drop_vs_base_last_window": float(drop),
                            }
                        )
                    if deadline is not None and time.perf_counter() >= deadline:
                        degraded = True
                        break
                actual[rung_index] = probed_here
                ranked_rung = rank_by_raw_drop(rung_survivors)
                if degraded:
                    # A partial rung has no completed halving decision;
                    # rank every survivor that was actually probed.
                    final_records = ranked_rung
                    break
                kept_records = ranked_rung[: min(int(keep), len(ranked_rung))]
                final_records = kept_records
                active_indices = [
                    int(record["candidate_idx"])
                    for record in kept_records
                ]

            ranked_final = rank_by_raw_drop(final_records)
            if ranked_final:
                winner_index = int(ranked_final[0]["candidate_idx"])
                winner_spec = per_candidate[winner_index]["spec"]
                if winner_spec is None:
                    raise RuntimeError("ranked candidate has no LegoSpec")
            else:
                winner_index = None
                fallback = "rotation" if cfg.fallback_on_budget else None
                if fallback is None:
                    raise RuntimeError(
                        "tournament produced zero survivors and fallback is disabled"
                    )
                winner_spec = self._fallback_preset_spec(event_index)
                # SS1b (2026-08-14): a fallback IS a degraded event --
                # the tournament produced zero survivors and we silently
                # rotation-rotate. Mark the event as degraded so the
                # ``on_degraded_tournament`` callback fires with this
                # signal AND the summary dict carries ``degraded=True``.
                # This is the loud-failure path the campaign driver
                # relies on: a callback that raises after one such event
                # stops the run instead of letting the silent-rotation
                # bug repeat.
                degraded = True

            survivor_indices = {int(record["candidate_idx"]) for record in ranked_final}
            for item in per_candidate:
                latest_tel = item["tels"][-1] if item["tels"] else {}
                verdict = item["verdicts"][-1] if item["verdicts"] else {
                    "hard_broken": bool(item["spec_error"]),
                    "quarantined": False,
                    "flags": {},
                    "reason": item["spec_error"] or generator_error or "not_probed",
                }
                if not item["probed"] and generator_error:
                    latest_tel = self._failure_tel(generator_error)
                row = {
                    "candidate_idx": int(item["candidate_idx"]),
                    "candidate_id": item["candidate_id"],
                    "spec": item["spec"],
                    "raw_drops_per_rung": item["drops"],
                    "tel": latest_tel,
                    "tel_per_rung": item["tels"],
                    "health_verdicts": item["verdicts"],
                    "health_flags": verdict["flags"],
                    "hard_broken": bool(verdict["hard_broken"]),
                    "quarantined": bool(verdict["quarantined"]),
                    "objective_broken_reason": verdict["reason"],
                    "survived": int(item["candidate_idx"]) in survivor_indices,
                    "winner": int(item["candidate_idx"]) == winner_index,
                    "degraded": bool(degraded),
                }
                rows.append(row)
                recorder.record_candidate(**row)
                # SS3 (2026-08-14 full-feature campaign): when
                # ``self._full_feature_builder`` is wired (campaign driver
                # sets it), emit a SECOND row carrying the 136-field full
                # feature dict to the SAME jsonl file -- additive, NOT a
                # replacement. When None (existing arms A/B callers), this
                # block is a no-op.
                if self._full_feature_builder is not None:
                    try:
                        full_row = self._full_feature_builder(
                            tel=latest_tel,
                            broken=(verdict["flags"] if verdict else None),
                            candidate_ctx={
                                "spec": item["spec"],
                                "metadata": getattr(item["candidate"], "metadata", None)
                                if item.get("candidate") is not None
                                else None,
                                # `[F-cost-fix 2026-08-15]` Measured HERE, not
                                # threaded through ``tel`` -- ``tel`` is
                                # ``record_candidate``'s byte-exact-as-evaluated
                                # field (see T6:
                                # test_t6_jsonl_records_exact_per_loser_telemetry
                                # _and_wallclock_vram, which broke when an
                                # earlier round injected "cost" into ``tel``).
                                # ``_measure_cost()`` reads VRAM only (no
                                # ``time.perf_counter()`` call), so it also
                                # cannot disturb the OTHER test that broke
                                # earlier for that exact reason.
                                "cost": self._measure_cost(),
                            },
                            run_ctx=self._run_ctx,
                        )
                        recorder.record_full_features(
                            candidate_idx=int(item["candidate_idx"]),
                            features=full_row,
                        )
                    except Exception as exc:
                        # NEVER let the full-feature path abort the
                        # existing ``record_candidate`` path -- the SPEC
                        # explicitly says "purely additive, same discipline
                        # as this session's ``shadow_metrics_fn`` seam".
                        # The error is logged into the recorder's n_rows
                        # count by skipping the call (no extra field is
                        # added; the JSONL row sequence stays consistent).
                        # Re-raise only when the campaign driver asks for
                        # loud failures via ``on_degraded_tournament``.
                        if self._on_full_feature_error is not None:
                            self._on_full_feature_error(exc, item)

            if torch.cuda.is_available():
                recorder.peak_vram_bytes = max(
                    int(recorder.peak_vram_bytes),
                    int(torch.cuda.max_memory_allocated()),
                )
            budget_expired = deadline is not None and time.perf_counter() >= deadline
            degraded = bool(degraded or budget_expired)
            recorder.finalize(
                rungs_planned=planned,
                rungs_actually_run=actual,
                candidates_probed=sum(
                    1 for item in per_candidate if item["probed"]
                ),
                survivor_indices=[
                    int(record["candidate_idx"]) for record in ranked_final
                ],
                winner_index=winner_index,
                winner_spec=winner_spec,
                fallback=fallback,
                budget_seconds=float(cfg.budget_seconds),
                degraded=degraded,
                budget_expired=bool(budget_expired),
                candidate_shortfall=max(
                    0,
                    (planned[0] if planned else 0) - len(candidates),
                ),
            )
            self._last_event_summary = {
                "rungs_planned": planned,
                "rungs_actually_run": actual,
                "candidates_probed": sum(
                    1 for item in per_candidate if item["probed"]
                ),
                "candidate_shortfall": max(
                    0, (planned[0] if planned else 0) - len(candidates)
                ),
                "survivor_indices": [
                    int(record["candidate_idx"]) for record in ranked_final
                ],
                "winner_index": winner_index,
                "event_index": event_index,
                "winner": winner_spec,
                "fallback": fallback,
                "degraded": degraded,
                "budget_expired": bool(budget_expired),
                "wall_clock_seconds": time.perf_counter() - event_start,
                "peak_vram_bytes": int(recorder.peak_vram_bytes),
            }
            # SS1b: invoke the callback whenever the event degraded OR a fallback
            # preset was used. Done AFTER ``_last_event_summary`` is populated so
            # the callback always sees the final, consistent view. Done BEFORE
            # ``return winner_spec`` so a callback that raises aborts the call
            # (the caller / driver decides whether to keep going -- by default
            # a None callback is a no-op, byte-identical to today).
            if self._on_degraded_tournament is not None and (
                bool(self._last_event_summary.get("degraded"))
                or self._last_event_summary.get("fallback") is not None
            ):
                self._on_degraded_tournament(self._last_event_summary)
            return winner_spec
        finally:
            # `[REVERTED 2026-08-15]` Unconditional restore, matching the
            # unconditional capture restored above -- see that comment.
            try:
                self._guard.restore(
                    self._net,
                    self._optim,
                    guard_snap,
                    scaler=self._scaler,
                    optim_factory=self._optim_factory,
                )
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self._event_index = event_index + 1


__all__ = ["TournamentConfig", "TournamentLegoRecipe"]
