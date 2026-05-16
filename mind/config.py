"""Project-wide configuration dataclasses.

All magic numbers and tunables live here so they can be inspected from one place.
Values are loaded from environment variables when applicable (see .env.example).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_path(key: str, default: str) -> Path:
    return Path(_env(key, default)).resolve()


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT
    data: Path = field(default_factory=lambda: _env_path("EVOL_DATA_DIR", str(PROJECT_ROOT / "data")))
    checkpoints: Path = field(default_factory=lambda: _env_path("EVOL_CHECKPOINT_DIR", str(PROJECT_ROOT / "checkpoints")))
    logs: Path = field(default_factory=lambda: _env_path("EVOL_LOG_DIR", str(PROJECT_ROOT / "logs")))
    tokenizer: Path = field(default_factory=lambda: PROJECT_ROOT / "tokenizer" / "v2")


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = field(default_factory=lambda: _env("EVOL_DEVICE", "cuda"))
    amp_dtype: str = field(default_factory=lambda: _env("EVOL_AMP_DTYPE", "fp16"))
    run_name: str = field(default_factory=lambda: _env("EVOL_RUN_NAME", "v0_genesis"))
    log_level: str = field(default_factory=lambda: _env("EVOL_LOG_LEVEL", "INFO"))
    sdp_math_threshold_seq_len: int = 512


@dataclass(frozen=True)
class ModelConfig:
    """V0 seed architecture — see MIND_V2_MASTER_PLAN.md §4."""
    vocab_size: int = 26112
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    head_dim: int = 32
    ffn_mult: int = 3
    max_seq_len: int = 256
    tied_embeddings: bool = True

    position_kind: str = "kerple"
    attention_kind: str = "softmax"
    ffn_kind: str = "swiglu"
    norm_kind: str = "pre_rms"
    cross_layer_kind: str = "none"

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise ValueError("ModelConfig.dim must be > 0")
        if self.n_layers <= 0:
            raise ValueError("ModelConfig.n_layers must be > 0")
        if self.n_heads <= 0:
            raise ValueError("ModelConfig.n_heads must be > 0")
        if self.head_dim != self.dim // self.n_heads or self.dim % self.n_heads != 0:
            raise ValueError("ModelConfig head_dim must equal dim // n_heads")
        if self.attention_kind == "differential" and self.head_dim % 2 != 0:
            raise ValueError("Differential attention requires even head_dim")
        if self.vocab_size <= 0 or self.max_seq_len <= 0 or self.ffn_mult <= 0:
            raise ValueError("ModelConfig sizes must be positive")
        if self.position_kind not in {"kerple", "rope", "latent", "nope"}:
            raise ValueError(f"unknown position_kind={self.position_kind!r}")
        if self.attention_kind not in {"softmax", "relu2", "differential", "sigmoid"}:
            raise ValueError(f"unknown attention_kind={self.attention_kind!r}")
        if self.ffn_kind not in {"swiglu", "geglu", "vanilla", "relu2_ffn"}:
            raise ValueError(f"unknown ffn_kind={self.ffn_kind!r}")
        if self.norm_kind not in {"pre_rms", "post_rms", "sandwich", "deep"}:
            raise ValueError(f"unknown norm_kind={self.norm_kind!r}")
        if self.cross_layer_kind not in {"none", "single_skip", "multi_skip", "hyper"}:
            raise ValueError(f"unknown cross_layer_kind={self.cross_layer_kind!r}")


@dataclass(frozen=True)
class TrainPreset:
    """One named training configuration. All hyperparameters live here, not in the UI.

    The web layer only accepts a preset name; users do not tweak these from the
    browser. If a value here is wrong, fix it in this file and reload — never
    add a knob to the UI. See `feedback_no_ui_knobs.md` in memory.
    """
    total_steps: int
    batch_size: int
    seq_len: int
    peak_lr: float
    warmup_steps: int
    val_every: int
    val_batches: int
    ckpt_every: int          # 0 = only final
    log_every: int
    weight_decay: float
    grad_clip: float
    seed: int
    run_name: str
    train_bin: str = "data/tokenized/tr_train.bin"
    val_bin: str = "data/tokenized/en_dev.bin"
    # WSD scheduler floor: cosine decay terminates at min_lr instead of 0.0
    # so the final stable region keeps a micro-tuning signal alive. 1e-5
    # ≈ 3% of peak_lr at 3e-4; harmless for early training (warmup overrides).
    min_lr: float = 1e-5
    # Post-commit LR damping (see WSDSchedule docstring). Engine wires these
    # through to the scheduler; damp_window=0 disables damping entirely.
    post_commit_damp_window: int = 100
    post_commit_damp_factor: float = 0.85
    post_growth_damp_window: int = 200
    post_growth_damp_factor: float = 0.70
    intradoc_masking: bool = True
    # Defaults match Faz 11+ dev/train split: train pulls from the large
    # tr_train.bin; cross-lingual val_loss reads the held-out en_dev.bin. These
    # are used by the non-evolution path (smoke runs) — evolution mode loads
    # the full per-bucket train+eval dicts via buckets.py.


# 100-step smoke — quick sanity check, ~18s wall-clock on RX 6650 XT.
TRAIN_SMOKE = TrainPreset(
    total_steps=100,
    batch_size=64,
    seq_len=256,
    peak_lr=3e-4,
    warmup_steps=50,
    val_every=50,
    val_batches=4,
    ckpt_every=0,            # no intermediate checkpoint for smoke
    log_every=10,
    weight_decay=0.01,
    grad_clip=1.0,
    seed=42,
    run_name="smoke",
)

# Full V0 run — 50k steps so the model trains over ~0.87 epochs of the
# 944.6M-token TR+EN corpus (945MB × 2 / uint16 = 472.4M tok/lang × 2). At
# batch=64 × seq=256 = 16,384 tok/step, 50k step → 819M token consumed
# (≈ 0.87 epoch, %13 replay buffer). Earlier 30k preset (492M, 0.52 epoch)
# left half the corpus unseen; 60k would push past 1 epoch and start replay.
# warmup_steps=1500 (was 500) gives 3× softer ramp at the start —
# defensible for a 4.2M-param model with AdamW β2=0.95. ckpt_every=3000
# keeps total ckpt count near the old 30k×ckpt_every=2k count (17 vs 15).
# val_every=100 is held fixed: plato detector window is step-based
# (`plato_window_steps=1000`); going to 150 would seed only ~6-7 val points
# per window vs 10, hurting EMA-slope reliability.
TRAIN_FULL = TrainPreset(
    total_steps=50000,
    batch_size=64,
    seq_len=256,
    peak_lr=3e-4,
    warmup_steps=1500,
    val_every=100,
    val_batches=4,
    ckpt_every=3000,
    log_every=10,
    weight_decay=0.01,
    grad_clip=1.0,
    seed=42,
    run_name="v0_genesis",
)


@dataclass(frozen=True)
class DataPrepPreset:
    """V0 dev corpus — high-quality streaming sources, capped at dev sizes.

    Sources chosen for quality over the deprecated mC4 baseline:
      - lumees/turkish-corpus-100b: deduplicated + quality-filtered Turkish, 100B tokens.
      - HuggingFaceFW/fineweb_edu_100BT-shuffled: edu-filtered English from FineWeb, 100B.

    HF streaming means we read only `tr_tokens + en_tokens` from the pool;
    the 100B+100B headroom is for future, larger model variants — we are
    nowhere near "feeding the full dataset" for V0.
    """
    tr_tokens: int = 500_000_000
    en_tokens: int = 500_000_000
    dev_tokens_per_lang: int = 5_000_000
    tr_repo: str = "lumees/turkish-corpus-100b"
    tr_config: str = "pretrain"
    en_repo: str = "HuggingFaceFW/fineweb_edu_100BT-shuffled"
    en_config: str | None = None
    output_dir: str = "data/tokenized"


DATA_PREP = DataPrepPreset()


@dataclass(frozen=True)
class V1DataPrepPreset:
    """Faz 11+ buckets — tr_long, code, recall. Master plan §299.

    Sources are left as `None` placeholders so the user can pick concrete
    HuggingFace repos (Wikipedia-TR long articles, TheStack-1.0 subset).
    The web `/api/data/prepare_v1/start` endpoint returns 501 when both
    `tr_long_repo` and `code_repo` are None; otherwise it tokenizes
    whichever sources are configured. The `recall` bucket is synthetic
    (NIAH + factual QA) and runs through a separate generator, not this
    streaming preset.
    """
    tr_long_repo: str | None = None
    tr_long_config: str | None = None
    tr_long_tokens: int = 10_000_000
    code_repo: str | None = None
    code_config: str | None = None
    code_tokens: int = 5_000_000


V1_DATA_PREP = V1DataPrepPreset()


TRAIN_PRESETS: dict[str, TrainPreset] = {
    "smoke": TRAIN_SMOKE,
    "full": TRAIN_FULL,
}


# --- Faz 5 Selection Engine ---------------------------------------------------


@dataclass(frozen=True)
class TriageConfig:
    """Faz 14 — A5 two-stage tournament controls.

    `enabled=True` by default (Faz 14): every tournament runs the two-stage
    triage. The engine reads `cfg.triage.enabled`
    at tournament-dispatch time to choose the path. Both stages share the same
    pre-tournament snapshot, recent_winners, family_try_counts and blacklist —
    the triage layer is purely a budget-allocation filter in front of the
    existing tournament evaluator.

    Why these defaults: 50 stage-1 candidates × 100 steps = 5000 probe-step-budget;
    stage-2 = 5 finalists × 600 steps = 3000 step-budget — total ~8000 vs the
    historical V0 5 × 600 = 3000 (≈2.7× wall-clock for ~10× breadth of search).
    Stage-1 probe_steps=100 (was 40): empirical 10-tournament run showed
    depth-family mutations (depth_add/dup/depth_remove) had 0/50 stage-2 survival
    with 40-step probes — width/atom-swap families finish iterated-dynamics
    readaptation in ~10 post-ramp steps, but depth changes the residual stream
    chain length (N → N+1) so downstream layers need much longer to readapt.
    With mask_ramp_ratio=0.3, 100 steps → ramp ends at step 30, leaving 70
    post-ramp training steps (vs old 28). eval_tail_window=3 over
    probe_eval_count=5 picks tail points 60/80/100, fully post-ramp.
    Wall-clock impact: ~+40 s per tournament (acceptable for level playing field).

    Re-roll mechanism (instant re-roll on NaN/Inf/grad_explode/invalid_action):
    failed slots draw a fresh action from the action pool minus the per-tournament
    micro-blacklist of patlamış genes, capped at `reroll_budget` extra draws.
    OOM is excluded (fragmantasyon birikimi — yenisi de OOM olmaya yatkın).
    Worst-case wall-clock impact: 20 × ~30-50ms NaN-probes ≈ +1 sec/tournament.
    """
    enabled: bool = True
    stage1_candidates: int = 50
    stage1_probe_steps: int = 100
    # 30 → 40 → 100 progression. 10-tournament data showed depth-family at 0/50
    # stage-2 survival with 40-step probes — width/atom-swap families recover
    # from init-disruption in ~10 post-ramp steps, but depth_add changes the
    # residual stream's *iterated function depth* (N → N+1), so downstream
    # layers (trained assuming shorter chain) need substantially longer to
    # readapt to the new dynamics. Equal-treatment fix: 100 steps for ALL
    # families — depth gets fair shot, width/micro just probe a bit longer.
    # (Per-family override considered but rejected: equal probe budget is
    # fairer and avoids tuning N separate timings.)
    top_k_survivors: int = 4
    # K=4 survivors + 1 no_op = 5 stage-2 candidates → identical width to V0
    # `candidates_per_tournament=5`. Stage-2 uses the existing tournament
    # evaluator which expects no_op at index 0.

    triage_log_filename: str = "triage_log.jsonl"
    # Stage-1 records go to a separate log so the main arena_log stays the
    # historic record the sampler reads via `last_n_tournaments(5)`. Mixing
    # 50 stage-1 rows into arena_log would 10× its size and confuse the
    # recent-winners / near-miss signals.

    near_miss_family_bias_n: int = 0
    # When the last few tournaments contain a near-miss (composite > no_op but
    # didn't win), reserve this many of `stage1_candidates` for actions in the
    # near-miss family. Remaining stage-1 slots fill uniformly from the rest of
    # the pool. The exact near-miss action is NOT excluded from the family
    # pool — it has its normal share of the bias allocation. Set 0 to disable.

    near_miss_lookback: int = 2
    # How many recent tournaments to scan for near-misses. 2 keeps the bias
    # responsive to the most recent signal without letting an old near-miss
    # dominate stage-1 budget indefinitely.

    reroll_budget: int = 20
    # Maximum number of "extra draws" the stage-1 loop is allowed to perform
    # when a probe fails with a reroll-triggering veto. Global counter, not
    # per-slot — the pool is shared, a single budget reflects total slack.

    reroll_veto_reasons: tuple[str, ...] = (
        "nan_or_inf",
        "grad_explode",
        "invalid_action",
    )
    # Veto reasons that trigger an instant re-roll. OOM is intentionally
    # excluded: redrawing rarely helps (fragmentation already accumulated)
    # and the candidate is just as likely to OOM again. `invalid_action` is
    # matched by exact name OR `invalid_action: <ExcType>` prefix in the loop.

    empty_cache_after_reroll_veto: bool = True
    # Call `torch.cuda.empty_cache()` after each reroll-triggering veto.
    # Cheap insurance against allocator fragmentation from 50-probe stages.
    topology_signal_bias_n: int = 4


@dataclass(frozen=True)
class SelectionConfig:
    """Tournament + composite-scoring defaults for EvolutionAI V0.

    These numbers are **derived from this project's profile** (FP16 / 8 GB /
    4.2M params / 2 buckets at V0 / atom-swap-only mutations) — not imported
    wholesale from any prior project. Each value has a comment explaining the
    reasoning. Tune via `arena_log` analysis once we've run real tournaments;
    don't touch on a hunch.

    Tournament knobs live here, NOT in the UI. The web layer can only pick a
    preset name (`SELECTION_SMOKE` / `SELECTION_FULL`), not individual values.
    """

    # --- Probe shape ---------------------------------------------------------
    probe_steps: int = 600
    # 600 step × (b=64, s=256) = ~10M token per probe, 5 cands → ~50M token per
    # tournament. At ~104K tok/s on RX 6650 XT that's ~8 min/tournament. Why
    # 600 (was 300): with the shortened MSG ramp (0.3×) the new gene gets
    # ~70% of probe as unmasked training — ~420 steps vs the old ~120. That's
    # 3.5× more pure-training budget for the mutation to actually show its
    # quality, removing the structural favoritism of base.

    mask_ramp_ratio: float = 0.3
    # Fraction of probe_steps used to ramp the MSG mask from 0 → 1.
    # First-principle pick: 0.5 would mean half the probe is blended (mask < 1)
    # so the new branch never trains alone; 0.1 would slam the new gene in
    # with cold weights. 0.3 leaves 70% of the probe with mask=1 — the new
    # branch trains as itself for the majority of the probe, with a brief
    # warm-up phase so the optimizer doesn't see a discontinuous loss step.

    probe_eval_count: int = 5
    # 5 eval points over the probe. With probe_steps=600 and ratio=0.3 the
    # mask-ramp finishes at step 180/600 = 30%, so eval points at
    # 120/240/360/480/600 give us 1 mid-ramp + 4 post-ramp samples
    # (the tail_window=3 still trims to the last 3 for loss_mean/loss_var).

    eval_tail_window: int = 3
    # Number of trailing eval points used by `loss_mean`/`loss_var`. The
    # rationale above pins this to 3 of 5 — never tune individually.

    candidates_per_tournament: int = 5
    # K=5: 1 no_op + 4 uniform by default. Exploit / smart-explore remain
    # configurable, but positive feedback is disabled for the full preset.

    # --- Composite scoring ---------------------------------------------------
    weights: tuple[tuple[str, float], ...] = (
        ("loss_mean",   0.35),   # absolute bucket loss remains the primary signal.
        ("loss_worst",  0.30),   # no-regression on either V0 bucket (Pareto-like)
        ("loss_var",    0.10),   # tail stability — a learning new gene has
                                  # natural variance worth tolerating, but not
                                  # enough to outrank real bucket gains.
        ("loss_slope",  0.15),   # convergence trajectory. A mutation that
                                  # is still improving at probe end ranks above a
                                  # saturated no_op even when absolute loss lags.
        ("grad_stable", 0.10),   # noisy grads ≈ unstable training ahead
        ("ppg",         0.00),   # telemetry/tie-breaker only. Directly scoring
                                  # ppg favored tiny no-op-like topology/micro wins.
        ("ppt",         0.00),   # telemetry/tie-breaker only.
    )
    # Reasoning: total still sums to 1.00. We trade 10pts of loss_mean +
    # 5pts of loss_var for a new loss_slope metric. This breaks the structural
    # favoritism toward no_op (which always has the lowest absolute loss but
    # may be at slope ≈ 0) by also rewarding mutations that are still learning.

    param_floor_M: float = 1e-3
    # ppg denominator floor (megaparams). At V0 ppg=0 weight makes this moot,
    # but kept here for Faz 12 onward where macros add params.

    # --- Adaptive material-gain gates ---------------------------------------
    material_risk_stdev_weight: float = 0.25
    # risk_adjusted_gain = mean_gain - this * stdev(bucket_gains).

    material_normal_mean_gain: float = 0.0015
    material_normal_risk_gain: float = 0.0005
    material_normal_worst_delta: float = 0.0020

    material_topology_mean_gain: float = 0.0020
    material_topology_risk_gain: float = 0.0010
    material_topology_worst_delta: float = 0.0015

    material_growth_mean_gain: float = 0.0010
    material_growth_worst_delta: float = 0.0030

    promotion_enabled: bool = True
    promotion_probe_steps: int = 1200
    promotion_stage2_mean_gain: float = 0.0003
    promotion_stage2_worst_delta: float = 0.0060
    promotion_final_mean_gain: float = 0.0025
    promotion_final_risk_gain: float = 0.0010
    promotion_final_worst_delta: float = 0.0030

    # --- Winner gates --------------------------------------------------------
    sig_margin_floor: float = 0.5
    # Minimum composite gap winner needs over no_op. Below this, we call it
    # noise and stay STEADY.

    pareto_bypass_wins: int = 5
    # Strong-domination bypass: if a candidate beats no_op on ≥5 of 7 weighted
    # metrics AND composite > no_op, it skips the sig_margin_floor gate.
    # Rationale: at V0 two metrics (ppt, loss_var) structurally favor no_op every
    # tournament. 5/7 means "won every contestable metric and at least one of
    # the no_op-favored ones too" — that's not noise. Caught example: T9
    # topology:2.none_to_single_skip had pareto=6/7 but rejected because
    # composite gap (0.077) < floor (0.5). Bypass would have committed it.

    pareto_min_wins: int = 3
    # Out of 6 weighted metrics at V0, ≥ 3 must beat no_op. Calibrated from
    # 9 post-B+A+C tournaments where the data showed 2 metrics structurally
    # favor no_op every time:
    #   - ppt: no_op trains continuously during probe, mutations have a
    #     warm-init transition cost → no_op's improvement-per-time wins 9/9.
    #   - loss_var: mutations have natural variance during the ramp → no_op
    #     wins 8/9.
    # Of the 4 remaining metrics, mutations win loss_worst 9/9 and loss_slope
    # 9/9. Requiring ≥4 wins amounts to "win 4/4 contestable metrics", which
    # rejects every real mutation. 3/6 ≈ 50% — majority of contestable, still
    # strict enough to reject lucky-on-one-metric candidates.

    use_bootstrap_ci_gate: bool = False
    # Bootstrap CI on bucket loss is sound in principle, but at V0 with only
    # 2 buckets the resampled-mean CIs are huge and the gate rarely fires.
    # Re-enable in Faz 8 when bucket count goes to 5.

    bootstrap_resamples: int = 1000
    bootstrap_confidence: float = 0.95

    # --- Hard veto thresholds ------------------------------------------------
    grad_explode_factor: float = 5.0
    # `grad_norm_p99 > 5× no_op_grad_norm_p99` aborts a probe.

    bucket_worst_threshold_nat: float = 0.05
    # The worst bucket may not get more than +0.05 nat worse than baseline.
    # ~5% local regression — picked from the master plan §7.1 #5; tightening
    # starves the engine in V0 where bucket variance is naturally high.

    train_val_gap_factor: float = 2.0
    # `train_val_gap > 2× no_op_gap` is an overfit veto.

    # --- Anti-stagnation -----------------------------------------------------
    streak_threshold: int = 3
    # Same family winning 3 in a row → -penalty next time. 3 is the floor for
    # calling a pattern (not noise).

    inverse_mutation_tabu_ttl: int = 5
    # If an action's exact inverse won within the last N tournaments, penalize
    # this candidate. Stops same-layer FFN A→B→A oscillation without blocking
    # the same swap direction on other layers.

    inverse_mutation_penalty: float = 1.0
    # Composite-z penalty for inverse-tabued candidates.

    micro_commit_cooldown_tournaments: int = 8
    # After a micro action commits, keep that exact action out of the pool for
    # N tournaments. This prevents optimizer drift around a canonical value
    # from repeatedly re-admitting the same snap-back action.

    commit_action_cooldown_tournaments: int = 8
    # After any action commits, keep the exact action out of the pool for a
    # few tournaments. This is broader than the micro snap-back guard and
    # prevents short-term action replay.

    bonus_every: int = 0
    # 0 disables the least-tried-family exploration bonus.

    streak_penalty: float = 0.5      # in composite-z-score units (~0.5σ)
    explore_bonus: float = 0.0       # winner-family bonus disabled by default

    # --- Sampling slot allocation -------------------------------------------
    slots: tuple[tuple[str, int], ...] = (
        ("no_op",          1),
        ("uniform",        4),
    )

    # --- Kerple stability ----------------------------------------------------
    kerple_weight_decay: float = 0.01
    kerple_log_min: float = -2.0
    kerple_log_max: float = 2.0
    kerple_clamp_interval_steps: int = 200
    # Kerple logs drift slowly; clamping every step adds tiny GPU kernels and
    # can make ROCm/display-GPU scheduling choppier. Clamp periodically plus at
    # probe end instead.

    topology_prune_gate_threshold: float = 0.01
    # Cross-layer topology is cheap in parameters but not in runtime memory
    # kernels. After checkpoint load or topology commit, collapse topology links
    # whose effective learned gate is <= this threshold back to identity.
    # Probe-time candidates are not pruned, so gates can still learn from zero.

    # --- Engine plumbing -----------------------------------------------------
    arena_log_filename: str = "arena_log.jsonl"
    empty_cache_after_each_probe: bool = True
    scaler_underflow_floor: float = 8.0
    # Hard veto reasons abort a candidate immediately — no stage-2 survival,
    # no scoring. Single source of truth for triage._is_hard_veto and any
    # other consumer. Adding a reason here automatically propagates.
    hard_veto_reasons: frozenset[str] = frozenset({
        "nan_or_inf",
        "oom",
        "grad_explode",
        "invalid_action",
        "gradient_underflow_collapse",
    })
    adaptive_k_min: int = 4
    adaptive_k_max: int = 6
    adaptive_k_default: int = 5
    adaptive_k_history_window: int = 10
    adaptive_k_high_threshold: float = 0.25
    adaptive_k_low_threshold: float = 0.15

    # --- Faz 14: triage (default off, V1 preset turns it on) ----------------
    triage: TriageConfig = TriageConfig()


# V0 default — full 600-step probe per candidate (mask ramp = 0.3× = 180 steps).
# Triage is always on (Faz 14): every plato fires a two-stage tournament —
# 30 cheap stage-1 probes → top-4 by tail-loss → full stage-2 tournament.
SELECTION_FULL = SelectionConfig()

# Smoke preset — same shape, shrunk for fast web/CI runs.
# 30 step × 0.3 ramp = 9 ramp steps; 21 post-ramp steps of clean training.
SELECTION_SMOKE = SelectionConfig(
    probe_steps=30,
    probe_eval_count=5,
    eval_tail_window=3,
    bootstrap_resamples=200,
    triage=TriageConfig(
        stage1_candidates=8,
        stage1_probe_steps=10,
        top_k_survivors=4,
        near_miss_family_bias_n=0,
        reroll_budget=4,
    ),
)

SELECTION_PRESETS: dict[str, SelectionConfig] = {
    "smoke": SELECTION_SMOKE,
    "full": SELECTION_FULL,
}


PATHS = Paths()
RUNTIME = RuntimeConfig()
MODEL = ModelConfig()
SELECTION = SELECTION_FULL


# --- Faz 6/7 signals + plato detection ---------------------------------------


@dataclass(frozen=True)
class SignalsConfig:
    """Plato detector + monitor thresholds for EvolutionAI V0.

    Derived from this project's observed training behavior — see
    `feedback_no_archive_imports.md`. The principle: a plato is "training is
    no longer making progress" — but during the WSD decay phase, loss
    flattens BY DESIGN, so we must NOT fire there.

    Empirical reference (Faz 3 V0 smoke run on 2026-05-11):
      - early warmup-stable: val_loss 9.57 → 9.17 over 100 steps ≈ -0.4 nat/100step
      - the slope shrinks naturally as the model converges; "stalled"
        starts around |slope| < 0.005 nat/100step in stable phase
    """
    plato_window_steps: int = 1000
    # Need enough history to distinguish "noise" from "no progress". 1000
    # steps = ~10 log_every=100 ticks; standard error of slope shrinks ~1/√n.

    plato_slope_threshold_nat_per_100_steps: float = 0.005
    # Below this slope (in absolute value, val_loss decreasing) we call it
    # stalled. Reference: V0 early-phase slope was ~0.4 (80× this threshold).

    plato_min_steps_before_fire: int = 1500
    # Don't fire any plato detection in the first N steps — warmup variance
    # is high and one early plato false-positive would burn budget.

    plato_ema_alpha: float = 0.1
    # EMA smoothing factor on val_loss before slope is measured.
    # alpha=0.1 → effective window ~10 latest val_loss observations.

    plato_require_phase: str = "stable"
    # WSD phases: warmup / stable / decay. Plato fires ONLY in stable.
    # During decay the scheduler is reducing LR → loss naturally flattens.

    rearm_after_tournament_steps: int = 500
    # Quiet window after a tournament — don't fire another plato detect for
    # at least N steps so the new gene gets time to settle in.


SIGNALS = SignalsConfig()


# --- Faz 7 Watchdog (Slow-Onset Rollback) ------------------------------------


@dataclass(frozen=True)
class WatchdogConfig:
    """Slow-onset rollback watchdog. Master plan §9.

    After a tournament COMMITs, the watchdog watches val_loss for a fixed
    window. If rolling val_loss stays above `threshold_factor × pre-commit`
    for `consecutive_breaches` evals in a row, the engine rolls the model
    back to the pre-commit snapshot, blacklists the action for a while, and
    pauses tournament firing for a cooldown.

    Defaults come from the master plan §9; calibrated on Variant D, but the
    behaviour is what's invariant — the numbers themselves are re-tunable on
    the first real run.
    """

    window_steps: int = 8000
    # How many steps post-commit we keep watching. Long enough that a "true"
    # regression has time to show; short enough that the rollback target
    # snapshot isn't too stale.

    threshold_factor: float = 1.05
    # Trigger threshold relative to pre-commit val_loss. 1.05 = "5% worse".
    # Tighter rejects too-many marginal commits; looser misses real
    # regressions. Master plan §9 default.

    consecutive_breaches: int = 3
    # Must breach the threshold on 3 consecutive eval rounds (not just one
    # noisy spike) before triggering rollback.

    blacklist_ttl_steps: int = 20000
    # After rollback, exclude the offending action from the mutation pool
    # for N more training steps. Long enough that the model state has
    # genuinely moved on before retrying that specific swap.

    post_rollback_cooldown_steps: int = 10000
    # After rollback, no new tournament fires for N steps. Gives the engine
    # time to recover and stabilise before re-evaluating mutations.


WATCHDOG = WatchdogConfig()
