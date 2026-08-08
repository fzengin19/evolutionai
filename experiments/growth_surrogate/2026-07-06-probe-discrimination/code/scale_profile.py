"""Central scale system -- ONE numeric variable `scale` is THE source of truth.

`resolve_scale(scale=S)` for any positive numeric S (1, 5, 10, 20, 2.5, ...) returns a
coherent `ScaleProfile` in which EVERYTHING is derived from `scale`: base architecture,
target + measured param count, Lego budget, candidate mix, and the filesystem-safe id
used for dataset / checkpoint paths. No architecture field is an independent hand-edit:
turn `scale`, and a coherent model plans itself. `from_dict` re-resolves from `scale`.

TWO VALIDATED ANCHORS + a MEASURED continuum. `scale == 1` (the ~8.9M direct-tied pilot) and
`scale == 10` (the frozen 57M reference) short-circuit to their MEASURED arch + built
count (validation_status="validated") -- they are NEVER re-searched, so the anchors
stay byte-identical. For any OTHER positive `scale`, the arch is chosen by a real
param-targeted SEARCH (scale_planner builds + counts candidates and picks the arch
whose MEASURED count is closest to the proportional target `ref*scale/reference_scale`);
that profile is validation_status="measured" and carries BOTH target_param_count and
built_param_count (they differ -- the fixed-vocab embedding floor makes small scales
land above strict proportionality; the report shows both ratios, never just target).

`reference` is the numeric `scale == 10` ALONE (float equality): only it maps to the
legacy flat paths (`runs/base/main`, `autonomous_growth_dataset.jsonl`) for seed-0
continuity. `scale == 1` is a validated anchor but NOT the reference -- it uses the
generic `scale_1/` paths like every other non-reference scale. `scale == 10.5` is not
the reference.

Types are stdlib-only; the real param-targeted search (the only part that builds
networks) lives in `scale_planner.py` and is lazy-imported ONLY for a non-anchor
scale, so importing this module (and resolving the anchors) never pulls torch.
Experiment lane only; not promoted.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

# The two MEASURED anchors (never re-searched). `reference` is scale 10 alone.
VALIDATED_ANCHORS: tuple[int, ...] = (1, 10)
REFERENCE_SCALE = 10
# Two EXPLICIT, non-shared embedding-rank roles (never collapsed into one mutable
# default): every NEW base -- newly trained, predictor-data-factory, or any
# non-reference scale -- is DIRECT TIED (rank 0); only the frozen scale-10 / 57M
# reference keeps low-rank factorization, and that is legacy compatibility ONLY,
# ineligible for a new predictor-training base.
DIRECT_EMB_RANK = 0                    # future/new default: direct TIED embeddings.
SCALE10_HISTORICAL_EMB_RANK = 320      # the scale-10 / 57M reference ALONE (legacy only).
_REF_BUILT = 57_364_307   # frozen reference base (BASE_RUN_SPEC.expected_param_count)
_REF_OBSERVED_TOKENS = 5_151_260_672


class UnsupportedScaleError(ValueError):
    """resolve_scale was asked for a non-positive / non-finite scale. Any FINITE
    POSITIVE scale resolves -- validated anchors exactly, everything else by search."""


# --------------------------------------------------------------------------
# Named resolver rules (scale-INVARIANT constants + the two anchor tables).
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ConstRule:
    rule_id: str
    doc: str
    value: object

    def resolve(self, scale):
        return self.value


# -- scale-invariant rules (constants) --------------------------------------
HEAD_DIM_RULE = ConstRule("arch.head_dim.const64",
    "head_dim is the fixed scale-invariant unit; width scales via n_heads.", 64)
FFN_MULT_RULE = ConstRule("arch.ffn_mult.const3",
    "FFN hidden multiplier is a ratio -> scale-invariant.", 3)
SEQ_LEN_RULE = ConstRule("regime.seq_len.const256",
    "seq_len is a training-regime constant, NOT scaled with model size.", 256)
PROBE_LADDER_RULE = ConstRule("probe.ladder.const",
    "canonical predictor ladder held identical across scales: N50, N125, N400, N1000.",
    (50, 125, 400, 1_000))
ISLAND_WARMUP_RULE = ConstRule("warmup.island.const200",
    "island optimizer warmup is a step count, not a size -> constant 200.", 200)
LEGO_DEPTH_RULE = ConstRule("lego.depth_range.const",
    "Lego depth 1-4 at every scale; over-cap combos are budget-rejected downstream.",
    (1, 4))
HYPER_PORT_RULE = ConstRule("lego.hyper_ports.const", "1-2 hyper ports at every scale.",
    (1, 2))
LEGO_MIN_FRAC_RULE = ConstRule("lego.min_frac.ref_band",
    "Lego band floor held equal to the reference graft-to-base ratio; the planner "
    "RAISES it to the buildable minimum.", 2_000_000 / _REF_BUILT)
LEGO_MAX_FRAC_RULE = ConstRule("lego.max_frac.ref_band",
    "Lego band ceiling held equal to the reference band.", 18_000_000 / _REF_BUILT)


# -- the two MEASURED anchors (short-circuit the search) --------------------
@dataclass(frozen=True)
class ArchTarget:
    """Machine-usable architecture resolution the planner builds + counts."""
    dim: int
    n_layers: int
    n_heads: int
    head_dim: int
    ffn_mult: int
    factorized_emb_rank: int
    seq_len: int


# scale 1 (the predictor-data-factory base) is DIRECT-tied now; scale 10 (the frozen
# reference) keeps its historical rank 320. Both counts are MEASURED by the real builder.
ANCHOR_ARCH: dict[int, ArchTarget] = {
    1: ArchTarget(dim=192, n_layers=7, n_heads=3, head_dim=64, ffn_mult=3,
                  factorized_emb_rank=DIRECT_EMB_RANK, seq_len=256),
    10: ArchTarget(dim=448, n_layers=16, n_heads=7, head_dim=64, ffn_mult=3,
                   factorized_emb_rank=SCALE10_HISTORICAL_EMB_RANK, seq_len=256),
}
# scale 1 re-measured direct-tied (rank 0): body 3,882,642 + embed 26112*192 = 8,896,146
# (was 5,566,098 at rank 64). scale 10 unchanged, byte-identical.
ANCHOR_BUILT: dict[int, int] = {1: 8_896_146, 10: 57_364_307}

# Search SEED (starting point for the param-targeted coordinate search on a non-anchor
# scale): deterministic log-linear laws through the two anchors. The SEARCH -- not this
# seed -- picks the final arch by measured param count.
PLANNED_SEED_RULE_ID = "arch.search_seed.loglin"
PLANNED_SEARCH_RULE_ID = "arch.search.param_targeted_build"
PLANNED_BASE_TARGET_RULE_ID = "base.param_target.proportional"
PLANNED_BASE_BUILT_RULE_ID = "base.param_built.searched_measured"
PLANNED_MIX_RULE_ID = "candidate.mix.coverage_heavy"
PLANNED_COST_RULE_ID = "cost.budget_id.autofit"
ANCHOR_ARCH_RULE_ID = "arch.anchor.measured_table"
ANCHOR_BUILT_RULE_ID = "base.param_built.anchor_measured"
ANCHOR_MIX_RULE_ID = "candidate.mix.anchor_table"
ANCHOR_COST_RULE_ID = "cost.budget_id.anchor_table"

# per-anchor mix + cost (the reference explored 100% random at seed-0; the pilot is
# coverage-heavy predictor-light).
_ANCHOR_MIX: dict[int, tuple] = {
    10: (1.0, 0.0, "none: seed-0 was 100% constrained-random coverage"),
    1: (0.70, 0.30, "57m_seed0 tabular predictor -- steers only the <=30% minority"),
}
# Probe geometry is a separate contract from base-training geometry. A candidate
# has the frozen base plus an additional trainable Lego island in memory, so the
# largest base-training batch is not necessarily safe to probe. These values are
# measured against the campaign's worst-case generated candidate.
_ANCHOR_PROBE_MICRO_BATCH: dict[int, int] = {10: 128, 1: 128}
_ANCHOR_COST: dict[int, str] = {10: "cuda-mb128-seq256-pf1", 1: "cuda-mb128-seq256-pf1"}

# Per-scale learning-rate anchors. Each entry is
# (lr, micro_batch, accum_steps, seq_len) at the validated batch geometry.
# The scaling rule normalises against tokens_per_step so changing the
# geometry produces a documented lr automatically. The reference anchor
# (scale 10) is the eta-sweep winner from
# experiments/base_eta/2026-07-02-sweep (winner.json: 0.01 at the 57M
# reference geometry, mb 128). The scale-1 anchor is the experiment-
# validated provisional choice at mb 768, seq 256 (see
# experiments/growth_surrogate/2026-07-11-scale1-lr-selection, Stage B
# result: 600 steps, val 4.50 from initial 10.21, no divergence; mb 768
# also passed Stage A qualify -- 20/20 finite steps). The long resumed run
# needs a small VRAM safety margin, so the continuation anchor is mb 736 at
# the same measured eta 0.005. Non-anchor scales
# inherit the reference (scale 10) anchor -- they do not have a measured
# sweep, so the proportional formula carries them until a measurement lands.
_ANCHOR_LR: dict[int, tuple[float, int, int, int]] = {
    10: (0.01, 128, 1, 256),
    1: (0.005, 736, 1, 256),
}
_BASE_SEQ_LEN_ANCHOR = 256
_BASE_ACCUM_ANCHOR = 1


def _tokens_per_step(micro_batch: int, accum_steps: int, seq_len: int) -> int:
    """Effective optimizer-step batch size in tokens."""
    return int(micro_batch) * int(accum_steps) * int(seq_len)


def anchor_for_scale(scale: float) -> tuple[float, int, int, int] | None:
    """Return (lr, micro_batch, accum_steps, seq_len) for a measured anchor, or None."""
    idx = float(scale)
    anchor_key = int(idx) if idx.is_integer() else None
    if anchor_key in _ANCHOR_LR:
        return _ANCHOR_LR[anchor_key]
    return None


def probe_micro_batch_for(scale: float) -> int:
    """Return the CUDA probe batch for calibration and campaign collection.

    This deliberately does not reuse the base-training micro-batch. On an
    unmeasured scale, use the conservative reference probe geometry until a
    largest-candidate VRAM measurement is recorded for that scale.
    """
    idx = float(scale)
    anchor_key = int(idx) if idx.is_integer() else None
    return int(_ANCHOR_PROBE_MICRO_BATCH.get(
        anchor_key, _ANCHOR_PROBE_MICRO_BATCH[REFERENCE_SCALE]))


def compute_lr_for(
    scale: float,
    *,
    micro_batch: int,
    accum_steps: int = _BASE_ACCUM_ANCHOR,
    seq_len: int = _BASE_SEQ_LEN_ANCHOR,
) -> float:
    """Per-scale learning rate, scaled from the anchor by tokens_per_step.

    Schedule-free (sf_normuon) intuition: bigger batches reduce gradient noise,
    so lr can be lower without losing progress -- the opposite of the classical
    Goyal/You linear scaling rule, but consistent with schedule-free's internal
    `c_t = beta * c_{t-1} + (1 - beta) * x_t` averaging. The scaling exponent
    is 0.5 (sqrt of per-step tokens), so `lr * sqrt(tokens_per_step)` is
    constant across batch geometries for a given scale.

    A measured anchor (scale 10 from the eta-sweep, scale 1 from this
    experiment's Stage B) is preferred over a formula-only guess: the formula
    reproduces the anchor's own batch geometry exactly and rescales only when
    the geometry changes.
    """
    anchor = anchor_for_scale(scale)
    if anchor is None:
        # Non-anchor scale: no measurement exists; carry the reference anchor.
        anchor = _ANCHOR_LR[REFERENCE_SCALE]
    base_lr, base_mb, base_accum, base_seq = anchor
    base_tps = _tokens_per_step(base_mb, accum_steps=base_accum, seq_len=base_seq)
    cur_tps = _tokens_per_step(micro_batch, accum_steps=accum_steps, seq_len=seq_len)
    if cur_tps <= 0:
        raise ValueError(f"non-positive tokens_per_step: mb={micro_batch} "
                         f"accum={accum_steps} seq={seq_len}")
    return base_lr * (base_tps / cur_tps) ** 0.5


def _seed_n_heads(scale: float) -> int:
    return max(1, round(3 + 4 * math.log10(scale)))     # 1->3, 10->7


def _seed_n_layers(scale: float) -> int:
    return max(1, round(7 + 9 * math.log10(scale)))     # 1->7, 10->16


def _target_params(scale: float) -> int:
    """Proportional target = reference_params * scale / reference_scale. The embedding
    floor makes the BUILT count deviate from this; the search picks the nearest
    buildable arch and the profile records both."""
    return int(round(_REF_BUILT * float(scale) / float(REFERENCE_SCALE)))


def scale_path_id(scale) -> str:
    """A filesystem-safe id derived from the numeric scale: 5 -> 'scale_5',
    2.5 -> 'scale_2p5', 10.5 -> 'scale_10p5'. A derived path token, NOT a label."""
    f = float(scale)
    body = str(int(f)) if f.is_integer() else repr(f)
    return "scale_" + body.replace(".", "p").replace("-", "neg")


def is_reference(scale) -> bool:
    """The reference is the numeric scale 10 ALONE (float equality). 10.5 is not it."""
    return float(scale) == float(REFERENCE_SCALE)


# --------------------------------------------------------------------------
# Resolved-output value objects.
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CandidateMixPolicy:
    random_least_seen_min_frac: float
    predictor_guided_max_frac: float
    predictor_source: str


@dataclass(frozen=True)
class BaseTrainingBudget:
    target_tokens: int
    min_tokens_before_freeze: int
    saturation_window_tokens: int
    tokens_per_parameter: float
    rule_id: str


@dataclass(frozen=True)
class ScaleProfile:
    """A resolved profile. `scale` is the INPUT; every other field is a RESOLVED OUTPUT.
    Construct ONLY via `resolve_scale`."""
    scale: float
    reference_scale: int
    validation_status: str                    # "validated" (anchor) | "measured" (searched)
    scale_path_id: str
    arch: ArchTarget
    island_warmup: int
    probe_ladder: tuple[int, ...]
    lego_param_min_frac: float
    lego_param_max_frac: float
    lego_depth_range: tuple[int, int]
    hyper_port_count_range: tuple[int, int]
    candidate_mix_policy: CandidateMixPolicy
    cost_budget_id: str
    target_param_count: int
    built_param_count: int                    # MEASURED: built + counted by the real builder
    reference_built_param_count: int
    rule_ids: dict[str, str]

    # -- param-scale views: BOTH the intended (target) and the achieved (built) ratio,
    #    so no report can claim scale=5 is 0.5x when the built model is 0.62x. --------
    @property
    def target_param_scale_vs_reference(self) -> float:
        return float(self.target_param_count) / float(self.reference_built_param_count or 1)

    @property
    def built_param_scale_vs_reference(self) -> float:
        return float(self.built_param_count) / float(self.reference_built_param_count or 1)

    def intended_lego_budget(self) -> tuple[int, int]:
        base = self.built_param_count
        return (round(self.lego_param_min_frac * base), round(self.lego_param_max_frac * base))

    def lego_param_frac(self, island_params: int) -> float:
        base = self.built_param_count or 1
        return float(island_params) / float(base)

    def lr_for_micro_batch(
        self,
        micro_batch: int,
        accum_steps: int = _BASE_ACCUM_ANCHOR,
        seq_len: int = _BASE_SEQ_LEN_ANCHOR,
    ) -> float:
        """Learning rate for this profile at a given batch geometry.

        See `compute_lr_for` for the scaling rule and anchor provenance.
        """
        return compute_lr_for(
            self.scale,
            micro_batch=micro_batch,
            accum_steps=accum_steps,
            seq_len=seq_len,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lego_depth_range"] = list(self.lego_depth_range)
        d["hyper_port_count_range"] = list(self.hyper_port_count_range)
        d["probe_ladder"] = list(self.probe_ladder)
        d["target_param_scale_vs_reference"] = self.target_param_scale_vs_reference
        d["built_param_scale_vs_reference"] = self.built_param_scale_vs_reference
        lo, hi = self.intended_lego_budget()
        d["lego_budget_intended"] = {"min": lo, "max": hi}
        return d

    @staticmethod
    def from_dict(d: dict) -> "ScaleProfile":
        return resolve_scale(d["scale"])

    def metadata_fields(self, *, island_params: int | None = None) -> dict:
        lo, hi = self.intended_lego_budget()
        training = training_budget_for(self)
        out = {
            "scale": self.scale,
            "reference_scale": int(self.reference_scale),
            "validation_status": self.validation_status,
            "scale_path_id": self.scale_path_id,
            "target_param_count": int(self.target_param_count),
            "built_param_count": int(self.built_param_count),
            "target_param_scale_vs_reference": self.target_param_scale_vs_reference,
            "built_param_scale_vs_reference": self.built_param_scale_vs_reference,
            "arch": asdict(self.arch),
            "probe_ladder": list(self.probe_ladder),
            "island_warmup": int(self.island_warmup),
            "cost_budget_id": self.cost_budget_id,
            "rule_ids": dict(self.rule_ids),
            "lego_budget_intended": {"min": lo, "max": hi,
                                     "min_frac": self.lego_param_min_frac,
                                     "max_frac": self.lego_param_max_frac},
            "base_training_budget": asdict(training),
        }
        if island_params is not None:
            out["lego_param_frac"] = self.lego_param_frac(island_params)
        return out


_RESOLVE_CACHE: dict[float, ScaleProfile] = {}


def training_budget_for(profile: ScaleProfile) -> BaseTrainingBudget:
    """Match the saturated reference's observed tokens-per-parameter.

    A smaller base should not inherit the reference spec's absolute 20B cap. The
    rounded proportional budget keeps training intensity comparable while the
    60% minimum and 20% saturation window provide enough history for the existing
    two-window saturation rule.
    """
    tokens_per_parameter = _REF_OBSERVED_TOKENS / _REF_BUILT
    target = max(
        1_000_000,
        round((profile.built_param_count * tokens_per_parameter) / 1_000_000)
        * 1_000_000,
    )
    return BaseTrainingBudget(
        target_tokens=int(target),
        min_tokens_before_freeze=round(target * 0.60),
        saturation_window_tokens=round(target * 0.20),
        tokens_per_parameter=float(tokens_per_parameter),
        rule_id="base.training.reference_tokens_per_parameter",
    )


def _norm_scale(scale) -> float:
    try:
        idx = float(scale)
    except (TypeError, ValueError):
        raise UnsupportedScaleError(f"scale {scale!r} is not numeric")
    if not (idx > 0) or not math.isfinite(idx):
        raise UnsupportedScaleError(
            f"scale {scale!r} must be a finite positive number.")
    return idx


def _common(scale, *, arch, status, target, built, mix, cost, arch_rule, built_rule) -> ScaleProfile:
    # Keep an int-valued scale as int (so ids / metadata read '5' not '5.0').
    scale_val = int(scale) if float(scale).is_integer() else float(scale)
    return ScaleProfile(
        scale=scale_val, reference_scale=REFERENCE_SCALE, validation_status=status,
        scale_path_id=scale_path_id(scale), arch=arch,
        island_warmup=ISLAND_WARMUP_RULE.resolve(scale),
        probe_ladder=PROBE_LADDER_RULE.resolve(scale),
        lego_param_min_frac=LEGO_MIN_FRAC_RULE.resolve(scale),
        lego_param_max_frac=LEGO_MAX_FRAC_RULE.resolve(scale),
        lego_depth_range=LEGO_DEPTH_RULE.resolve(scale),
        hyper_port_count_range=HYPER_PORT_RULE.resolve(scale),
        candidate_mix_policy=mix, cost_budget_id=cost,
        target_param_count=int(target), built_param_count=int(built),
        reference_built_param_count=ANCHOR_BUILT[REFERENCE_SCALE],
        rule_ids={
            "arch": arch_rule, "head_dim": HEAD_DIM_RULE.rule_id,
            "ffn_mult": FFN_MULT_RULE.rule_id, "seq_len": SEQ_LEN_RULE.rule_id,
            "island_warmup": ISLAND_WARMUP_RULE.rule_id,
            "probe_ladder": PROBE_LADDER_RULE.rule_id,
            "lego_min_frac": LEGO_MIN_FRAC_RULE.rule_id,
            "lego_max_frac": LEGO_MAX_FRAC_RULE.rule_id,
            "lego_depth_range": LEGO_DEPTH_RULE.rule_id,
            "hyper_ports": HYPER_PORT_RULE.rule_id,
            "candidate_mix": (ANCHOR_MIX_RULE_ID if status == "validated" else PLANNED_MIX_RULE_ID),
            "cost_budget_id": (ANCHOR_COST_RULE_ID if status == "validated" else PLANNED_COST_RULE_ID),
            "base_param_target": PLANNED_BASE_TARGET_RULE_ID,
            "base_param_built": built_rule,
        },
    )


def resolve_scale(scale) -> ScaleProfile:
    """THE single constructor: numeric `scale` -> a coherent resolved ScaleProfile.

    A validated anchor (1 or 10, float equality) resolves from the MEASURED table
    exactly, WITHOUT any search (byte-identical to before). Any other positive scale
    resolves via a real param-targeted arch SEARCH (scale_planner builds + counts).
    Only a non-positive / non-finite scale raises. Results are cached per numeric scale.
    """
    idx = _norm_scale(scale)
    if idx in _RESOLVE_CACHE:
        return _RESOLVE_CACHE[idx]

    target = _target_params(idx)

    if any(idx == float(a) for a in VALIDATED_ANCHORS):
        key = int(idx)
        mix = CandidateMixPolicy(*_ANCHOR_MIX[key])
        prof = _common(idx, arch=ANCHOR_ARCH[key], status="validated", target=target,
                       built=ANCHOR_BUILT[key], mix=mix, cost=_ANCHOR_COST[key],
                       arch_rule=ANCHOR_ARCH_RULE_ID, built_rule=ANCHOR_BUILT_RULE_ID)
        _RESOLVE_CACHE[idx] = prof
        return prof

    # Non-anchor: real param-targeted search (lazy import -- only this path pulls torch).
    import scale_planner as _SPL
    arch, built, _n_builds = _SPL.search_arch_for_target(
        target, seed_n_heads=_seed_n_heads(idx), seed_n_layers=_seed_n_layers(idx),
        head_dim=HEAD_DIM_RULE.resolve(idx), ffn_mult=FFN_MULT_RULE.resolve(idx),
        seq_len=SEQ_LEN_RULE.resolve(idx))
    mix = CandidateMixPolicy(0.70, 0.30,
                             "non-anchor scale: coverage-heavy random / least-seen; any "
                             "predictor steer is the <=30% minority only")
    prof = _common(idx, arch=arch, status="measured", target=target, built=built,
                   mix=mix, cost=f"cuda-mbAUTOFIT-seq{SEQ_LEN_RULE.resolve(idx)}-pf1",
                   arch_rule=PLANNED_SEARCH_RULE_ID, built_rule=PLANNED_BASE_BUILT_RULE_ID)
    _RESOLVE_CACHE[idx] = prof
    return prof


# Back-compat aliases (older code / docs import these names). New generic code must use
# resolve_scale(scale=...) and the numeric `scale` instead.
REAL_57M_SCALE10 = resolve_scale(10)
PILOT_5M_SCALE1 = resolve_scale(1)
