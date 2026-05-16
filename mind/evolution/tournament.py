"""Selection engine — composite scoring + Pareto + bootstrap CI + anti-stag.

All numeric defaults come from `mind.config.SelectionConfig` (V0 profile,
first-principles reasoning documented inline there). This module is the
implementation; the *contract* is `docs/specs/SELECTION_ENGINE_SPEC.md`.

Public surface:
  - `raw_metrics`         — 6 raw metrics for one candidate
  - `composite_zscore`    — z-normalized + weighted composite, with per-metric breakdown
  - `bootstrap_ci`, `ci_overlaps` — CI helpers
  - `pareto_wins_vs_no_op`        — Pareto majority count
  - `probe_time_veto`, `post_probe_veto` — hard veto reasons
  - `anti_stagnation_for`         — streak penalty / explore bonus
  - `evaluate_tournament`         — orchestrates the lot, returns a Verdict
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from mind.config import SELECTION, SelectionConfig
from mind.evolution.action_utils import action_family, inverse_action
from mind.mutations._classify import same_type_streak


# Order is fixed and shared with the spec. New metrics go at the end.
METRIC_NAMES: tuple[str, ...] = (
    "loss_mean", "loss_worst", "loss_var", "loss_slope",
    "grad_stable", "ppg", "ppt",
)


def _weights_dict(cfg: SelectionConfig) -> dict[str, float]:
    return dict(cfg.weights)


# ---------------------------------------------------------------------------
# Raw metrics + composite
# ---------------------------------------------------------------------------


def _zscore(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    return (arr - arr.mean()) / (arr.std() + 1e-9)


def raw_metrics(
    candidate: dict,
    pre_event_val_loss: float,
    cfg: SelectionConfig = SELECTION,
) -> dict[str, float]:
    """Compute 7 raw (higher-is-better) metrics for one candidate.

    Inputs from the candidate's probe record:
      - `bucket_val_loss`        dict[bucket → loss]
      - `loss_eval_pts`          list of probe eval losses
      - `grad_norm_history`      per-step grad norms
      - `param_delta_M`          megaparams added (atom-swap → 0)
      - `probe_wall_clock_sec`   probe duration in seconds
    """
    # Vetoed candidates can have an empty bucket dict (probe aborted before any
    # bucket eval). np.max/np.mean on [] would crash with "zero-size array";
    # default to [nan] so we get nan metrics, which the veto_mask in
    # composite_zscore filters out of z-normalization.
    bucket = list(candidate["bucket_val_loss"].values()) or [float("nan")]
    eval_pts = candidate.get("loss_eval_pts") or [float("nan")]
    tail_n = min(cfg.eval_tail_window, len(eval_pts))
    eval_tail = eval_pts[-tail_n:]
    grads = candidate.get("grad_norm_history") or [0.0]

    val_loss_delta = float(np.mean(bucket)) - float(pre_event_val_loss)

    net_delta = float(candidate.get("net_param_delta_M", candidate.get("param_delta_M", 0.0)))
    ppg_denom = max(abs(net_delta), cfg.param_floor_M)
    ppt_denom = max(float(candidate.get("probe_wall_clock_sec", 0.0)), 1e-3)

    # loss_slope: linear regression of loss_eval_pts over the probe.
    # Higher-is-better convention: improving (decreasing loss) → positive metric.
    # Needs ≥3 finite points; otherwise return 0 (neutral after z-normalization).
    ys_full = np.asarray(eval_pts, dtype=float)
    finite_mask = np.isfinite(ys_full)
    if int(finite_mask.sum()) >= 3:
        ys = ys_full[finite_mask]
        xs = np.arange(len(ys), dtype=float)
        slope = float(np.polyfit(xs, ys, 1)[0])
    else:
        slope = 0.0
    loss_slope_metric = -slope

    return {
        "loss_mean":   -float(np.mean(bucket)),
        "loss_worst":  -float(np.max(bucket)),
        "loss_var":    -float(np.var(eval_tail)),
        "loss_slope":  loss_slope_metric,
        "grad_stable": -float(np.std(grads)),
        "ppg":         -val_loss_delta / ppg_denom,
        "ppt":         -val_loss_delta / ppt_denom,
    }


def composite_zscore(
    candidates: list[dict],
    pre_event_val_loss: float,
    cfg: SelectionConfig = SELECTION,
    veto_mask: list[bool] | None = None,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Return (composite_per_candidate, per_metric_zscore_dicts).

    Z-scores each metric ACROSS *non-vetoed* candidates, then weights by
    `cfg.weights`. Vetoed candidates produce NaN intermediate metrics (empty
    eval_pts, missing data) that would poison the mean/std of valid ones, so
    we exclude them from the normalization. Vetoed candidates still appear
    in the returned arrays — their composite is set to a neutral 0.0 so the
    winner-picking loop's `veto_reasons[i] is not None` check is what filters
    them, not silent NaN.
    """
    if not candidates:
        return np.array([]), []

    raws = [raw_metrics(c, pre_event_val_loss, cfg) for c in candidates]
    weights = _weights_dict(cfg)
    if veto_mask is None:
        veto_mask = [False] * len(candidates)
    active_idxs = [i for i, v in enumerate(veto_mask) if not v]

    z_per_metric: dict[str, np.ndarray] = {}
    for name in METRIC_NAMES:
        all_vals = np.asarray([r[name] for r in raws], dtype=float)
        if len(active_idxs) < 2:
            # Not enough non-vetoed candidates to compute variance → flat z=0.
            z_per_metric[name] = np.zeros(len(candidates), dtype=float)
            continue
        active_vals = all_vals[active_idxs]
        mean = float(active_vals.mean())
        std = float(active_vals.std()) + 1e-9
        z_full = np.zeros(len(candidates), dtype=float)
        for i in active_idxs:
            z_full[i] = (all_vals[i] - mean) / std
        z_per_metric[name] = z_full

    composite = np.zeros(len(candidates), dtype=float)
    for name, w in weights.items():
        if w == 0.0:
            continue
        composite += w * z_per_metric[name]

    per_cand = [
        {name: float(z_per_metric[name][i]) for name in METRIC_NAMES}
        for i in range(len(candidates))
    ]
    return composite, per_cand


# ---------------------------------------------------------------------------
# Margin + Pareto + Bootstrap CI
# ---------------------------------------------------------------------------


def significance_margin(composite: np.ndarray, cfg: SelectionConfig = SELECTION) -> float:
    """Minimum gap winner needs over no_op: max(floor, 0.5 * std)."""
    if len(composite) == 0:
        return cfg.sig_margin_floor
    return max(cfg.sig_margin_floor, 0.5 * float(np.std(composite)))


def pareto_wins_vs_no_op(
    cand_raw: dict[str, float],
    no_op_raw: dict[str, float],
    cfg: SelectionConfig = SELECTION,
) -> int:
    """How many *weighted* metrics this candidate beats no_op on (strict).

    Metrics with weight=0 in the composite are excluded from the Pareto count.
    Reason: ppg has weight=0 at V0 (atom-swaps have Δparams=0 → meaningless),
    but its raw value uses a floor denominator, so no_op structurally wins ppg
    every tournament. Counting that toward Pareto would silently veto every
    real mutation. The composite already ignores zero-weight metrics; Pareto
    should too, for consistency.
    """
    weights = dict(cfg.weights)
    return sum(
        1 for n in METRIC_NAMES
        if weights.get(n, 0.0) > 0.0 and cand_raw[n] > no_op_raw[n]
    )


def bootstrap_ci(
    bucket_losses: list[float],
    n_resamples: int | None = None,
    confidence: float | None = None,
    seed: int = 0,
    cfg: SelectionConfig = SELECTION,
) -> tuple[float, float]:
    """Bootstrap CI on the mean of bucket losses (deterministic with `seed`).

    At V0 we have n=2 buckets; the CI is wide and the overlap gate is OFF by
    default (`cfg.use_bootstrap_ci_gate=False`). Still computed because the
    arena log stores it for offline analysis and Faz 8 enables the gate.
    """
    n_resamples = n_resamples or cfg.bootstrap_resamples
    confidence = confidence or cfg.bootstrap_confidence

    arr = np.asarray(bucket_losses, dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan")
    if len(arr) == 1:
        v = float(arr[0])
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo_q = (1.0 - confidence) / 2.0
    hi_q = 1.0 - lo_q
    return float(np.quantile(means, lo_q)), float(np.quantile(means, hi_q))


def ci_overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


# ---------------------------------------------------------------------------
# Hard veto
# ---------------------------------------------------------------------------


VETO_REASONS: tuple[str, ...] = (
    "nan_or_inf",
    "oom",
    "grad_explode",
    "bucket_worst",
    "train_val_gap",
)


def probe_time_veto(
    step_loss: float | None = None,
    step_grad: float | None = None,
    oom: bool = False,
    grad_norm_p99: float | None = None,
    no_op_grad_norm_p99: float | None = None,
    cfg: SelectionConfig = SELECTION,
) -> str | None:
    """Cheapest-first vetoes evaluated *during* the probe. Returns reason or None."""
    if step_loss is not None and (math.isnan(step_loss) or math.isinf(step_loss)):
        return "nan_or_inf"
    if step_grad is not None and (math.isnan(step_grad) or math.isinf(step_grad)):
        return "nan_or_inf"
    if oom:
        return "oom"
    if (
        grad_norm_p99 is not None
        and no_op_grad_norm_p99 is not None
        and no_op_grad_norm_p99 > 0
        and grad_norm_p99 > cfg.grad_explode_factor * no_op_grad_norm_p99
    ):
        return "grad_explode"
    return None


def post_probe_veto(
    bucket_val_loss: dict[str, float],
    no_op_bucket_loss: dict[str, float] | None = None,
    train_val_gap: float | None = None,
    no_op_train_val_gap: float | None = None,
    cfg: SelectionConfig = SELECTION,
) -> str | None:
    """Vetoes evaluated after the probe finishes (before composite).

    Baseline is the no_op probe's bucket eval — same probe shape, same buckets,
    only difference is the mutation. Comparing to anything else (e.g. the full
    val_corpus loss) mixes distributions and silently vetoes everything once
    bucket eval drifts above val_loss as training progresses.

    `no_op_bucket_loss=None` means the no_op probe is unusable (it itself was
    probe-time vetoed or returned empty buckets); in that case we skip the
    bucket-comparison vetoes — the tournament's composite + significance gate
    still filters bad candidates.
    """
    vals = list(bucket_val_loss.values())
    if not vals:
        return None

    if no_op_bucket_loss:
        worst_delta = max(
            bucket_val_loss[b] - no_op_bucket_loss.get(b, bucket_val_loss[b])
            for b in bucket_val_loss
        )
        if worst_delta > cfg.bucket_worst_threshold_nat:
            return "bucket_worst"

    if (
        train_val_gap is not None
        and no_op_train_val_gap is not None
        and no_op_train_val_gap > 0
        and train_val_gap > cfg.train_val_gap_factor * no_op_train_val_gap
    ):
        return "train_val_gap"

    return None


# ---------------------------------------------------------------------------
# Anti-stagnation
# ---------------------------------------------------------------------------


def _action_family(action: str | None) -> str | None:
    """Family key for streak detection (layer-agnostic).

    Atom-swap action format is `<layer_idx>.<axis>.<old>_to_<new>` → family
    `<axis>.<new>`. Faz 10/11/12 prefixed variants:
      - ``micro:<l>.<param>.to_<v>``    → ``micro.<param>``
      - ``depth_add:after=<i>``         → ``depth_add``
      - ``depth_remove:layer=<i>``      → ``depth_remove``
      - ``dup:layer=<i>``               → ``dup``
      - ``topology:<l>.<old>_to_<new>`` → ``topology.<new>``
      - ``width:<l>.<axis>.h<o>_to_h<n>`` → ``width.<axis>``
      - ``atom:<...>``                  → same as bare atom_swap.

    The layer index is intentionally dropped: hitting the same axis-swap on
    different layers still counts as a stagnation pattern worth penalizing.
    """
    return action_family(action)


@dataclass(frozen=True)
class AntiStagnationAdjustment:
    penalty: float = 0.0
    bonus: float = 0.0

    @property
    def delta(self) -> float:
        return self.bonus - self.penalty


@dataclass(frozen=True)
class MaterialStats:
    mean_gain: float = 0.0
    risk_adjusted_gain: float = 0.0
    worst_bucket_delta: float = 0.0
    gate_pass: bool = False
    gate_reason: str = "no_op"
    promotion_eligible: bool = False
    kind: str = "noop"


def _candidate_kind(action: str | None) -> str:
    if action is None:
        return "noop"
    if action.startswith("topology:"):
        return "topology"
    if action.startswith("width:") or action.startswith("depth_add:") or action.startswith("dup:"):
        return "growth"
    return "normal"


def material_stats_for(
    candidate: dict,
    no_op_bucket_loss: dict[str, float] | None,
    cfg: SelectionConfig = SELECTION,
    *,
    promotion_final: bool = False,
) -> MaterialStats:
    """Compute no-op-relative material gain and gate decisions."""
    action = candidate.get("action")
    kind = _candidate_kind(action)
    if kind == "noop":
        return MaterialStats(kind=kind)
    if not no_op_bucket_loss:
        return MaterialStats(kind=kind, worst_bucket_delta=float("inf"), gate_reason="material_gate:no_noop")

    bucket = candidate.get("bucket_val_loss") or {}
    shared = [b for b in bucket if b in no_op_bucket_loss]
    if not shared:
        return MaterialStats(kind=kind, worst_bucket_delta=float("inf"), gate_reason="material_gate:no_buckets")

    gains: list[float] = []
    deltas: list[float] = []
    for b in shared:
        cand_v = float(bucket[b])
        noop_v = float(no_op_bucket_loss[b])
        if not (math.isfinite(cand_v) and math.isfinite(noop_v)):
            return MaterialStats(kind=kind, worst_bucket_delta=float("inf"), gate_reason="material_gate:nonfinite")
        gains.append(noop_v - cand_v)
        deltas.append(cand_v - noop_v)

    mean_gain = float(np.mean(gains))
    worst_delta = float(np.max(deltas))
    risk_gain = mean_gain - float(cfg.material_risk_stdev_weight) * float(np.std(gains))

    if promotion_final:
        gate_pass = (
            kind == "growth"
            and mean_gain >= cfg.promotion_final_mean_gain
            and risk_gain >= cfg.promotion_final_risk_gain
            and worst_delta <= cfg.promotion_final_worst_delta
        )
        reason = "material_gate:pass" if gate_pass else "material_gate:promotion_final"
        return MaterialStats(
            mean_gain=mean_gain,
            risk_adjusted_gain=risk_gain,
            worst_bucket_delta=worst_delta,
            gate_pass=gate_pass,
            gate_reason=reason,
            promotion_eligible=False,
            kind=kind,
        )

    if kind == "topology":
        gate_pass = (
            mean_gain >= cfg.material_topology_mean_gain
            and risk_gain > cfg.material_topology_risk_gain
            and worst_delta <= cfg.material_topology_worst_delta
        )
        reason = "material_gate:pass" if gate_pass else "material_gate:topology"
    elif kind == "growth":
        gate_pass = (
            mean_gain >= cfg.material_growth_mean_gain
            and worst_delta <= cfg.material_growth_worst_delta
        )
        reason = "material_gate:pass" if gate_pass else "material_gate:growth"
    else:
        gate_pass = (
            mean_gain >= cfg.material_normal_mean_gain
            and risk_gain > cfg.material_normal_risk_gain
            and worst_delta <= cfg.material_normal_worst_delta
        )
        reason = "material_gate:pass" if gate_pass else "material_gate:normal"

    promotion_eligible = (
        kind == "growth"
        and not gate_pass
        and cfg.promotion_enabled
        and (mean_gain >= cfg.promotion_stage2_mean_gain or risk_gain > 0.0)
        and worst_delta <= cfg.promotion_stage2_worst_delta
    )

    return MaterialStats(
        mean_gain=mean_gain,
        risk_adjusted_gain=risk_gain,
        worst_bucket_delta=worst_delta,
        gate_pass=gate_pass,
        gate_reason=reason,
        promotion_eligible=promotion_eligible,
        kind=kind,
    )


def anti_stagnation_for(
    action: str | None,
    recent_winners: list[str | None],
    tournament_index: int,
    family_try_counts: dict[str, int] | None = None,
    cfg: SelectionConfig = SELECTION,
) -> AntiStagnationAdjustment:
    """Compute streak penalty + exploration bonus for one candidate."""
    fam = _action_family(action)
    pen = 0.0
    bon = 0.0

    if fam is not None and len(recent_winners) >= cfg.streak_threshold:
        last_n = [_action_family(w) for w in recent_winners[-cfg.streak_threshold:]]
        if all(f == fam for f in last_n):
            pen += cfg.streak_penalty
    if action is not None:
        type_streak = same_type_streak(
            action,
            recent_winners,
            threshold=cfg.streak_threshold,
        )
        if type_streak and pen == 0.0:
            pen += cfg.streak_penalty

    ttl = int(cfg.inverse_mutation_tabu_ttl)
    inv = inverse_action(action)
    if inv is not None and ttl > 0:
        recent_actions = [w for w in recent_winners[-ttl:] if w is not None]
        if inv in recent_actions:
            pen += cfg.inverse_mutation_penalty

    if (
        family_try_counts
        and cfg.bonus_every > 0
        and tournament_index > 0
        and tournament_index % cfg.bonus_every == 0
    ):
        sorted_families = sorted(family_try_counts.items(), key=lambda kv: (kv[1], kv[0]))
        least_fam, _ = sorted_families[0]
        if fam == least_fam:
            bon = cfg.explore_bonus

    return AntiStagnationAdjustment(penalty=pen, bonus=bon)


# ---------------------------------------------------------------------------
# Final verdict
# ---------------------------------------------------------------------------


@dataclass
class TournamentVerdict:
    winner_idx: int | None
    winner_action: str | None
    composite: list[float]
    per_metric_z: list[dict[str, float]]
    pareto_wins: list[int]
    ci_overlaps_no_op: list[bool]
    bootstrap_ci: list[tuple[float, float]]
    veto_reasons: list[str | None]
    diversity: list[AntiStagnationAdjustment]
    material: list[MaterialStats] = field(default_factory=list)
    reason: str = "STEADY"
    sig_margin: float = 0.0


def evaluate_tournament(
    candidates: list[dict],
    pre_event_val_loss: float,
    no_op_grad_norm_p99: float | None = None,
    no_op_train_val_gap: float | None = None,
    recent_winners: list[str | None] | None = None,
    family_try_counts: dict[str, int] | None = None,
    tournament_index: int = 0,
    bootstrap_seed: int = 0,
    cfg: SelectionConfig = SELECTION,
) -> TournamentVerdict:
    """Score the candidate list and return a winner (or STEADY).

    `candidates[0]` MUST be the no_op baseline — sampler contract.
    Each dict carries the probe outputs; this function fills the rest.
    """
    if not candidates:
        return TournamentVerdict(
            winner_idx=None, winner_action=None, composite=[], per_metric_z=[],
            pareto_wins=[], ci_overlaps_no_op=[], bootstrap_ci=[],
            veto_reasons=[], diversity=[], reason="STEADY: no candidates",
        )

    recent = list(recent_winners or [])

    # Apples-to-apples baseline: the no_op probe ran the same shape (probe steps,
    # bucket evals) on the unmodified model. Comparing candidate buckets to anything
    # else is a distribution mismatch — see post_probe_veto docstring.
    no_op_bucket = candidates[0].get("bucket_val_loss") or {}
    no_op_finite = no_op_bucket and all(math.isfinite(v) for v in no_op_bucket.values())
    no_op_baseline = dict(no_op_bucket) if no_op_finite else None

    # 1. Post-probe veto sweep -- skip any candidate already flagged probe-time.
    #    No_op never vetoes itself (its bucket eval IS the baseline).
    veto_reasons: list[str | None] = []
    for i, c in enumerate(candidates):
        v = c.get("veto_reason")
        if v is None and i > 0:
            v = post_probe_veto(
                bucket_val_loss=c["bucket_val_loss"],
                no_op_bucket_loss=no_op_baseline,
                train_val_gap=c.get("train_val_gap"),
                no_op_train_val_gap=no_op_train_val_gap,
                cfg=cfg,
            )
        veto_reasons.append(v)

    # 2. Raw + composite -- vetoed candidates excluded from z-norm so their
    #    NaN-prone metrics don't poison the rest.
    raws = [raw_metrics(c, pre_event_val_loss, cfg) for c in candidates]
    composite, per_metric_z = composite_zscore(
        candidates, pre_event_val_loss, cfg,
        veto_mask=[v is not None for v in veto_reasons],
    )

    # 3. Anti-stag adjustment applied to composite BEFORE picking winner
    diversity: list[AntiStagnationAdjustment] = []
    for i, c in enumerate(candidates):
        adj = anti_stagnation_for(
            action=c.get("action"),
            recent_winners=recent,
            tournament_index=tournament_index,
            family_try_counts=family_try_counts,
            cfg=cfg,
        )
        diversity.append(adj)
        composite[i] += adj.delta

    # 3b. Material-gain gate telemetry. The gate is applied in the winner loop
    # rather than as a veto so composite telemetry remains comparable.
    material = [
        material_stats_for(c, no_op_baseline, cfg=cfg)
        for c in candidates
    ]
    for c, m in zip(candidates, material):
        c["material_mean_gain"] = float(m.mean_gain)
        c["material_risk_adjusted_gain"] = float(m.risk_adjusted_gain)
        c["material_worst_bucket_delta"] = float(m.worst_bucket_delta)
        c["material_gate_pass"] = bool(m.gate_pass)
        c["material_gate_reason"] = m.gate_reason
        c["promotion_eligible"] = bool(m.promotion_eligible)

    composite_list = [float(x) for x in composite]

    # 4. Pareto + CI
    no_op_raw = raws[0]
    no_op_bucket = list(candidates[0]["bucket_val_loss"].values())
    no_op_ci = bootstrap_ci(no_op_bucket, seed=bootstrap_seed, cfg=cfg)

    pareto_wins = [pareto_wins_vs_no_op(r, no_op_raw, cfg=cfg) for r in raws]
    cis = [bootstrap_ci(list(c["bucket_val_loss"].values()), seed=bootstrap_seed, cfg=cfg) for c in candidates]
    overlaps = [ci_overlaps(ci, no_op_ci) for ci in cis]

    # 5. Winner selection -- ranked by composite, gates applied in order
    sig_margin = significance_margin(composite, cfg)
    no_op_composite = composite_list[0]

    ranked: list[tuple[float, float, float, float, float, float, int]] = [
        (
            material[i].mean_gain,
            material[i].risk_adjusted_gain,
            -material[i].worst_bucket_delta,
            composite_list[i],
            raws[i]["ppg"],
            raws[i]["ppt"],
            i,
        )
        for i in range(1, len(candidates))     # skip no_op slot 0
        if veto_reasons[i] is None and material[i].gate_pass
    ]
    ranked.sort(reverse=True)

    winner_idx: int | None = None
    reason = (
        "STEADY: material gate"
        if any(v is None and i > 0 for i, v in enumerate(veto_reasons))
        else "STEADY: no eligible candidate"
    )
    for _, _, _, score, _, _, i in ranked:
        passes_margin = score >= no_op_composite + sig_margin
        # Strong-domination bypass: pareto >= pareto_bypass_wins (default 5/7) AND
        # composite strictly better than no_op. Skips the sig_margin floor for
        # candidates that beat no_op on a clear majority of weighted metrics.
        # Without this, T9 topology:2.none_to_single_skip (pareto=6/7, composite
        # gap=0.077 < floor=0.5) and similar near-misses are silently rejected.
        # We cannot `break` on margin failure anymore — a lower-composite candidate
        # could still bypass via pareto.
        bypass_margin = (
            pareto_wins[i] >= cfg.pareto_bypass_wins
            and score > no_op_composite
        )
        if not passes_margin and not bypass_margin:
            reason = "STEADY: below significance margin"
            continue
        if pareto_wins[i] < cfg.pareto_min_wins:
            reason = f"STEADY: pareto wins {pareto_wins[i]} < {cfg.pareto_min_wins}"
            continue
        if cfg.use_bootstrap_ci_gate and overlaps[i]:
            reason = "STEADY: bootstrap CI overlaps no_op"
            continue
        winner_idx = i
        reason = "COMMIT: pareto-bypass" if not passes_margin else "COMMIT"
        break

    winner_action = candidates[winner_idx]["action"] if winner_idx is not None else None

    return TournamentVerdict(
        winner_idx=winner_idx,
        winner_action=winner_action,
        composite=composite_list,
        per_metric_z=per_metric_z,
        pareto_wins=pareto_wins,
        ci_overlaps_no_op=overlaps,
        bootstrap_ci=cis,
        veto_reasons=veto_reasons,
        diversity=diversity,
        material=material,
        reason=reason,
        sig_margin=sig_margin,
    )
