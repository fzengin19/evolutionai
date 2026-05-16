"""Replay arena and triage logs into compact selection-health reports."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any


@dataclass
class ReplayReport:
    n_tournaments: int = 0
    winner_count: int = 0
    no_op_winner_count: int = 0
    winners_worse_than_no_op_bucket_mean: int = 0
    winners_worse_than_no_op_worst_bucket: int = 0
    mean_gain_distribution: dict[str, float] = field(default_factory=dict)
    risk_adjusted_gain_distribution: dict[str, float] = field(default_factory=dict)
    worst_bucket_delta_distribution: dict[str, float] = field(default_factory=dict)
    family_repeat_rate: dict[str, float] = field(default_factory=dict)
    action_repeat_rate: dict[str, float] = field(default_factory=dict)
    blacklist_coverage: float = 0.0
    cooldown_coverage: float = 0.0
    topology_commit_rate: float = 0.0
    topology_commit_after_material_gate_rate: float = 0.0
    growth_commit_rate: float = 0.0
    growth_promotion_success_rate: float = 0.0
    material_gate_pass_rate_by_family: dict[str, float] = field(default_factory=dict)
    pareto_bypass_fire_count: int = 0
    rollback_rate: float = 0.0
    mean_probe_wall_clock_sec: float = 0.0
    underflow_collapse_count: int = 0
    underflow_collapse_during_ramp_count: int = 0
    incomplete_record_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def replay_arena(
    arena_log_path: Path | str,
    triage_log_path: Path | str | None = None,
    *,
    window: tuple[int, int] | None = None,
    output_path: Path | str | None = None,
) -> ReplayReport:
    rows = _read_jsonl(Path(arena_log_path))
    if triage_log_path is not None:
        rows.extend(_read_jsonl(Path(triage_log_path)))
    if window is not None:
        lo, hi = window
        rows = [r for r in rows if lo <= int(r.get("tournament_id", -1)) <= hi]
    report = _build_report(rows)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        out.with_suffix(".md").write_text(_markdown(report), encoding="utf-8")
    return report


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("rb") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                out.append(json.loads(raw.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
    return out


def _build_report(rows: list[dict[str, Any]]) -> ReplayReport:
    by_tid: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_tid.setdefault(int(r.get("tournament_id", -1)), []).append(r)
    winners = [r for r in rows if r.get("is_winner")]
    no_op_winners = [r for r in winners if r.get("action") is None or r.get("is_no_op")]
    complete = [r for r in rows if _has_material_fields(r)]
    families = [str(r.get("family") or _family_from_action(r.get("action"))) for r in winners]
    actions = [str(r.get("action")) for r in winners if r.get("action")]
    topology_winners = [r for r in winners if str(r.get("family") or "").startswith("topology")]
    growth_winners = [r for r in winners if _family_from_action(r.get("action")) in {"width", "depth", "dup"}]
    promoted = [r for r in rows if r.get("promotion_outcome") == "promoted"]
    promotion_rows = [r for r in rows if r.get("promotion_outcome") not in (None, "n/a")]
    wall = [_float(r.get("probe_wall_clock_sec")) for r in rows if _float(r.get("probe_wall_clock_sec")) > 0]

    report = ReplayReport(
        n_tournaments=len([tid for tid in by_tid if tid >= 0]),
        winner_count=len(winners),
        no_op_winner_count=len(no_op_winners),
        winners_worse_than_no_op_bucket_mean=sum(1 for r in winners if _float(r.get("mean_gain", r.get("material_mean_gain"))) < 0),
        winners_worse_than_no_op_worst_bucket=sum(1 for r in winners if _float(r.get("worst_bucket_delta", r.get("material_worst_bucket_delta"))) > 0),
        mean_gain_distribution=_dist([_float(r.get("mean_gain", r.get("material_mean_gain"))) for r in complete]),
        risk_adjusted_gain_distribution=_dist([_float(r.get("risk_adjusted_gain", r.get("material_risk_adjusted_gain"))) for r in complete]),
        worst_bucket_delta_distribution=_dist([_float(r.get("worst_bucket_delta", r.get("material_worst_bucket_delta"))) for r in complete]),
        family_repeat_rate=_repeat_rate(families),
        action_repeat_rate=_top_repeats(actions),
        blacklist_coverage=_fraction(rows, "blacklist_hit"),
        cooldown_coverage=_fraction(rows, "cooldown_active"),
        topology_commit_rate=(len(topology_winners) / len(winners)) if winners else 0.0,
        topology_commit_after_material_gate_rate=(
            sum(1 for r in topology_winners if _gate_accept(r)) / len(topology_winners)
            if topology_winners else 0.0
        ),
        growth_commit_rate=(len(growth_winners) / len(winners)) if winners else 0.0,
        growth_promotion_success_rate=(len(promoted) / len(promotion_rows)) if promotion_rows else 0.0,
        material_gate_pass_rate_by_family=_gate_rates(rows),
        pareto_bypass_fire_count=sum(1 for r in rows if r.get("pareto_bypass_fired")),
        rollback_rate=(sum(1 for r in winners if r.get("rolled_back_at") is not None) / len(winners)) if winners else 0.0,
        mean_probe_wall_clock_sec=mean(wall) if wall else 0.0,
        underflow_collapse_count=sum(1 for r in rows if r.get("veto_reason") == "gradient_underflow_collapse"),
        underflow_collapse_during_ramp_count=sum(1 for r in rows if r.get("veto_reason") == "gradient_underflow_collapse" and r.get("during_ramp")),
        incomplete_record_count=len(rows) - len(complete),
    )
    return report


def _has_material_fields(r: dict[str, Any]) -> bool:
    return any(k in r for k in ("mean_gain", "material_mean_gain", "risk_adjusted_gain", "material_risk_adjusted_gain"))


def _float(v: Any) -> float:
    try:
        if v is None:
            return 0.0
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _dist(vals: list[float]) -> dict[str, float]:
    vals = sorted(v for v in vals if v == v)
    if not vals:
        return {}
    def pct(p: float) -> float:
        idx = min(len(vals) - 1, max(0, round((len(vals) - 1) * p)))
        return float(vals[idx])
    return {"p10": pct(0.10), "p25": pct(0.25), "p50": pct(0.50), "p75": pct(0.75), "p90": pct(0.90)}


def _repeat_rate(items: list[str]) -> dict[str, float]:
    if len(items) < 2:
        return {}
    repeats: dict[str, int] = {}
    totals: dict[str, int] = {}
    for prev, cur in zip(items, items[1:]):
        totals[cur] = totals.get(cur, 0) + 1
        if prev == cur:
            repeats[cur] = repeats.get(cur, 0) + 1
    return {k: repeats.get(k, 0) / v for k, v in totals.items()}


def _top_repeats(items: list[str]) -> dict[str, float]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    total = max(1, len(items))
    pairs = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    return {k: v / total for k, v in pairs}


def _fraction(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for r in rows if r.get(field)) / len(rows) if rows else 0.0


def _gate_accept(r: dict[str, Any]) -> bool:
    if r.get("material_gate_decision") == "accept":
        return True
    if r.get("material_gate_pass") is True:
        return True
    return False


def _gate_rates(rows: list[dict[str, Any]]) -> dict[str, float]:
    by_family: dict[str, list[bool]] = {}
    for r in rows:
        fam = str(r.get("family") or _family_from_action(r.get("action")))
        by_family.setdefault(fam, []).append(_gate_accept(r))
    return {fam: sum(vals) / len(vals) for fam, vals in by_family.items() if vals}


def _family_from_action(action: Any) -> str:
    if action is None:
        return "noop"
    s = str(action)
    if s.startswith("width:"):
        return "width"
    if s.startswith("topology:"):
        return "topology"
    if s.startswith("depth_"):
        return "depth"
    if s.startswith("dup:"):
        return "dup"
    if s.startswith("micro:"):
        return "micro"
    return "atom"


def _markdown(report: ReplayReport) -> str:
    d = report.to_dict()
    lines = ["# Replay Report", ""]
    for key, value in d.items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    return "\n".join(lines)
