"""Pre-registered statistics: effective sample size, and what may be claimed.

Protocol section 16.1. Two rules this module makes it hard to break:

* **The raw row count is never a sample size.** Rows within an event are
  correlated -- they share a base state, a corpus region and a candidate pool
  -- so thousands of rows from one chain are not thousands of independent
  observations. Every reported quantity carries an ESS, computed at BOTH the
  event and the tour level.
* **Only the unbiased lane may carry a population claim.** `top` and `bottom`
  were selected precisely BECAUSE of their measured outcome, so no weighting
  scheme recovers a population estimand from them. They are legitimate for
  conditional and discriminative work and illegitimate for "blocks in general
  do X".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .lanes import CENSUS_ORIGIN, UNBIASED_LANE, Lane, ProbabilityOrigin


@dataclass(frozen=True)
class EffectiveSampleSize:
    """One Kish design-effect reading."""

    cluster: str
    rows: int
    clusters: int
    mean_cluster_size: float
    intra_cluster_correlation: float
    ess: float

    def as_dict(self) -> dict[str, object]:
        return {
            "cluster": self.cluster,
            "rows": self.rows,
            "clusters": self.clusters,
            "mean_cluster_size": self.mean_cluster_size,
            "intra_cluster_correlation": self.intra_cluster_correlation,
            "effective_sample_size": self.ess,
        }


def intra_cluster_correlation(clusters: Sequence[Sequence[float]]) -> float:
    """One-way random-effects estimate of the ICC.

    `sigma_between / (sigma_between + sigma_within)`, from the classic
    decomposition of the total variance of the label in question. Clamped to
    [0, 1]: a negative between-cluster variance component is an artifact of
    the estimator on small samples, not evidence that rows within an event are
    ANTI-correlated, and letting it through would inflate the ESS above the
    row count.
    """
    groups = [[float(v) for v in group] for group in clusters if len(group) > 0]
    total_rows = sum(len(group) for group in groups)
    if len(groups) < 2 or total_rows <= len(groups):
        return 0.0

    grand_mean = sum(sum(group) for group in groups) / total_rows
    group_means = [sum(group) / len(group) for group in groups]

    between = sum(
        len(group) * (mean - grand_mean) ** 2
        for group, mean in zip(groups, group_means)
    ) / (len(groups) - 1)
    within = sum(
        sum((value - mean) ** 2 for value in group)
        for group, mean in zip(groups, group_means)
    ) / (total_rows - len(groups))

    # The unbiased between-cluster variance component needs the design size.
    sizes = [len(group) for group in groups]
    n0 = (
        total_rows - sum(size**2 for size in sizes) / total_rows
    ) / (len(groups) - 1)
    if n0 <= 0:
        return 0.0
    sigma_between = (between - within) / n0
    denominator = sigma_between + within
    if denominator <= 0:
        return 0.0
    return max(0.0, min(1.0, sigma_between / denominator))


def effective_sample_size(
    clusters: Sequence[Sequence[float]], *, cluster_name: str
) -> EffectiveSampleSize:
    """Kish design effect: `ESS = n / (1 + (m_bar - 1) * ICC)`.

    `m_bar` is the MEAN number of rows per cluster. With one row per cluster
    the correction vanishes and ESS equals the row count, which is correct:
    unclustered rows carry their full weight.
    """
    groups = [list(group) for group in clusters if len(group) > 0]
    rows = sum(len(group) for group in groups)
    if rows == 0:
        return EffectiveSampleSize(cluster_name, 0, 0, 0.0, 0.0, 0.0)
    mean_size = rows / len(groups)
    icc = intra_cluster_correlation(groups)
    design_effect = 1.0 + (mean_size - 1.0) * icc
    return EffectiveSampleSize(
        cluster=cluster_name,
        rows=rows,
        clusters=len(groups),
        mean_cluster_size=mean_size,
        intra_cluster_correlation=icc,
        ess=rows / design_effect if design_effect > 0 else float(rows),
    )


def group_by(
    rows: Sequence[Mapping[str, object]], *, key: str, value_path: str
) -> list[list[float]]:
    """Collect one label into clusters keyed by a base-context field.

    `value_path` is a dotted path into the row, so the caller names the label
    explicitly rather than this module guessing which number matters.
    """
    grouped: dict[object, list[float]] = {}
    for row in rows:
        context = row.get("base_context") or {}
        cluster = context.get(key)
        value = _dig(row, value_path)
        if cluster is None or value is None:
            continue
        grouped.setdefault(cluster, []).append(float(value))
    return [grouped[cluster] for cluster in sorted(grouped, key=repr)]


def _dig(row: Mapping[str, object], path: str) -> object | None:
    current: object = row
    for part in path.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
        if current is None:
            return None
    return current


def unbiased_rows(rows: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """The only subset a population statement may be computed from."""
    kept = []
    for row in rows:
        selection = row.get("selection_context") or {}
        if selection.get("lane") == UNBIASED_LANE.value:
            kept.append(row)
    return kept


def report(
    rows: Sequence[Mapping[str, object]], *, value_path: str
) -> dict[str, object]:
    """The standard census: both ESS readings, on the unbiased lane only.

    The header states which lane the numbers came from, because a reported
    quantity that does not name its lane is not interpretable under protocol
    H5, and because the unbiased lane is unbiased CONDITIONAL ON HEALTH -- a
    qualifier the report must carry rather than imply.
    """
    lane_rows = unbiased_rows(rows)
    return {
        "lane": UNBIASED_LANE.value,
        "conditional_on": "health_passed_at_previous_horizon",
        "label": value_path,
        "rows": len(lane_rows),
        "by_event": effective_sample_size(
            group_by(lane_rows, key="event_index", value_path=value_path),
            cluster_name="event",
        ).as_dict(),
        "by_tour": effective_sample_size(
            group_by(lane_rows, key="tour_index", value_path=value_path),
            cluster_name="tour",
        ).as_dict(),
    }


def may_carry_population_claim(
    lane: Lane, origin: ProbabilityOrigin | None = None
) -> bool:
    """Whether a statement of the form 'blocks in general do X' is supportable.

    Two origins support one: a genuine random draw from the eligible pool, and
    a CENSUS. The census is the stronger of the two -- at the screen every
    candidate the generator produced is measured, so there is no sampling
    error to carry at all. Refusing it because its lane is labelled `top`
    would throw away the only complete picture of the generator this dataset
    contains, on the strength of a label that describes a quota column rather
    than how the row got there.
    """
    if origin is CENSUS_ORIGIN:
        return True
    return lane is UNBIASED_LANE
