"""What the offline analysis tooling requires of a row.

READ FROM: experiments/growth_surrogate/2026-07-06-probe-discrimination/
           code/campaign_schema.py
READ ON:   2026-08-25

Restated here as literal data. This line does not import that module, and its
tests must not depend on it continuing to exist -- protocol H10a. The purpose
of the restatement is one assertion: a row this line writes carries everything
the existing tooling looks for, so the store stays readable by it.
"""
from __future__ import annotations

#: The shared wire-format version the tooling checks for.
DATASET_SCHEMA_VERSION = 7

#: Blocks the tooling requires to be dicts on every row.
REQUIRED_BLOCKS = (
    "candidate_genome",
    "base_context",
    "selection_context",
    "observation_context",
    "anchor_observation",
)

#: Selection fields the tooling reads. This line's own contract is a superset:
#: it adds `lane`, `cumulative_inclusion_probability`, `stratum_shortfall`,
#: `diversity_signature` and `attempt_index`, and it renames the historical
#: `selection_probability` to `inclusion_probability` because the older name
#: never said what it was a probability OF (protocol section 4.11).
REQUIRED_SELECTION_FIELDS = (
    "source",
    "selection_policy_id",
    "selection_reason",
    "selected_for_horizon",
    "candidate_pool_size",
    "eligible_pool_size",
    "source_quota",
    "probability_origin",
    "decision_input_horizon",
    "decision_id",
)

#: Anchor-observation fields the tooling reads.
REQUIRED_ANCHOR_FIELDS = (
    "anchor_plan_id",
    "anchor_plan_version",
    "anchor_fingerprint",
    "base_checkpoint_sha256",
    "horizon",
    "status",
    "n_anchors",
    "base_losses",
    "candidate_losses",
    "loss_deltas",
    "mean_loss_delta",
    "worst_loss_delta",
    "improved_anchor_fraction",
    "measurement_origin",
    "evaluated_at_stage",
)

#: Top-level fields the tooling reads directly.
REQUIRED_TOP_LEVEL = (
    "dataset_schema_version",
    "N",
    "hard_broken",
    "quarantined",
    "objective_broken",
    "broken",
    "recovery",
)

#: Probe fields the tooling and the extreme-horizon cohort selector filter on.
REQUIRED_PROBE_FIELDS = ("probe_status", "steps_requested")

#: Accepted anchor statuses.
ANCHOR_STATUSES = ("measured", "not_measured_diverged", "not_scheduled")
