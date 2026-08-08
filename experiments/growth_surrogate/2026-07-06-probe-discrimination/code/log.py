"""M6 -- sample logger (single-writer jsonl, schema-validated, atomic append).

One labeled sample per line in ``results/samples.jsonl``. Every write is
validated against the schema FIRST (so a malformed sample never lands) and then
appended under an exclusive file lock + fsync, so concurrent writers serialise
and no line is ever interleaved. Pure stdlib; no evolutionai import needed.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

try:  # POSIX advisory lock for single-writer serialisation
    import fcntl
except ImportError:  # pragma: no cover -- non-POSIX
    fcntl = None  # type: ignore[assignment]

SCHEMA_VERSION = "1"            # probe-discrimination dry-run samples
SCHEMA_VERSION_CAMPAIGN = "2"   # generational-campaign samples (adds the fields below)

# Extra keys a real CAMPAIGN sample must carry on top of REQUIRED_KEYS, so a
# cross-generation, cross-cost, cross-policy sample set stays comparable
# (campaign plan section 5 schema extension).
CAMPAIGN_KEYS: frozenset[str] = frozenset({
    "generation_id", "parent_snapshot_id", "freeze_policy", "trainable_window_k",
    "cost", "saturation_rule_version", "winner_selection_version",
    "predictor_version",
})

# A v2 campaign ``cost`` dict must be the full MEASURED vector so improvement-
# per-cost stays comparable across generations / policies / hardware. Values may
# be None where a field is not applicable (peak_vram on CPU, flops not yet
# estimated) -- but the KEY must be present, and the numeric ones must be numbers.
COST_REQUIRED_KEYS: frozenset[str] = frozenset({
    "trainable_param_count", "step_time", "optimizer_state_bytes",
    "optimizer_state_origin", "cost_budget_id", "peak_vram", "flops_per_token",
    "tokens_to_target_improvement",
})
_COST_ORIGINS = frozenset({"measured", "estimated"})
_COST_NUMBER_OR_NONE = ("step_time", "optimizer_state_bytes", "peak_vram",
                        "flops_per_token", "tokens_to_target_improvement")

# Top-level provenance + candidate + result keys the predictor will need to
# compare samples across base generations and config changes.
REQUIRED_KEYS: frozenset[str] = frozenset({
    # provenance
    "git_sha", "rule_threshold_version", "schema_version",
    "base_snapshot_id", "base_ckpt_path", "base_ckpt_sha256",
    "base_tokens", "base_step", "corpus_id", "sampler_seed", "batch_plan",
    "optimizer", "precision", "device", "crn_seed",
    # candidate + result
    "campaign_round", "lego_spec", "probe", "broken", "objective_broken",
    "stage_eliminated", "outcome", "dry_run",
})
_DICT_KEYS = ("lego_spec", "probe", "broken", "batch_plan", "optimizer")
_OUTCOMES = frozenset({"loser_objective", "eliminated_late", "survived", "winner"})
_STAGES = frozenset({"short", "long", "ab", None})


def validate(sample: dict) -> tuple[bool, str]:
    """(ok, reason). Structural schema check -- required keys, sub-dicts, enums."""
    if not isinstance(sample, dict):
        return False, "sample is not a dict"
    missing = REQUIRED_KEYS - set(sample.keys())
    if missing:
        return False, f"missing keys: {sorted(missing)}"
    for k in _DICT_KEYS:
        if not isinstance(sample.get(k), dict):
            return False, f"{k} must be a dict"
    if not isinstance(sample.get("objective_broken"), bool):
        return False, "objective_broken must be bool"
    if not isinstance(sample.get("dry_run"), bool):
        return False, "dry_run must be bool"
    if sample.get("outcome") not in _OUTCOMES:
        return False, f"outcome not in {sorted(_OUTCOMES)}"
    if sample.get("stage_eliminated") not in _STAGES:
        return False, "stage_eliminated not in {short,long,ab,null}"
    sv = str(sample.get("schema_version"))
    if sv not in (SCHEMA_VERSION, SCHEMA_VERSION_CAMPAIGN):
        return False, f"schema_version not in {{{SCHEMA_VERSION},{SCHEMA_VERSION_CAMPAIGN}}}"
    if sv == SCHEMA_VERSION_CAMPAIGN:
        miss = CAMPAIGN_KEYS - set(sample.keys())
        if miss:
            return False, f"campaign schema missing: {sorted(miss)}"
        cost = sample.get("cost")
        if not isinstance(cost, dict):
            return False, "cost must be a dict"
        cmiss = COST_REQUIRED_KEYS - set(cost.keys())
        if cmiss:
            return False, f"cost missing keys: {sorted(cmiss)}"
        if not isinstance(cost.get("trainable_param_count"), int):
            return False, "cost.trainable_param_count must be int"
        if cost.get("optimizer_state_origin") not in _COST_ORIGINS:
            return False, f"cost.optimizer_state_origin not in {sorted(_COST_ORIGINS)}"
        if not (isinstance(cost.get("cost_budget_id"), str) and cost["cost_budget_id"]):
            return False, "cost.cost_budget_id must be a non-empty string"
        for ck in _COST_NUMBER_OR_NONE:
            v = cost.get(ck)
            if v is not None and not isinstance(v, (int, float)):
                return False, f"cost.{ck} must be a number or null"
    return True, ""


def _sanitize_nonfinite(obj):
    """Recursively replace non-finite floats (NaN/Inf) with None so the durable
    JSON is always valid. The RAW probe series legitimately carry NaN/Inf on a
    diverged candidate -- that is the in-memory `diverge` signal `objective_broken`
    reads BEFORE the row is written -- but the persisted dataset must never contain
    a NaN/Inf token. We null them at write time (task: "no NaN/Inf in JSON; use
    null") rather than crash the append (which would abort the whole campaign on
    exactly the divergent candidates the probe exists to label)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_nonfinite(v) for v in obj]
    return obj


def _json_line(obj: dict) -> str:
    """Sanitized, strict-JSON one line. allow_nan=False is a belt-and-suspenders
    guard: sanitization already removed every non-finite float, so it only ever
    fires if a new non-finite path is added without sanitizing -- a loud failure
    beats silently writing an invalid `NaN` token."""
    return json.dumps(_sanitize_nonfinite(obj), ensure_ascii=True, allow_nan=False) + "\n"


def _atomic_append(path: Path | str, line: str) -> None:
    """Append one line under an exclusive advisory lock + fsync (single-writer,
    never interleaved). Shared by the schema-checked and schema-less writers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def append_sample(path: Path | str, sample: dict) -> None:
    """Validate then atomically append one sample line under an exclusive lock."""
    ok, why = validate(sample)
    if not ok:
        raise ValueError(f"sample schema invalid: {why}")
    _atomic_append(path, _json_line(sample))


def append_row(path: Path | str, obj: dict) -> None:
    """Schema-LESS atomic append -- for the autonomous-campaign dataset, which
    carries its own richer per-tier schema (candidate_id / tier / features / cost /
    generator metadata) rather than the probe-discrimination REQUIRED_KEYS.

    Non-finite scalars (a diverged candidate's raw NaN/Inf probe series) are nulled
    at write time so the durable dataset stays valid JSON without aborting the
    append -- the divergence itself is already captured in `broken`/`objective_broken`."""
    _atomic_append(path, _json_line(obj))
