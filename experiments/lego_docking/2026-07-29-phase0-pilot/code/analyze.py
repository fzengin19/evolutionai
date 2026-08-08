"""Phase-0 feasibility/power pilot -- analysis.

Reads the appended JSON rows from ``pilot.py`` and emits:

  - ``results/power_report.json``: per-arm summary statistics, paired
    bootstrap CIs on the two pilot contrasts (``gain_vs_zero_port`` and
    ``gain_vs_widen``), required-n for 80% power at alpha 0.05, and the
    cost vector per arm.
  - A short table on stdout.

The "deliverable" is the required-n estimate for each contrast. The
protocol's decision rule says: "If the pilot is not powered, refuse to
state a verdict -- the pilot's output is the required n". So we print
"POWERED: yes" only when ``current_n >= required_n`` for BOTH
contrasts; otherwise we print "POWERED: no" and explicitly state which
contrast is short.

Paired bootstrap: per genome x seed, ``delta_arm = val_ce(arm) -
val_ce(reference)``. Bootstrap-resample the deltas across the
``genome * seed`` cells. Effect size = mean(delta) / sd(delta).
Between-genome variance: variance of per-genome MEAN delta across
seeds -- the genome-level variance component.

Required-n formula (paired delta power):
  required_n = ceil( (z_alpha + z_beta)^2 * observed_variance / mean_gain^2 )
with z_alpha = z(0.05 two-sided) = 1.96, z_beta = z(0.80 power) =
0.8416. The observed variance is the between-genome variance when it is
estimable, otherwise the paired-cell delta variance. ``current_n =
num_genomes * num_seeds``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
# NOTE: ``experiments/ab_harness`` must NOT go on ``sys.path`` -- its
# ``statistics.py`` shadows the stdlib module that torch inductor's Triton
# codegen imports. The package-path import below only needs ``REPO``.
for _p in (str(HERE), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.ab_harness.statistics import paired_bootstrap_ci  # noqa: E402

ARMS: tuple[str, ...] = ("zero_port", "incumbent", "widen_match", "continued_base")
ALPHA = 0.05
Z_ALPHA = 1.959963984540054
Z_BETA = 0.8416212335729143


def _read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _per_arm_summary(rows: list[dict]) -> dict:
    by_arm: dict[str, list[float]] = {a: [] for a in ARMS}
    for r in rows:
        arm = str(r.get("arm", ""))
        val_ce = r.get("val_ce")
        if arm in by_arm and val_ce is not None and math.isfinite(float(val_ce)):
            by_arm[arm].append(float(val_ce))
    out: dict = {}
    for arm, values in by_arm.items():
        if values:
            mean = sum(values) / len(values)
            var = sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1)
            out[arm] = {
                "n": len(values),
                "mean_val_ce": float(mean),
                "sd_val_ce": float(math.sqrt(var)),
                "min_val_ce": float(min(values)),
                "max_val_ce": float(max(values)),
            }
        else:
            out[arm] = {
                "n": 0,
                "mean_val_ce": None,
                "sd_val_ce": None,
                "min_val_ce": None,
                "max_val_ce": None,
            }
    return out


def _cost_vector(rows: list[dict]) -> dict:
    """Aggregate cost fields per arm (mean across cells)."""
    by_arm: dict[str, dict] = {
        a: {"train_flops": [], "inference_flops": [], "wall_seconds": [],
            "trainable_param_count": [], "peak_vram_bytes": []}
        for a in ARMS
    }
    for r in rows:
        arm = str(r.get("arm", ""))
        if arm not in by_arm:
            continue
        for field, key in (
            ("train_flops", "train_flops"),
            ("inference_flops", "inference_flops"),
            ("wall_seconds", "wall_seconds"),
            ("trainable_param_count", "trainable_param_count"),
            ("peak_vram_bytes", "peak_vram_bytes"),
        ):
            v = r.get(key)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                by_arm[arm][field].append(fv)
    out: dict = {}
    for arm, fields in by_arm.items():
        out[arm] = {
            key: (
                float(sum(vs) / len(vs)) if vs else None
            )
            for key, vs in fields.items()
        }
    return out


def _by_genome_seed_arm(rows: list[dict]) -> dict[tuple[str, int, str], float]:
    """Index rows by (genome_id, seed, arm) -> val_ce (skipping censored)."""
    table: dict[tuple[str, int, str], float] = {}
    for r in rows:
        genome_id = str(r.get("genome_id", ""))
        seed = int(r.get("seed", -1))
        arm = str(r.get("arm", ""))
        val_ce = r.get("val_ce")
        try:
            finite = val_ce is not None and math.isfinite(float(val_ce))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            continue
        if r.get("status", "completed") != "completed":
            continue
        table[(genome_id, seed, arm)] = float(val_ce)  # type: ignore[arg-type]
    return table


def _paired_contrast(
    table: dict[tuple[str, int, str], float],
    *, arm_x: str, arm_y: str,
) -> dict:
    """Compute paired bootstrap on ``val_ce(arm_x) - val_ce(arm_y)``.

    Gain is reported as ``val_ce(reference) - val_ce(arm)``: positive
    means arm is BETTER (lower loss). The paired dimension is
    ``(genome_id, seed)``; each pair contributes one delta. Cells where
    either arm is missing or censored are dropped (so the contrast
    reflects the COMPLETE subset, not the union).
    """
    deltas: list[float] = []
    pairs: list[tuple[str, int, float, float]] = []
    for (genome, seed, arm), val in table.items():
        if arm != arm_x:
            continue
        key_y = (genome, seed, arm_y)
        if key_y not in table:
            continue
        val_y = table[key_y]
        # gain = reference - candidate (positive = candidate better)
        delta = float(val_y) - float(val)
        deltas.append(delta)
        pairs.append((genome, seed, float(val), float(val_y)))
    if not deltas:
        return {
            "n_pairs": 0,
            "gain_mean": None,
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
            "effect_size": None,
            "between_genome_variance": None,
            "ref_arm": arm_y,
            "candidate_arm": arm_x,
        }
    stats = paired_bootstrap_ci(deltas, seed=0, alpha=ALPHA)
    mean_d = float(stats.mean_delta)
    var_d = (
        sum((d - mean_d) ** 2 for d in deltas) / max(len(deltas) - 1, 1)
    )
    sd_d = float(math.sqrt(var_d))
    effect = mean_d / sd_d if sd_d > 0 else None

    # Between-genome variance: variance of per-genome MEAN delta across seeds.
    by_genome: dict[str, list[float]] = {}
    for genome, seed, val, val_y in pairs:
        by_genome.setdefault(genome, []).append(val_y - val)
    per_genome_means = [
        sum(ds) / len(ds) for ds in by_genome.values() if ds
    ]
    if len(per_genome_means) > 1:
        gm = sum(per_genome_means) / len(per_genome_means)
        between_genome_var = sum(
            (m - gm) ** 2 for m in per_genome_means
        ) / (len(per_genome_means) - 1)
    else:
        between_genome_var = 0.0
    return {
        "n_pairs": int(stats.n_samples),
        "gain_mean": mean_d,
        "ci_low": float(stats.ci_low),
        "ci_high": float(stats.ci_high),
        "p_value": float(stats.p_value),
        "effect_size": (float(effect) if effect is not None else None),
        "observed_effect": mean_d,
        "delta_variance": float(var_d),
        "between_genome_variance": float(between_genome_var),
        "variance_for_power": float(
            between_genome_var if between_genome_var > 0 else var_d
        ),
        "ref_arm": arm_y,
        "candidate_arm": arm_x,
    }


def _required_n(contrast: dict, *, target_power: float = 0.80) -> dict:
    """Required ``n`` (cells = genome * seed) for the contrast.

    Textbook paired-delta formula:
        n_required = ceil( (z_alpha + z_beta)^2 * sd(delta)^2 / effect^2 )
    With z_alpha = Z(1 - alpha/2) and z_beta = Z(target_power). For
    alpha=0.05 two-sided and power=0.80, z_alpha=1.96, z_beta=0.8416.

    If effect==0 or sd==0, required_n is undefined (the contrast is
    inconclusive -- it can be neither rejected nor powered).
    """
    observed_effect = contrast.get("observed_effect", contrast.get("gain_mean"))
    var = contrast.get(
        "variance_for_power",
        contrast.get("between_genome_variance", contrast.get("delta_variance", 0.0)),
    )
    n_pairs = contrast.get("n_pairs", 0)
    if observed_effect is None or var is None:
        return {"required_n": None, "current_n": n_pairs, "powered": False,
                "reason": "effect_size_undefined"}
    if not math.isfinite(float(observed_effect)) or float(observed_effect) == 0.0:
        return {"required_n": None, "current_n": n_pairs, "powered": False,
                "reason": "effect_size_zero_or_undefined"}
    if not math.isfinite(float(var)) or float(var) <= 0:
        return {"required_n": None, "current_n": n_pairs, "powered": False,
                "reason": "zero_variance"}
    z = Z_ALPHA + Z_BETA
    req = math.ceil((z ** 2) * float(var) / (float(observed_effect) ** 2))
    return {
        "required_n": int(req),
        "current_n": int(n_pairs),
        "powered": bool(int(n_pairs) >= int(req)),
        "sd_delta": float(math.sqrt(float(var))),
        "effect_size": (
            float(contrast["effect_size"])
            if contrast.get("effect_size") is not None else None
        ),
        "observed_effect": float(observed_effect),
        "variance_used": float(var),
        "reason": None,
    }


def analyze(rows_path: Path, *, out_path: Path) -> int:
    rows = _read_rows(rows_path)
    if not rows:
        print(f"NO ROWS in {rows_path}", file=sys.stderr)
        return 2
    summary = _per_arm_summary(rows)
    cost = _cost_vector(rows)
    table = _by_genome_seed_arm(rows)

    contrasts = {
        "gain_vs_zero_port": _paired_contrast(
            table, arm_x="incumbent", arm_y="zero_port",
        ),
        "gain_vs_widen": _paired_contrast(
            table, arm_x="incumbent", arm_y="widen_match",
        ),
    }
    contrasts_by_arm = {
        "gain_vs_zero_port": {
            arm: _paired_contrast(table, arm_x=arm, arm_y="zero_port")
            for arm in ARMS if arm != "zero_port"
        },
        "gain_vs_widen": {
            arm: _paired_contrast(table, arm_x=arm, arm_y="widen_match")
            for arm in ARMS if arm != "widen_match"
        },
    }
    required = {
        name: _required_n(contrast) for name, contrast in contrasts.items()
    }
    all_powered = all(c.get("powered", False) for c in required.values())
    verdict = "POWERED: yes" if all_powered else "POWERED: no"
    if not all_powered:
        verdict += " (pilot is not powered; refusing to state a verdict)"
    short_contrasts: list[str] = []
    for name, c in contrasts.items():
        n = c.get("n_pairs", 0)
        effect = c.get("effect_size")
        gain = c.get("gain_mean")
        req = required[name].get("required_n")
        short_contrasts.append(
            f"{name}: n_pairs={n} effect={effect} gain_mean={gain} "
            f"required_n={req} powered={required[name].get('powered')}"
        )
    report = {
        "input_rows_path": str(rows_path),
        "n_rows_total": len(rows),
        "per_arm_summary": summary,
        "contrasts": contrasts,
        "contrasts_by_arm": contrasts_by_arm,
        "required_n": required,
        "required_n_by_arm": {
            name: {
                arm: _required_n(value)
                for arm, value in values.items()
            }
            for name, values in contrasts_by_arm.items()
        },
        "cost_vector_per_arm": cost,
        "verdict": verdict,
        "all_powered": bool(all_powered),
    }
    if out_path.is_file() and out_path.stat().st_size > 0:
        raise SystemExit(f"refusing to overwrite non-empty report file: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    temp_path.replace(out_path)

    print("=" * 78)
    print(f"PILOT POWER ANALYSIS: {rows_path}")
    print("=" * 78)
    print("PER-ARM VAL CE SUMMARY:")
    for arm in ARMS:
        s = summary[arm]
        if s["n"] > 0:
            print(
                f"  {arm:>15s}  n={s['n']:>4d}  "
                f"mean={s['mean_val_ce']:.4f}  sd={s['sd_val_ce']:.4f}  "
                f"[{s['min_val_ce']:.4f}, {s['max_val_ce']:.4f}]"
            )
        else:
            print(f"  {arm:>15s}  n=0  (no completed cells)")
    print()
    print("CONTRASTS (paired bootstrap, alpha=0.05, bootstrap seed=0):")
    for contrast_line in short_contrasts:
        print(f"  {contrast_line}")
    print()
    print("COST VECTOR PER ARM:")
    for arm in ARMS:
        c = cost[arm]
        if c["train_flops"] is not None:
            print(
                f"  {arm:>15s}  train_flops={c['train_flops']:.3e}  "
                f"inference_flops={c['inference_flops']:.3e}  "
                f"wall_s={c['wall_seconds']:.3f}  "
                f"trainable_params={c['trainable_param_count']:.0f}  "
                f"peak_vram={c['peak_vram_bytes']}"
            )
        else:
            print(f"  {arm:>15s}  (no cost rows)")
    print()
    print(f"VERDICT: {verdict}")
    print(f"wrote {out_path}")
    print("=" * 78)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", dest="rows_path", type=Path, required=True,
                        help="JSONL output of pilot.py")
    parser.add_argument("--out", dest="out_path", type=Path, required=True,
                        help="JSON power report")
    args = parser.parse_args(argv)
    return analyze(args.rows_path, out_path=args.out_path)


if __name__ == "__main__":
    raise SystemExit(main())
