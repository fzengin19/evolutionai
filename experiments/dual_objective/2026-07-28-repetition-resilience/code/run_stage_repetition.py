"""Stage driver: one repetition regime, three objective arms, N seeds.

Stage 1 (decision gate) is the high-repetition regime; stage 2 (the
low-repetition regime) runs ONLY if stage 1 separates, because stage 1
alone cannot attribute an effect to repetition -- it would be equally
consistent with "the diffusion objective is a generic regulariser".

Usage:
  python .../code/run_stage_repetition.py --regime high_rep
  python .../code/run_stage_repetition.py --regime low_rep --seeds 1 2 3
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dual_objective_run import ArmSpec, RunConfig, train_arm  # noqa: E402
from repeated_corpus import (  # noqa: E402
    TokenSlice,
    fixed_eval_windows,
    slice_tokens_for,
)

from experiments.ab_harness.statistics import paired_bootstrap_ci  # noqa: E402

RESULTS = HERE.parent / "results"

# Paper-verified optimal AR share per repetition level (arXiv 2512.14549,
# Table 2): 63/64 at 1 repetition, 3/4 at 32, 1/8 at 128.
#
# Stage 0 measured that 128 repetitions is a COLLAPSE FLOOR at our capacity
# ratio (held-out CE exceeds ln(V) while the probe hits 0.06), so 'high_rep'
# is the 32-repetition point -- also directly tabulated by the paper. The
# 128 point is kept as 'extreme_rep' for the record, not as the gate.
REGIMES = {
    "high_rep": {"repetitions": 32, "alpha_paper": 3 / 4, "alpha_explore": 1 / 8},
    "extreme_rep": {"repetitions": 128, "alpha_paper": 1 / 8, "alpha_explore": 3 / 4},
    "low_rep": {"repetitions": 1, "alpha_paper": 63 / 64, "alpha_explore": 3 / 4},
}
# 'dual_light' is the naive "small auxiliary loss" intuition, kept in EVERY
# regime so the intuition is falsifiable rather than assumed.
LIGHT_ALPHA = 63 / 64
MATERIAL_MARGIN = 0.01  # nats; pre-registered in protocol.md, descriptive
NOISE_PROBABILITY = 0.15


def _arms(regime: str, *, exploratory: bool) -> list[ArmSpec]:
    """Stage arms, including the two controls the council made mandatory."""
    alpha_paper = float(REGIMES[regime]["alpha_paper"])
    arms = [
        ArmSpec(name="ar", alpha_ar=1.0),
        ArmSpec(name="dual_paper", alpha_ar=alpha_paper),
        # Optimization control: same steps, same schedule, same data order,
        # but the AR objective sees only alpha_paper of the tokens -- the
        # dual arm's exact AR exposure, with no diffusion objective.
        ArmSpec(name="ar_thin", alpha_ar=alpha_paper, skip_non_ar=True),
        # Regularisation control: input corruption without bidirectional
        # context or the 1/t weighting.
        ArmSpec(name="ar_noise", alpha_ar=1.0, input_noise=NOISE_PROBABILITY),
    ]
    if abs(alpha_paper - LIGHT_ALPHA) > 1e-9:
        arms.append(ArmSpec(name="dual_light", alpha_ar=LIGHT_ALPHA))
    explore = float(REGIMES[regime]["alpha_explore"])
    if exploratory and abs(alpha_paper - explore) > 1e-9:
        arms.append(ArmSpec(name="dual_mid", alpha_ar=explore))
    return arms


def _compare(
    by_arm: dict[str, dict[int, dict]], treatment: str, reference: str, why: str
) -> dict | None:
    """Paired treatment-minus-reference comparison on held-out AR CE."""
    treated, control = by_arm.get(treatment), by_arm.get(reference)
    if not treated or not control:
        return None
    seeds = sorted(set(treated) & set(control))
    if not seeds:
        return None
    deltas = [
        treated[s]["final_heldout_ar_ce"] - control[s]["final_heldout_ar_ce"]
        for s in seeds
    ]
    window_deltas = np.concatenate(
        [
            np.asarray(treated[s]["heldout_per_window_ce"])
            - np.asarray(control[s]["heldout_per_window_ce"])
            for s in seeds
        ]
    )
    stats = paired_bootstrap_ci(window_deltas, n_resamples=4000, seed=17)
    mean_delta = float(np.mean(deltas))
    return {
        "treatment": treatment,
        "reference": reference,
        "question": why,
        "seeds": seeds,
        "per_seed_delta_heldout_ce": [float(d) for d in deltas],
        "mean_delta_heldout_ce": mean_delta,
        "sign_agreement": (
            f"{sum(1 for d in deltas if d < 0)}/{len(deltas)} favour {treatment}"
        ),
        "all_seeds_favour_treatment": all(d < 0 for d in deltas),
        "material_by_margin": abs(mean_delta) >= MATERIAL_MARGIN,
        "window_level_bootstrap": {
            "note": (
                "window-level variance ONLY -- not a substitute for "
                "seed/data-order variance; the primary test is the sign test"
            ),
            "mean_delta": stats.mean_delta,
            "ci_low": stats.ci_low,
            "ci_high": stats.ci_high,
            "n_windows": stats.n_samples,
        },
        "per_seed_delta_memorization_gap": [
            float(
                treated[s]["final_memorization_gap"]
                - control[s]["final_memorization_gap"]
            )
            for s in seeds
        ],
    }


def _summarise(records: list[dict], regime: str) -> dict:
    by_arm: dict[str, dict[int, dict]] = {}
    for record in records:
        by_arm.setdefault(record["arm"], {})[record["seed"]] = record

    wanted = [
        ("dual_paper", "ar", "PRIMARY: does the dual objective beat pure AR?"),
        (
            "dual_paper",
            "ar_thin",
            "is the win the diffusion objective, or merely fewer AR updates "
            "on the same tokens? (optimization control)",
        ),
        (
            "dual_paper",
            "ar_noise",
            "is the win dual-specific, or would any cheap input-corruption "
            "regulariser do it? (regularisation control)",
        ),
        (
            "dual_light",
            "ar",
            "does the naive small-auxiliary-loss mix (alpha=63/64) work in "
            "the high-repetition regime?",
        ),
        ("dual_mid", "ar", "exploratory alpha=3/4 coverage"),
        ("ar_thin", "ar", "does simply seeing each token fewer times help?"),
        ("ar_noise", "ar", "does the cheap regulariser alone help?"),
    ]
    comparisons = [
        result
        for treatment, reference, why in wanted
        if (result := _compare(by_arm, treatment, reference, why)) is not None
    ]
    arm_means = {
        arm: {
            "mean_final_heldout_ar_ce": float(
                np.mean([r["final_heldout_ar_ce"] for r in per_seed.values()])
            ),
            "mean_final_memorization_gap": float(
                np.mean([r["final_memorization_gap"] for r in per_seed.values()])
            ),
            "mean_final_heldout_diffusion_ce": float(
                np.mean([r["final_heldout_diffusion_ce"] for r in per_seed.values()])
            ),
            "mean_tokens_per_sec": float(
                np.mean([r["tokens_per_sec"] for r in per_seed.values()])
            ),
        }
        for arm, per_seed in by_arm.items()
    }
    return {
        "regime": regime,
        "decision_rule": (
            "GO-forward iff dual_paper beats ar on ALL seeds with "
            f"|mean delta| >= {MATERIAL_MARGIN} nats, AND survives BOTH "
            "controls (ar_thin, ar_noise). A win over ar alone is reported "
            "as 'dual beats AR', not as dual-specific causality."
        ),
        "arm_means": arm_means,
        "comparisons": comparisons,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", choices=sorted(REGIMES), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument(
        "--exploratory",
        action="store_true",
        help="add the alpha=3/4 exploratory arm (council: optional coverage)",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA required (GPU tests are mandatory)", file=sys.stderr)
        return 2
    device = torch.device("cuda")

    cfg = RunConfig()
    if args.steps is not None:
        cfg = replace(cfg, steps=args.steps)

    repetitions = REGIMES[args.regime]["repetitions"]
    slice_tokens = slice_tokens_for(
        steps=cfg.steps,
        seqs_per_step=cfg.seqs_per_step,
        seq_len=cfg.seq_len,
        target_repetitions=repetitions,
    )
    train_corpus = TokenSlice(
        REPO / cfg.train_data,
        seq_len=cfg.seq_len,
        offset_tokens=cfg.train_offset_tokens,
        n_tokens=slice_tokens,
    )
    heldout_corpus = TokenSlice(
        REPO / cfg.heldout_data,
        seq_len=cfg.seq_len,
        offset_tokens=cfg.heldout_offset_tokens,
        n_tokens=cfg.heldout_tokens,
    )
    heldout_starts = fixed_eval_windows(heldout_corpus, cfg.eval_windows, seed=4242)
    probe_starts = fixed_eval_windows(train_corpus, cfg.eval_windows, seed=4243)

    suffix = f"_{args.tag}" if args.tag else ""
    jsonl_path = RESULTS / f"{args.regime}{suffix}.jsonl"
    summary_path = RESULTS / f"{args.regime}{suffix}_summary.json"
    RESULTS.mkdir(parents=True, exist_ok=True)

    print(
        f"regime={args.regime} target_repetitions={repetitions} "
        f"slice_tokens={train_corpus.n_tokens:,} windows={train_corpus.n_windows:,} "
        f"steps={cfg.steps} tokens/step={cfg.tokens_per_step:,} "
        f"total_tokens={cfg.steps * cfg.tokens_per_step:,}",
        flush=True,
    )

    records: list[dict] = []
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for spec in _arms(args.regime, exploratory=args.exploratory):
            for seed in args.seeds:
                print(
                    f"== {spec.name} (alpha_AR={spec.alpha_ar:.4f}, "
                    f"skip_non_ar={spec.skip_non_ar}, noise={spec.input_noise}) "
                    f"seed={seed}",
                    flush=True,
                )
                record = train_arm(
                    cfg=cfg,
                    spec=spec,
                    seed=seed,
                    train_corpus=train_corpus,
                    heldout_corpus=heldout_corpus,
                    heldout_starts=heldout_starts,
                    train_probe_starts=probe_starts,
                    device=device,
                )
                record["regime"] = args.regime
                record["target_repetitions"] = repetitions
                records.append(record)
                handle.write(json.dumps(record) + "\n")
                handle.flush()

    summary = _summarise(records, args.regime)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
