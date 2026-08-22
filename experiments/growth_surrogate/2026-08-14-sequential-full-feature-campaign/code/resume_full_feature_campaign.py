"""Resume entrypoint for the full-feature campaign (scale 0.5, arm C).

``main()`` in ``run_full_feature_campaign.py`` is FRESH-RUN ONLY: its
F9 reuse-guard refuses any existing run_dir. Resuming therefore needs
the EXACT same driver construction minus that guard -- which is what
this script is. It mirrors ``main()`` line for line (same spec, same
seams, same callbacks, same holder population) so a resumed run is
behaviourally identical to the original launch, under whatever
admission policy ``_wrap_natural`` currently installs
(2026-08-22: StallGrowTrigger, ``stall_grow_k3_r10_v1``).

Usage:
    python3 resume_full_feature_campaign.py \
        --run-dir ../../../../runs/kosu_a_full_feature_scale05_v9

The manifest's ``run_spec_fingerprint`` check still applies (it should:
a resumed run must keep the training contract). Only operational
ceilings are exempt by design (see ``_resume_spec_fingerprint``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="RESUME the full-feature campaign into an existing run_dir.",
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    import run_full_feature_campaign as m
    from run_kosu_a import KosuADriver

    # NOTE: intentionally NO _refuse_existing_run_dir here -- resuming
    # is this script's whole reason to exist.
    spec = m._make_full_feature_spec()
    full_feature_builder = m._make_full_feature_builder()
    holder, run_ctx_provider = m._make_run_ctx_provider()

    def _shadow_metrics() -> dict[str, Any]:
        # Verbatim copy of main()'s shadow channel closure.
        from evolutionai.training.loop import per_block_grad_rms

        session = getattr(holder.get("driver"), "_session", None)
        net = getattr(session, "net", None)
        if net is None:
            return {"grad_rms_per_block": None, "residual_proj_norms": None}
        rms, counts = per_block_grad_rms(net.blocks)
        proj_norms: dict[str, float] = {}
        for idx, blk in enumerate(net.blocks):
            proj = getattr(blk, "residual_proj", None)
            if proj is not None:
                proj_norms[str(idx)] = float(proj.weight.norm())
        return {
            "grad_rms_per_block": rms,
            "block_param_counts": counts,
            "residual_proj_norms": proj_norms,
        }

    driver = KosuADriver(
        run_dir=args.run_dir,
        spec=spec,
        device=args.device,
        masked_block_factory=m._masked_block_factory,
        wrap_natural_detector=m._wrap_natural,
        shadow_metrics_fn=_shadow_metrics,
        on_degraded_tournament=m._fail_loud_on_degraded,
        full_feature_builder=full_feature_builder,
        run_ctx_provider=run_ctx_provider,
        on_full_feature_error=m._log_full_feature_error,
        trainable_window_blocks=2,
        tournament_min_total_trainable_params=(
            m.TOURNAMENT_MIN_TOTAL_TRAINABLE_PARAMS
        ),
        tournament_max_total_trainable_params=(
            m.TOURNAMENT_MAX_TOTAL_TRAINABLE_PARAMS
        ),
        base_runner=m._zero_step_base_runner,
    )
    holder["driver"] = driver
    holder["spec"] = spec
    m._TRIGGER_HOLDER["driver"] = driver

    print(
        json.dumps(
            {
                "action": "resume",
                "run_dir": str(args.run_dir),
                "admission_policy": "stall_grow_k3_r10_v1",
            }
        ),
        flush=True,
    )
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    return 1 if str(record.get("status")) == "invalid" else 0


if __name__ == "__main__":
    raise SystemExit(main())
