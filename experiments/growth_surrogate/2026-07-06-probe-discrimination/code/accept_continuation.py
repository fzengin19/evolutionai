"""CPU acceptance for outcome-blind N1000 -> N3000 cohort selection."""
from __future__ import annotations

import sys
from pathlib import Path
import json
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_schema as CS  # noqa: E402
from continuation import select_continuation_cohort  # noqa: E402
import continuation_runner  # noqa: E402
from resumable_probe_checkpoint import save_resumable_checkpoint  # noqa: E402


def _row(cid: str, quality: float, *, broken: bool = False) -> dict:
    return {
        "candidate_id": cid,
        "N": 1000,
        "objective_broken": broken,
        "probe": {"probe_status": "completed"},
        "features": {"loss_drop_vs_base_last_window": quality},
        # This field is deliberately changed between two selections. It is a
        # post-integration outcome and must not influence membership.
        "post_integration": {"utility_quality_delta": quality * 100.0},
    }


def main() -> int:
    rows = [_row(f"c{i:02d}", (-0.20 + i * 0.02)) for i in range(20)]
    rows.append(_row("broken", 99.0, broken=True))
    selected = select_continuation_cohort(rows, fraction=0.5, seed=17)
    changed = [dict(row, post_integration={"utility_quality_delta": -999.0}) for row in rows]
    selected_changed = select_continuation_cohort(changed, fraction=0.5, seed=17)

    assert [item.candidate_id for item in selected] == [
        item.candidate_id for item in selected_changed
    ]
    assert len(selected) == 10
    assert all(item.inclusion_probability > 0.0 for item in selected)
    assert len({item.stratum for item in selected}) >= 3
    assert all(item.candidate_id != "broken" for item in selected)
    assert all(item.horizon == 3000 for item in selected)
    assert CS.stage_for_n(3000) is CS.ObservationStage.AFTER_N3000
    assert CS.stage_for_n(10000) is CS.ObservationStage.POST_INTEGRATION

    # MemmapCorpus is stateless: TrainLoop's RNG fully determines its batches,
    # so sampler_state=None is valid as long as the loop RNG is present.
    with tempfile.TemporaryDirectory(prefix="accept-stateless-checkpoint-") as tmp:
        root = Path(tmp)
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loop_rng_state = np.random.default_rng(17).bit_generator.state
        stateless = root / "stateless.pt"
        save_resumable_checkpoint(
            stateless,
            model=model,
            optimizer=optimizer,
            sampler=object(),
            loop_rng_state=loop_rng_state,
            step=1_000,
            metadata={"candidate_id": "stateless"},
        )
        assert continuation_runner._is_resumable(stateless)

        missing_loop_rng = root / "missing_loop_rng.pt"
        save_resumable_checkpoint(
            missing_loop_rng,
            model=model,
            optimizer=optimizer,
            sampler=object(),
            loop_rng_state=None,
            step=1_000,
            metadata={"candidate_id": "missing-loop-rng"},
        )
        assert not continuation_runner._is_resumable(missing_loop_rng)

    # The historical N1000 dataset contains legacy checkpoints that only
    # have model weights.  The runner must refuse those rows instead of
    # silently restarting them and labelling the result as N3000.
    with tempfile.TemporaryDirectory(prefix="accept-continuation-") as tmp:
        root = Path(tmp)
        source = root / "source.jsonl"
        output = root / "continuation.jsonl"
        manifest = root / "manifest.json"
        legacy = dict(rows[0])
        legacy["probe"] = {
            "probe_status": "completed",
            "checkpoint_path": str(root / "legacy.pt"),
        }
        source.write_text(json.dumps(legacy) + "\n", encoding="utf-8")
        continuation_runner.run(
            input_dataset=source,
            output_dataset=output,
            manifest_path=manifest,
            fraction=1.0,
            seed=17,
            scale=1,
            execute=False,
        )
        saved_manifest = json.loads(manifest.read_text(encoding="utf-8"))
        assert saved_manifest["written_rows"] == 0
        assert saved_manifest["statuses"]["c00"] == "not_resumable_legacy_or_missing"
        assert not output.exists()

    print("accept_continuation: GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
