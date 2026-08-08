"""Acceptance for manifest-vs-dataset crash-window validation."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import autonomous_data_loop as ADL  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="accept-generation-guard-") as tmp:
        root = Path(tmp)
        manifest = root / "manifest.json"
        dataset = root / "dataset.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "generation_id": 7,
                    "stopped_early": False,
                    "ladder": [[0, 50], [1, 125]],
                    "rows_per_tier": {"0": 1, "1": 1},
                }
            ),
            encoding="utf-8",
        )
        dataset.write_text(
            json.dumps(
                {
                    "generation_id": 7,
                    "tier": 0,
                    "N": 50,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        assert not ADL._generation_complete(manifest, dataset)
        with dataset.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "generation_id": 7,
                        "tier": 1,
                        "N": 125,
                    }
                )
                + "\n"
            )
        assert ADL._generation_complete(manifest, dataset)

    # Generator-version guard: a PARTIAL generation minted by an older
    # generator must never be continued (a remint under the live pool would
    # produce a different candidate set); it is sealed stopped_early with the
    # ACTUAL counts instead. Matching versions and empty generations pass.
    import random_legos as RL

    with tempfile.TemporaryDirectory(prefix="accept-generation-guard-") as tmp:
        root = Path(tmp)
        manifest = root / "manifest.json"
        dataset = root / "dataset.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "generation_id": 9,
                    "stopped_early": False,
                    "ladder": [[0, 50], [1, 125]],
                    "rows_per_tier": {"0": 2},
                }
            ),
            encoding="utf-8",
        )
        stale_row = {
            "generation_id": 9,
            "tier": 0,
            "N": 50,
            "generator_metadata": {"generator_version": "0-stale"},
        }
        live_row = {
            "generation_id": 9,
            "tier": 0,
            "N": 50,
            "generator_metadata": {"generator_version": str(RL.GENERATOR_VERSION)},
        }
        dataset.write_text(
            json.dumps(stale_row) + "\n" + json.dumps(stale_row) + "\n",
            encoding="utf-8",
        )
        assert ADL._generation_version_mismatch(dataset, 9) == "0-stale"
        assert ADL._generation_version_mismatch(dataset, 8) is None  # empty gen
        ADL._seal_stale_generation(manifest, dataset, 9, "0-stale")
        sealed = json.loads(manifest.read_text(encoding="utf-8"))
        assert sealed["stopped_early"] is True
        assert sealed["total_rows"] == 2
        assert sealed["rows_per_tier"] == {"0": 2}
        assert "generator version changed" in sealed["seal_reason"]
        assert not ADL._generation_complete(manifest, dataset)  # honest stop

        dataset.write_text(json.dumps(live_row) + "\n", encoding="utf-8")
        assert ADL._generation_version_mismatch(dataset, 9) is None  # live rows pass
    print("accept_generation_resume_guard: GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
