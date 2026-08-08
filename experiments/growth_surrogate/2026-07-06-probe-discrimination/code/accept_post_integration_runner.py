"""CPU contract acceptance for the post-integration runner's pure edges."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import post_integration_runner as PIR  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="accept-post-integration-") as tmp:
        root = Path(tmp)
        source = root / "source.jsonl"
        source.write_text(json.dumps({
            "candidate_id": "candidate-1", "N": 1000,
            "hard_broken": True, "quarantined": False,
        }) + "\n", encoding="utf-8")
        out = root / "out.jsonl"
        # Planning is read-only and must not create an outcome for a missing
        # protocol; this guard verifies the explicit CLI shape is not bypassed.
        assert PIR._existing_ids(
            out, protocol_hash="a" * 64, scale_path_id="scale_1"
        ) == set()
        row = json.loads(source.read_text(encoding="utf-8"))
        assert PIR.split_for_candidate(row["candidate_id"]) in {
            "train", "calibration", "holdout",
        }

        selected = PIR._select_source_rows([
            {"candidate_id": "candidate-1", "N": 125},
            {"candidate_id": "candidate-1", "N": 400},
            {"candidate_id": "candidate-1", "N": 3000},
            {"candidate_id": "candidate-2", "N": 400},
            {"candidate_id": "candidate-3", "N": 125},
        ], min_horizon=400)
        assert set(selected) == {"candidate-1", "candidate-2"}
        assert selected["candidate-1"]["N"] == 3000
    print("accept_post_integration_runner: GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
