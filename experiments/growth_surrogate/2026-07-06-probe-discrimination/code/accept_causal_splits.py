"""CPU acceptance for outcome-blind permanent split assignment."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from causal_splits import (  # noqa: E402
    SPLITS,
    split_for_candidate,
    split_manifest_hash,
    split_manifest_payload,
)


def main() -> int:
    ids = [f"candidate-{i}" for i in range(1000)]
    assignments = [split_for_candidate(value) for value in ids]
    assert set(assignments) == set(SPLITS)
    assert assignments == [split_for_candidate(value) for value in ids]
    counts = {name: assignments.count(name) for name in SPLITS}
    assert all(0 < count < len(ids) for count in counts.values())
    assert len(split_manifest_hash()) == 64
    assert split_manifest_payload()["fractions"] == {
        "train": 0.70, "calibration": 0.15, "holdout": 0.15,
    }
    print("accept_causal_splits: GREEN", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
