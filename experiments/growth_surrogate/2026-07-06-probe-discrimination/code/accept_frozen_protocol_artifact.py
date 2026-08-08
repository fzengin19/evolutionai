"""Acceptance for the checked-in Scale-1 frozen protocol artifact."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

from causal_protocol import validate_frozen_manifest  # noqa: E402
from freeze_scale1_protocol import build_protocol  # noqa: E402


def main() -> int:
    checkpoint = REPO / "runs/base/scale_1/checkpoints/ckpt_step_0000007914.pt"
    artifact = (
        HERE.parent
        / "results/scale_1/probe_campaign_20260717/paired_outcomes/protocol.json"
    )
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert validate_frozen_manifest(payload) == (True, "ok")
    rebuilt = build_protocol(base_checkpoint=checkpoint, scale_path_id="scale_1")
    assert rebuilt == payload
    print("accept_frozen_protocol_artifact: GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
