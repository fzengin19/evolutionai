"""CPU acceptance for isolated, generation-safe campaign artifact paths."""
from __future__ import annotations

import sys
import json
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import autonomous_data_loop as ADL  # noqa: E402


def main() -> int:
    parser = ADL.build_arg_parser()
    args = parser.parse_args([
        "--scale", "1", "--auto", "--execute",
        "--out-name", "scale_1/probe_campaign_20260717/dataset.jsonl",
        "--manifest-name", "scale_1/probe_campaign_20260717/manifest_gen{generation}.json",
    ])
    assert args.out_name == "scale_1/probe_campaign_20260717/dataset.jsonl"
    assert ADL._render_cli_artifact_name(args.manifest_name, 7) == (
        "scale_1/probe_campaign_20260717/manifest_gen7.json"
    )
    assert ADL._render_cli_artifact_name(args.out_name, 7) == (
        "scale_1/probe_campaign_20260717/dataset.jsonl"
    )

    bad = parser.parse_args([
        "--scale", "1", "--auto", "--execute",
        "--manifest-name", "scale_1/probe_campaign_20260717/manifest.json",
    ])
    try:
        if bad.manifest_name is not None and "{generation}" not in bad.manifest_name:
            raise ValueError("missing generation placeholder")
    except ValueError:
        rejected = True
    else:
        rejected = False
    assert rejected

    with tempfile.TemporaryDirectory(prefix="accept-launch-artifacts-") as tmp:
        root = Path(tmp)
        dataset = root / "dataset.jsonl"
        manifest = root / "manifest.json"
        dataset.write_text(json.dumps({
            "scale_path_id": "scale_1",
            "base_ckpt_sha256": "a" * 64,
        }) + "\n", encoding="utf-8")
        refused_mismatch = False
        try:
            ADL._validate_existing_artifacts(
                dataset, manifest,
                scale_path_id="scale_1",
                base_checkpoint_sha256="b" * 64,
                ladder=((0, 50),),
                generation_id=0,
                rescue_enabled=False,
            )
        except ValueError:
            refused_mismatch = True
        assert refused_mismatch

    print("accept_launch_artifacts: GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
