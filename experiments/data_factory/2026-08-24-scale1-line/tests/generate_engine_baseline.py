"""Record the PRE-CHANGE loss curves the engine window is judged against.

Protocol phase A-2. Run this ONCE, before `evolutionai/` is touched, and
commit the result. Then make the engine change and run the test suite: if the
curves moved, the change is not observation-only and is reverted.

Run from the repository root, in the GPU environment:

    ~/.evoenv/bin/micromamba run -r ~/.evoenv/root -n evoenv python \
        experiments/data_factory/2026-08-24-scale1-line/tests/generate_engine_baseline.py

It REFUSES to overwrite an existing baseline. Re-baselining after a change is
exactly the failure this gate exists to prevent, so it cannot be done by
accident -- delete the file deliberately if the segments themselves are ever
redefined, and say so in the protocol when you do.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))

import engine_segment_matrix as matrix  # noqa: E402

BASELINE = HERE / "frozen_expectations" / "engine_loss_curves.json"


def main() -> int:
    if BASELINE.exists():
        print(f"REFUSING: {BASELINE} already exists.")
        print("A baseline is recorded once, before the engine change. Re-recording")
        print("it afterwards would make the gate assert that a change equals itself.")
        return 1
    if not matrix.corpus_available():
        print(f"the real token corpus is not present at {matrix.DEV_TOKENS}")
        return 1

    import torch

    if not torch.cuda.is_available():
        print("protocol H13: this baseline is recorded on the real device only")
        return 1

    curves = matrix.run_all()
    payload = {
        "recorded_on": "2026-08-26",
        "recorded_before": "the protocol section 2.5 engine window (phase A-2)",
        "steps": matrix.STEPS,
        "seed": matrix.SEED,
        "curves": curves,
    }
    BASELINE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {BASELINE}")
    for name, curve in curves.items():
        print(f"  {name}: {curve[0]} ... {curve[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
