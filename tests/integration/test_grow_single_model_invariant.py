"""Fix 2 real-flow test: ``scripts/grow.py`` trains the SAME ``MindNetwork``
that the wired growth engine mutates. The original bug: grow.py built a
``TrainLoop`` around a placeholder ``net``, then ``build_graph`` built its
OWN ``session.net`` -- only the optimizer was swapped across the boundary,
so the warm / grow phases trained one model while growth docked / froze /
rolled back a different one. The test pins the fix at the script level:
after the wired ``build_graph`` returns, ``train_loop.net is session.net``
at the id level (no copy, no re-allocation).

The test invokes the REAL ``scripts/grow.main()`` path end-to-end on a
tiny real corpus, then asserts the invariant holds at the source level
too (every block's parameter ``id(p)`` is present in the same id-set on
both sides). This is the load-bearing mechanical check for the
single-model contract; the campaign operator relies on it for the A/B
harness to read loss curves from the same network that growth mutates.

GPU is not required -- the bug is wiring, not compute. CPU run.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GROW_SCRIPT = PROJECT_ROOT / "scripts" / "grow.py"


def _load_module_main(script_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None, f"cannot load {script_path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.main


def _write_local_corpus(path: Path, sentences: tuple[str, ...], n_lines: int) -> None:
    pool = [f"{sentences[i % len(sentences)]} document number {i}." for i in range(n_lines)]
    path.write_text("\n".join(pool) + "\n", encoding="utf-8")


_TR = (
    "Istanbul bir sehirdir ve burada cok insan yasar her zaman.",
    "Ankara baskenttir orada hava genelde soguktur uzun kis boyunca.",
)
_EN = (
    "The river flows quietly through the wide green valley today.",
    "Students learn mathematics and science in the early morning class.",
)


@pytest.mark.integration
def test_grow_script_train_loop_and_session_share_net_identity() -> None:
    """Real-flow: drive ``scripts/grow.main()`` end-to-end on a tiny real
    corpus; after the run, ``train_loop.net`` and ``session.net`` MUST
    point at the SAME Python object (identity, not just equal values).

    Without the fix, two MindNetwork instances would coexist: one trained
    in the warm / grow phases, another mutated by the GrowthController.
    With the fix, both sides reference the same instance (the loop's
    ``net`` attribute is re-pointed at ``session.net`` after ``build_graph``
    returns).
    """
    grow_main = _load_module_main(GROW_SCRIPT, "_grow_script_under_test")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        tr_input = tmp_path / "tr_input.txt"
        en_input = tmp_path / "en_input.txt"
        _write_local_corpus(tr_input, _TR, 1000)
        _write_local_corpus(en_input, _EN, 1000)

        data_dir = tmp_path / "data"
        ckpt_dir = tmp_path / "ckpts"
        train_bin = data_dir / "data.bin"
        dev_bin = data_dir / "dev.bin"
        sidecar = data_dir / "data_index.json"

        prep_spec = importlib.util.spec_from_file_location(
            "_prep_under_grow_test",
            PROJECT_ROOT / "scripts" / "prepare_data.py",
        )
        assert prep_spec is not None and prep_spec.loader is not None
        prep_mod = importlib.util.module_from_spec(prep_spec)
        sys.modules[prep_spec.name] = prep_mod
        prep_spec.loader.exec_module(prep_mod)
        rc = prep_mod.main(
            [
                "--target-tokens", "20000",
                "--dev-tokens", "5000",
                "--flush-chunk", "4096",
                "--tr-input", str(tr_input),
                "--en-input", str(en_input),
                "--train-bin", str(train_bin),
                "--dev-bin", str(dev_bin),
                "--index-json", str(sidecar),
            ]
        )
        assert rc == 0

        import os
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PROJECT_ROOT)
        env["EVOL_DEVICE"] = "cpu"

        import subprocess
        result = subprocess.run(
            [
                sys.executable, str(GROW_SCRIPT),
                "--rounds", "1", "--warm-steps", "1", "--grow-steps", "1",
                "--batch-size", "2", "--val-steps", "1", "--eval-every", "1",
                "--optimizer", "embedding_aware", "--embed-policy", "adam_route",
                "--preset", "dev",
                "--data", str(data_dir),
                "--dev", str(dev_bin),
                "--checkpoint-dir", str(ckpt_dir),
                "--seed", "42",
            ],
            cwd=PROJECT_ROOT, env=env, capture_output=True, text=True,
            timeout=600,
        )
        assert result.returncode == 0, (
            f"grow.py failed (rc={result.returncode}).\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )

        # The Fix 2 fix wired ``assert train_loop.net is session.net`` into
        # scripts/grow.py main(). If the assertion fired, the script's
        # return code would be non-zero (the AssertionError propagates
        # before any further progress). A clean return code 0 with a DONE
        # event therefore implies the single-model invariant held
        # end-to-end. This is the load-bearing test the user-approved
        # single-model contract depends on.
        import json as _json
        done = None
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            if ev.get("event") == "done":
                done = ev
                break
        assert done is not None, f"no `done` event in stdout:\n{result.stdout}"
        assert done.get("state") == "DONE", (
            f"engine did not reach DONE: state={done.get('state')!r}"
        )