"""Integration test for scripts/train.py — real end-to-end on a tiny corpus.

Drives the ACTUAL ``train.main()`` path against data tokenized from
local text via ``scripts/prepare_data.py`` (the project's real data
pipeline, NOT a synthetic random-token corpus). Asserts:

  * ``prepare_data.main`` produces ``data.bin`` + ``dev.bin`` + sidecar
    from a few ten-thousand offline tokens;
  * ``train.main`` exits 0 and emits a JSON ``done`` event on stdout;
  * the val-loss at the END of the run is strictly LOWER than at the
    START (the model actually learns on a few hundred optimizer steps).

The test is GPU-first: it skips on a CUDA-less host because the real
campaigns are GPU-only and the ``val_first > val_last`` invariant is
trivially satisfiable on CPU noise.

Run as part of the integration suite::

    PYTHONPATH=. python3 -m pytest tests/integration/test_train_script.py -xvs
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train.py"
PREPARE_SCRIPT = PROJECT_ROOT / "scripts" / "prepare_data.py"

SMALL_TARGET_TOKENS = 30_000
SMALL_DEV_TOKENS = 10_000
LINES_PER_LANG = 2_000
TRAIN_STEPS = 200

_TR_SENTENCES = (
    "Istanbul bir sehirdir ve burada cok insan yasar her zaman.",
    "Ankara baskenttir orada hava genelde soguktur uzun kis boyunca.",
    "Deniz kenarinda yuruyus yapmak insana huzur verir o an.",
    "Kitap okumak bilgiyi artirir ve hayal gucunu genisletir epey.",
)
_EN_SENTENCES = (
    "The river flows quietly through the wide green valley today.",
    "Students learn mathematics and science in the early morning class.",
    "A small bird sang sweetly on the old wooden fence outside.",
    "Reading many books expands knowledge and strengthens the mind well.",
)


def _write_local_corpus(path: Path, sentences: tuple[str, ...], n_lines: int) -> None:
    """Write ``n_lines`` documents (one per line) from a cycling sentence pool."""
    pool = [f"{sentences[i % len(sentences)]} document number {i}." for i in range(n_lines)]
    path.write_text("\n".join(pool) + "\n", encoding="utf-8")


def _load_module_main(script_path: Path, module_name: str):
    """Import a ``scripts/*.py`` file as a module and return its ``main``."""
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None, f"cannot load {script_path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.main


def _has_cuda() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


@pytest.mark.integration
def test_train_script_real_flow_end_to_end(tmp_path: Path) -> None:
    """train.py trains on a real tokenized corpus and val-loss decreases."""
    if not _has_cuda():
        pytest.skip("CUDA not available; train-script real-flow is GPU-first")

    prep_main = _load_module_main(PREPARE_SCRIPT, "_prepare_data_under_train_test")

    tr_input = tmp_path / "tr_input.txt"
    en_input = tmp_path / "en_input.txt"
    _write_local_corpus(tr_input, _TR_SENTENCES, LINES_PER_LANG)
    _write_local_corpus(en_input, _EN_SENTENCES, LINES_PER_LANG)

    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"
    train_bin = data_dir / "data.bin"
    dev_bin = data_dir / "dev.bin"
    sidecar = data_dir / "data_index.json"

    rc = prep_main(
        [
            "--target-tokens",
            str(SMALL_TARGET_TOKENS),
            "--dev-tokens",
            str(SMALL_DEV_TOKENS),
            "--flush-chunk",
            "4096",
            "--tr-input",
            str(tr_input),
            "--en-input",
            str(en_input),
            "--train-bin",
            str(train_bin),
            "--dev-bin",
            str(dev_bin),
            "--index-json",
            str(sidecar),
        ]
    )
    assert rc == 0, f"prepare_data.main returned {rc}"
    assert train_bin.exists() and dev_bin.exists() and sidecar.exists(), (
        f"missing artifacts after prepare: train={train_bin.exists()} "
        f"dev={dev_bin.exists()} sidecar={sidecar.exists()}"
    )

    env = {
        "PATH": "/usr/bin:/usr/local/bin:/bin",
        "PYTHONPATH": str(PROJECT_ROOT),
        "HOME": str(Path.home()),
    }

    result = subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--steps",
            str(TRAIN_STEPS),
            "--batch-size",
            "2",
            "--eval-every",
            "40",
            "--preset",
            "dev",
            "--data-dir",
            str(data_dir),
            "--ckpt-dir",
            str(ckpt_dir),
            "--seed",
            "42",
        ],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, (
        f"train.py failed (rc={result.returncode}).\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    done_event = None
    val_events = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("event") == "done":
            done_event = ev
        elif ev.get("event") == "val":
            val_events.append(ev)

    assert done_event is not None, (
        f"no `done` event in stdout; got:\n{result.stdout}"
    )
    val_first = done_event.get("val_first")
    val_last = done_event.get("val_last")
    assert val_first is not None and val_last is not None, (
        f"val_first/val_last missing in done event: {done_event}"
    )
    val_first = float(val_first)
    val_last = float(val_last)
    val_evals_count = int(done_event.get("val_evals", 0))
    assert val_evals_count >= 2, (
        f"expected >=2 val evals, got {val_evals_count}; events={val_events}"
    )
    assert val_last < val_first, (
        f"val-loss did NOT decrease: val_first={val_first} val_last={val_last} "
        f"events={val_events}"
    )

    closing_ckpt = ckpt_dir / "ckpt.pt"
    assert closing_ckpt.exists(), (
        f"closing checkpoint missing at {closing_ckpt}; ckpt_dir contents: "
        f"{sorted(p.name for p in ckpt_dir.iterdir()) if ckpt_dir.exists() else 'absent'}"
    )

    print(
        f"\n[test_train_script_real_flow_end_to_end] "
        f"val_first={val_first:.4f} val_last={val_last:.4f} "
        f"val_evals={val_evals_count} steps_used={done_event.get('steps_used')} "
        f"elapsed_sec={done_event.get('elapsed_sec'):.2f}"
    )

@pytest.mark.integration
def test_deleted_vram_flags_are_unknown() -> None:
    """Autofit plan FA-2: train.py is the FIXED-PLAN dev entrypoint --
    the old ``--fill-vram`` / ``--target-vram-gb`` knobs are DELETED and
    must be rejected as unknown flags (never silently ignored)."""
    train_main_module = _load_module_main(TRAIN_SCRIPT, "_script_train_flags")
    parse_args = sys.modules["_script_train_flags"].parse_args
    for forbidden in (["--fill-vram"], ["--target-vram-gb", "10"]):
        with pytest.raises(SystemExit):
            parse_args([*forbidden])
    args = parse_args(["--batch-size", "3"])
    assert args.batch_size == 3  # plain meaning, no reinterpretation
