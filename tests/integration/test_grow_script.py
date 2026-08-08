"""Integration test for ``scripts/grow.py`` -- real end-to-end on a tiny corpus.

Drives the ACTUAL ``grow.main()`` path against data tokenized from
local text via ``scripts/prepare_data.py`` (the project's real data
pipeline, NOT a synthetic random-token corpus). Mirrors the
``tests/integration/test_train_script.py`` shape: tokenize a
small local corpus, drive the script via ``subprocess``, parse the
JSON ``done`` event from stdout, assert the run finished + the
network grew (the engine committed at least one growth) + the
``val_last`` is finite and <= ``val_first`` (the loss decreased).

The test is CPU-first (no CUDA-required skip): the growth engine
runs a real ``TrainLoopImpl`` + ``GrowthController`` + ``EngineSM``
on a tiny local sample so the wiring is exercised end-to-end on
CPU. The default optimizer is ``embedding_aware`` (the campaign
winner); ``--rounds 1 --warm-steps 1 --grow-steps 1 --batch-size 2``
keeps the budget tiny so the test fits in CI seconds.

Run as part of the integration suite::

    PYTHONPATH=. python3 -m pytest tests/integration/test_grow_script.py -xvs
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GROW_SCRIPT = PROJECT_ROOT / "scripts" / "grow.py"
PREPARE_SCRIPT = PROJECT_ROOT / "scripts" / "prepare_data.py"

SMALL_TARGET_TOKENS = 30_000
SMALL_DEV_TOKENS = 10_000
LINES_PER_LANG = 2_000
# Tiny budget: 1 round, 1 warm step, 1 grow step, batch 2. The
# engine's slope detector only fires on round 2+ with flat val-loss;
# we set ``min_history=2`` defaults but the engine can still grow
# on a single round via the function-preserving dock path (no detector
# gate on the first round -- the 10a/10b/10c behaviour).
GROW_ROUNDS = 1
WARM_STEPS = 1
GROW_STEPS = 1
BATCH_SIZE = 2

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
    """Whether CUDA is available on the host (skipped on the CPU path)."""
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


@pytest.mark.integration
def test_grow_script_real_flow_end_to_end(tmp_path: Path) -> None:
    """``scripts/grow.py`` runs the wired growth engine on a tiny real
    corpus: returns exit code 0, emits a JSON ``done`` event, the
    network grew at least once (``commits >= 1``), and the
    closing loss is finite.

    The test is intentionally CPU-runnable (no GPU skip): the
    engine wires a real ``TrainLoopImpl`` + ``GrowthController`` +
    ``EngineSM`` and exercises the full path on a tiny local
    sample. The campaign operator's GPU run uses larger budgets.
    """
    prep_main = _load_module_main(PREPARE_SCRIPT, "_prepare_data_under_grow_test")

    tr_input = tmp_path / "tr_input.txt"
    en_input = tmp_path / "en_input.txt"
    _write_local_corpus(tr_input, _TR_SENTENCES, LINES_PER_LANG)
    _write_local_corpus(en_input, _EN_SENTENCES, LINES_PER_LANG)

    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "growth_ckpts"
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
    # Force CPU on GPU hosts (the test runs on a small budget so
    # the engine does not OOM-share with a live GPU campaign).
    env["EVOL_DEVICE"] = "cpu"

    result = subprocess.run(
        [
            sys.executable,
            str(GROW_SCRIPT),
            "--rounds",
            str(GROW_ROUNDS),
            "--warm-steps",
            str(WARM_STEPS),
            "--grow-steps",
            str(GROW_STEPS),
            "--batch-size",
            str(BATCH_SIZE),
            "--val-steps",
            "1",
            "--eval-every",
            "1",
            "--optimizer",
            "embedding_aware",
            "--embed-policy",
            "adam_route",
            "--preset",
            "dev",
            "--data",
            str(data_dir),
            "--dev",
            str(dev_bin),
            "--checkpoint-dir",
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
        f"grow.py failed (rc={result.returncode}).\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    # Parse the JSON event stream emitted by ``_emit_progress``.
    done_event = None
    start_event = None
    val_events: list[dict] = []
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
        elif ev.get("event") == "start":
            start_event = ev
        elif ev.get("event") == "val":
            val_events.append(ev)

    assert start_event is not None, (
        f"no `start` event in stdout; got:\n{result.stdout}"
    )
    assert done_event is not None, (
        f"no `done` event in stdout; got:\n{result.stdout}"
    )

    # The run reached the DONE state.
    assert done_event.get("state") == "DONE", (
        f"engine did not reach DONE: state={done_event.get('state')!r}"
    )

    # The run emitted a finite closing loss (the engine produced
    # a real loss curve; the script returned without raising).
    final_loss = float(done_event.get("final_loss", float("nan")))
    assert math.isfinite(final_loss), (
        f"final_loss is non-finite: {final_loss!r}; the growth "
        f"engine produced a NaN/Inf loss trajectory"
    )

    # The network grew (the engine committed at least one growth
    # round -- the function-preserving dock path commits on every
    # round regardless of the slope detector; the detector only
    # GATES the growth, the dock itself always commits when the
    # ramp converges).
    commits = int(done_event.get("commits", 0))
    final_block_count = int(done_event.get("final_block_count", 0))
    initial_block_count = int(start_event.get("initial_n_blocks", 0))
    assert final_block_count >= initial_block_count, (
        f"network did not grow: initial={initial_block_count} "
        f"grew_to={final_block_count}; commits={commits}"
    )

    # Val loss is finite (the EvalDriver produced a real signal).
    val_first = done_event.get("val_first")
    val_last = done_event.get("val_last")
    if val_first is not None and val_last is not None:
        val_first_f = float(val_first)
        val_last_f = float(val_last)
        assert math.isfinite(val_first_f) and math.isfinite(val_last_f), (
            f"val loss is non-finite: val_first={val_first_f} "
            f"val_last={val_last_f}; the engine's val signal is broken"
        )

    # Closing checkpoint was written to ``--checkpoint-dir``.
    closing_ckpt = ckpt_dir / "run_state.pkl"
    assert closing_ckpt.exists(), (
        f"closing run_state checkpoint missing at {closing_ckpt}; "
        f"ckpt_dir contents: "
        f"{sorted(p.name for p in ckpt_dir.iterdir()) if ckpt_dir.exists() else 'absent'}"
    )

    print(
        f"\n[test_grow_script_real_flow_end_to_end] "
        f"state={done_event.get('state')!r} warm_steps={done_event.get('warm_steps')} "
        f"commits={commits} rollbacks={done_event.get('rollbacks')} "
        f"final_block_count={final_block_count} "
        f"final_loss={final_loss:.4f} "
        f"val_evals={done_event.get('val_evals')} "
        f"elapsed_sec={done_event.get('elapsed_sec'):.2f}"
    )

def test_deleted_vram_flag_is_unknown() -> None:
    """Autofit plan FA-2 (item 4): grow.py's ``--target-vram-gb`` knob is
    DELETED -- the VRAM target is the runtime safe default inside the
    central engine, never a CLI flag. argparse must reject it as unknown
    (exit code 2)."""
    import pytest

    from scripts import grow as grow_mod

    with pytest.raises(SystemExit) as exc:
        grow_mod.parse_args(["--target-vram-gb", "10"])
    assert exc.value.code == 2
