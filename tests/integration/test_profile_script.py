"""End-to-end integration test for scripts/run_profile.py.

Runs the script as a subprocess and asserts:
  * exit code is 0,
  * stdout contains the hotspot table headers and at least one
    label per stage (forward, loss, backward, optimizer_step),
  * stdout contains a non-empty ``torch.cuda.max_memory_allocated``
    line whose MB value is greater than zero (proves the script
    actually exercised the GPU).

The test is GPU-mandatory: it skips on a CPU-only host because the
script itself refuses to run without CUDA.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_profile.py"


def _has_python_path() -> bool:
    """The script imports ``evolutionai.*``; we need it on PYTHONPATH."""
    return True


@pytest.mark.integration
def test_profile_script_runs_end_to_end_on_gpu() -> None:
    """``python scripts/profile.py`` produces a hotspot table on the GPU."""
    if shutil.which("nvidia-smi") is None:
        pytest.skip("nvidia-smi not on PATH; assuming CUDA-less host")
    try:
        import torch
    except ImportError:
        pytest.skip("torch not installed")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    env = {
        "PATH": "/usr/bin:/usr/local/bin:/bin",
        "PYTHONPATH": str(PROJECT_ROOT),
        "HOME": str(Path.home()),
    }

    result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--steps", "6", "--warmup", "1"],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, (
        f"profile.py failed (rc={result.returncode}).\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    stdout = result.stdout

    assert "Hotspot ranking by total GPU time:" in stdout
    assert "Hotspot ranking by peak VRAM delta:" in stdout

    for required_label in ("forward", "loss", "backward", "optimizer_step"):
        assert required_label in stdout, (
            f"expected label {required_label!r} in profile output; got:\n{stdout}"
        )

    match = re.search(
        r"profile: torch\.cuda\.max_memory_allocated\s*=\s*([0-9]+\.[0-9]+)\s*MB",
        stdout,
    )
    assert match is not None, f"peak-VRAM line missing in:\n{stdout}"
    peak_mb = float(match.group(1))
    assert peak_mb > 0.0, f"peak VRAM was {peak_mb} MB; expected >0"


@pytest.mark.integration
def test_profile_script_refuses_to_run_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """The script exits non-zero with a clear message on a CPU-only host."""
    if shutil.which("nvidia-smi") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                pytest.skip("CUDA is available; CPU-only guard is not exercisable here")
        except ImportError:
            pass

    fake_torch = PROJECT_ROOT / "scripts" / "_fake_torch_no_cuda.py"
    fake_torch.write_text(
        "import sys\n"
        "class _Cuda:\n"
        "    @staticmethod\n"
        "    def is_available():\n"
        "        return False\n"
        "class _Torch:\n"
        "    cuda = _Cuda\n"
        "sys.modules['torch'] = _Torch\n"
    )
    try:
        env = {
            "PATH": "/usr/bin:/usr/local/bin:/bin",
            "PYTHONPATH": f"{PROJECT_ROOT}:{fake_torch.parent}",
            "HOME": str(Path.home()),
        }
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--steps", "2", "--warmup", "0"],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "CUDA" in combined
    finally:
        fake_torch.unlink(missing_ok=True)