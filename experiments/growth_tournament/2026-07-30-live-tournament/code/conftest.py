"""Pytest conftest for the Kosu A tournament experiment.

Registers the ``gpu`` marker in this experiment's namespace so
``-m "not gpu"`` deselects GPU tests cleanly in a CPU-only worker
sandbox. The ``gpu`` marker is also registered globally in
``pyproject.toml`` so the strict-marker check passes everywhere.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_torch_rng_between_tests():
    """Keep the shared CPU/CUDA Torch RNG from crossing test boundaries.

    The preceding GPU growth tests build fresh networks and advance Torch's
    process-global RNG. Resetting it for every test keeps the public topology
    test independent of that earlier consumption.
    """
    try:
        import torch
    except ImportError:
        yield
        return

    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    yield


@pytest.fixture(autouse=True)
def _tiny_data_dir(tmp_path_factory, monkeypatch):
    """Point the driver's ``DATA_DIR`` at a tiny real corpus.

    `[G1 2026-08-02]` The growth phase now reads the REAL corpus and
    refuses to run on a synthetic one (``assert_real_corpus``). The
    repo's ``data/data.bin`` is ~38 GB; at the tiny spec's ``seq_len=4``
    that is ~5e9 windows and the shuffled sampler tries to allocate a
    37 GB permutation. So the tests get their own tiny FILE-BACKED
    corpus rather than a fake object: the guard stays strict, and the
    tests exercise the same ``ShuffledSinglePassCorpus`` /
    ``MemmapCorpus`` classes production uses.

    Only the module-level constant is redirected -- no production
    behaviour is patched, and no test needs to know about it.
    """
    import numpy as np

    data_dir = tmp_path_factory.mktemp("kosu_a_data")
    rng = np.random.default_rng(0)
    # Vocab 64 is the tiny spec's; values stay in range for every spec
    # used in this suite. 40k train tokens is ~10k windows at seq_len 4.
    (data_dir / "data.bin").write_bytes(
        rng.integers(0, 64, size=40_000).astype(np.uint16).tobytes()
    )
    (data_dir / "dev.bin").write_bytes(
        rng.integers(0, 64, size=8_000).astype(np.uint16).tobytes()
    )
    try:
        import run_kosu_a
    except ImportError:  # test_tournament.py does not import the driver
        yield
        return
    monkeypatch.setattr(run_kosu_a, "DATA_DIR", data_dir)
    yield


@pytest.fixture(autouse=True)
def _reclaim_vram_between_tests():
    """Return VRAM to the driver between tests.

    `[2026-08-02]` The production-sized GPU tests (R7, R18, the GPU
    smoke) now build a 38M-param base with ``compile_model=True`` and
    ``micro_batch=128`` -- the frozen production plan. Several such
    tests in ONE pytest process leave the caching allocator holding
    fragmented blocks, and a later test OOMs on a box with a single
    16 GB card. That failure is an artefact of sharing a process, not
    a defect in the code under test: each of these tests passes when
    run alone.

    Freeing the cache after every test makes the suite deterministic
    without weakening any assertion. It does NOT hide a real OOM --
    a test that genuinely needs more than the card has still fails.
    """
    yield
    import gc

    try:
        import torch
    except ImportError:
        return

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def pytest_configure(config: object) -> None:
    """Register the ``gpu`` marker so the strict-marker check
    in pyproject.toml accepts it.

    Registered in two places: here (so the experiment's own
    ``pytest -m 'not gpu'`` works without a config-file edit) and
    in ``pyproject.toml`` (so the rest of the repo's pytest
    invocation also accepts it).
    """
    config.addinivalue_line(
        "markers",
        "gpu: requires a CUDA device (the cpu-only worker sandbox "
        "cannot run these; deselect with -m 'not gpu')",
    )
