"""Plan §14A.1: configure_torch_runtime sets the full allocator config."""
from __future__ import annotations

import importlib
import os


def test_configure_sets_all_keys(monkeypatch):
    monkeypatch.delenv("PYTORCH_HIP_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    import mind.runtime_env as runtime_env

    importlib.reload(runtime_env)
    runtime_env.configure_torch_runtime()

    expected = runtime_env.ALLOC_CONF
    assert "expandable_segments:True" in expected
    assert "garbage_collection_threshold:0.8" in expected
    assert "max_split_size_mb:128" in expected
    assert os.environ["PYTORCH_HIP_ALLOC_CONF"] == expected
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == expected


def test_configure_respects_existing_env(monkeypatch):
    """setdefault must not override a user-provided value."""
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "max_split_size_mb:64")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    import mind.runtime_env as runtime_env

    importlib.reload(runtime_env)
    runtime_env.configure_torch_runtime()

    assert os.environ["PYTORCH_HIP_ALLOC_CONF"] == "max_split_size_mb:64"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == runtime_env.ALLOC_CONF


def test_verify_rocm_warns_on_missing_keys(monkeypatch):
    """verify_rocm.run_all surfaces env_warnings when alloc conf is incomplete."""
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "max_split_size_mb:128")
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
    import verify_rocm
    importlib.reload(verify_rocm)

    warnings = verify_rocm._check_alloc_conf()
    assert warnings, "expected at least one warning for partial alloc conf"
    assert "expandable_segments" in warnings[0]
    assert "garbage_collection_threshold" in warnings[0]


def test_verify_rocm_silent_when_full(monkeypatch):
    import mind.runtime_env as runtime_env

    importlib.reload(runtime_env)
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", runtime_env.ALLOC_CONF)
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
    import verify_rocm
    importlib.reload(verify_rocm)

    assert verify_rocm._check_alloc_conf() == []
