"""Environment loading: reads .env, configures torch runtime.

Phase 0 contract — implemented in Phase 0 wiring.
"""

from __future__ import annotations


def configure_torch_runtime(env_path: str | None = None) -> None:
    """Load .env and apply torch runtime configuration.

    Reads CUDA_VISIBLE_DEVICES, TOKENIZERS_PARALLELISM, and precision
    flags. Idempotent.
    """
    raise NotImplementedError("runtime.env.configure_torch_runtime is a Phase 0 stub")
