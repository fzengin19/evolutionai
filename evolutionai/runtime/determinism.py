"""Best-effort determinism toggle for long-horizon campaigns (§10.b).

The CRN/A-B harness already pins determinism where it is mandatory. This
helper is the OPT-IN switch for a production growth campaign that wants
the same guarantee end-to-end -- it is deliberately NOT on by default,
because ``cudnn.benchmark=False`` + ``use_deterministic_algorithms``
costs throughput, and the campaigns are fill-the-GPU / perf-sensitive.

CPU-safe: the CUDA branches are skipped when CUDA is unavailable, so the
helper is importable and callable on a CPU-only host.
"""

from __future__ import annotations

import torch

__all__ = ["set_best_effort_determinism"]


def set_best_effort_determinism(seed: int) -> None:
    """Seed the RNGs and request deterministic kernels (best-effort).

    Idempotent: calling it twice with the same seed leaves the process in
    the same configured state. ``warn_only=True`` keeps a non-deterministic
    op (one without a deterministic implementation) a WARNING rather than a
    hard error, so enabling determinism never crashes a campaign mid-run.
    """
    s = int(seed)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
