"""Isolate the AttnRes cross cost. The pilot's wall column cannot separate it.

In the pilot every arm runs in a fixed order inside one process, so compile and
contention noise lands unevenly (the control varied 169-209s across seeds while
gdn_attnres was pinned at 227-230s). This times the cross modules alone, at the
pilot's dims and source count, so the reported overhead is a measurement rather
than an inference.

Run from the repo root.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from injected_registry import UniformAttnResCross  # noqa: E402

from evolutionai.model.axes.cross.attn_res import AttnResCross  # noqa: E402
from evolutionai.model.axes.cross.multi_skip import MultiSkipCross  # noqa: E402
from evolutionai.model.axes.cross.none import NoneCross  # noqa: E402

DIM, B, S = 256, 16, 256
N_SOURCES = 5  # block 5 of a 6-block stack: the deepest, most expensive site


def bench(mod, x, prior, iters=200) -> float:
    for _ in range(20):
        mod(x, prior).sum().backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        mod(x, prior).sum().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("GPU-mandatory")
    dev = torch.device("cuda")
    torch.manual_seed(0)
    x = torch.randn(B, S, DIM, device=dev, requires_grad=True)
    prior = [torch.randn(B, S, DIM, device=dev) for _ in range(N_SOURCES)]

    for name, mod in (
        ("none", NoneCross(dim=DIM)),
        ("multi_skip", MultiSkipCross(dim=DIM)),
        ("attn_res", AttnResCross(dim=DIM)),
        ("attn_res_uniform", UniformAttnResCross(dim=DIM)),
    ):
        mod = mod.to(dev)
        with torch.no_grad():
            if hasattr(mod, "gate"):
                mod.gate.fill_(0.5)  # a trained gate, not the identity shortcut
        print(f"{name:18s} {bench(mod, x, prior):7.3f} ms/call (fwd+bwd, "
              f"{N_SOURCES} sources)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
