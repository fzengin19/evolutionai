#!/usr/bin/env python3
"""Independent GPU verification of the embedding-aware NorMuon (LR-fusion Arm B).

Proves the three embedding policies on real CUDA forward/backward/step:
  - orthogonalize == plain NorMuon (byte-equal control arm)
  - adam_route    -> embedding NOT orthogonalized (differs), hidden unchanged
  - scaled        -> embedding lr scaled by mult, hidden unchanged
  - island-seam   -> base byte-frozen under every policy

Run: PYTHONPATH=. python3 scripts/verify_arm_b.py
"""

from __future__ import annotations

import torch
import torch.nn as nn

from evolutionai.training.optimizer.embedding_aware_normuon import (
    EmbeddingAwareNormuonFactory,
)
from evolutionai.training.optimizer.normuon import NormuonFactory

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LR = 0.3


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(64, 16)
        self.hidden = nn.Linear(16, 16, bias=False)
        self.head = nn.Linear(16, 64, bias=False)

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(self.embed(tok)))


def _step_delta(make_opt, *, island: bool = False) -> dict:
    """Build a fresh deterministic net, take one real CUDA step, return
    per-named-param weight deltas (post - pre)."""
    torch.manual_seed(123)
    net = _Net().to(DEV)
    pre = {n: p.data.detach().clone() for n, p in net.named_parameters()}
    embed_ids = {id(net.embed.weight)}
    island_ids = {id(net.hidden.weight)} if island else None
    opt = make_opt(net, embed_ids, island_ids)
    torch.manual_seed(7)
    tok = torch.randint(0, 64, (8, 8), device=DEV)
    loss = (net(tok) ** 2).mean()
    for p in net.parameters():
        if p.grad is not None:
            p.grad.zero_()
    loss.backward()
    opt.step()
    return {n: (p.data - pre[n]) for n, p in net.named_parameters()}


def _mag(t: torch.Tensor) -> float:
    return float(t.abs().mean())


print(f"[verify_arm_b] device={DEV}")

norm = lambda net, eids, iid: NormuonFactory().build(net, lr=LR, new_params=iid)
ortho = lambda net, eids, iid: EmbeddingAwareNormuonFactory(
    embed_params=eids, embed_policy="orthogonalize").build(net, lr=LR, new_params=iid)
adam = lambda net, eids, iid: EmbeddingAwareNormuonFactory(
    embed_params=eids, embed_policy="adam_route").build(net, lr=LR, new_params=iid)
scaled2 = lambda net, eids, iid: EmbeddingAwareNormuonFactory(
    embed_params=eids, embed_policy="scaled", embed_lr_mult=2.0).build(net, lr=LR, new_params=iid)

d_norm = _step_delta(norm)
d_ortho = _step_delta(ortho)
d_adam = _step_delta(adam)
d_scaled = _step_delta(scaled2)

print("=== [1] orthogonalize == NorMuon (byte-equal control) ===")
for n in d_norm:
    assert torch.equal(d_ortho[n], d_norm[n]), f"orthogonalize != NorMuon on {n}"
print("  ALL params byte-equal to plain NorMuon  OK")

print("=== [2] adam_route: embed differs, hidden unchanged ===")
assert not torch.equal(d_adam["embed.weight"], d_ortho["embed.weight"]), "embed NOT re-routed"
assert torch.equal(d_adam["hidden.weight"], d_ortho["hidden.weight"]), "hidden changed by adam_route"
print(f"  embed |delta| NS={_mag(d_ortho['embed.weight']):.5f} vs adam={_mag(d_adam['embed.weight']):.5f} (differ); hidden identical  OK")

print("=== [3] scaled (mult=2): embed ~2x, hidden unchanged ===")
ratio = _mag(d_scaled["embed.weight"]) / max(_mag(d_ortho["embed.weight"]), 1e-12)
assert torch.equal(d_scaled["hidden.weight"], d_ortho["hidden.weight"]), "hidden changed by scaled"
assert 1.6 < ratio < 2.4, f"embed scale ratio {ratio:.2f} not ~2x"
print(f"  embed scale ratio = {ratio:.2f} (~2x); hidden identical  OK")

print("=== [4] island-seam: base byte-frozen under each policy ===")
for name, mk in (("ortho", ortho), ("adam", adam), ("scaled", scaled2)):
    d = _step_delta(mk, island=True)
    assert _mag(d["embed.weight"]) == 0.0, f"{name}: embed (base) moved under island-seam"
    assert _mag(d["head.weight"]) == 0.0, f"{name}: head (base) moved under island-seam"
    assert _mag(d["hidden.weight"]) > 0.0, f"{name}: island (hidden) did not move"
    print(f"  {name}: base embed+head frozen, island hidden moved  OK")

print("\nALL ARM-B CHECKS PASSED")
