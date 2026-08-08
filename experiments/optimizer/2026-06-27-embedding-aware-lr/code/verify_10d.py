"""Independent 10d verification (real-flow, NOT the agent's forged-grad unit test).

Builds a REAL net via wiring (NorMuon default), splits island=last-block /
base=embed+lm_head+block0, runs REAL forward->CE->backward->step 8x, and
asserts: base BYTE-FROZEN (torch.equal), island CHANGED, losses finite.
"""
import torch
import torch.nn as nn
from evolutionai.orchestration import wiring
from evolutionai.training.optimizer.normuon import NormuonFactory
from evolutionai.training.optimizer.adamw import AdamWFactory

DIM, VOCAB, SEQ, BATCH = 32, 64, 8, 2
CFG = {
    "model": {"dim": DIM, "vocab_size": VOCAB, "max_seq_len": SEQ,
              "n_blocks": 2, "n_heads": 4, "head_dim": 8},
    "growth": {"max_rounds": 2, "train_steps_per_round": 1, "integrate_max_steps": 1,
               "lr": 1e-3, "seed": 0, "min_history": 2, "window": 2,
               "slope_threshold": 1.0, "regression_margin": 0.05, "val_regression_eps": 1.0},
    "freeze": {"thaw_steps": 2},
    "consolidation": {"ratio": 0.01, "min_samples": 2, "seed": 0},
    "warm_steps": 0,
}

def real_island_seam(factory, label):
    session = wiring.build_graph(CFG, train_loop=_Stub())
    net = session.net
    # island = LAST block's params; base = embed + lm_head + block[0]
    island = list(net.blocks[-1].parameters())
    island_ids = {id(p) for p in island}
    base_named = [("embed", net.embed.weight), ("lm_head", net.lm_head.weight)]
    base_named += [(f"block0.{i}", p) for i, p in enumerate(net.blocks[0].parameters())]
    base_snap = {name: p.data.detach().clone() for name, p in base_named}
    island_snap = [p.data.detach().clone() for p in island]

    opt = factory.build(net, lr=0.5, new_params=island_ids)
    losses = []
    for step in range(8):
        torch.manual_seed(100 + step)
        tokens = torch.randint(0, VOCAB, (BATCH, SEQ))
        targets = torch.randint(0, VOCAB, (BATCH, SEQ))
        logits = net(tokens)
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        for p in net.parameters():
            if p.grad is not None:
                p.grad.zero_()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))

    # (1) all losses finite
    assert all((l == l) and abs(l) != float("inf") for l in losses), f"{label}: non-finite loss {losses}"
    # (2) base BYTE-FROZEN
    for name, p in base_named:
        assert torch.equal(p.data, base_snap[name]), f"{label}: BASE {name} CHANGED -> island-seam VIOLATED"
    # (3) island CHANGED (at least one param moved)
    moved = any(not torch.equal(p.data, snap) for p, snap in zip(island, island_snap))
    assert moved, f"{label}: island did NOT change -> optimizer not stepping island"
    print(f"  {label}: OK  losses {losses[0]:.4f}->{losses[-1]:.4f}  base-frozen={True}  island-moved={moved}")
    return losses

class _Stub:
    def run_segment(self, *, steps, on_progress=None, on_val=None, stop_flag=None):
        from evolutionai.core.types.records import SegmentResult
        return SegmentResult(closing_loss=0.5, steps_used=int(steps), loss_curve=(0.5,)*int(steps), extras={})

print("=== Independent 10d real-flow island-seam ===")
print("[A] NorMuon (default):")
real_island_seam(NormuonFactory(), "NorMuon")
print("[B] AdamW (override path still works):")
real_island_seam(AdamWFactory(), "AdamW")
print("ALL INDEPENDENT CHECKS PASSED")
