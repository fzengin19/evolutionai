"""Independent SF-NorMuon verification (real-flow). Targets the c_t fix + WD-on-Z + island-seam."""
import torch
import torch.nn as nn
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory, _SFNorMuonImpl

print("=== [1] c_t fix: post-warmup X is a TRUE average (X != Z), c_t -> 0 ===")
# Tiny 2D param net. warmup=5, run 50 steps.
net = nn.Sequential(nn.Linear(8, 8, bias=False))
opt = _SFNorMuonImpl(net.parameters(), lr=0.1, warmup=5, weight_decay=0.0)
x_minus_z = []
c_implied = []
for step in range(50):
    torch.manual_seed(step)
    xb = torch.randn(4, 8)
    loss = (net(xb) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    st = opt.state[list(net.parameters())[0]]
    xz = float((st["x"] - st["z"]).abs().mean())
    x_minus_z.append(xz)
    # c_t = eta^2/s_t = 1/t for constant eta -> must decrease toward 0
    c_implied.append(float((0.1*0.1) / st["s"].item()))
print(f"  c_t at t=1,10,25,50: {c_implied[0]:.4f}, {c_implied[9]:.4f}, {c_implied[24]:.4f}, {c_implied[49]:.4f}")
assert c_implied[49] < c_implied[9] < c_implied[0], "c_t NOT decreasing -> bug not fixed"
assert c_implied[49] < 0.05, f"c_t={c_implied[49]} not ->0 (would be ~1/50=0.02)"
# X must DIFFER from Z AFTER warmup (true averaging lives, not X=Z)
post_warmup_gap = x_minus_z[-1]
assert post_warmup_gap > 1e-6, f"X==Z after warmup (gap={post_warmup_gap}) -> schedule-free DEAD"
print(f"  |X-Z| at t=50 = {post_warmup_gap:.6f} (>0 => true average ALIVE post-warmup)  c_t decreasing OK")

print("=== [2] WD on Z (not Y/X): lambda>0, ZERO grad -> Z shrinks ===")
net2 = nn.Sequential(nn.Linear(8, 8, bias=False))
opt2 = _SFNorMuonImpl(net2.parameters(), lr=0.1, warmup=2, weight_decay=0.5)
p = list(net2.parameters())[0]
# one real step to init state
xb = torch.randn(4, 8); (net2(xb)**2).mean().backward(); opt2.step()
z_before = opt2.state[p]["z"].abs().mean().item()
# now feed ZERO gradient for several steps -> WD on Z must shrink Z
for _ in range(5):
    p.grad = torch.zeros_like(p)
    opt2.step()
z_after = opt2.state[p]["z"].abs().mean().item()
print(f"  |Z| before={z_before:.5f} after 5 zero-grad steps={z_after:.5f}")
assert z_after < z_before, "Z did NOT shrink under zero-grad -> WD NOT on Z"
print("  WD-on-Z confirmed (Z decays toward 0 with no gradient)")

print("=== [3] island-seam byte-frozen (real backward) ===")
net3 = nn.Sequential(nn.Linear(8, 6, bias=False), nn.Linear(6, 6, bias=False))
base_p = list(net3[0].parameters())   # fc0 = base
island_p = list(net3[1].parameters()) # fc1 = island
opt3 = SFNorMuonFactory().build(net3, lr=0.2, new_params={id(p) for p in island_p})
base_snap = [p.data.clone() for p in base_p]
isl_snap = [p.data.clone() for p in island_p]
for step in range(6):
    torch.manual_seed(99+step)
    xb = torch.randn(4, 8)
    loss = (net3(xb)**2).mean()
    for pp in net3.parameters():
        if pp.grad is not None: pp.grad.zero_()
    loss.backward(); opt3.step()
for p, snap in zip(base_p, base_snap):
    assert torch.equal(p.data, snap), "BASE changed -> island-seam VIOLATED"
moved = any(not torch.equal(p.data, snap) for p, snap in zip(island_p, isl_snap))
assert moved, "island did NOT change"
print(f"  base byte-frozen={True}, island moved={moved}  island-seam OK")

print("\nALL INDEPENDENT SF-NorMuon CHECKS PASSED")
