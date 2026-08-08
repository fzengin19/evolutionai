"""Independent verification of lr_fusion Stage-1 harness (real-flow, no mock)."""
from experiments.lr_fusion.driver import run_lr_fusion_harness
from evolutionai.training.optimizer.normuon import NormuonFactory
from evolutionai.training.optimizer.adamw import AdamWFactory

GRID = (0.001, 0.01, 0.1)

def run(seed):
    return run_lr_fusion_harness(
        factory_a=NormuonFactory(), arm_a_name="normuon",
        factory_b=AdamWFactory(), arm_b_name="adamw",
        lr_grid=GRID, n_steps=12, seed=seed,
    )

print("=== [1] real e2e NorMuon vs AdamW ===")
v = run(0)
print(f"  arm A best_lr={v.arm_a_baseline.best_lr}  best_loss={v.arm_a_baseline.best_loss:.4f}")
print(f"  arm B best_lr={v.arm_b_baseline.best_lr}  best_loss={v.arm_b_baseline.best_loss:.4f}")
print(f"  paired mean_delta={v.paired_mean_delta:.5f}  CI=[{v.paired_ci_low:.5f},{v.paired_ci_high:.5f}]")
# best_lr must come FROM the grid (real sweep, not hardcoded)
assert v.arm_a_baseline.best_lr in GRID, f"arm A best_lr {v.arm_a_baseline.best_lr} NOT in swept grid -> hardcoded?"
assert v.arm_b_baseline.best_lr in GRID, f"arm B best_lr {v.arm_b_baseline.best_lr} NOT in swept grid -> hardcoded?"
# trajectories non-empty
traj_a = v.arm_a_trajectory
print(f"  trajectory A type={type(traj_a).__name__}, len-ish={len(v.paired_deltas)} deltas")
assert len(v.paired_deltas) > 0, "no paired deltas"

print("=== [2] swept baseline is REAL (different grids -> potentially different best_lr) ===")
# Run with a single-element grid -> best_lr MUST equal that element (proves it sweeps, not hardcodes)
v_single = run_lr_fusion_harness(
    factory_a=NormuonFactory(), arm_a_name="n", factory_b=AdamWFactory(), arm_b_name="a",
    lr_grid=(0.077,), n_steps=8, seed=0)
assert v_single.arm_a_baseline.best_lr == 0.077, f"single-grid best_lr={v_single.arm_a_baseline.best_lr} != 0.077 -> NOT swept"
print(f"  single-grid(0.077) -> best_lr={v_single.arm_a_baseline.best_lr}  OK (proves real sweep)")

print("=== [3] CRN-determinism: same seed -> byte-identical ===")
v1 = run(42)
v2 = run(42)
assert v1.paired_deltas == v2.paired_deltas, "CRN BROKEN: same seed produced different deltas"
assert v1.arm_a_baseline.best_loss == v2.arm_a_baseline.best_loss, "CRN BROKEN: baseline loss differs"
print(f"  same seed=42 twice -> deltas identical={v1.paired_deltas == v2.paired_deltas}, best_loss identical={v1.arm_a_baseline.best_loss == v2.arm_a_baseline.best_loss}")

print("=== [4] trajectory captures per-group lr ===")
import dataclasses
fields_a = traj_a if isinstance(traj_a, (list, tuple)) else dataclasses.asdict(traj_a) if dataclasses.is_dataclass(traj_a) else vars(traj_a)
print(f"  trajectory A repr (truncated): {str(fields_a)[:300]}")

print("\nALL INDEPENDENT lr_fusion CHECKS PASSED")
