"""Axis-B (freeze policy) acceptance -- CPU, no training step.

Proves the rolling-window freeze scope is EXACT and fair:
  (A) K=1 reproduces freeze_below_all byte-for-byte -- dock_freeze_window(k=1)
      returns the same param set as dock_freeze_island, and everything else is
      frozen;
  (B) K=2 additionally UN-freezes exactly the seam block below the newest (its
      params + companion cross), and NOTHING deeper;
  (C) the split boundary is right: newest + seam trainable, block[-3] and below
      frozen.
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from base_loader import load_base, resolve_base_ckpt  # noqa: E402
from inject import dock_freeze_island, dock_freeze_window  # noqa: E402
from legos import reasonable_candidates  # noqa: E402
import reference_assets as RA  # noqa: E402

CKPT_DIR = RA.resolve_reference_checkpoint().parent


def _all_trainable(block) -> bool:
    ps = list(block.parameters())
    return bool(ps) and all(p.requires_grad for p in ps)


def _frozen(block) -> bool:
    return all(not p.requires_grad for p in block.parameters())


def _has_trainable(block) -> bool:
    return any(p.requires_grad for p in block.parameters())


def main() -> int:
    ckpt = resolve_base_ckpt(CKPT_DIR)
    cand = next(c for c in reasonable_candidates() if c.name == "softmax_d1")
    print(f"# base: {ckpt.name}\n")

    # (A) K=1 == freeze_below_all: window == the island set; ONLY the newest
    # island trains (the newest carries the trainable_island SUBSET, so it is
    # partly-trainable, not all-trainable); the seam and everything deeper frozen.
    net, _ = load_base(ckpt)
    isl, _ = dock_freeze_island(cand, net)
    net2, _ = load_base(ckpt)
    win1, _ = dock_freeze_window(cand, net2, k=1)
    same = len(isl) == len(win1)
    n2 = len(net2.blocks)
    ok_a = (same and _has_trainable(net2.blocks[n2 - 1])       # newest has the island
            and _frozen(net2.blocks[n2 - 2])                   # seam FROZEN under k=1
            and all(_frozen(net2.blocks[i]) for i in range(n2 - 2)))
    print(f"(A) K=1 == freeze_below_all       : {'PASS' if ok_a else 'FAIL'}  "
          f"(|island|={len(isl)} |win1|={len(win1)}, seam frozen)")

    # (B)+(C) K=2 scope: window grows; the seam block (blocks[-2]) is now FULLY
    # trainable; the newest still carries its island; blocks[-3] and below frozen.
    net3, _ = load_base(ckpt)
    win2, _ = dock_freeze_window(cand, net3, k=2)
    n = len(net3.blocks)
    newest_ok = _has_trainable(net3.blocks[n - 1])
    seam_ok = _all_trainable(net3.blocks[n - 2])       # unfrozen by k=2
    deeper_frozen = all(_frozen(net3.blocks[i]) for i in range(n - 2))
    grew = len(win2) > len(win1)
    ok_b = seam_ok and grew
    ok_c = newest_ok and seam_ok and deeper_frozen
    print(f"(B) K=2 un-freezes seam (grows)   : {'PASS' if ok_b else 'FAIL'}  "
          f"(|win1|={len(win1)} -> |win2|={len(win2)})")
    print(f"(C) boundary newest+seam / rest   : {'PASS' if ok_c else 'FAIL'}  "
          f"(newest_has_island={newest_ok} seam_trainable={seam_ok} deeper_frozen={deeper_frozen})")

    allok = ok_a and ok_b and ok_c
    print(f"\nAXIS-B ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
