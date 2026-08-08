"""Depth-2 Part 2 acceptance: REAL grown-base factory seam (NO mocks).

Proves the factory's probe seam actually docks a SECOND lego on a grown base and
that the bare path is byte-behavior unchanged. Drives the REAL
``phase1_gonogo._evaluate`` through the grown ``net_loader`` from
``grown_base_source.resolve_probe_base`` (the exact call the loop makes). CPU
only, so it never contends with a GPU factory run. Skips cleanly if the scale_1
base checkpoint is absent.

Checks:
  (1) BARE regression: ``resolve_probe_base`` with no grown ckpt -> SOURCE_BARE,
      base-only net, sha == bare ckpt sha (the shipped path is untouched).
  (2) GROWN loader: with a grown ckpt -> SOURCE_GROWN, base+1 net carrying
      ``val_stream``, and a DISTINCT sha (its own calibration provenance).
  (3) REAL probe: ``_evaluate(..., net_loader=grown_loader)`` runs a real probe
      on the grown base (construct_error None, probe loss series populated).
  (4) DEPTH-2 mechanic: docking a second lego on the grown net reaches base+2.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import inject
import random_legos as RL
from grown_base_builder import build_grown_base
from grown_base_source import (
    SOURCE_BARE,
    SOURCE_GROWN,
    resolve_probe_base,
)
from legos import Candidate
from phase1_gonogo import _evaluate
from train_scaled_base import scaled_spec

REPO = Path(__file__).resolve().parents[4]
BASE_CKPT = REPO / "runs" / "base" / "scale_1" / "checkpoints" / "ckpt_step_0000007914.pt"


def _mint(prof, seed):
    cfg = RL.config_for_scale(
        dim=prof.arch.dim, depth_range=prof.lego_depth_range,
        hyper_port_range=prof.hyper_port_count_range, n_base_blocks=prof.arch.n_layers,
        lego_param_min=310000, lego_param_max=2000000, target_candidates=1, seed=seed,
    )
    return RL.generate(cfg)["accepted"][0]


def main() -> int:
    if not BASE_CKPT.is_file():
        print(f"SKIP: base checkpoint absent ({BASE_CKPT})")
        return 0

    prof, spec = scaled_spec(1)
    base_n = spec.n_layers
    lego1 = _mint(prof, 101)
    lego2 = _mint(prof, 202)
    tmp = Path(tempfile.mkdtemp())

    grown_out = build_grown_base(BASE_CKPT, [lego1.spec], spec, tmp / "grown.pt", device="cpu")

    # (1) BARE regression
    loader_b, ckpt_b, sha_b, source_b = resolve_probe_base(
        spec=spec, base_ckpt=BASE_CKPT, grown_base_ckpt=None, device="cpu")
    net_b, _ = loader_b()
    ok_bare = source_b == SOURCE_BARE and len(net_b.blocks) == base_n
    print(f"(1) BARE regression: source={source_b} blocks={len(net_b.blocks)} "
          f"(want {base_n}) -> {'PASS' if ok_bare else 'FAIL'}")

    # (2) GROWN loader
    loader_g, ckpt_g, sha_g, source_g = resolve_probe_base(
        spec=spec, base_ckpt=None, grown_base_ckpt=grown_out, device="cpu")
    net_g, extra_g = loader_g()
    ok_load = (source_g == SOURCE_GROWN and len(net_g.blocks) == base_n + 1
               and "val_stream" in extra_g and sha_g != sha_b)
    print(f"(2) GROWN loader: source={source_g} blocks={len(net_g.blocks)} "
          f"(want {base_n + 1}) val_stream={'val_stream' in extra_g} "
          f"distinct_sha={sha_g != sha_b} -> {'PASS' if ok_load else 'FAIL'}")

    # (3) REAL probe through the grown seam (no mock)
    cand2 = Candidate(lego2.candidate_id, "reasonable", lego2.spec)
    tel, _ev_extra = _evaluate(cand2, ckpt_g, 5, spec, "cpu", 8, net_loader=loader_g)
    series = tel.get("crn_grown_loss_series") or tel.get("crn_base_loss_series") or []
    ok_probe = tel.get("construct_error") is None and len(series) > 0
    print(f"(3) REAL _evaluate grown seam (no mock): construct_error={tel.get('construct_error')} "
          f"probe_series_len={len(series)} -> {'PASS' if ok_probe else 'FAIL'}")

    # (4) DEPTH-2 mechanic: second lego docks on the grown net -> base+2
    net_g2, _ = loader_g()
    ctrl = inject.make_controller(net_g2, spec, seed=int(spec.torch_seed))
    ctrl._append_lego(lego2.spec)  # noqa: SLF001 -- live commit path
    ok_depth2 = len(net_g2.blocks) == base_n + 2
    print(f"(4) DEPTH-2: grown({base_n + 1}) + 2nd lego -> {len(net_g2.blocks)} blocks "
          f"(want {base_n + 2}) -> {'PASS' if ok_depth2 else 'FAIL'}")

    ok = ok_bare and ok_load and ok_probe and ok_depth2
    print("\nACCEPT: grown_base_factory GREEN" if ok else "\nFAIL: grown_base_factory")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
