#!/usr/bin/env python3
"""Depth -> parameter-count ladder for the product-run start/target sizing.

Why this exists: the product-run plan (docs/plans/2026-07-30-urun-kosusu-plani.md)
picks a START depth and a TARGET depth from parameter counts. The first draft
quoted those counts from an interactive shell command that saved NOTHING, and
the independent fact-check correctly flagged them UNVERIFIABLE on disk. This
script re-measures them and WRITES the artifact.

It also dumps the Genesis per-layer pattern at every depth, because the council
raised that the 10-layer regime may not preserve the 16-layer layout (4 global
softmax layers + a hyper-crossed deep tail). The pattern is DESCRIPTIVE output
here -- it is read by a human, not gated on.

Everything runs on CUDA (project rule: no silent CPU fallback).

    ~/.venvs/evolutionai-mamba/bin/python \
        experiments/lego_docking/2026-07-30-product-preflight/code/measure_depth_ladder.py
"""

from __future__ import annotations

import dataclasses
import json
import platform
import subprocess
from collections import Counter
from pathlib import Path

import torch

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.config.growth import genesis_hybrid_block_specs
from evolutionai.orchestration import wiring


DEPTHS = (8, 10, 11, 12, 14, 16, 18, 20, 22, 24, 26)
RESULTS = Path(__file__).resolve().parents[1] / "results"


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def _build(n_layers: int):
    """Build the base network at ``n_layers``, everything else at spec."""
    spec = dataclasses.replace(
        BASE_RUN_SPEC,
        n_layers=n_layers,
        base_blocks=None,          # let __post_init__ derive the Genesis pattern
        expected_param_count=-1,   # the drift guard is what we are measuring
    )
    return wiring.build_base_network(spec)


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required (project rule: GPU-mandatory, no CPU fallback)")

    rows = []
    for n in DEPTHS:
        net = _build(n)
        blocks = genesis_hybrid_block_specs(n)
        total = sum(p.numel() for p in net.parameters())
        rows.append({
            "n_layers": n,
            "param_count": total,
            "attention_kinds": dict(Counter(b["attention"] for b in blocks)),
            "n_global_softmax": sum(1 for b in blocks if b["attention"] == "softmax"),
            "n_hyper_cross": sum(1 for b in blocks if b.get("cross") == "hyper"),
            "pattern": [
                f"{i}:{b['attention']}/{b.get('cross', 'none')}"
                for i, b in enumerate(blocks)
            ],
        })
        del net
        torch.cuda.empty_cache()

    by_depth = {r["n_layers"]: r["param_count"] for r in rows}
    # Per-block marginal cost, measured rather than assumed: the embedding is
    # depth-independent, so consecutive differences isolate one block.
    marginal = {
        f"{a}->{b}": by_depth[b] - by_depth[a]
        for a, b in zip(DEPTHS, DEPTHS[1:])
    }

    artifact = {
        "purpose": "depth -> param-count ladder for product-run start/target sizing",
        "git_head": _git_head(),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "held_constant": {
            "dim": BASE_RUN_SPEC.dim,
            "head_dim": BASE_RUN_SPEC.head_dim,
            "n_heads": BASE_RUN_SPEC.n_heads,
            "ffn_mult": BASE_RUN_SPEC.ffn_mult,
            "factorized_emb_rank": BASE_RUN_SPEC.factorized_emb_rank,
            "vocab_size": BASE_RUN_SPEC.vocab_size,
            "qk_norm": BASE_RUN_SPEC.qk_norm,
        },
        "committed_spec_check": {
            "committed_n_layers": BASE_RUN_SPEC.n_layers,
            "committed_expected_param_count": BASE_RUN_SPEC.expected_param_count,
            "measured_at_committed_depth": by_depth.get(BASE_RUN_SPEC.n_layers),
            "matches": by_depth.get(BASE_RUN_SPEC.n_layers)
            == BASE_RUN_SPEC.expected_param_count,
        },
        "ladder": rows,
        "marginal_param_cost_per_two_blocks": marginal,
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "depth_param_ladder.json"
    out.write_text(json.dumps(artifact, indent=2) + "\n")

    for r in rows:
        print(
            f"{r['n_layers']:3d} katman  {r['param_count']:>12,} param   "
            f"softmax={r['n_global_softmax']} hyper={r['n_hyper_cross']}"
        )
    check = artifact["committed_spec_check"]
    print(
        f"\ndonmus spec sagalamasi (n_layers={check['committed_n_layers']}): "
        f"{'GECTI' if check['matches'] else 'KALDI'}"
    )
    print(f"artefakt: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
