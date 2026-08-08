"""Audit the saturated base checkpoint (READ-ONLY) and emit results/checkpoint_audit.json.

Verifies, from the file itself (no guessing):
  - SHA256 digest;
  - training step, consumed tokens, expected vs actual parameter count;
  - architecture record: per-block attention kind, and exactly WHICH block indices
    carry plain softmax attention (the only BP-compatible attach points);
  - optimizer state presence/shape (param groups, per-param state entries);
  - sampler/RNG state presence (needed for a faithful continue arm);
  - the frozen validation stream recorded in the checkpoint (the shared fixed
    val set every arm must reuse);
  - saturation evidence from val_history (last-2M-token improvement).

Never writes to the checkpoint or the base run directory.

Usage:
  python checkpoint_audit.py [--ckpt PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[4]
DEFAULT_CKPT = REPO / "runs" / "base" / "main" / "checkpoints" / "ckpt_step_0000157204.pt"
RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def sha256_of(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def audit(ckpt_path: Path) -> dict:
    assert ckpt_path.exists(), f"checkpoint missing: {ckpt_path}"
    digest = sha256_of(ckpt_path)
    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    for key in ("step", "net_state", "optim_state", "arch", "extra"):
        assert key in d, f"checkpoint missing top-level key: {key}"

    sd = d["net_state"]
    n_elems = int(sum(t.numel() for t in sd.values() if hasattr(t, "numel")))
    extra = d["extra"]
    run_spec = dict(extra["run_spec"])
    expected = int(run_spec.get("expected_param_count", -1))

    arch = d["arch"]
    block_specs = list(arch.block_specs)
    attn_kinds = [b["attention"] for b in block_specs]
    softmax_blocks = [i for i, k in enumerate(attn_kinds) if k == "softmax"]
    skipped = {k: [i for i, a in enumerate(attn_kinds) if a == k]
               for k in sorted(set(attn_kinds)) if k != "softmax"}

    og = d["optim_state"]["param_groups"]
    vs = extra["val_stream"]
    vh = list(extra.get("val_history", []))
    # Saturation evidence: best val in the last quarter vs the quarter before it.
    sat = None
    if len(vh) >= 8:
        q = len(vh) // 4
        prev_best = min(v for _, v in vh[-2 * q:-q])
        last_best = min(v for _, v in vh[-q:])
        sat = {"prev_quarter_best": prev_best, "last_quarter_best": last_best,
               "improvement": prev_best - last_best}

    report = {
        "ckpt_path": str(ckpt_path),
        "sha256": digest,
        "size_bytes": ckpt_path.stat().st_size,
        "step": int(d["step"]),
        "consumed_tokens": int(extra["consumed_tokens"]),
        "net_state_tensors": len(sd),
        "net_state_numel": n_elems,
        "expected_param_count": expected,
        "param_count_note": ("net_state numel includes non-trainable mask/buffer "
                             "tensors; expected_param_count counts trainables"),
        "run_spec": {k: run_spec[k] for k in
                     ("dim", "n_layers", "n_heads", "head_dim", "qk_norm", "ffn_mult",
                      "factorized_emb_rank", "vocab_size", "seq_len", "sparse_window",
                      "sparse_anchor_period", "optimizer", "weight_decay", "lr",
                      "warmup_steps", "torch_seed") if k in run_spec},
        "batch_plan": dict(extra["batch_plan"]),
        "attention_kinds_per_block": attn_kinds,
        "bp_attach_blocks_softmax": softmax_blocks,
        "bp_skipped_blocks": skipped,
        "optimizer": {"param_groups": len(og),
                      "group_keys": sorted(og[0].keys()),
                      "state_entries": len(d["optim_state"]["state"])},
        "sampler_state": dict(extra.get("sampler_state", {})),
        "rng_state_present": "rng" in extra,
        "scaler_state": d.get("scaler_state") is not None,
        "val_stream": {k: (v if not isinstance(v, list) else len(v))
                       for k, v in vs.items()},
        "val_history_len": len(vh),
        "val_last": vh[-1] if vh else None,
        "saturation_evidence": sat,
    }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    args = ap.parse_args()
    report = audit(Path(args.ckpt))
    out = RESULTS / "checkpoint_audit.json"
    with out.open("w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps({k: report[k] for k in
                      ("ckpt_path", "sha256", "step", "consumed_tokens",
                       "net_state_numel", "expected_param_count",
                       "bp_attach_blocks_softmax", "saturation_evidence")}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
