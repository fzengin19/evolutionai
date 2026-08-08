#!/usr/bin/env python3
"""Reference-asset protection manifest (pilot protocol 2026-07-07, task 1).

Records -- so a later pilot run can NEVER silently mutate them -- the identity of the
frozen reference assets the scale-1 pilot must leave untouched:

  * the saturated 57M reference checkpoints (runs/base/main), path + size + mtime +
    sha256;
  * the real-scale (scale_index=10) autonomous dataset, path + row count + sha256;
  * the scale_index=10 profile identity (id, arch, observed param count).

Read-only: it opens the files to hash them, writes ONLY the manifest under results/.
Run from repo root:

    python experiments/growth_surrogate/2026-07-06-probe-discrimination/code/write_reference_manifest.py

Hashing the ~1.03 GB checkpoint is a few seconds on NVMe (affordable, so it is done);
pass --no-hash-ckpt to record size+mtime only and mark the checkpoint hash deferred.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scale_profile as SPR  # noqa: E402
import reference_assets as RA  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[4]
RESULTS = Path(__file__).resolve().parent.parent / "results"
REF_CKPT_DIR = RA.resolve_reference_checkpoint().parent
REF_DATASET = RESULTS / "autonomous_growth_dataset.jsonl"
MANIFEST_OUT = RESULTS / "reference_assets_manifest.json"


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _file_record(path: Path, *, do_hash: bool) -> dict:
    st = path.stat()
    rec = {"path": str(path.relative_to(REPO_ROOT)), "exists": True,
           "size_bytes": int(st.st_size), "mtime": int(st.st_mtime)}
    if do_hash:
        rec["sha256"] = _sha256(path)
    else:
        rec["sha256"] = None
        rec["sha256_deferred"] = True
    return rec


def build_manifest(*, hash_ckpt: bool = True) -> dict:
    ref = SPR.REAL_57M_SCALE10
    ckpts = {}
    for name in ("ckpt_step_0000157204.pt", "ckpt.pt"):
        p = REF_CKPT_DIR / name
        ckpts[name] = _file_record(p, do_hash=hash_ckpt) if p.exists() else {
            "path": str((REF_CKPT_DIR / name).relative_to(REPO_ROOT)), "exists": False}

    n_rows = None
    dataset_rec: dict = {"path": str(REF_DATASET.relative_to(REPO_ROOT)), "exists": False}
    if REF_DATASET.exists():
        n_rows = sum(1 for ln in REF_DATASET.read_text(encoding="utf-8").splitlines()
                     if ln.strip())
        dataset_rec = _file_record(REF_DATASET, do_hash=True)
        dataset_rec["row_count"] = n_rows

    return {
        "purpose": "DO NOT MODIFY these assets. They are the frozen 57M reference the "
                   "smaller-scale pilots (scale != 10) must never overwrite, prune, or "
                   "resume into.",
        "reference_scale": SPR.REFERENCE_SCALE,
        "reference_scale_path_id": ref.scale_path_id,
        "reference_arch": {
            "dim": ref.arch.dim, "n_layers": ref.arch.n_layers,
            "n_heads": ref.arch.n_heads, "head_dim": ref.arch.head_dim,
            "ffn_mult": ref.arch.ffn_mult,
            "factorized_emb_rank": ref.arch.factorized_emb_rank,
            "seq_len": ref.arch.seq_len},
        "reference_built_param_count": ref.built_param_count,
        "reference_checkpoints": ckpts,
        "reference_dataset": dataset_rec,
        "pilot_scale": 1,
        "pilot_scale_path_id": SPR.resolve_scale(1).scale_path_id,
        "pilot_isolation": {
            "run_dir": "runs/base/scale_1",
            "dataset": "results/scale_1/dataset.jsonl",
            "manifest": "results/scale_1/manifest.json",
            "note": "a non-reference scale writes ONLY under runs/base/scale_<id> and "
                    "results/scale_<id>/ -- never runs/base/main or "
                    "autonomous_growth_dataset.jsonl."},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write the reference-asset protection manifest.")
    ap.add_argument("--no-hash-ckpt", action="store_true",
                    help="record size+mtime only for the 1 GB checkpoints (hash deferred).")
    args = ap.parse_args(argv)
    manifest = build_manifest(hash_ckpt=not args.no_hash_ckpt)
    RESULTS.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ck = manifest["reference_checkpoints"].get("ckpt_step_0000157204.pt", {})
    ds = manifest["reference_dataset"]
    print(f"# reference manifest -> {MANIFEST_OUT}")
    print(f"# ckpt   {ck.get('path')}  size={ck.get('size_bytes')}  "
          f"sha256={(ck.get('sha256') or 'DEFERRED')[:16]}")
    print(f"# dataset {ds.get('path')}  rows={ds.get('row_count')}  "
          f"sha256={(ds.get('sha256') or '')[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
