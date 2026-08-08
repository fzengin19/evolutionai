#!/usr/bin/env python3
"""One-time vendoring of the BLiMP + TurBLiMP minimal-pair eval sets.

The permanent capability pipeline must be OFFLINE (a network-bound eval can
hang the auto-trigger). This script downloads a FIXED, deterministic sample
of each set ONCE and writes it to data/eval_minimal_pairs/ as plain JSON
(JSON is not scanned by the naming gate, so Turkish TurBLiMP sentences are
fine). Run it once with network; after that every eval is local.

Deterministic = the first N rows per category (no randomness), so scores
are comparable across checkpoints. Output schema per file::

    {"dataset": "blimp", "about": "...",
     "pairs": [{"category": <str>, "good": <str>, "bad": <str>}, ...]}

Usage:  python scripts/vendor_eval_data.py
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

OUT_DIR = Path("data/eval_minimal_pairs")
N_PER_BLIMP = 20
N_PER_TURBLIMP = 50

BLIMP_RAW = "https://raw.githubusercontent.com/alexwarstadt/blimp/master/data/{}.jsonl"
BLIMP_API = "https://api.github.com/repos/alexwarstadt/blimp/contents/data"


def _http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "eval-vendor"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def vendor_blimp() -> Path:
    print("# BLiMP: listing paradigms ...", flush=True)
    listing = json.loads(_http_get(BLIMP_API).decode())
    uids = sorted(e["name"][:-6] for e in listing if e["name"].endswith(".jsonl"))
    print(f"# BLiMP: {len(uids)} paradigms, {N_PER_BLIMP} pairs each", flush=True)
    pairs: list[dict] = []
    for i, uid in enumerate(uids, 1):
        try:
            lines = _http_get(BLIMP_RAW.format(uid)).decode().splitlines()
        except Exception as exc:
            print(f"  skip {uid}: {exc}", flush=True)
            continue
        for line in lines[:N_PER_BLIMP]:
            d = json.loads(line)
            pairs.append({
                "category": d.get("linguistics_term", uid),
                "good": d["sentence_good"],
                "bad": d["sentence_bad"],
            })
        if i % 15 == 0:
            print(f"  ... {i}/{len(uids)}", flush=True)
    out = OUT_DIR / "blimp.json"
    out.write_text(json.dumps(
        {"dataset": "blimp",
         "about": f"BLiMP English minimal pairs, first {N_PER_BLIMP} per paradigm "
                  "(deterministic). good must score higher than bad.",
         "pairs": pairs}, ensure_ascii=True), encoding="utf-8")
    print(f"# BLiMP -> {out}  ({len(pairs)} pairs)", flush=True)
    return out


def vendor_turblimp() -> Path:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    phenomena = [
        "anaphor_agreement", "argument_structure_ditransitive",
        "argument_structure_transitive", "binding", "determiners", "ellipsis",
        "irregular_forms", "island_effects", "nominalization", "npi_licensing",
        "passives", "quantifiers", "relative_clauses", "scrambling",
        "subject_agreement", "suspended_affixation",
    ]
    print(f"# TurBLiMP: {len(phenomena)} phenomena, {N_PER_TURBLIMP} pairs each",
          flush=True)
    pairs: list[dict] = []
    for ph in phenomena:
        try:
            path = hf_hub_download(
                "juletxara/turblimp", f"data/{ph}-00000-of-00001.parquet",
                repo_type="dataset",
            )
            df = pd.read_parquet(path).head(N_PER_TURBLIMP)
        except Exception as exc:
            print(f"  skip {ph}: {exc}", flush=True)
            continue
        for _, row in df.iterrows():
            pairs.append({
                "category": ph,
                "good": str(row["sentence_good"]),
                "bad": str(row["sentence_bad"]),
            })
    out = OUT_DIR / "turblimp.json"
    out.write_text(json.dumps(
        {"dataset": "turblimp",
         "about": f"TurBLiMP Turkish minimal pairs, first {N_PER_TURBLIMP} per "
                  "phenomenon (deterministic). good must score higher than bad.",
         "pairs": pairs}, ensure_ascii=True), encoding="utf-8")
    print(f"# TurBLiMP -> {out}  ({len(pairs)} pairs)", flush=True)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vendor_blimp()
    vendor_turblimp()
    print("# done. vendored sets are now offline under data/eval_minimal_pairs/",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
