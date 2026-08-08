#!/usr/bin/env python3
"""Stream-sample a TR/EN text corpus for tokenizer training.

Streams the public datasets listed in ``SOURCES`` below (TR + EN web/
wiki corpora -- the same sources the model pretrains on), cleans +
dedups, and writes a plain-text corpus for `spm_train`. The produced
tokenizer + corpus artifacts are pinned by the data manifest
(``manifest.json``, base plan Phase 1) -- THAT is the record of what
was trained on; no old-project artifact is a decision source. Writes
INCREMENTALLY (kill-safe). SP's `shuffle_input_sentence=true` handles
ordering, so file-level interleave is not required.

Run: PYTHONPATH=. python3 scripts/prepare_tokenizer_corpus.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from datasets import load_dataset

OUT_DIR = Path("data/tokenizer_corpus")
N_PER_LANG = 500_000
MIN_CHARS = 16
MAX_CHARS = 8192
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_HTML = re.compile(r"<[^>]+>")


def _clean(text: str) -> str | None:
    if not text:
        return None
    text = _HTML.sub(" ", text)
    text = _CTRL.sub("", text)
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = re.sub(r" {2,}", " ", text).strip()
    if not (MIN_CHARS <= len(text) <= MAX_CHARS):
        return None
    return text


def _stream(fh, repo: str, config: str | None, n: int, seen: set) -> int:
    print(f"[stream] {repo} (config={config}) target={n} ...", flush=True)
    ds = load_dataset(repo, config, split="train", streaming=True)
    kept = scanned = 0
    for row in ds:
        scanned += 1
        text = row.get("text") or row.get("content")
        line = _clean(text) if isinstance(text, str) else None
        if line is None:
            continue
        h = hashlib.sha1(line.encode("utf-8")).digest()
        if h in seen:
            continue
        seen.add(h)
        fh.write(line + "\n")
        kept += 1
        if kept % 100_000 == 0:
            fh.flush()
            print(f"  [{repo}] kept {kept:>9,} / scanned {scanned:>9,}", flush=True)
        if kept >= n:
            break
    fh.flush()
    print(f"[stream] {repo} DONE: kept {kept:,} (scanned {scanned:,})", flush=True)
    return kept


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    corpus_path = OUT_DIR / "corpus.txt"
    seen: set = set()
    with corpus_path.open("w", encoding="utf-8") as fh:
        n_tr = _stream(fh, "lumees/turkish-corpus-100b", "pretrain", N_PER_LANG, seen)
        n_en = _stream(fh, "HuggingFaceFW/fineweb_edu_100BT-shuffled", None, N_PER_LANG, seen)
    raw = corpus_path.read_bytes()
    stats = {"tr_lines": n_tr, "en_lines": n_en, "total_lines": n_tr + n_en,
             "total_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    (OUT_DIR / "corpus_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[done] {n_tr:,} TR + {n_en:,} EN = {n_tr + n_en:,} lines, "
          f"{len(raw) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
