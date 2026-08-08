#!/usr/bin/env python3
"""Prepare an immutable response-only SFT artifact from messages JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evolutionai.data.tokenizer import MultrenizerTokenizer
from sft_pipeline import prepare_sft_artifact, tokenizer_assets_fingerprint

TOKENIZER_ASSETS = Path(__file__).resolve().parents[4] / "data" / "tokenizer_assets"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tokenizer = MultrenizerTokenizer(TOKENIZER_ASSETS)
    manifest = prepare_sft_artifact(
        source_path=args.source,
        output_dir=args.output_dir,
        tokenizer=tokenizer,
        tokenizer_fingerprint=tokenizer_assets_fingerprint(TOKENIZER_ASSETS),
        seq_len=int(args.seq_len),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
