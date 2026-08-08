#!/usr/bin/env python3
"""Build the HuggingFace `tokenizers` runtime from the SentencePiece model.

Builds the runtime FROM SCRATCH (LlamaConverter pattern) so the
byte_fallback decoder is NOT silently dropped. Reads the SP .model protobuf
directly for vocab + scores + byte-fallback pieces.

Run: PYTHONPATH=. python3 scripts/build_hf_tokenizer.py
"""

from __future__ import annotations

import json
from pathlib import Path

from sentencepiece import sentencepiece_model_pb2 as pb2
from tokenizers import Tokenizer, decoders, pre_tokenizers, processors
from tokenizers.models import Unigram

ASSETS = Path("data/tokenizer_assets")
SP_MODEL = ASSETS / "tokenizer.model"


def main() -> None:
    proto = pb2.ModelProto()
    proto.ParseFromString(SP_MODEL.read_bytes())
    vocab = [(p.piece, p.score) for p in proto.pieces]

    tok = Tokenizer(Unigram(vocab, unk_id=0, byte_fallback=True))
    # Encoder side: SP metaspace, no dummy-prefix prepend (matches training).
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never")
    # Decoder side: undo metaspace -> bytes -> fuse. NO Strip (add_dummy_prefix=false).
    tok.decoder = decoders.Sequence([
        decoders.Replace("▁", " "),
        decoders.ByteFallback(),
        decoders.Fuse(),
    ])
    # NO post-processor: this tokenizer is purely lossless. BOS/EOS framing
    # is a training-pipeline concern (the loop adds them), so encode/decode
    # stays byte-exact for decode(encode(x))==x.
    tok.save(str(ASSETS / "tokenizer.json"))

    # Special-tokens map + minimal config for the HF Fast wrapper.
    named = [p.piece for p in proto.pieces
             if p.piece.startswith("<") and p.piece.endswith(">")]
    (ASSETS / "special_tokens_map.json").write_text(json.dumps({
        "unk_token": "<unk>", "bos_token": "<s>", "eos_token": "</s>",
        "pad_token": "<pad>", "mask_token": "<mask>",
    }, indent=2))
    (ASSETS / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 8192,
        "unk_token": "<unk>", "bos_token": "<s>", "eos_token": "</s>",
        "pad_token": "<pad>", "mask_token": "<mask>",
        "clean_up_tokenization_spaces": False,
    }, indent=2))
    print(f"[done] wrote tokenizer.json (+config, +special_map); "
          f"vocab={tok.get_vocab_size()}, named_specials={len(named)}")


if __name__ == "__main__":
    main()
