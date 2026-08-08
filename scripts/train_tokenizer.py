#!/usr/bin/env python3
"""Train the SentencePiece Unigram tokenizer (byte-fallback, lossless).

Produces data/tokenizer_assets/tokenizer.model + tokenizer.vocab from the
streamed corpus. Plain names (no version suffix). Config per the approved
plan with the corrections (identity normalization, byte_fallback, no
dummy-prefix, split_digits).

Run: PYTHONPATH=. python3 scripts/train_tokenizer.py
"""

from __future__ import annotations

from pathlib import Path

import sentencepiece as spm

CORPUS = "data/tokenizer_corpus/corpus.txt"
PREFIX = "data/tokenizer_assets/tokenizer"
VOCAB_SIZE = 26112

# Named control tokens (the organized block; the 217 ad-hoc utility tokens
# are dropped — byte_fallback covers emoji). unk/bos/eos/pad come from the
# id flags; <mask> is a control symbol. Everything else is user-defined.
NAMED = [
    "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|sep|>",
    "<think>", "</think>", "<|step|>", "<|reflection|>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<|code|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
    "<|tr|>", "<|en|>", "<|context|>", "<|/context|>", "<|cite|>",
    "<|image|>", "<|audio|>", "<|video|>", "<|file|>",
    "<|file_raw|>", "<|/file_raw|>",
    "<|json|>", "<|table|>", "<|bos|>", "<|eos|>",
]
RESERVED = [f"<|reserved_{i}|>" for i in range(64)]
USER_DEFINED = NAMED + RESERVED


def main() -> None:
    Path("data/tokenizer_assets").mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=CORPUS,
        model_prefix=PREFIX,
        vocab_size=VOCAB_SIZE,
        model_type="unigram",
        character_coverage=1.0,
        byte_fallback=True,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        add_dummy_prefix=False,
        split_digits=True,
        split_by_unicode_script=True,
        split_by_whitespace=True,
        max_sentence_length=4096,
        shuffle_input_sentence=True,
        input_sentence_size=150_000,
        seed_sentencepiece_size=200_000,
        train_extremely_large_corpus=False,
        num_threads=8,
        unk_id=0, bos_id=1, eos_id=2, pad_id=3,
        unk_piece="<unk>", bos_piece="<s>", eos_piece="</s>", pad_piece="<pad>",
        control_symbols=["<mask>"],
        user_defined_symbols=USER_DEFINED,
    )
    print(f"[done] wrote {PREFIX}.model + {PREFIX}.vocab (vocab_size={VOCAB_SIZE})")


if __name__ == "__main__":
    main()
