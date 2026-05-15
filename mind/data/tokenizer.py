"""Tokenizer wrapper — loads the pretrained Unigram from `tokenizer/v2/`.

Master plan §8.3 — this project does NOT train a tokenizer. We use
`fzengin18/multrenizer` (Unigram), a local copy of which ships in the repo
under `tokenizer/v2/`. This module just wraps HuggingFace's
`PreTrainedTokenizerFast` and exposes:

  - `load_tokenizer()` — singleton getter.
  - `encode(text, add_bos=True)` / `decode(ids)`.
  - `apply_chat(messages, add_generation_prompt=False)` — chat template helper.
  - `vocab_info()` — sizes + key special-token IDs for diagnostics.

The model's `vocab_size` (config) is 128-aligned to 26,112; the tokenizer's
effective size (`len(tokenizer)`) is ≤ 26,112 so we always have headroom.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from transformers import PreTrainedTokenizerFast

from mind.config import PATHS


# These special tokens MUST exist in the tokenizer — checked in verify.
REQUIRED_SPECIALS = (
    "<s>", "</s>", "<unk>", "<pad>",
    "<|system|>", "<|user|>", "<|assistant|>", "<|end|>",
    "<think>", "</think>",
    "<tool_call>", "</tool_call>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
    "<|tr|>", "<|en|>",
)


@lru_cache(maxsize=1)
def load_tokenizer() -> PreTrainedTokenizerFast:
    """Load the project's Unigram tokenizer from `tokenizer/v2/`.

    Cached — repeated calls return the same instance.
    """
    return PreTrainedTokenizerFast.from_pretrained(str(PATHS.tokenizer))


def encode(text: str, add_bos: bool = True) -> list[int]:
    tok = load_tokenizer()
    ids = tok.encode(text, add_special_tokens=False)
    if add_bos:
        ids = [tok.bos_token_id, *ids]
    return ids


def decode(ids: list[int], skip_special_tokens: bool = False) -> str:
    tok = load_tokenizer()
    return tok.decode(ids, skip_special_tokens=skip_special_tokens)


def apply_chat(
    messages: list[dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    """Render a list of {role, content} dicts via the tokenizer's chat template."""
    tok = load_tokenizer()
    return tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


def vocab_info() -> dict[str, Any]:
    """Diagnostic snapshot of tokenizer state — used by the verify script."""
    tok = load_tokenizer()
    specials = {t: tok.convert_tokens_to_ids(t) for t in REQUIRED_SPECIALS}
    return {
        "tokenizer_class": tok.__class__.__name__,
        "vocab_size_base": tok.vocab_size,
        "vocab_size_total": len(tok),
        "added_vocab_count": len(tok.get_added_vocab()),
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id,
        "unk_token_id": tok.unk_token_id,
        "specials": specials,
        "model_max_length": tok.model_max_length,
    }
