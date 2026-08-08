"""Multrenizer-backed tokenizer adapter (plan §3.6, §6 Faz 1)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

from tokenizers import Tokenizer as HFTokenizer

from evolutionai.core.errors import RawFileFramingError, TokenizerError
from evolutionai.core.interfaces.tokenizer import Tokenizer

VOCAB_ALIGNMENT = 512

_RAW_FILE_OPEN = "<|file_raw|>"
_RAW_FILE_CLOSE = "<|/file_raw|>"
_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


class MultrenizerTokenizer(Tokenizer):
    """Multilingual tokenizer loaded from ``data/tokenizer_assets/``.

    Wraps the HuggingFace ``tokenizers`` library. The underlying tokenizer
    reports ``vocab_size=25679``; the padded size ``26112`` (= 25679 rounded
    up to the nearest 512-multiple, equivalently 204x128) is exposed instead
    because torch kernels (embedding matmul, softmax) run measurably faster
    when the vocab dimension is 128-aligned, and 512 = 4x128 preserves that
    alignment with extra headroom (433 reserved slots) for future tokens.
    Round-trip is byte-exact for any input the underlying tokenizer was
    trained on (multilingual, including Turkish).
    """

    def __init__(self, assets_dir: Path | str) -> None:
        self._assets_dir = Path(assets_dir)
        self._tokenizer_json = self._assets_dir / "tokenizer.json"
        if not self._tokenizer_json.exists():
            raise TokenizerError(f"tokenizer.json not found at {self._tokenizer_json}")
        try:
            self._hf = HFTokenizer.from_file(str(self._tokenizer_json))
        except Exception as exc:
            raise TokenizerError(f"Failed to load tokenizer: {exc}") from exc
        raw = self._hf.get_vocab_size()
        self.vocab_size = ((raw + VOCAB_ALIGNMENT - 1) // VOCAB_ALIGNMENT) * VOCAB_ALIGNMENT

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return self._hf.encode(text).ids

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        """Encode many documents at once.

        Delegates to the underlying HuggingFace ``tokenizers`` Rust
        backend's ``encode_batch``, which parallelises across all CPU
        cores via its internal Rayon thread pool. Empty inputs yield
        empty id lists. This is the multi-core path used by the corpus
        builder (``scripts/prepare_data.py``); the single-document
        ``encode`` is single-threaded and left unchanged for callers
        that tokenize one string at a time.
        """
        if not texts:
            return []
        return [enc.ids for enc in self._hf.encode_batch(list(texts))]

    def decode(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        return self._hf.decode(list(ids))

    @cached_property
    def special_token_ids(self) -> dict[str, int]:
        """Map of special-token literal string -> token id, cached at load time.

        Stable across runs because it is derived from the loaded vocabulary.
        Includes the four core tokens (``<s>``, ``</s>``, ``<pad>``, ``<unk>``)
        and every token present in the loaded ``additional_special_tokens``
        map. Names that are not in the loaded vocab are silently absent.
        """
        vocab = self._hf.get_vocab()
        out: dict[str, int] = {}
        for name, idx in vocab.items():
            if name.startswith("<") and name.endswith(">"):
                out[name] = idx
        return out

    def _inverse_vocab(self) -> dict[int, str]:
        """Cached id -> token-string map. The HF vocab is fixed for a loaded
        tokenizer, so build the inverse ONCE and reuse it -- the previous code
        rebuilt the whole O(vocab) dict on every ``_byte_token_value`` call, i.e.
        once per byte token while walking a raw-file id stream."""
        cached = getattr(self, "_inverse_vocab_cache", None)
        if cached is None:
            cached = {idx: tok for tok, idx in self._hf.get_vocab().items()}
            self._inverse_vocab_cache = cached
        return cached

    def _byte_token_value(self, token_id: int) -> int | None:
        """Return the byte value (0-255) for a ``<0xNN>`` byte token, or None.

        Looks up the underlying token string by id and validates that it
        matches the byte-token shape. Returns ``None`` for any token that
        is not a byte token.
        """
        inverse = self._inverse_vocab()
        tok = inverse.get(token_id)
        if tok is None:
            return None
        match = _BYTE_TOKEN_RE.match(tok)
        if match is None:
            return None
        return int(match.group(1), 16)

    def encode_raw_file(self, payload: bytes) -> list[int]:
        """Encode an arbitrary byte payload using the raw-file framing contract.

        The result is ``[<|file_raw|>, <0xNN>, <0xNN>, ..., <0xNN>, <|/file_raw|>]``
        where each byte of ``payload`` is emitted as the corresponding
        ``<0xNN>`` byte token. The framing sentinels are required so the
        decoder can locate the byte region without a length field.

        An empty payload returns the two sentinels with no byte tokens in
        between (the framing is still emitted so the decoder sees a valid
        framed region).
        """
        open_id = self.special_token_ids.get(_RAW_FILE_OPEN)
        close_id = self.special_token_ids.get(_RAW_FILE_CLOSE)
        if open_id is None or close_id is None:
            raise RawFileFramingError(
                "raw-file framing sentinels are not in the loaded vocabulary; "
                f"expected {_RAW_FILE_OPEN!r} and {_RAW_FILE_CLOSE!r}"
            )
        ids: list[int] = [open_id]
        for byte_value in payload:
            byte_token = f"<0x{byte_value:02X}>"
            token_id = self._hf.token_to_id(byte_token)
            if token_id is None:
                raise RawFileFramingError(
                    f"byte token {byte_token!r} is not in the loaded vocabulary; "
                    "the tokenizer must be trained with byte_fallback=true"
                )
            ids.append(token_id)
        ids.append(close_id)
        return ids

    def decode_raw_file(self, ids: Sequence[int]) -> bytes:
        """Decode a raw-file framed id sequence back to the original bytes.

        Walks byte-token ids directly (NOT through ``tokenizers.decode``)
        so non-UTF-8 byte payloads round-trip losslessly. The HF
        ``ByteFallback`` decoder joins adjacent byte tokens via
        ``String::from_utf8``; if the byte sequence is not valid UTF-8 each
        byte becomes a separate U+FFFD replacement character. This method
        bypasses that path entirely.

        Raises ``RawFileFramingError`` on a missing sentinel, an extra
        sentinel, or any non-byte token between the opening and closing
        sentinels.
        """
        open_id = self.special_token_ids.get(_RAW_FILE_OPEN)
        close_id = self.special_token_ids.get(_RAW_FILE_CLOSE)
        if open_id is None or close_id is None:
            raise RawFileFramingError(
                "raw-file framing sentinels are not in the loaded vocabulary"
            )
        id_list = list(ids)
        if not id_list or id_list[0] != open_id:
            raise RawFileFramingError(
                f"raw-file id sequence must start with {_RAW_FILE_OPEN!r}"
            )
        if id_list[-1] != close_id:
            raise RawFileFramingError(
                f"raw-file id sequence must end with {_RAW_FILE_CLOSE!r}"
            )
        out = bytearray()
        for token_id in id_list[1:-1]:
            byte_value = self._byte_token_value(token_id)
            if byte_value is None:
                raise RawFileFramingError(
                    f"token id {token_id} is not a <0xNN> byte token; "
                    "raw-file regions may contain only byte tokens"
                )
            out.append(byte_value)
        return bytes(out)


__all__ = ["MultrenizerTokenizer", "Tokenizer"]
