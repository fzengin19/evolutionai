"""MultrenizerTokenizer tests (plan §3.6 Tokenizer ABC, §6 Faz 1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from evolutionai.core.errors import TokenizerError
from evolutionai.core.interfaces.tokenizer import Tokenizer
from evolutionai.data.tokenizer import MultrenizerTokenizer


@pytest.fixture
def assets_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "tokenizer_assets"


@pytest.mark.unit
def test_vocab_size_is_padded_to_128_multiple(assets_dir: Path) -> None:
    """Vocab exposed as 26112 (25679 padded up to nearest 128-multiple)."""
    tok = MultrenizerTokenizer(assets_dir)
    assert tok.vocab_size == 26112
    assert tok.vocab_size % 128 == 0


@pytest.mark.unit
def test_encode_round_trip(assets_dir: Path) -> None:
    tok = MultrenizerTokenizer(assets_dir)
    text = "Merhaba d\u00fcnya"
    ids = tok.encode(text)
    assert isinstance(ids, list)
    assert all(isinstance(i, int) for i in ids)
    assert all(0 <= i < 26112 for i in ids)
    assert tok.decode(ids) == text


@pytest.mark.unit
def test_encode_empty_string(assets_dir: Path) -> None:
    tok = MultrenizerTokenizer(assets_dir)
    assert tok.encode("") == []


@pytest.mark.unit
def test_decode_empty_list(assets_dir: Path) -> None:
    tok = MultrenizerTokenizer(assets_dir)
    assert tok.decode([]) == ""


@pytest.mark.unit
def test_isinstance_tokenizer_abc(assets_dir: Path) -> None:
    tok = MultrenizerTokenizer(assets_dir)
    assert isinstance(tok, Tokenizer)


@pytest.mark.unit
def test_implements_tokenizer_abc() -> None:
    assert issubclass(MultrenizerTokenizer, Tokenizer)


@pytest.mark.unit
def test_missing_tokenizer_json_raises(tmp_path: Path) -> None:
    with pytest.raises(TokenizerError):
        MultrenizerTokenizer(tmp_path)
