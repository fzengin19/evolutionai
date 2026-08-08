"""Tokenizer rebuild verification gate (plan §G).

Three sub-gates over the rebuilt byte-fallback tokenizer:

  G.1 round-trip stress (decode(encode(x)) == x) for TR/EN/ZWJ/VS/CJK/RTL/BOM/
      whitespace/raw-file bytes.
  G.2 zero-UNK assertion on a stress corpus.
  G.3 STRUCTURAL inspection of the HF runtime decoder chain — catches the
      silent byte_fallback drop and the wrong decoder order.

The text path reserves exactly one codepoint — U+2581 (the metaspace marker),
which the decoder turns back into a space (the standard SentencePiece/Llama
property). Arbitrary/binary content that must survive U+2581 byte-exactly goes
through the raw-file channel (encode_raw_file/decode_raw_file), which is tested
to round-trip every one of the 256 byte values.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from pathlib import Path

import pytest

from evolutionai.core.errors import RawFileFramingError
from evolutionai.data.tokenizer import MultrenizerTokenizer


ASSETS_DIR = Path(__file__).resolve().parents[2] / "data" / "tokenizer_assets"

METASPACE = "▁"  # the one codepoint the text path reserves (decodes to space)


@pytest.fixture(scope="module")
def TOK() -> Iterator[MultrenizerTokenizer]:
    """Construct the tokenizer once per module from the committed assets."""
    assert (ASSETS_DIR / "tokenizer.json").exists(), (
        "tokenizer.json missing -- run scripts/build_hf_tokenizer.py"
    )
    yield MultrenizerTokenizer(ASSETS_DIR)


@pytest.mark.properties
def test_g3_decoder_chain_has_byte_fallback_and_replace(TOK: MultrenizerTokenizer) -> None:
    """G.3 structural: decoder chain MUST contain ByteFallback + Replace(U+2581,' ').

    Catches the silent byte_fallback drop at the structural level, independent
    of any round-trip behaviour. Inspects the serialized JSON because the HF
    Python decoder objects do not expose their children as attributes.
    """
    dec = json.loads(TOK._hf.to_str())["decoder"]
    assert dec["type"] == "Sequence", f"top decoder is {dec['type']}, not Sequence"
    chain = dec["decoders"]
    assert chain[0]["type"] == "Replace" and chain[0].get("pattern", {}).get("String") == METASPACE, (
        f"first decoder must be Replace(U+2581,' '); got {chain[0]!r}"
    )
    assert any(d["type"] == "ByteFallback" for d in chain), (
        "ByteFallback missing from decoder chain; SP->HF conversion dropped byte_fallback"
    )
    assert not any(d["type"] == "Strip" for d in chain), (
        "Strip is in the chain; would delete a genuine leading space and break round-trip"
    )


@pytest.mark.properties
def test_g3_unigram_byte_fallback_field_is_true(TOK: MultrenizerTokenizer) -> None:
    """G.3 structural: SP trainer_spec.byte_fallback MUST be True.

    Reads the SP .model protobuf directly because the HF Python Unigram
    object does not expose a .byte_fallback attribute.
    """
    sp_model = ASSETS_DIR / "tokenizer.model"
    assert sp_model.exists(), "tokenizer.model missing -- run scripts/train_tokenizer.py"
    from sentencepiece import sentencepiece_model_pb2

    proto = sentencepiece_model_pb2.ModelProto()
    proto.ParseFromString(sp_model.read_bytes())
    assert proto.trainer_spec.byte_fallback, (
        "SP trainer_spec.byte_fallback is False; was the model retrained without "
        "--byte_fallback=true?"
    )
    assert proto.trainer_spec.model_type == 1, "expected Unigram (model_type=1)"


@pytest.mark.properties
def test_g3_all_byte_tokens_present(TOK: MultrenizerTokenizer) -> None:
    """G.3 structural: all 256 <0xNN> byte tokens MUST be in the vocab."""
    vocab = TOK._hf.get_vocab()
    for byte_value in range(256):
        assert f"<0x{byte_value:02X}>" in vocab, (
            f"byte token <0x{byte_value:02X}> missing from vocab"
        )


@pytest.mark.properties
def test_g2_no_unk_emitted_for_stress_corpus(TOK: MultrenizerTokenizer) -> None:
    """G.2: with byte_fallback=true, no input can produce <unk>."""
    stress = [
        "Istanbul",
        "\u0130stanbul",
        "Ankara'da bir g\u00fcn",
        "\U0001F1F9\U0001F1F7",
        "\U0001F468‍\U0001F469‍\U0001F467",
        "❤️",
        "你好世界",
        "שלום",
        "﻿start",
        "  multiple   spaces  ",
    ]
    unk_id = TOK.special_token_ids.get("<unk>")
    assert unk_id is not None, "<unk> not in vocab"
    for line in stress:
        ids = TOK.encode(line)
        assert unk_id not in ids, f"<unk> emitted for {line!r}: ids {ids!r}"


@pytest.mark.properties
def test_g1_roundtrip_random_samples(TOK: MultrenizerTokenizer) -> None:
    """G.1: 10K random samples, decode(encode(s)) == s byte-exactly.

    Excludes U+2581: it is the metaspace marker the text path reserves (it
    decodes back to a space). Content needing U+2581 uses the raw-file channel.
    """
    rng = random.Random(42)
    printable = [
        chr(c) for c in range(0x110000)
        if (chr(c).isprintable() or c in (0x09, 0x0A, 0x0D)) and c != 0x2581
    ]
    for _ in range(10_000):
        s = "".join(rng.choices(printable, k=rng.randint(0, 256)))
        ids = TOK.encode(s)
        decoded = TOK.decode(ids)
        assert decoded == s, f"round-trip failed for {s!r}"


@pytest.mark.properties
def test_g1_roundtrip_turkish_special_chars(TOK: MultrenizerTokenizer) -> None:
    """G.1: Turkish dotted/dotless I round-trip across positions."""
    cases = [
        "\u0130stanbul",
        "izmir",
        "Ankara",
        "Isparta",
        "\u0131spanak",
        "T\u00dcRK\u0130YE",
        "T\u00fcrkiye'nin ba\u015fkenti Ankara'd\u0131r.",
        "\u0130\u011eI\u0131",
        "  \u0130stanbul  ",
        "i.\u0130.\u0131.I",
    ]
    for s in cases:
        ids = TOK.encode(s)
        assert TOK.decode(ids) == s, f"TR case failed: {s!r}"


@pytest.mark.properties
def test_g1_roundtrip_flag_zwj_vs16_emoji(TOK: MultrenizerTokenizer) -> None:
    """G.1: multi-codepoint flags + ZWJ + variation-selector emoji round-trip."""
    cases = [
        "\U0001F1F9\U0001F1F7",
        "\U0001F1FA\U0001F1F8",
        "\U0001F1EF\U0001F1F5",
        "\U0001F468‍\U0001F469‍\U0001F467",
        "\U0001F469‍\U0001F4BB",
        "\U0001F3F3️‍\U0001F308",
        "❤️",
        "✌️",
    ]
    for s in cases:
        ids = TOK.encode(s)
        assert TOK.decode(ids) == s, f"emoji case failed: {s!r}"


@pytest.mark.properties
def test_g1_roundtrip_cjk_rtl_combining(TOK: MultrenizerTokenizer) -> None:
    """G.1: CJK + RTL + combining marks + 4-byte UTF-8 round-trip."""
    cases = [
        "你好世界",
        "日本語テスト",
        "한국어",
        "שלום עולם",
        "مرحبا بالعالم",
        "n̈",
        "Z͓",
        "\U0001D4D3\U0001D558\U0001D55A\U0001D55A\U0001D55C",
        "\U0001F3F4\U000E0067\U000E0062\U000E0065\U000E006E\U000E0067\U000E007F",
    ]
    for s in cases:
        ids = TOK.encode(s)
        assert TOK.decode(ids) == s, f"unicode case failed: {s!r}"


@pytest.mark.properties
def test_g1_roundtrip_whitespace(TOK: MultrenizerTokenizer) -> None:
    """G.1: leading/trailing/repeated/tab/newline whitespace round-trip."""
    cases = [
        "",
        " ",
        "  ",
        "\n",
        "\t\t\t",
        "  hello  ",
        "a\n\n\nb",
        "  multiple   spaces   here  ",
        "\thello\nworld\n",
        " line1\n  line2\n   line3",
        "\n\n  leading-ws  \n\n",
    ]
    for s in cases:
        ids = TOK.encode(s)
        assert TOK.decode(ids) == s, f"whitespace case failed: {s!r}"


@pytest.mark.properties
def test_g1_raw_file_bytes_roundtrip(TOK: MultrenizerTokenizer) -> None:
    """G.1: raw-file framing round-trip via encode_raw_file/decode_raw_file.

    decode_raw_file walks byte-token ids directly so non-UTF-8 payloads
    round-trip losslessly even though the HF ByteFallback decoder corrupts
    invalid UTF-8 sequences.
    """
    payloads = [
        b"",
        b"hello",
        b"\x00\x01\x02\xff\xfe",
        b"<|/file_raw|>",
        bytes(range(256)),
        "T\u00fcrk\u00e7e \u0130\u00e7erik \U0001F30D".encode("utf-8"),
        b"\xe2\x96\x81",  # UTF-8 of U+2581 (metaspace) -- byte-exact via raw channel
        b"\x00" * 1000,
    ]
    for p in payloads:
        ids = TOK.encode_raw_file(p)
        assert TOK.decode_raw_file(ids) == p, f"raw-file round-trip failed: {p!r}"


@pytest.mark.properties
def test_g1_raw_file_safety_sentinel_inside_payload(TOK: MultrenizerTokenizer) -> None:
    """G.1: a payload containing the literal 16-byte closing sentinel
    <|/file_raw|> must byte-tokenize, not be confused for the real sentinel.
    """
    payload = b"AAA<|/file_raw|>BBB"
    ids = TOK.encode_raw_file(payload)
    assert ids[0] == TOK.special_token_ids["<|file_raw|>"]
    assert ids[-1] == TOK.special_token_ids["<|/file_raw|>"]
    assert TOK.decode_raw_file(ids) == payload


@pytest.mark.properties
def test_g1_raw_file_rejects_non_byte_in_region(TOK: MultrenizerTokenizer) -> None:
    """G.1: decode_raw_file raises if a non-byte token is inside the region."""
    open_id = TOK.special_token_ids["<|file_raw|>"]
    close_id = TOK.special_token_ids["<|/file_raw|>"]
    s_id = TOK.special_token_ids["<s>"]
    with pytest.raises(RawFileFramingError):
        TOK.decode_raw_file([open_id, s_id, close_id])


@pytest.mark.properties
def test_g1_raw_file_rejects_missing_close(TOK: MultrenizerTokenizer) -> None:
    """G.1: decode_raw_file raises if the closing sentinel is missing."""
    open_id = TOK.special_token_ids["<|file_raw|>"]
    byte_id = TOK._hf.token_to_id("<0x41>")
    with pytest.raises(RawFileFramingError):
        TOK.decode_raw_file([open_id, byte_id])


@pytest.mark.properties
def test_special_token_ids_contains_core(TOK: MultrenizerTokenizer) -> None:
    """G.1: the four core tokens + the two raw-file sentinels are in the vocab."""
    for name in ("<unk>", "<s>", "</s>", "<pad>", "<|file_raw|>", "<|/file_raw|>"):
        assert name in TOK.special_token_ids, f"missing core special: {name}"
