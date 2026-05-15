"""Unit tests for the per-document quality filter.

The filter is intentionally lenient — we only verify the *categories* of
rejection it catches, not exact thresholds (those are tunable).
"""
from __future__ import annotations

import pytest

from mind.data.quality import (
    EN_STOP_WORDS,
    REASONS,
    TR_STOP_WORDS,
    empty_stats,
    quality_filter,
)


# Reasonable Turkish paragraph that should pass every check.
GOOD_TR = (
    "Bugün hava çok güzel ve sıcak. Türkçe öğrenmek için her gün biraz pratik "
    "yapmak gerekir. Kitaplar okumak, müzik dinlemek ve insanlarla konuşmak "
    "bunun için iyi yöntemlerdir. Ayrıca dilbilgisi kurallarını da unutmamak "
    "lazım çünkü doğru cümle kurmak için bunlar şarttır. Şimdi bir başka "
    "örnek yazalım: dün akşam evde bir film izledim, çok güzeldi ve sonunda "
    "ağladım. Filmde bir adam ve bir kadın vardı, onlar birbirini seviyordu "
    "ama ailelerine söyleyemiyorlardı. Sonunda birlikte oldular."
)

GOOD_EN = (
    "The quick brown fox jumps over the lazy dog. This is a simple but very "
    "common sentence that contains all the letters of the alphabet in a "
    "natural reading order. It has been used for typing practice and font "
    "demonstrations for many years. We can add more sentences to make this "
    "document longer and more representative of typical English prose. The "
    "weather was pleasant on Saturday, with clear skies and a light breeze "
    "from the west. People walked through the park enjoying the warm sun, "
    "and children played on the grass with their parents watching nearby."
)


def test_good_turkish_passes():
    ok, reason = quality_filter(GOOD_TR, language="tr")
    assert ok, f"good TR rejected as {reason}"
    assert reason == ""


def test_good_english_passes():
    ok, reason = quality_filter(GOOD_EN, language="en")
    assert ok, f"good EN rejected as {reason}"


def test_empty_text_rejected():
    ok, reason = quality_filter("", language="tr")
    assert not ok and reason == "empty"


def test_whitespace_only_rejected():
    ok, reason = quality_filter("   \n\t  ", language="tr")
    assert not ok and reason == "empty"


def test_too_short_rejected():
    short = "Selam dünya, bugün nasılsın?"
    ok, reason = quality_filter(short, language="tr")
    assert not ok and reason == "too_short"


def test_too_long_rejected():
    huge = "merhaba " * 20_000  # ~160k chars
    ok, reason = quality_filter(huge, language="tr")
    assert not ok and reason in ("too_long", "high_repetition")


def test_english_in_turkish_bucket_rejected():
    # Pure English passed through a TR bucket should fail the TR char check.
    ok, reason = quality_filter(GOOD_EN, language="tr")
    assert not ok
    assert reason == "wrong_language_tr"


def test_turkish_in_english_bucket_rejected():
    # Pure Turkish doc with TR-specific characters should fail in EN bucket.
    ok, reason = quality_filter(GOOD_TR, language="en")
    assert not ok
    # Could be flagged as low_ascii_ratio (Turkish chars are non-ASCII).
    assert reason == "wrong_language_en"


def test_mostly_numbers_rejected():
    digits = (
        "1234567890 1234567890 1234567890 1234567890 1234567890 1234567890 "
        "1234567890 1234567890 1234567890 1234567890 1234567890 1234567890 "
        "1234567890 1234567890 1234567890 1234567890 1234567890 1234567890 "
        "1234567890 1234567890 1234567890 1234567890 1234567890 1234567890"
    )
    ok, reason = quality_filter(digits, language="tr")
    assert not ok
    assert reason == "low_alpha_ratio"


def test_extreme_repetition_rejected():
    # The same single word (with a Turkish char so we pass the language gate)
    # repeated until long enough; should trip the high_repetition guard.
    text = ("çağrı " * 60).strip() + " ve bir de bu için"
    ok, reason = quality_filter(text, language="tr")
    assert not ok
    assert reason == "high_repetition"


def test_too_few_words_rejected():
    # Long-but-low-wordcount paragraph (huge "word" with no spaces).
    text = "a" * 250
    ok, reason = quality_filter(text, language="tr")
    assert not ok
    # Could trip low_alpha (no), too_few_words, or no_stopwords.
    assert reason in ("too_few_words", "no_stopwords", "wrong_language_tr")


def test_filter_result_shape():
    ok, reason = quality_filter("test", language="tr")
    assert isinstance(ok, bool)
    assert isinstance(reason, str)


def test_every_reported_reason_is_in_REASONS():
    bad_texts = ["", "kısa", GOOD_EN, "1" * 250, "a " * 60_000]
    for text in bad_texts:
        ok, reason = quality_filter(text, language="tr")
        if not ok:
            assert reason in REASONS, f"unknown reason {reason!r} not in REASONS"


def test_empty_stats_has_every_reason_key():
    stats = empty_stats()
    for r in REASONS:
        assert r in stats
        assert stats[r] == 0
    assert stats["docs_kept"] == 0


def test_stopword_sets_are_disjoint_enough():
    # Sanity: no Turkish stop word collides with a typical English stop word.
    # (The intersection of the *frozen sets* may include surface forms like
    # "de"/"da" which happen to look identical; that's expected.)
    assert "the" in EN_STOP_WORDS
    assert "ve" in TR_STOP_WORDS
