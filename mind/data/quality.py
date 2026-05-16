"""Per-document quality filter for the V0 dev corpus.

Both upstream sources (`lumees/turkish-corpus-100b`, `fineweb_edu_100BT`) are
already heavily filtered, so this is a *cheap second line of defense* against
the docs that slipped through: too-short menus, too-long CSV dumps, the
wrong-language doc in the wrong bucket, the high-repetition junk that
sometimes leaks from web crawls.

The filter is intentionally lenient — anything aggressive would starve the
pipeline (the prep would never reach the target token count). Empirically a
healthy filter keeps ≥ 80% of input docs.

Public API:
  - `FilterResult = (passed: bool, reason: str)` — `reason` is empty when passed.
  - `quality_filter(text, language)` — returns a FilterResult.
  - `REASONS` — tuple of every possible rejection reason; used by UI / stats.
"""
from __future__ import annotations

from collections import Counter
from typing import Literal

Language = Literal["tr", "en"]


# --- Tunables (kept loose; tightening starves the pipeline) -----------------

MIN_LEN_CHARS = 200
MAX_LEN_CHARS = 100_000
MIN_WORD_COUNT = 20
MAX_TOP_WORD_SHARE = 0.25     # top word can't be more than 25% of doc
MIN_ALPHA_RATIO = 0.5         # at least half of chars must be letters
MIN_TR_CHAR_RATIO = 0.005     # at least 1 in 200 chars must be Turkish-specific
MIN_ASCII_RATIO_EN = 0.85
MAX_TR_CHAR_RATIO_EN = 0.01    # EN bucket rejects ≥1% Turkish-specific chars
MIN_STOPWORD_HITS = 1         # ≥1 common stop word must appear


TURKISH_CHARS = frozenset("çÇşŞğĞüÜöÖıİ")
TR_STOP_WORDS = frozenset({
    "ve", "bir", "bu", "için", "ile", "de", "da", "mi", "mı", "mu", "mü",
    "ne", "ki", "şu", "o", "ben", "sen", "biz", "siz", "onlar",
    "ama", "fakat", "ancak", "çünkü", "yani", "veya", "gibi", "kadar",
})
EN_STOP_WORDS = frozenset({
    "the", "of", "and", "a", "to", "in", "is", "that", "for", "it",
    "as", "was", "with", "be", "by", "on", "not", "this", "are", "or",
    "from", "an", "but", "have", "has", "had",
})


REASONS = (
    "empty",
    "too_short",
    "too_long",
    "too_few_words",
    "low_alpha_ratio",
    "wrong_language_tr",
    "wrong_language_en",
    "high_repetition",
    "no_stopwords",
)


FilterResult = tuple[bool, str]


def quality_filter(text: str, language: Language = "tr") -> FilterResult:
    """Return (passed, reason). Reason is empty if passed."""
    if not text or text.isspace():
        return False, "empty"

    n = len(text)
    if n < MIN_LEN_CHARS:
        return False, "too_short"
    if n > MAX_LEN_CHARS:
        return False, "too_long"

    # Alpha ratio — guards against numeric dumps, code, symbol salad.
    alpha = sum(1 for c in text if c.isalpha())
    if alpha / n < MIN_ALPHA_RATIO:
        return False, "low_alpha_ratio"

    # Language-specific character distribution check.
    if language == "tr":
        tr_chars = sum(1 for c in text if c in TURKISH_CHARS)
        if tr_chars / n < MIN_TR_CHAR_RATIO:
            return False, "wrong_language_tr"
    elif language == "en":
        ascii_chars = sum(1 for c in text if c.isascii())
        if ascii_chars / n < MIN_ASCII_RATIO_EN:
            return False, "wrong_language_en"
        # Reject TR-flavored text leaking into the EN bucket: even a Turkish
        # doc that happens to be mostly ASCII (e.g. heavy in plain letters)
        # will still hit this threshold if any ç/ş/ğ/ü/ö/ı density is present.
        tr_chars = sum(1 for c in text if c in TURKISH_CHARS)
        if tr_chars / n > MAX_TR_CHAR_RATIO_EN:
            return False, "wrong_language_en"

    # Word-level checks.
    words = text.split()
    if len(words) < MIN_WORD_COUNT:
        return False, "too_few_words"

    # Repetition: dominant single word.
    lower_words = [w.lower() for w in words]
    word_counts = Counter(lower_words)
    top_count = word_counts.most_common(1)[0][1]
    if top_count / len(words) > MAX_TOP_WORD_SHARE:
        return False, "high_repetition"
    if has_excessive_ngram_repetition(text):
        return False, "high_repetition"

    # Stop-word presence (language sanity).
    word_set = set(lower_words)
    stop_words = TR_STOP_WORDS if language == "tr" else EN_STOP_WORDS
    if len(word_set & stop_words) < MIN_STOPWORD_HITS:
        return False, "no_stopwords"

    return True, ""


def has_excessive_ngram_repetition(text: str, n: int = 4, threshold: float = 0.3) -> bool:
    tokens = text.split()
    if len(tokens) < n:
        return False
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return False
    counts = Counter(ngrams)
    top_count = counts.most_common(1)[0][1]
    return (top_count / len(ngrams)) > threshold


def turkish_score(text: str) -> float:
    alpha = sum(1 for c in text if c.isalpha())
    if alpha == 0:
        return 0.0
    tr_chars = sum(1 for c in text if c in TURKISH_CHARS)
    diacritic_score = min(1.0, (tr_chars / alpha) * 10.0)
    lower = text.lower()
    markers = (" bir", " ve ", "lar ", "ler ", "dır", "dir", "yor", "mek", "mak")
    hits = sum(lower.count(m) for m in markers)
    marker_score = min(1.0, hits / max(1, len(text) // 200))
    return 0.6 * diacritic_score + 0.4 * marker_score


class HashDeduplicator:
    """Small in-memory hash deduplicator."""

    def __init__(self, max_size: int = 100_000) -> None:
        self.max_size = int(max_size)
        self._seen: set[int] = set()

    def is_duplicate(self, text: str) -> bool:
        key = hash(" ".join(text.lower().split()))
        if key in self._seen:
            return True
        if len(self._seen) >= self.max_size:
            self._seen.clear()
        self._seen.add(key)
        return False


def empty_stats() -> dict[str, int]:
    """Zero-initialized stats dict aligned with REASONS."""
    return {"docs_kept": 0, **{r: 0 for r in REASONS}}
