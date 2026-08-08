"""Integration test for scripts/prepare_data.py — real-flow end-to-end.

Drives the ACTUAL ``prepare_data.main()`` path on a small LOCAL sample
(via the ``--tr-input`` / ``--en-input`` offline options): tokenize a few
ten-thousand tokens, write ``data.bin`` and ``dev.bin``, then open both
via ``MemmapCorpus`` and pull a ``random_batch`` from each. Asserts:

  * the on-disk file size matches the sidecar ``n_tokens`` * 2 (uint16);
  * ``MemmapCorpus`` opens without error and exposes the expected
    ``vocab_size`` / ``seq_len`` defaults;
  * ``random_batch`` returns the documented ``(B, T)`` shape and
    ``int64`` dtype;
  * ``y`` is exactly ``x`` shifted by one (next-token-prediction
    contract);
  * every token id in the batch is in ``[0, vocab_size)`` so the file
    cannot overflow the embedding table.

The real ``MultrenizerTokenizer`` / append-mode writer / sidecar logic is
exercised here. Using a local sample keeps the test deterministic and
network-free, so the integration gate stays fast.

Run as part of the integration suite::

    PYTHONPATH=. python3 -m pytest tests/integration/test_prepare_data.py -xvs
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "prepare_data.py"

# Small enough to finish in seconds, large enough that train and dev both
# exceed seq_len=2048 so random_batch has a valid window in each.
SMALL_TARGET_TOKENS = 30_000
SMALL_DEV_TOKENS = 10_000
LINES_PER_LANG = 2_000

_TR_SENTENCES = (
    "Istanbul bir sehirdir ve burada cok insan yasar her zaman.",
    "Ankara baskenttir orada hava genelde soguktur uzun kis boyunca.",
    "Deniz kenarinda yuruyus yapmak insana huzur verir o an.",
    "Kitap okumak bilgiyi artirir ve hayal gucunu genisletir epey.",
)
_EN_SENTENCES = (
    "The river flows quietly through the wide green valley today.",
    "Students learn mathematics and science in the early morning class.",
    "A small bird sang sweetly on the old wooden fence outside.",
    "Reading many books expands knowledge and strengthens the mind well.",
)


def _write_local_corpus(path: Path, sentences: tuple[str, ...], n_lines: int) -> None:
    """Write ``n_lines`` documents (one per line) from a cycling sentence pool."""
    pool = [f"{sentences[i % len(sentences)]} document number {i}." for i in range(n_lines)]
    path.write_text("\n".join(pool) + "\n", encoding="utf-8")


def _load_prepare_data_main():
    """Import the script as a module so its HF-cache redirection runs once."""
    spec = importlib.util.spec_from_file_location("_prepare_data_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT_PATH}"
    module = importlib.util.module_from_spec(spec)
    # Register the module in sys.modules so that @dataclass introspection
    # (which looks up cls.__module__ in sys.modules) works under Python 3.14.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.main


@pytest.mark.integration
def test_prepare_data_real_flow_end_to_end(tmp_path: Path) -> None:
    """Drive prepare_data.main on a tiny local sample and validate via MemmapCorpus."""
    main = _load_prepare_data_main()

    tr_input = tmp_path / "tr_input.txt"
    en_input = tmp_path / "en_input.txt"
    _write_local_corpus(tr_input, _TR_SENTENCES, LINES_PER_LANG)
    _write_local_corpus(en_input, _EN_SENTENCES, LINES_PER_LANG)

    rc = main(
        [
            "--target-tokens",
            str(SMALL_TARGET_TOKENS),
            "--dev-tokens",
            str(SMALL_DEV_TOKENS),
            "--flush-chunk",
            "4096",
            "--tr-input",
            str(tr_input),
            "--en-input",
            str(en_input),
            "--train-bin",
            str(tmp_path / "data.bin"),
            "--dev-bin",
            str(tmp_path / "dev.bin"),
            "--index-json",
            str(tmp_path / "data_index.json"),
        ]
    )
    assert rc == 0, f"prepare_data.main returned {rc}"

    train_bin = tmp_path / "data.bin"
    dev_bin = tmp_path / "dev.bin"
    sidecar = tmp_path / "data_index.json"
    assert train_bin.exists(), f"train bin missing: {train_bin}"
    assert dev_bin.exists(), f"dev bin missing: {dev_bin}"
    assert sidecar.exists(), f"sidecar missing: {sidecar}"

    meta = json.loads(sidecar.read_text(encoding="utf-8"))

    train_meta = meta["files"]["data.bin"]
    dev_meta = meta["files"]["dev.bin"]
    train_n = int(train_meta["n_tokens"])
    dev_n = int(dev_meta["n_tokens"])
    vocab_size = int(meta["tokenizer"]["vocab_size"])

    # File size == n_tokens * sizeof(uint16): proves the layout is a flat
    # uint16 stream and there is no header / padding.
    assert train_bin.stat().st_size == train_n * 2, (
        f"train size {train_bin.stat().st_size} != n_tokens*2 ({train_n * 2})"
    )
    assert dev_bin.stat().st_size == dev_n * 2, (
        f"dev size {dev_bin.stat().st_size} != n_tokens*2 ({dev_n * 2})"
    )

    # Train + dev == target — no tokens dropped on the floor.
    assert train_n + dev_n == SMALL_TARGET_TOKENS, (
        f"train+dev={train_n + dev_n} != target={SMALL_TARGET_TOKENS}"
    )

    # All ids on disk are in [0, vocab_size).
    train_arr = np.memmap(train_bin, dtype=np.uint16, mode="r")
    dev_arr = np.memmap(dev_bin, dtype=np.uint16, mode="r")
    assert int(train_arr.max()) < vocab_size, (
        f"train max id {int(train_arr.max())} >= vocab_size {vocab_size}"
    )
    assert int(dev_arr.max()) < vocab_size, (
        f"dev max id {int(dev_arr.max())} >= vocab_size {vocab_size}"
    )

    from evolutionai.data.corpus import MemmapCorpus

    train_corpus = MemmapCorpus(train_bin, vocab_size=vocab_size)
    dev_corpus = MemmapCorpus(dev_bin, vocab_size=vocab_size)
    assert train_corpus.seq_len == 2048
    assert dev_corpus.seq_len == 2048

    # random_batch: (B, T) int64 with target = input shifted by one.
    rng = np.random.default_rng(42)
    x, y = train_corpus.random_batch(4, rng)
    assert x.shape == (4, 2048)
    assert y.shape == (4, 2048)
    assert x.dtype == np.int64
    assert y.dtype == np.int64
    np.testing.assert_array_equal(y[:, :-1], x[:, 1:])

    # Batch ids stay in vocab range — embedding lookups cannot OOB.
    assert int(x.max()) < vocab_size
    assert int(y.max()) < vocab_size
    assert int(x.min()) >= 0
    assert int(y.min()) >= 0

    x_dev, _ = dev_corpus.random_batch(2, np.random.default_rng(7))
    assert x_dev.shape == (2, 2048)
    assert int(x_dev.max()) < vocab_size

    # Per-language counters and round layout recorded in the sidecar.
    assert meta["tr"]["tokens_written_total"] > 0
    assert meta["en"]["tokens_written_total"] > 0
    assert int(meta["round_count"]) >= 1
    assert int(meta["round_token_size"]) == 1_000_000_000

    print(
        f"\n[test_prepare_data_real_flow_end_to_end] "
        f"tr_tokens={meta['tr']['tokens_written_total']:,} "
        f"en_tokens={meta['en']['tokens_written_total']:,} "
        f"train_bin={train_n:,} dev_bin={dev_n:,} "
        f"vocab_size={vocab_size}"
    )
