"""Faz 8 unit tests — bucket discovery + A4 season rotation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from mind.data.buckets import (
    V0_BUCKETS,
    V1_BUCKETS,
    all_buckets,
    discover_available_buckets,
    load_bucket_corpora,
)
from mind.evolution.season import (
    SEASON,
    SeasonConfig,
    current_phase,
    dominant_bucket,
    season_mix,
)


# ---------------------------------------------------------------------------
# BucketSpec + discovery
# ---------------------------------------------------------------------------


def test_v0_buckets_have_tr_and_en():
    names = {b.name for b in V0_BUCKETS}
    assert names == {"tr_dev", "en_dev"}


def test_v1_buckets_have_three_capabilities():
    names = {b.name for b in V1_BUCKETS}
    assert names == {"tr_long", "code", "recall"}


def test_all_buckets_unions_v0_and_v1():
    names = {b.name for b in all_buckets()}
    assert names == {"tr_dev", "en_dev", "tr_long", "code", "recall"}


def test_discover_only_returns_files_that_exist(tmp_path):
    # Create just tr_dev.bin
    (tmp_path / "tr_dev.bin").write_bytes(b"\x00" * 16)
    out = discover_available_buckets(tmp_path)
    assert set(out.keys()) == {"tr_dev"}


def test_discover_v0_only_by_default(tmp_path):
    """Even if v1 .bin files exist, include_v1=False excludes them."""
    for name in ("tr_dev.bin", "en_dev.bin", "tr_long.bin"):
        (tmp_path / name).write_bytes(b"\x00" * 16)
    out = discover_available_buckets(tmp_path)        # include_v1 defaults False
    assert set(out.keys()) == {"tr_dev", "en_dev"}


def test_discover_with_v1_flag_includes_them(tmp_path):
    for name in ("tr_dev.bin", "tr_long.bin", "code.bin"):
        (tmp_path / name).write_bytes(b"\x00" * 16)
    out = discover_available_buckets(tmp_path, include_v1=True)
    assert set(out.keys()) == {"tr_dev", "tr_long", "code"}


def test_load_bucket_corpora_opens_existing_files(tmp_path):
    """Each .bin file gets a MemmapCorpus opened."""
    # Make a minimal valid memmap (uint32-typed corpus is what MemmapCorpus expects).
    arr = np.arange(2048, dtype=np.uint32)
    (tmp_path / "tr_dev.bin").write_bytes(arr.tobytes())
    (tmp_path / "en_dev.bin").write_bytes(arr.tobytes())
    corpora = load_bucket_corpora(tmp_path, seq_len=16)
    assert set(corpora.keys()) == {"tr_dev", "en_dev"}
    # Each should be a usable MemmapCorpus (random_batch works).
    for corp in corpora.values():
        x, y = corp.random_batch(2)
        assert x.shape == (2, 16)
        assert y.shape == (2, 16)


# ---------------------------------------------------------------------------
# SeasonConfig defaults
# ---------------------------------------------------------------------------


def test_default_season_config_matches_plan():
    assert SEASON.warmup_end_step == 5000
    assert SEASON.bilingual_end_step == 30000
    assert SEASON.season_period == 10000
    assert "tr_general" in SEASON.rotation
    assert "en_general" in SEASON.rotation


# ---------------------------------------------------------------------------
# season_mix — phase 1 (warmup)
# ---------------------------------------------------------------------------


def test_phase1_warmup_full_turkish():
    """Step 0-4999 is 100% TR."""
    mix = season_mix(step=0, available_buckets=["tr_dev", "en_dev"])
    assert mix["tr_dev"] == 1.0
    assert mix["en_dev"] == 0.0


def test_phase1_warmup_falls_back_to_uniform_without_tr():
    """If tr_dev isn't available, mix uniformly over remaining."""
    mix = season_mix(step=100, available_buckets=["en_dev", "code"])
    assert mix["en_dev"] == pytest.approx(0.5)
    assert mix["code"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# season_mix — phase 2 (bilingual)
# ---------------------------------------------------------------------------


def test_phase2_bilingual_70_30():
    mix = season_mix(step=10000, available_buckets=["tr_dev", "en_dev"])
    assert mix["tr_dev"] == pytest.approx(0.7)
    assert mix["en_dev"] == pytest.approx(0.3)


def test_phase2_bilingual_extra_buckets_get_zero():
    """tr_long/code/recall aren't in phase 2 mixture; they get 0 weight."""
    mix = season_mix(
        step=15000,
        available_buckets=["tr_dev", "en_dev", "tr_long", "code"],
    )
    assert mix["tr_long"] == 0.0
    assert mix["code"] == 0.0
    assert mix["tr_dev"] == pytest.approx(0.7)


def test_phase2_solo_tr_falls_to_full_weight():
    """Single-language phase 2 means we give the only available 100%."""
    mix = season_mix(step=20000, available_buckets=["tr_dev"])
    assert mix["tr_dev"] == 1.0


# ---------------------------------------------------------------------------
# season_mix — phase 3 (season rotation)
# ---------------------------------------------------------------------------


def test_phase3_first_slot_dominates_tr():
    """30000-39999 step → first rotation slot → tr_general (alias tr_dev)."""
    mix = season_mix(step=30001, available_buckets=["tr_dev", "en_dev"])
    assert mix["tr_dev"] == pytest.approx(0.6)
    assert mix["en_dev"] == pytest.approx(0.4)


def test_phase3_second_slot_dominates_en():
    """40000-49999 step → second slot → en_general (alias en_dev)."""
    mix = season_mix(step=40500, available_buckets=["tr_dev", "en_dev"])
    assert mix["en_dev"] == pytest.approx(0.6)
    assert mix["tr_dev"] == pytest.approx(0.4)


def test_phase3_rotation_wraps_around():
    """After all 5 slots (50K steps later), rotation returns to tr_general."""
    # bilingual_end=30000, period=10000, rotation has 5 slots → cycle = 50K
    mix_a = season_mix(step=30000, available_buckets=["tr_dev", "en_dev"])
    mix_b = season_mix(step=30000 + 50000, available_buckets=["tr_dev", "en_dev"])
    assert mix_a == mix_b


def test_phase3_missing_dominant_falls_to_uniform():
    """If rotation points at tr_long but we don't have it, fall back uniformly."""
    # Step 50000: slot_idx = (50000-30000)//10000 = 2 → tr_long
    mix = season_mix(step=50000, available_buckets=["tr_dev", "en_dev"])
    assert mix["tr_dev"] == pytest.approx(0.5)
    assert mix["en_dev"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Validity: weights sum to 1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step", [0, 4999, 5000, 15000, 29999, 30000, 45000, 90000])
def test_mix_sums_to_one(step):
    mix = season_mix(step=step, available_buckets=["tr_dev", "en_dev"])
    total = sum(mix.values())
    assert total == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("step", [50000, 60000, 70000, 80000])
def test_mix_sums_to_one_with_full_v1(step):
    mix = season_mix(
        step=step,
        available_buckets=["tr_dev", "en_dev", "tr_long", "code", "recall"],
    )
    total = sum(mix.values())
    assert total == pytest.approx(1.0, abs=1e-6)


def test_empty_bucket_list_returns_empty_mix():
    assert season_mix(step=10000, available_buckets=[]) == {}


# ---------------------------------------------------------------------------
# Phase + dominant bucket helpers
# ---------------------------------------------------------------------------


def test_current_phase_thresholds():
    assert current_phase(0) == "warmup"
    assert current_phase(4999) == "warmup"
    assert current_phase(5000) == "bilingual"
    assert current_phase(29999) == "bilingual"
    assert current_phase(30000) == "season"
    assert current_phase(100000) == "season"


def test_dominant_bucket_none_in_early_phases():
    assert dominant_bucket(0) is None
    assert dominant_bucket(15000) is None


def test_dominant_bucket_cycles():
    """Phase 3 dominant bucket cycles through the rotation."""
    # slots 0..4 over steps 30000..79999
    assert dominant_bucket(30000) == "tr_general"
    assert dominant_bucket(40000) == "en_general"
    assert dominant_bucket(50000) == "tr_long"
    assert dominant_bucket(60000) == "code"
    assert dominant_bucket(70000) == "recall"
    # Wraps back
    assert dominant_bucket(80000) == "tr_general"


# ---------------------------------------------------------------------------
# Custom config overrides
# ---------------------------------------------------------------------------


def test_custom_warmup_end_changes_phase_boundary():
    cfg = SeasonConfig(warmup_end_step=1000, bilingual_end_step=2000)
    mix1 = season_mix(step=500, available_buckets=["tr_dev", "en_dev"], cfg=cfg)
    assert mix1["tr_dev"] == 1.0
    mix2 = season_mix(step=1500, available_buckets=["tr_dev", "en_dev"], cfg=cfg)
    assert mix2["tr_dev"] == pytest.approx(0.7)


def test_custom_dominant_share():
    cfg = SeasonConfig(dominant_share=0.9)
    mix = season_mix(
        step=30001,
        available_buckets=["tr_dev", "en_dev"],
        cfg=cfg,
    )
    assert mix["tr_dev"] == pytest.approx(0.9)
    assert mix["en_dev"] == pytest.approx(0.1)
