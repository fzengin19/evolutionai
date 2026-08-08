"""atomic_write durability + crash-safety (audit fix-forward, task 3)."""
from __future__ import annotations

import pickle

import pytest

from evolutionai.runtime.atomic_io import (
    atomic_write,
    atomic_write_bytes,
    atomic_write_text,
)


@pytest.mark.unit
def test_atomic_write_bytes_roundtrip_and_no_temp(tmp_path) -> None:
    p = tmp_path / "sub" / "f.bin"          # parent created on demand
    atomic_write_bytes(p, b"hello world")
    assert p.read_bytes() == b"hello world"
    assert not list(p.parent.glob("*.tmp"))   # temp promoted, none left behind


@pytest.mark.unit
def test_atomic_write_uses_unique_temp_per_writer(tmp_path) -> None:
    """Concurrent-safe: two open atomic_write contexts for the SAME path must use
    DISTINCT temp files, so they cannot corrupt each other before either replaces."""
    p = tmp_path / "shared.bin"
    with atomic_write(p) as fh1:
        tmp1 = fh1.name
        with atomic_write(p) as fh2:
            tmp2 = fh2.name
            fh2.write(b"second")
        fh1.write(b"first")
    assert tmp1 != tmp2, "each writer must get its own temp file (no fixed name.tmp)"
    assert not tmp1.endswith("shared.bin.tmp")   # not the old fixed name
    assert not list(p.parent.glob("*.tmp"))       # both promoted/cleaned


@pytest.mark.unit
def test_atomic_write_handle_form_for_torch_style_save(tmp_path) -> None:
    p = tmp_path / "obj.pkl"
    payload = {"step": 7, "data": [1, 2, 3]}
    with atomic_write(p) as fh:
        pickle.dump(payload, fh)
    assert pickle.loads(p.read_bytes()) == payload


@pytest.mark.unit
def test_atomic_write_crash_mid_write_preserves_previous(tmp_path) -> None:
    p = tmp_path / "f.bin"
    atomic_write_bytes(p, b"good-original")      # a durable previous version
    with pytest.raises(RuntimeError):
        with atomic_write(p) as fh:
            fh.write(b"partial-garbage")
            raise RuntimeError("simulated crash mid-write")
    assert p.read_bytes() == b"good-original", "previous version must survive a failed write"
    assert not list(p.parent.glob("*.tmp")), "failed write must not leak a temp file"


@pytest.mark.unit
def test_atomic_write_text_overwrites_atomically(tmp_path) -> None:
    p = tmp_path / "task.json"
    atomic_write_text(p, '{"a": 1}')
    atomic_write_text(p, '{"a": 2}')
    assert p.read_text() == '{"a": 2}'
    assert not list(p.parent.glob("*.tmp"))
