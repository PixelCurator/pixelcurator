"""atomic_io: success path and crash-safety (old file survives, no temp left)."""
import os

import numpy as np
import pytest

import atomic_io


def _leftovers(d):
    return [p.name for p in d.iterdir() if p.name.endswith(".tmp")]


def test_text_and_bytes_success(tmp_path):
    t = tmp_path / "a.txt"
    atomic_io.atomic_write_text(t, "hello\n")
    assert t.read_text() == "hello\n"
    b = tmp_path / "b.bin"
    atomic_io.atomic_write_bytes(b, b"\x00\x01")
    assert b.read_bytes() == b"\x00\x01"
    atomic_io.atomic_write_text(t, "new")
    assert t.read_text() == "new"
    assert _leftovers(tmp_path) == []


def test_npy_via_file_object_keeps_name(tmp_path):
    p = tmp_path / "emb.npy"
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    with atomic_io.atomic_write(p) as f:
        np.save(f, arr)
    assert p.name == "emb.npy" and _leftovers(tmp_path) == []
    assert np.array_equal(np.load(p), arr)


def test_failure_mid_write_keeps_old_file(tmp_path):
    p = tmp_path / "data.csv"
    p.write_bytes(b"old,content\n")
    with pytest.raises(RuntimeError):
        with atomic_io.atomic_write(p, "w", newline="") as f:
            f.write("partial")
            raise RuntimeError("boom")
    assert p.read_bytes() == b"old,content\n"
    assert _leftovers(tmp_path) == []


def test_failure_in_replace_keeps_old_file(tmp_path, monkeypatch):
    p = tmp_path / "data.txt"
    p.write_bytes(b"old")

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        atomic_io.atomic_write_text(p, "new")
    assert p.read_bytes() == b"old"
    assert _leftovers(tmp_path) == []


def test_check_index_aligned():
    atomic_io.check_index_aligned(5, 5)
    with pytest.raises(atomic_io.MisalignedEmbeddings):
        atomic_io.check_index_aligned(5, 4)
