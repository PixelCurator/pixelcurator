"""A crash between the steps of a write leaves old or new data, never a mix (#83)."""
import csv
import json
import multiprocessing
import os

import numpy as np
import pytest

import atomic_io


class Crash(BaseException):
    """Stands in for the process dying: nothing after the failing step runs."""


def _crash_on_replace(monkeypatch, nth):
    real, calls = os.replace, []

    def replace(src, dst):
        calls.append(dst)
        if len(calls) == nth:
            raise Crash
        real(src, dst)
    monkeypatch.setattr(atomic_io.os, "replace", replace)


def _write(emb, idx, n):
    arr = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
    atomic_io.write_pair(emb, lambda f: np.save(f, arr), idx,
                         json.dumps([f"u{i}" for i in range(n)]))


# write_pair renames five times: staged npy, staged index, marker, npy, index.
@pytest.mark.parametrize("nth,expected", [(1, 2), (2, 2), (3, 2), (4, 3), (5, 3)])
def test_crash_during_pair_write_never_mixes_generations(tmp_path, monkeypatch, nth, expected):
    emb, idx = tmp_path / "e.npy", tmp_path / "e.json"
    _write(emb, idx, 2)
    with monkeypatch.context() as m:
        _crash_on_replace(m, nth)
        with pytest.raises(Crash):
            _write(emb, idx, 3)

    arr, uuids = atomic_io.load_pair(emb, np.load, idx)

    assert len(arr) == len(uuids) == expected
    assert {p.name for p in tmp_path.iterdir()} == {"e.npy.lock", "e.json", "e.npy"}


def test_next_write_completes_an_interrupted_one_first(tmp_path, monkeypatch):
    emb, idx = tmp_path / "e.npy", tmp_path / "e.json"
    _write(emb, idx, 2)
    with monkeypatch.context() as m:
        _crash_on_replace(m, 5)
        with pytest.raises(Crash):
            _write(emb, idx, 3)
    _write(emb, idx, 4)
    arr, uuids = atomic_io.load_pair(emb, np.load, idx)
    assert len(arr) == len(uuids) == 4


def test_crash_during_append_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "c.csv"
    atomic_io.append_csv_rows(path, [["a", "1"]], header=["uuid", "n"])
    before = path.read_bytes()
    with monkeypatch.context() as m:
        _crash_on_replace(m, 1)
        with pytest.raises(Crash):
            atomic_io.append_csv_rows(path, [["b", "2"], ["c", "3"]])
    assert path.read_bytes() == before


def test_append_writes_header_once_and_separates_unterminated_line(tmp_path):
    path = tmp_path / "c.csv"
    atomic_io.append_csv_rows(path, [["a", "1"]], header=["uuid", "n"])
    path.write_bytes(path.read_bytes().rstrip(b"\r\n"))
    atomic_io.append_csv_rows(path, [["b", "2"]], header=["uuid", "n"])
    with path.open(newline="") as f:
        assert list(csv.reader(f)) == [["uuid", "n"], ["a", "1"], ["b", "2"]]


def _appender(path, tag):
    for i in range(40):
        atomic_io.append_csv_rows(path, [[tag, i]])


def test_concurrent_processes_lose_no_rows(tmp_path):
    path = tmp_path / "c.csv"
    procs = [multiprocessing.Process(target=_appender, args=(path, t)) for t in "abc"]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    with path.open(newline="") as f:
        assert len(list(csv.reader(f))) == 120
