"""Tests for 05_write_albums.py: corrections replay, failure propagation,
and the --write confirmation gate. The Photos bridge (subprocess helper /
photoscript) is always mocked -- the real Photos library is never touched."""
import csv
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from .conftest import REPO_ROOT, TEST_UUIDS, make_pixel_root

# Import with PIXEL_ROOT pointing at a throwaway dir so the module-level log
# file is not created under the real ~/photo-sort.
import tempfile

_import_root = Path(tempfile.mkdtemp(prefix="pc_write_import_"))
os.environ["PIXEL_ROOT"] = str(_import_root)
_spec = importlib.util.spec_from_file_location("write_albums_05", REPO_ROOT / "05_write_albums.py")
wa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wa)
del os.environ["PIXEL_ROOT"]


@pytest.fixture
def root(tmp_path, monkeypatch):
    r = make_pixel_root(tmp_path / "root")
    # The helper subprocess is mocked; CI has no osxphotos venv to point at.
    monkeypatch.setenv("PIXEL_OSXPHOTOS_PYTHON", sys.executable)
    monkeypatch.setattr(wa, "ROOT", r)
    monkeypatch.setattr(wa, "ASSIGN_CSV", r / "metadata" / "assignments.csv")
    monkeypatch.setattr(wa, "CORRECTIONS_CSV", r / "metadata" / "corrections.csv")
    monkeypatch.setattr(wa, "RENAMES_CSV", r / "metadata" / "renames.csv")
    with (r / "metadata" / "renames.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["current_album", "count", "new_album", "enabled", "notes"])
        for a in ("Garten", "Kochen", "Diverses", "Yves"):
            w.writerow([a, 1, a, "1", ""])
    return r


def _correct(root, rows):
    with (root / "metadata" / "corrections.csv").open("a", newline="") as f:
        w = csv.writer(f)
        for uid, album in rows:
            w.writerow([uid, album, "2026-01-01T00:00:00", "manual"])


class Recorder:
    """Stand-in for subprocess.run: records (album, uuids) per helper call."""

    def __init__(self, fail_albums=()):
        self.calls = []
        self.fail_albums = set(fail_albums)

    def __call__(self, cmd, **kw):
        album, uuid_file = cmd[-2], Path(cmd[-1])
        self.calls.append((album, uuid_file.read_text().split()))
        if album in self.fail_albums:
            return subprocess.CompletedProcess(cmd, 1, stdout="chunk 0 failed: boom\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="added ok\n", stderr="")


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["05_write_albums.py", *argv])
    return wa.main()


def test_thrash_corrected_uuid_is_not_written(root, monkeypatch):
    _correct(root, [(TEST_UUIDS[0], "Thrash")])
    rec = Recorder()
    monkeypatch.setattr(wa.subprocess, "run", rec)
    assert _run(monkeypatch, "--write", "--yes") == 0
    written = {u for _, uids in rec.calls for u in uids}
    assert TEST_UUIDS[0] not in written
    assert "Garten" not in {a for a, _ in rec.calls}  # its only member was trashed
    assert TEST_UUIDS[1] in written


def test_test_album_correction_is_not_written(root, monkeypatch):
    _correct(root, [(TEST_UUIDS[1], "_test_")])
    rec = Recorder()
    monkeypatch.setattr(wa.subprocess, "run", rec)
    assert _run(monkeypatch, "--write", "--yes") == 0
    assert TEST_UUIDS[1] not in {u for _, uids in rec.calls for u in uids}


def test_correction_overrides_assignment(root, monkeypatch):
    _correct(root, [(TEST_UUIDS[0], "Kochen")])
    rec = Recorder()
    monkeypatch.setattr(wa.subprocess, "run", rec)
    assert _run(monkeypatch, "--write", "--yes") == 0
    by_album = {a: set(u) for a, u in rec.calls}
    assert TEST_UUIDS[0] in by_album["Kochen"]
    assert "Garten" not in by_album


def test_tombstone_restores_assignment(root, monkeypatch):
    _correct(root, [(TEST_UUIDS[0], "Thrash"), (TEST_UUIDS[0], "")])
    rec = Recorder()
    monkeypatch.setattr(wa.subprocess, "run", rec)
    assert _run(monkeypatch, "--write", "--yes") == 0
    assert TEST_UUIDS[0] in dict(rec.calls)["Garten"]


def test_dry_run_reflects_corrections_and_writes_nothing(root, monkeypatch):
    _correct(root, [(TEST_UUIDS[0], "Thrash")])
    rec = Recorder()
    monkeypatch.setattr(wa.subprocess, "run", rec)
    assert _run(monkeypatch, "--dry-run") == 0
    assert rec.calls == []
    assert wa.load_effective_assignments().get("Garten") is None


def test_failing_chunk_exits_nonzero_with_summary(root, monkeypatch, caplog):
    rec = Recorder(fail_albums={"Kochen"})
    monkeypatch.setattr(wa.subprocess, "run", rec)
    with caplog.at_level("ERROR", logger="write"):
        assert _run(monkeypatch, "--write", "--yes") == 1
    text = caplog.text
    assert "album='Kochen'" in text and "photos=1" in text and "boom" in text
    # other albums were still attempted
    assert {"Garten", "Yves", "Diverses"} <= {a for a, _ in rec.calls}


def test_helper_script_exits_nonzero_on_chunk_error():
    # The embedded helper must not report success after a partial failure.
    assert "if errors:\n    sys.exit(1)" in wa._ADD_HELPER_SRC


def test_write_without_yes_on_non_tty_aborts(root, monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(wa.subprocess, "run", rec)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert _run(monkeypatch, "--write") != 0
    assert rec.calls == []


def test_write_interactive_decline_writes_nothing(root, monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(wa.subprocess, "run", rec)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _="": "no")
    assert _run(monkeypatch, "--write") != 0
    assert rec.calls == []
