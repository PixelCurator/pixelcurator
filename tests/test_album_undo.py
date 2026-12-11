"""Undo/redo of album merge and rename restores both CSVs exactly."""
import csv
import json
import urllib.request

import pytest

from tests.conftest import TEST_UUIDS, make_pixel_root, start_server_process


@pytest.fixture
def server(tmp_path):
    root = make_pixel_root(tmp_path / "root")
    proc, base = start_server_process(root, test_mode=False)
    yield root, base
    proc.terminate()
    proc.wait(timeout=10)


def _post(base, path, body=None):
    req = urllib.request.Request(
        base + path, data=json.dumps(body or {}).encode(), method="POST",
        headers={"Content-Type": "application/json", "Origin": base})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def _state(root):
    meta = root / "metadata"
    with (meta / "assignments.csv").open() as f:
        assigned = {r["uuid"]: r["album"] for r in csv.DictReader(f)}
    with (meta / "corrections.csv").open() as f:
        corrected = [(r["uuid"], r["new_album"]) for r in csv.DictReader(f)]
    return assigned, corrected


def _correct(base, uid, album):
    _post(base, "/api/reassign", {"uuid": uid, "new_album": album})


@pytest.mark.parametrize("path,body", [
    ("/api/merge-album", {"source": "Garten", "target": "Kochen"}),
    # renaming onto an existing album is a merge and must be undoable too
    ("/api/rename-album", {"old_name": "Garten", "new_name": "kochen"}),
])
def test_merge_undo_redo_undo(server, path, body):
    root, base = server
    _correct(base, TEST_UUIDS[2], "Garten")  # moved by the merge
    _correct(base, TEST_UUIDS[3], "Kochen")  # already in the target
    before = _state(root)

    _post(base, path, body)
    merged = _state(root)
    assert merged[0][TEST_UUIDS[0]] == "Kochen"
    assert (TEST_UUIDS[2], "Kochen") in merged[1]

    assert _post(base, "/api/undo")["ok"]
    assert _state(root) == before
    assert _post(base, "/api/redo")["ok"]
    assert _state(root) == merged
    assert _post(base, "/api/undo")["ok"]
    assert _state(root) == before


def test_rename_undo_redo_undo(server):
    root, base = server
    _correct(base, TEST_UUIDS[2], "Garten")
    before = _state(root)

    _post(base, "/api/rename-album", {"old_name": "Garten", "new_name": "Beet"})
    renamed = _state(root)
    assert renamed[0][TEST_UUIDS[0]] == "Beet"

    _post(base, "/api/undo")
    assert _state(root) == before
    _post(base, "/api/redo")
    assert _state(root) == renamed
    _post(base, "/api/undo")
    assert _state(root) == before
