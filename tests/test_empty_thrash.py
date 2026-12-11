"""Empty Thrash: only really deleted photos leave the state, and they stay out."""
import csv
import json
import sys
import urllib.request

import pytest

import corrections_log
from tests.conftest import TEST_UUIDS, make_pixel_root, start_server_process

OK, KEPT = TEST_UUIDS[0], TEST_UUIDS[1]

# Stands in for photoscript: deletes OK, fails for every other photo.
FAKE_PHOTOSCRIPT = f'''
class Photo:
    def __init__(self, uuid):
        if uuid != {OK!r}:
            raise ValueError("cannot delete")

class PhotosLibrary:
    def delete(self, photos):
        pass
'''


@pytest.fixture
def server(tmp_path, monkeypatch):
    root = make_pixel_root(tmp_path / "root")
    (tmp_path / "fake").mkdir()
    (tmp_path / "fake" / "photoscript.py").write_text(FAKE_PHOTOSCRIPT)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fake"))
    monkeypatch.setenv("PIXEL_OSXPHOTOS_PYTHON", sys.executable)
    proc, base = start_server_process(root, test_mode=False)
    yield root, base
    proc.terminate()
    proc.wait(timeout=10)


def _call(base, path, body=None):
    req = urllib.request.Request(
        base + path, data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Origin": base})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def test_partial_failure_keeps_the_failed_photo_in_thrash(server):
    root, base = server
    for uid in (OK, KEPT):
        _call(base, "/api/reassign", {"uuid": uid, "new_album": "Thrash"})

    result = _call(base, "/api/empty-thrash", {"confirm": "DELETE"})

    assert (result["deleted"], result["failed"]) == (1, 1)
    assert _call(base, "/api/corrections") == {KEPT: "Thrash"}
    with (root / "metadata" / "assignments.csv").open() as f:
        uuids = [r["uuid"] for r in csv.DictReader(f)]
    assert OK not in uuids and KEPT in uuids
    assert corrections_log.deleted(root / "metadata" / "corrections.csv") == {OK}
    similar = _call(base, f"/api/similar?uuid={KEPT}")["similar"]
    assert similar and OK not in [s["uuid"] for s in similar]


def test_deleted_is_lifted_by_a_later_entry(tmp_path):
    log = tmp_path / "corrections.csv"
    log.write_text("uuid,new_album,timestamp,source\n"
                   "a,,t,emptied\nb,,t,emptied\nb,,t,restore\n")
    assert corrections_log.deleted(log) == {"a"}
