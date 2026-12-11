"""Malformed input gets a 400 instead of an exception in the handler."""
import json
import urllib.error
import urllib.request
from urllib.parse import quote

import pytest

from tests.conftest import TEST_UUIDS, make_pixel_root, start_server_process


def _status(url, body=None, origin=None):
    req = urllib.request.Request(
        url, data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Origin": origin or ""})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


@pytest.mark.parametrize("n", ["x", "0", "-5"])
def test_similar_rejects_bad_n(server_url, n):
    assert _status(f"{server_url}/api/similar?uuid={TEST_UUIDS[0]}&n={n}") == 400


@pytest.mark.parametrize("uuids", [5, "abc", [["a"]]])
def test_reassign_rejects_bad_uuids(server_url, uuids):
    body = {"uuids": uuids, "new_album": "Garten"}
    assert _status(server_url + "/api/reassign", body, origin=server_url) == 400


def test_sheet_with_special_characters_is_reachable(tmp_path):
    root = make_pixel_root(tmp_path / "root")
    (root / "review" / "Café_#1?.html").write_text("sheet")
    (tmp_path / "secret").write_text("no")
    proc, base = start_server_process(root, test_mode=False)
    try:
        assert _status(f"{base}/{quote('Café_#1?.html')}") == 200
        assert _status(f"{base}/%2F{str(tmp_path / 'secret').lstrip('/')}") == 404
        assert _status(f"{base}/%2E%2E/%2E%2E/secret") == 403
    finally:
        proc.terminate()
        proc.wait(timeout=10)
