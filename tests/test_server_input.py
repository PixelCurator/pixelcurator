"""Malformed input gets a 400 instead of an exception in the handler."""
import json
import urllib.error
import urllib.request

import pytest

from tests.conftest import TEST_UUIDS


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
