"""Request-guard tests: Host allow-list, Origin / Sec-Fetch-Site checks and
Content-Type enforcement on the localhost review server (issue #68).

Raw http.client is used so Host / Origin headers can be set freely."""
import http.client
import json
import urllib.parse

import pytest

from .conftest import TEST_UUIDS, reset_corrections, reset_server_state


def _request(base, method, path, headers=None, body=None):
    u = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=5)
    try:
        # skip_host: let the test control the Host header completely
        conn.putrequest(method, path, skip_host=True)
        hdrs = {"Host": f"127.0.0.1:{u.port}"}
        hdrs.update(headers or {})
        for k, v in hdrs.items():
            conn.putheader(k, v)
        data = body.encode() if isinstance(body, str) else body
        if data is not None:
            conn.putheader("Content-Length", str(len(data)))
        conn.endheaders(data)
        r = conn.getresponse()
        return r.status, r.read(), dict(r.getheaders())
    finally:
        conn.close()


def _port(base):
    return urllib.parse.urlparse(base).port


def _json_post(base, path, payload, origin=None, ctype="application/json"):
    headers = {"Content-Type": ctype}
    if origin is not None:
        headers["Origin"] = origin
    return _request(base, "POST", path, headers, json.dumps(payload))


def test_wrong_host_rejected(server_url):
    status, _, _ = _request(server_url, "GET", "/api/albums", {"Host": "127.0.0.1:1"})
    assert status == 403


def test_dns_rebinding_host_rejected(server_url):
    status, _, _ = _request(server_url, "GET", "/api/albums",
                            {"Host": f"evil.example:{_port(server_url)}"})
    assert status == 403


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
def test_allowed_hosts_accepted(server_url, host):
    status, _, _ = _request(server_url, "GET", "/api/albums",
                            {"Host": f"{host}:{_port(server_url)}"})
    assert status == 200


def test_cross_origin_post_rejected(server_url):
    status, _, _ = _json_post(server_url, "/api/test-reset", {}, origin="http://evil.example")
    assert status == 403


def test_post_without_origin_rejected(server_url):
    status, _, _ = _json_post(server_url, "/api/test-reset", {})
    assert status == 403


def test_post_text_plain_rejected_415(server_url):
    status, _, _ = _json_post(server_url, "/api/test-reset", {},
                              origin=server_url, ctype="text/plain")
    assert status == 415


def test_same_origin_json_post_works(server_url, temp_root):
    reset_corrections(temp_root)
    reset_server_state(server_url)
    status, body, _ = _json_post(
        server_url, "/api/reassign",
        {"uuid": TEST_UUIDS[0], "new_album": "Kochen"},
        origin=server_url, ctype="application/json; charset=utf-8")
    assert status == 200, body
    reset_corrections(temp_root)
    reset_server_state(server_url)


def test_bodyless_same_origin_post_works(server_url):
    """The page's undo/redo buttons POST with no body and no Content-Type."""
    status, _, _ = _request(server_url, "POST", "/api/undo", {"Origin": server_url})
    assert status == 200


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
def test_get_with_cross_site_fetch_metadata_rejected(server_url, site):
    status, _, _ = _request(server_url, "GET", "/api/albums", {"Sec-Fetch-Site": site})
    assert status == 403


def test_get_with_same_origin_fetch_metadata_ok(server_url):
    status, _, _ = _request(server_url, "GET", "/api/albums", {"Sec-Fetch-Site": "same-origin"})
    assert status == 200


def test_work_starting_stream_blocked_cross_site(server_url):
    status, _, _ = _request(server_url, "GET", "/api/retrain-stream",
                            {"Sec-Fetch-Site": "cross-site"})
    assert status == 403


def test_no_cors_headers_on_rejection(server_url):
    _, _, headers = _request(server_url, "GET", "/api/albums", {"Host": "evil.example"})
    assert "access-control-allow-origin" not in {k.lower() for k in headers}


def test_empty_thrash_cross_origin_rejected_before_any_deletion(server_url, temp_root):
    """A cross-origin empty-thrash must be refused before the handler writes
    the photoscript helper or spawns the osxphotos subprocess. The server is
    a separate process, so the observable side effect is the helper file."""
    reset_corrections(temp_root)
    reset_server_state(server_url)
    helper = temp_root / "_delete_helper.py"
    helper.unlink(missing_ok=True)
    status, _, _ = _json_post(server_url, "/api/reassign",
                              {"uuid": TEST_UUIDS[0], "new_album": "Thrash"},
                              origin=server_url)
    assert status == 200  # Thrash is now non-empty: the handler would proceed
    for origin in ("http://evil.example", None):
        status, _, _ = _json_post(server_url, "/api/empty-thrash",
                                  {"confirm": "DELETE"}, origin=origin)
        assert status == 403
    assert not helper.exists(), "delete helper written -> handler ran past the guard"
    reset_corrections(temp_root)
    reset_server_state(server_url)
