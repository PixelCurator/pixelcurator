"""Data-integrity tests (issue #71): misaligned embeddings/index detection,
corrections.csv append-vs-rewrite race, and the global pipeline lock (409).

server.py is imported IN-PROCESS against a private temp root (module-level
state loads from PIXEL_ROOT); its real Handler is served on an ephemeral
port. Requests send the same-origin headers the #76 guard requires."""
import csv
import http.client
import importlib.util
import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

import atomic_io
from .conftest import REPO_ROOT, TEST_UUIDS, make_pixel_root


# ── embeddings / index alignment ──────────────────────────────────────────────

def test_misaligned_index_is_detected():
    with pytest.raises(atomic_io.MisalignedEmbeddings) as ei:
        atomic_io.check_index_aligned(10, 9, "clip_vitb32.npy")
    assert "10" in str(ei.value) and "9" in str(ei.value)


def test_aligned_index_passes():
    atomic_io.check_index_aligned(7, 7)


def test_incremental_check_exits_nonzero(monkeypatch):
    """07_incremental's guard turns a mismatch into a non-zero exit."""
    monkeypatch.setenv("PIXEL_ROOT", "/nonexistent-pixel-root")
    src = (REPO_ROOT / "07_incremental.py").read_text()
    # Only exercise the helper: extract it instead of running the script body.
    start = src.index("def _check_aligned")
    end = src.index("# ── detect helper")
    ns = {"atomic_io": atomic_io, "sys": sys, "EMB_NPY": "x.npy",
          "log": type("L", (), {"error": staticmethod(lambda m: None)})}
    exec(src[start:end], ns)
    with pytest.raises(SystemExit) as ei:
        ns["_check_aligned"]([0] * 3, ["a", "b"])
    assert ei.value.code == 3
    ns["_check_aligned"]([0] * 2, ["a", "b"])


# ── in-process server fixture ─────────────────────────────────────────────────

@pytest.fixture()
def srv(tmp_path, monkeypatch):
    root = make_pixel_root(tmp_path / "root")
    monkeypatch.setenv("PIXEL_ROOT", str(root))
    monkeypatch.setenv("PIXEL_PORT", "0")
    monkeypatch.delenv("PIXEL_TEST_MODE", raising=False)
    spec = importlib.util.spec_from_file_location("server_under_test", REPO_ROOT / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), mod.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    mod.httpd_port = httpd.server_address[1]
    mod.root = root
    yield mod
    httpd.shutdown()
    httpd.server_close()


def _req(mod, method, path, payload=None, timeout=30):
    port = mod.httpd_port
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = {"Origin": f"http://127.0.0.1:{port}"}
    body = None
    if payload is not None:
        body = json.dumps(payload)
        hdrs["Content-Type"] = "application/json"
    conn.request(method, path, body=body, headers=hdrs)
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r.status, data


# ── corrections.csv: append vs. rewrite ───────────────────────────────────────

def test_concurrent_append_and_rewrite_loses_nothing(srv):
    n = 150
    stop = threading.Event()

    def appender():
        for i in range(n):
            srv.apply_correction(TEST_UUIDS[i % 4], f"Album{i}", "manual")
        stop.set()

    def rewriter():
        # Rename a name that never matches: pure read-modify-write churn.
        while not stop.is_set():
            srv._remap_albums(srv.CORRECTIONS, "new_album", {"nope": "nope2"})

    t1, t2 = threading.Thread(target=appender), threading.Thread(target=rewriter)
    t2.start()
    t1.start()
    t1.join()
    t2.join()
    with srv.CORRECTIONS.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["new_album"] for r in rows] == [f"Album{i}" for i in range(n)]


# ── pipeline lock ─────────────────────────────────────────────────────────────

BUSY_POSTS = [
    ("/api/retrain", {"regenerate": False}),
    ("/api/merge-album", {"source": "Garten", "target": "Kochen"}),
    ("/api/rename-album", {"old_name": "Garten", "new_name": "Beet"}),
    ("/api/empty-thrash", {"confirm": "DELETE"}),
]


@pytest.mark.parametrize("path,payload", BUSY_POSTS)
def test_busy_post_gets_409_and_keeps_lock(srv, path, payload):
    assert srv._pipeline_lock.acquire(blocking=False)
    try:
        status, data = _req(srv, "POST", path, payload)
        assert status == 409
        assert "error" in json.loads(data)
        assert srv._pipeline_lock.locked()  # a rejected request must not release it
    finally:
        srv._pipeline_lock.release()


@pytest.mark.parametrize("path", ["/api/retrain-stream", "/api/inbox-process-stream",
                                  "/api/inbox-detect-stream"])
def test_busy_stream_gets_409(srv, path):
    assert srv._pipeline_lock.acquire(blocking=False)
    try:
        status, data = _req(srv, "GET", path)
        assert status == 409 and "error" in json.loads(data)
    finally:
        srv._pipeline_lock.release()


def test_busy_undo_of_merge_keeps_action(srv):
    srv._undo_stack.append({"type": "rename", "desc": "x",
                            "data": {"old_name": "a", "new_name": "b"}})
    assert srv._pipeline_lock.acquire(blocking=False)
    try:
        status, _ = _req(srv, "POST", "/api/undo", {})
        assert status == 409
        assert len(srv._undo_stack) == 1
    finally:
        srv._pipeline_lock.release()


def test_lock_released_after_success(srv):
    status, _ = _req(srv, "POST", "/api/rename-album", {"old_name": "Garten", "new_name": "Beet"})
    assert status == 200
    assert not srv._pipeline_lock.locked()


def test_second_request_409_while_stream_runs_then_released(srv, monkeypatch):
    flag = srv.root / "go"
    fake = srv.root / "06_retrain.py"
    monkeypatch.setattr(srv.config, "script", lambda name: str(srv.root / name))
    fake.write_text(
        "import sys, time\nfrom pathlib import Path\n"
        f"while not Path({str(flag)!r}).exists():\n    time.sleep(0.05)\n"
        "print('done')\n")
    result = {}

    def first():
        # SSE stream stays open (keep-alive): read events until the terminal one.
        port = srv.httpd_port
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request("GET", "/api/retrain-stream?regen=0",
                     headers={"Origin": f"http://127.0.0.1:{port}"})
        r = conn.getresponse()
        events = b""
        while b'"type": "done"' not in events and b'"type": "error"' not in events:
            line = r.fp.readline()
            if not line:
                break
            events += line
        conn.close()
        result["first"] = (r.status, events)

    t = threading.Thread(target=first)
    t.start()
    deadline = time.monotonic() + 10
    while not srv._pipeline_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert srv._pipeline_lock.locked()
    status, _ = _req(srv, "POST", "/api/merge-album", {"source": "Garten", "target": "Kochen"})
    assert status == 409
    flag.write_text("x")
    t.join(timeout=20)
    assert result["first"][0] == 200 and b'"type": "done"' in result["first"][1]
    assert not srv._pipeline_lock.locked()
    status, _ = _req(srv, "POST", "/api/merge-album", {"source": "Garten", "target": "Kochen"})
    assert status == 200
