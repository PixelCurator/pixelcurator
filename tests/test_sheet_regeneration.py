"""Contact-sheet regeneration from the server reports failures and is serialised (#83)."""
import json
import subprocess
import threading

import pytest

from tests import test_data_integrity as _di

_req = _di._req
srv = _di.srv  # reuse the in-process server fixture

FAIL = 'import sys; sys.stderr.write("boom\\nbad sheet\\n"); sys.exit(3)\n'
OK = "pass\n"


def _use_script(srv, monkeypatch, tmp_path, body):
    script = tmp_path / "fake_sheets.py"
    script.write_text(body)
    monkeypatch.setattr(srv.config, "script", lambda name: str(script))


def test_success_returns_none(srv, monkeypatch, tmp_path):
    _use_script(srv, monkeypatch, tmp_path, OK)
    assert srv._run_sheets() is None


def test_nonzero_exit_returns_error_with_last_stderr_line(srv, monkeypatch, tmp_path):
    _use_script(srv, monkeypatch, tmp_path, FAIL)
    err = srv._run_sheets()
    assert "exit 3" in err and "bad sheet" in err


def test_timeout_returns_error(srv, monkeypatch):
    def boom(*a, **k):
        raise subprocess.TimeoutExpired("x", 120)
    monkeypatch.setattr(srv.subprocess, "run", boom)
    assert "failed" in srv._run_sheets()


def test_regenerations_do_not_overlap(srv, monkeypatch, tmp_path):
    log = tmp_path / "spans.log"
    _use_script(srv, monkeypatch, tmp_path, (
        "import sys, time\n"
        f"f = open({str(log)!r}, 'a')\n"
        "f.write('start\\n'); f.flush()\n"
        "time.sleep(0.3)\n"
        "f.write('end\\n'); f.flush()\n"))
    threads = [threading.Thread(target=srv._run_sheets) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert log.read_text().split() == ["start", "end"] * 3


@pytest.mark.parametrize("path,payload", [
    ("/api/merge-album", {"source": "Garten", "target": "Kochen"}),
    ("/api/rename-album", {"old_name": "Garten", "new_name": "Beet"}),
])
def test_failed_regeneration_is_reported_not_hidden(srv, monkeypatch, tmp_path, path, payload):
    _use_script(srv, monkeypatch, tmp_path, FAIL)
    status, data = _req(srv, "POST", path, payload)
    body = json.loads(data)
    assert status == 200 and body["ok"] is True
    assert "bad sheet" in body["sheets_error"]


def test_successful_regeneration_has_no_error_field(srv, monkeypatch, tmp_path):
    _use_script(srv, monkeypatch, tmp_path, OK)
    _, data = _req(srv, "POST", "/api/rename-album", {"old_name": "Garten", "new_name": "Beet"})
    assert "sheets_error" not in json.loads(data)


def test_error_is_not_stored_in_the_undo_entry(srv, monkeypatch, tmp_path):
    _use_script(srv, monkeypatch, tmp_path, FAIL)
    _req(srv, "POST", "/api/merge-album", {"source": "Garten", "target": "Kochen"})
    assert "sheets_error" not in srv._undo_stack[-1]["data"]


def test_sheet_failure_message_goes_to_stderr(srv, monkeypatch, tmp_path, capsys):
    _use_script(srv, monkeypatch, tmp_path, FAIL)
    srv._run_sheets()
    assert "bad sheet" in capsys.readouterr().err
