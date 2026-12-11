"""config.py: data directory, sibling scripts and the osxphotos interpreter (#74)."""
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import config
from tests.conftest import TEST_UUIDS, make_pixel_root, start_server_process

REPO_ROOT = Path(__file__).resolve().parent.parent


def _post(base, path, body):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Origin": base})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_pixel_root_default_and_override(monkeypatch, tmp_path):
    monkeypatch.delenv("PIXEL_ROOT", raising=False)
    assert config.pixel_root() == Path.home() / "photo-sort"
    monkeypatch.setenv("PIXEL_ROOT", str(tmp_path))
    assert config.pixel_root() == tmp_path


def test_scripts_resolve_next_to_the_code_not_in_pixel_root(monkeypatch, tmp_path):
    monkeypatch.setenv("PIXEL_ROOT", str(tmp_path))
    assert config.script("04_contact_sheets.py") == str(REPO_ROOT / "04_contact_sheets.py")


def test_osxphotos_python_override(monkeypatch, tmp_path):
    fake = tmp_path / "python"
    fake.write_text("")
    monkeypatch.setenv("PIXEL_OSXPHOTOS_PYTHON", str(fake))
    assert config.osxphotos_python() == str(fake)


def test_osxphotos_python_missing_names_path_and_fix(monkeypatch, tmp_path):
    monkeypatch.setenv("PIXEL_OSXPHOTOS_PYTHON", str(tmp_path / "nope"))
    with pytest.raises(config.ConfigError) as exc:
        config.osxphotos_python()
    assert str(tmp_path / "nope") in str(exc.value)
    assert "PIXEL_OSXPHOTOS_PYTHON" in str(exc.value)


def test_empty_thrash_without_osxphotos_returns_json_error(monkeypatch, tmp_path):
    """Used to raise FileNotFoundError in the handler and drop the connection."""
    root = make_pixel_root(tmp_path / "root")
    monkeypatch.setenv("PIXEL_OSXPHOTOS_PYTHON", str(tmp_path / "nope"))
    proc, base = start_server_process(root, test_mode=False)
    try:
        status, _ = _post(base, "/api/reassign",
                          {"uuid": TEST_UUIDS[0], "new_album": "Thrash"})
        assert status == 200
        status, body = _post(base, "/api/empty-thrash", {"confirm": "DELETE"})
        assert status == 500
        assert body["ok"] is False
        assert "osxphotos Python not found" in body["error"]
        # Nothing was tombstoned: the photo is still in Thrash.
        assert "emptied" not in (root / "metadata" / "corrections.csv").read_text()
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_ui_regenerates_sheets_when_code_and_data_are_separate(tmp_path):
    """PIXEL_ROOT holds no scripts; a rename must still rebuild the sheets."""
    root = make_pixel_root(tmp_path / "root")
    assert not (root / "04_contact_sheets.py").exists()
    proc, base = start_server_process(root, test_mode=False)
    try:
        status, _ = _post(base, "/api/rename-album",
                          {"old_name": "Garten", "new_name": "Beet"})
        assert status == 200
        assert (root / "review" / "Beet.html").exists()
    finally:
        proc.terminate()
        proc.wait(timeout=10)
