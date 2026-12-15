"""persons_per_photo.json is produced from osxphotos and feeds the album rules (#84).

osxphotos is replaced by a fake module; all names are placeholders.
"""
import importlib.util
import json
import runpy
import sys
import types

import numpy as np

import persons
from tests.conftest import REPO_ROOT, make_pixel_root

CONFIG = ("Owner Name", {"Band Member A"}, {"Pet A"})
FAKE_OSXPHOTOS = '''
import datetime

class Photo:
    def __init__(self, uuid, names):
        self.uuid, self.persons = uuid, names
        self.path = self.original_filename = uuid + ".jpg"
        self.date = datetime.datetime(2026, 1, 1)
        self.path_derivatives, self.ismissing = [], False
        self.uti_original, self.isphoto, self.ismovie = "", True, False

class PhotosDB:
    def photos(self, **_):
        return [Photo("P1", ["Pet A", "_UNKNOWN_", "Owner Name"]), Photo("P2", ["_UNKNOWN_"])]
'''


def _spec_load(name, file):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_inventory_writes_named_persons_only(tmp_path, monkeypatch):
    fake = types.ModuleType("osxphotos")
    exec(FAKE_OSXPHOTOS, fake.__dict__)
    monkeypatch.setitem(sys.modules, "osxphotos", fake)
    monkeypatch.setenv("PIXEL_ROOT", str(tmp_path))
    out = tmp_path / "metadata" / persons.FILE_NAME

    runpy.run_path(str(REPO_ROOT / "inventory.py"))

    assert json.loads(out.read_text()) == {"P1": ["Owner Name", "Pet A"]}


def test_detect_merges_new_photos(tmp_path, monkeypatch):
    root = make_pixel_root(tmp_path / "root")
    (tmp_path / "fake").mkdir()
    (tmp_path / "fake" / "osxphotos.py").write_text(FAKE_OSXPHOTOS)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fake"))
    monkeypatch.setenv("PIXEL_OSXPHOTOS_PYTHON", sys.executable)
    out = root / "metadata" / persons.FILE_NAME
    out.write_text(json.dumps({"OLD": ["Band Member A"]}))
    incremental = _spec_load("incremental_persons", "07_incremental.py")
    monkeypatch.setattr(incremental, "ROOT", root)

    incremental.run_detect()

    assert json.loads(out.read_text()) == {
        "OLD": ["Band Member A"], "P1": ["Owner Name", "Pet A"]}
    assert not (root / "metadata" / "inbox_persons.json").exists()


def test_merge_drops_a_photo_whose_names_were_removed(tmp_path):
    out = tmp_path / persons.FILE_NAME
    persons.save(out, {"A": ["Pet A"], "B": ["Pet A"]}, merge=False)
    persons.save(out, {"A": []}, merge=True)
    assert persons.load(out) == {"B": ["Pet A"]}


def test_album_rules():
    def names_of(*args):
        return [a for a, _, _ in persons.albums(*args)]

    assert names_of(["Owner Name", "Band Member A"], CONFIG) == ["Yves", "Coven Call"]
    assert names_of(["Owner Name"], CONFIG, 0.3) == ["Yves", "Coven Call"]
    assert names_of(["Owner Name"], CONFIG, 0.1) == ["Yves"]
    assert names_of(["Band Member A"], CONFIG) == []
    assert names_of(["Pet A", "Somebody Else"], CONFIG) == ["Pet A", "Family & Friends"]
    assert persons.primary(["Owner Name", "Pet A", "Somebody Else"], CONFIG)[0] == "Pet A"
    assert persons.primary([], CONFIG) is None


def test_incremental_picks_the_person_album(tmp_path, monkeypatch):
    incremental = _spec_load("incremental_persons_2", "07_incremental.py")
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / persons.CONFIG_NAME).write_text(json.dumps(
        {"owner_name": "Owner Name", "band_members": ["Band Member A"], "pets": []}))
    persons.save(meta / persons.FILE_NAME,
                 {"A": ["Owner Name", "Band Member A"], "B": ["Somebody Else"]}, merge=False)
    monkeypatch.setattr(incremental, "ROOT", tmp_path)

    found = incremental._person_albums(
        ["A", "B", "C"], np.eye(3, dtype=np.float32), {"A": 0, "B": 1, "C": 2}, None)

    assert {u: a[0] for u, a in found.items()} == {"A": "Coven Call", "B": "Family & Friends"}
