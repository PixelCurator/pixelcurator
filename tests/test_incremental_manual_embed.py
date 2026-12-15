"""Manually sorted inbox photos are embedded and scored, not reclassified (#83).

CI has no ML stack, so torch, open_clip, PIL and nudenet are replaced by fakes.
"""
import contextlib
import csv
import importlib.util
import json
import sys
import types

import numpy as np
import pytest

import model_tag
from tests.conftest import REPO_ROOT, make_pixel_root

_spec = importlib.util.spec_from_file_location(
    "incremental_manual", REPO_ROOT / "07_incremental.py")
incremental = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(incremental)


class Tensor:
    def __init__(self, a):
        self.a = a

    def to(self, device):
        return self

    def norm(self, **_):
        return np.linalg.norm(self.a, axis=1, keepdims=True)

    def __truediv__(self, other):
        return Tensor(self.a / other)

    def cpu(self):
        return self

    def float(self):
        return self

    def numpy(self):
        return self.a.astype(np.float32)


class Model:
    def __init__(self, dim):
        self.dim = dim

    def to(self, device):
        return self

    def eval(self):
        return self

    def encode_image(self, batch):
        return Tensor(np.ones((batch.a, self.dim)))


class Detector:
    def detect(self, path):
        return [{"class": "ANUS_EXPOSED", "score": 0.9}]


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = make_pixel_root(tmp_path / "root")
    meta, emb = root / "metadata", root / "embeddings"
    model_tag.write_tag(emb / "clip_vitb32.npy")
    preview = tmp_path / "new.jpg"
    preview.write_bytes(b"jpg")
    with (meta / "inbox.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uuid", "original_filename", "date",
                    "derivative_path", "has_local_derivative"])
        w.writerow(["NEW", "new.jpg", "2026-01-01", str(preview), "True"])
    with (meta / "corrections.csv").open("a", newline="") as f:
        csv.writer(f).writerow(["NEW", "Garten", "t", "manual"])
    for attr, value in {
        "ROOT": root, "INV_CSV": meta / "inventory.csv", "INBOX_CSV": meta / "inbox.csv",
        "ASSIGN_CSV": meta / "assignments.csv", "CORRECTIONS_CSV": meta / "corrections.csv",
        "NSFW_CSV": meta / "nsfw_scores.csv", "EMB_NPY": emb / "clip_vitb32.npy",
        "EMB_IDX": emb / "clip_vitb32_uuids.json",
    }.items():
        monkeypatch.setattr(incremental, attr, value)
    return root


def _fake_ml(monkeypatch, dim):
    torch = types.ModuleType("torch")
    torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: False))
    torch.no_grad = contextlib.nullcontext
    torch.stack = lambda imgs: Tensor(len(imgs))
    open_clip = types.ModuleType("open_clip")
    open_clip.create_model_and_transforms = lambda *a, **k: (Model(dim), None, lambda i: i)
    pil = types.ModuleType("PIL")
    pil.Image = types.SimpleNamespace(
        open=lambda p: types.SimpleNamespace(convert=lambda mode: p))
    nudenet = types.ModuleType("nudenet")
    nudenet.NudeDetector = Detector
    for name, mod in (("torch", torch), ("open_clip", open_clip),
                      ("PIL", pil), ("nudenet", nudenet)):
        monkeypatch.setitem(sys.modules, name, mod)


def _assigned(root):
    with (root / "metadata" / "assignments.csv").open() as f:
        return {r["uuid"]: (r["album"], r["source"]) for r in csv.DictReader(f)}


def test_sorted_photo_is_embedded_and_keeps_the_users_album(root, monkeypatch):
    dim = np.load(root / "embeddings" / "clip_vitb32.npy").shape[1]
    _fake_ml(monkeypatch, dim)

    incremental.run_process(regen=False)

    uuids = json.loads((root / "embeddings" / "clip_vitb32_uuids.json").read_text())
    assert uuids.count("NEW") == 1
    assert len(np.load(root / "embeddings" / "clip_vitb32.npy")) == len(uuids)
    assert _assigned(root)["NEW"] == ("Garten", "manual_inbox")  # not the NSFW album
    with (root / "metadata" / "nsfw_scores.csv").open() as f:
        assert [r["uuid"] for r in csv.DictReader(f)] == ["NEW"]


def test_sorted_photo_is_committed_without_the_ml_stack(root, monkeypatch):
    for name in ("torch", "open_clip", "nudenet"):
        monkeypatch.setitem(sys.modules, name, None)  # makes the import fail

    incremental.run_process(regen=False)

    assert _assigned(root)["NEW"] == ("Garten", "manual_inbox")
    uuids = json.loads((root / "embeddings" / "clip_vitb32_uuids.json").read_text())
    assert "NEW" not in uuids
