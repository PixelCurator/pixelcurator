"""Tests for #72: incremental dedupe, corrections-only assignments, retrain
hold-out accuracy / untrained-album reporting, and timestamped backups.

Only pytest + numpy are needed (CI installs nothing else): the classifier is
a tiny numpy stand-in injected through the production seams, and no CLIP
model is loaded. Production modules are loaded via importlib (leading-digit
file names).
"""
import csv
import datetime as dt
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from .conftest import make_pixel_root

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


retrain = _load("retrain_72", "06_retrain.py")
incremental = _load("incremental_72", "07_incremental.py")


class NearestCentroid:
    """Minimal sklearn-like classifier (predict/predict_proba/classes_)."""

    def __init__(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array(sorted(set(y)))
        self.centroids = np.stack([X[y == c].mean(axis=0) for c in self.classes_])

    def _scores(self, X):
        s = X @ self.centroids.T
        e = np.exp(s - s.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        return self._scores(X)

    def predict(self, X):
        return self.classes_[self._scores(X).argmax(axis=1)]


def fake_trainer(X, y, w):
    return NearestCentroid(retrain.normalize(X), y)


def clustered_embeddings(albums, per_album, dim=8, seed=0):
    """Well separated clusters: album i lives around axis i."""
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for i, a in enumerate(albums):
        for _ in range(per_album):
            v = rng.normal(0, 0.05, dim)
            v[i] += 1.0
            rows.append(v / np.linalg.norm(v))
            labels.append(a)
    return np.array(rows, dtype=np.float32), labels


# ── 07: dedupe ────────────────────────────────────────────────────────────────

def test_split_already_embedded_drops_known_and_batch_duplicates():
    rows = [{"uuid": "A"}, {"uuid": "B"}, {"uuid": "A"}, {"uuid": "C"}]
    to_embed, already = incremental.split_already_embedded(rows, ["B"])
    assert [r["uuid"] for r in to_embed] == ["A", "C"]
    assert [r["uuid"] for r in already] == ["B"]


def test_append_new_embeddings_does_not_duplicate_uuid():
    old = np.eye(3, dtype=np.float32)
    old_uuids = ["A", "B", "C"]
    new = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.float32)
    # "B" already indexed; "D" repeated inside the batch
    emb, uuids, added = incremental.append_new_embeddings(
        old, old_uuids, new, ["B", "D", "D"])
    assert uuids == ["A", "B", "C", "D"]
    assert added == ["D"]
    assert emb.shape == (4, 3)
    assert np.array_equal(emb[1], old[1])          # existing row wins
    assert len(uuids) == len(set(uuids))


def test_append_new_embeddings_noop_when_all_known():
    old = np.eye(2, dtype=np.float32)
    emb, uuids, added = incremental.append_new_embeddings(
        old, ["A", "B"], old.copy(), ["A", "B"])
    assert emb is old and uuids == ["A", "B"] and added == []


def test_process_recovers_embedded_but_unrecorded_uuid_without_duplicates(tmp_path):
    """Crash simulation: the inbox uuid is already in the embedding index but
    not in inventory/assignments. A rerun must not grow the index."""
    pytest.importorskip("sklearn")  # classification step of --process
    root = make_pixel_root(tmp_path / "root")
    uuids = json.loads((root / "embeddings" / "clip_vitb32_uuids.json").read_text())
    inbox_uuid = uuids[4]                      # in index, not in inventory
    emb_before = np.load(root / "embeddings" / "clip_vitb32.npy")
    # sklearn needs >= 2 classes with enough corrections
    with (root / "metadata" / "corrections.csv").open("a", newline="") as f:
        w = csv.writer(f)
        for u in uuids[:2]:
            w.writerow([u, "Garten", "2026-01-01", "manual"])
        for u in uuids[2:4]:
            w.writerow([u, "Kochen", "2026-01-01", "manual"])
    env = {**os.environ, "PIXEL_ROOT": str(root)}
    # MIN_CORR=3: also relax by patching is not possible in a subprocess, so
    # the weak labels (conf >= 0.8: Garten 0.9, Kochen 0.85, Yves 0.95) train.
    r = subprocess.run([sys.executable, str(REPO_ROOT / "07_incremental.py"),
                        "--process", "--no-regen"],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    idx = json.loads((root / "embeddings" / "clip_vitb32_uuids.json").read_text())
    assert idx == uuids
    assert np.array_equal(np.load(root / "embeddings" / "clip_vitb32.npy"), emb_before)
    with (root / "metadata" / "assignments.csv").open() as f:
        assigned = [row["uuid"] for row in csv.DictReader(f)]
    assert assigned.count(inbox_uuid) == 1


# ── 06: corrections-only uuids survive the rewrite ────────────────────────────

def test_manually_sorted_inbox_photo_stays_in_rewritten_assignments(tmp_path, monkeypatch):
    emb, labels = clustered_embeddings(["Garten", "Kochen"], 6)
    uuids = [f"U{i}" for i in range(len(labels))]
    clf = fake_trainer(emb, labels, None)
    assign = tmp_path / "assignments.csv"
    assign.write_text("uuid,album,confidence,source\nMANUAL-1,Strand,1.0000,manual_inbox\n")
    monkeypatch.setattr(retrain, "ASSIGN_CSV", assign)
    corrections = {"MANUAL-1": "Strand", "U0": "Kochen", "TRASHED": "Thrash"}

    retrain.write_assignments(clf, emb, uuids, corrections)

    with assign.open() as f:
        rows = {r["uuid"]: r for r in csv.DictReader(f)}
    assert rows["MANUAL-1"]["album"] == "Strand"
    assert rows["MANUAL-1"]["confidence"] == "1.0000"
    assert rows["MANUAL-1"]["source"] == "correction"
    assert rows["U0"]["album"] == "Kochen"
    assert "TRASHED" not in rows                    # SKIP_ALBUMS never baked in


# ── 06: hold-out accuracy ─────────────────────────────────────────────────────

def test_split_holdout_is_deterministic_and_disjoint():
    corr = {f"U{i}": "A" for i in range(20)}
    a = retrain.split_holdout(corr)
    b = retrain.split_holdout(corr)
    assert a == b
    train, test = a
    assert len(test) == 4 and not set(train) & set(test)
    assert set(train) | set(test) == set(corr)


def test_holdout_accuracy_reports_line():
    albums = ["Garten", "Kochen"]
    emb, labels = clustered_embeddings(albums, 10)
    uuids = [f"U{i}" for i in range(len(labels))]
    uuid_to_idx = {u: i for i, u in enumerate(uuids)}
    corrections = dict(zip(uuids, labels))
    acc, n, msg = retrain.holdout_accuracy(corrections, {}, emb, uuid_to_idx,
                                           trainer=fake_trainer)
    assert n == 4 and acc == 1.0
    assert msg.startswith("Hold-out accuracy (corrections only")
    assert "4/4" in msg and "1.000" in msg


def test_holdout_accuracy_skipped_with_few_corrections():
    emb, labels = clustered_embeddings(["Garten"], 4)
    uuids = [f"U{i}" for i in range(4)]
    acc, n, msg = retrain.holdout_accuracy(
        dict(zip(uuids, labels)), {}, emb,
        {u: i for i, u in enumerate(uuids)}, trainer=fake_trainer)
    assert acc is None and n == 0
    assert "skipped" in msg


def test_holdout_excludes_heldout_uuids_from_weak_labels():
    emb, labels = clustered_embeddings(["Garten", "Kochen"], 10)
    uuids = [f"U{i}" for i in range(len(labels))]
    uuid_to_idx = {u: i for i, u in enumerate(uuids)}
    corrections = dict(zip(uuids, labels))
    # weak labels for the same photos with a WRONG album, high confidence
    assigned = {u: ("Wrong", 0.99, "retrain") for u in uuids}
    seen = {}

    def spy_trainer(X, y, w):
        seen["classes"] = set(y)
        return fake_trainer(X, y, w)

    retrain.holdout_accuracy(corrections, assigned, emb, uuid_to_idx, trainer=spy_trainer)
    # every uuid is a correction -> no weak label may leak in
    assert "Wrong" not in seen["classes"]


def test_albums_without_training_data_listed():
    assigned = {"a": ("Garten", 0.9, "r"), "b": ("Strand-unsure", 0.6, "r"),
                "c": ("Diverses", 0.2, "r"), "d": ("Thrash", 1.0, "c")}
    assert retrain.albums_without_training_data(assigned, ["Garten"]) == ["Strand"]


# ── 06: backup rotation ───────────────────────────────────────────────────────

def test_backup_rotation_keeps_only_last_five(tmp_path):
    target = tmp_path / "assignments.csv"
    base = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    for i in range(8):
        target.write_text(f"v{i}")
        retrain.rotate_backup(target, now=base + dt.timedelta(seconds=i))
    baks = sorted(tmp_path.glob("assignments.csv.*.bak"))
    assert len(baks) == retrain.BACKUP_KEEP == 5
    assert [b.read_text() for b in baks] == [f"v{i}" for i in range(3, 8)]


def test_retrain_leaves_emptied_photos_out(tmp_path, monkeypatch):
    log = tmp_path / "corrections.csv"
    log.write_text("uuid,new_album,timestamp,source\nb,,t,emptied\n")
    out = tmp_path / "assignments.csv"
    out.write_text("uuid,album,confidence,source\n")
    monkeypatch.setattr(retrain, "CORRECTIONS_CSV", log)
    monkeypatch.setattr(retrain, "ASSIGN_CSV", out)

    class Clf:
        classes_ = np.array(["Garten"])

        def predict(self, x):
            return np.array(["Garten"] * len(x))

        def predict_proba(self, x):
            return np.ones((len(x), 1))

    retrain.write_assignments(Clf(), np.eye(2, dtype=np.float32), ["a", "b"], {})
    assert [line.split(",")[0] for line in out.read_text().splitlines()[1:]] == ["a"]


def test_retrain_keeps_rows_another_process_added(tmp_path, monkeypatch):
    emb, labels = clustered_embeddings(["Garten", "Kochen"], 6)
    uuids = [f"U{i}" for i in range(len(labels))]
    clf = fake_trainer(emb, labels, None)
    assign = tmp_path / "assignments.csv"
    assign.write_text("uuid,album,confidence,source\nLATE,Garten,0.9,incremental\n")
    monkeypatch.setattr(retrain, "ASSIGN_CSV", assign)
    monkeypatch.setattr(retrain, "CORRECTIONS_CSV", tmp_path / "corrections.csv")

    retrain.write_assignments(clf, emb, uuids, {}, dry_run=False)

    with assign.open() as f:
        rows = {r["uuid"]: r["album"] for r in csv.DictReader(f)}
    assert rows["LATE"] == "Garten" and len(rows) == len(uuids) + 1
