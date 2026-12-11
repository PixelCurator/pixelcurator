"""New photos get the same NSFW treatment as the full pipeline."""
import csv
import importlib.util

import nsfw_labels
from tests.conftest import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "incremental_nsfw", REPO_ROOT / "07_incremental.py")
incremental = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(incremental)


class Detector:
    def detect(self, path):
        if path == "broken":
            raise ValueError("unreadable")
        return {"explicit": [{"class": "ANUS_EXPOSED", "score": 0.9}],
                "unsure": [{"class": "FEMALE_BREAST_EXPOSED", "score": 0.6}],
                "safe": []}[path]


def test_scores_are_recorded_and_override_the_topic(tmp_path, monkeypatch):
    out = tmp_path / "nsfw_scores.csv"
    monkeypatch.setattr(incremental, "NSFW_CSV", out)
    rows = [{"uuid": p, "derivative_path": p}
            for p in ("explicit", "unsure", "safe", "broken")]

    overrides = incremental.score_nsfw(rows, Detector())

    assert overrides == {"explicit": ("Pornografie", 0.9),
                         "unsure": ("Nacktheit-unsure", 0.6)}
    with out.open() as f:
        labels = {r["uuid"]: r["nsfw_label"] for r in csv.DictReader(f)}
    assert labels == {"explicit": "explicit", "unsure": "nude",
                      "safe": "safe", "broken": "error"}


def test_low_scores_do_not_override():
    assert nsfw_labels.album_for("explicit", 0.49, 0.8, 0.5) is None
    assert nsfw_labels.album_for("safe", 1.0, 0.8, 0.5) is None
