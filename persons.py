"""Person data and person-based album rules.

osxphotos (run by inventory.py and the detect step of 07_incremental.py) is the
only source of the names; they stay in PIXEL_ROOT/metadata, never in the repo.
06_taxonomy.py and 07_incremental.py share the album rules below.

Dependency-free (stdlib only): inventory.py imports it from the osxphotos venv.
"""
import json
from pathlib import Path

import atomic_io

FILE_NAME = "persons_per_photo.json"
CONFIG_NAME = "persons_config.json"
UNKNOWN = "_UNKNOWN_"  # osxphotos' name for a face nobody has been assigned to

STAGE_PROMPTS = [
    "a photo of a person performing on a concert stage with lights",
    "a photo of someone singing or playing guitar on stage",
    "a band member performing live at a concert",
]
STAGE_THRESHOLD = 0.22  # cosine similarity
# Highest first, for stages that keep a single album per photo.
_PRIORITY = {"Coven Call": 0, "pet": 1, "Yves": 2, "Family & Friends": 3}


def clean(names) -> list:
    """Sorted unique names without unnamed faces."""
    return sorted({n for n in names or [] if n and n != UNKNOWN})


def load(path) -> dict:
    """{uuid: [names]}, or {} if the file does not exist."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save(path, found: dict, *, merge: bool) -> int:
    """Write {uuid: names}; with `merge`, keep the entries of other photos.

    Photos without a named person are left out. Returns the number of photos
    with at least one name in the file."""
    path = Path(path)
    with atomic_io.locked(path):
        data = load(path) if merge else {}
        for uuid, names in found.items():
            names = clean(names)
            if names:
                data[uuid] = names
            else:
                data.pop(uuid, None)
        atomic_io.atomic_write_text(path, json.dumps(data, ensure_ascii=False))
    return len(data)


def load_config(path, log):
    """Return (owner_name, band_members, pets); all empty if the file is absent."""
    path = Path(path)
    if not path.exists():
        log.warning(
            "%s not found: no owner, band or pet albums; every named person "
            "counts as Family & Friends. Copy metadata/persons_config.example.json "
            "to create it.", path)
        return "", set(), set()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return cfg.get("owner_name", ""), set(cfg.get("band_members", [])), set(cfg.get("pets", []))


def albums(names, config, stage_similarity: float = 0.0) -> list:
    """Person albums for one photo as (album, source, confidence) tuples."""
    owner, band, pets = config
    present = set(names)
    found = []
    if owner in present:
        found.append(("Yves", "face", 1.0))
        if present & band:
            found.append(("Coven Call", "face+context", 1.0))
        elif stage_similarity > STAGE_THRESHOLD:
            found.append(("Coven Call", "face+context", float(stage_similarity)))
    found.extend((pet, "face", 1.0) for pet in sorted(present & pets))
    if present - {owner} - band - pets:
        found.append(("Family & Friends", "face", 1.0))
    return found


def primary(names, config, stage_similarity: float = 0.0):
    """The one person album a photo gets when it can only have one, or None."""
    return min(albums(names, config, stage_similarity),
               key=lambda a: _PRIORITY.get(a[0], _PRIORITY["pet"]), default=None)
