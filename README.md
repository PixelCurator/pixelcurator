# PixelCurator (Python prototype)

Sorts a macOS Photos.app library into albums on your own machine, using CLIP embeddings and NudeNet scores, with a browser UI for review. Photos are not uploaded anywhere; the model weights are downloaded on first use.

**Status (2026-12):** prototype. The native iPhone, iPad and Mac app is a separate rebuild in [PixelCurator/app](https://github.com/PixelCurator/app); earlier plans to package this Python code as a Mac app are superseded.

## What it does

1. `inventory.py` lists the library via [osxphotos](https://github.com/RhetTbull/osxphotos).
2. `01_embed.py` embeds each local preview with CLIP ViT-B-32 (OpenAI weights, QuickGELU).
3. `02_nsfw.py` scores each photo with NudeNet.
4. `06_taxonomy.py` assigns albums from CLIP text prompts, NSFW scores and, optionally, person names. The album list is hard-coded for one library: edit it for yours.
5. `server.py` serves the review UI: reassign photos, find similar ones, rename or merge albums, undo, process new photos and retrain on your corrections.
6. `05_write_albums.py` creates albums in Photos.app and adds photos to them. iCloud syncs those albums.

The review UI's "empty Thrash" action moves the photos in `Thrash` to Photos.app's Recently Deleted.

Assignments with confidence of at least 0.80 go to the album, 0.50 to 0.80 to `<album>-unsure`, and the rest to `Diverses`.

Person-based albums use the names you gave faces in Photos.app. `inventory.py` writes them to `metadata/persons_per_photo.json` (`{"<uuid>": ["<name>", …]}`), and `07_incremental.py --detect` adds new photos. Both read them through [osxphotos](https://github.com/RhetTbull/osxphotos). Run `inventory.py` again after naming more faces.

Before running `06_taxonomy.py`, copy `metadata/persons_config.example.json` to `$PIXEL_ROOT/metadata/persons_config.json` and enter your own name, band members and pets, spelled as Photos.app names them.

## Requirements

- macOS with a local Photos library (local previews are enough, originals are not needed)
- Python 3.12 (the version CI uses)
- [pipx](https://pipx.pypa.io) for osxphotos
- Full Disk Access for the terminal that runs the scripts
- Apple Silicon recommended; embedding falls back to the CPU elsewhere

## Run

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

pipx install osxphotos
pipx inject osxphotos photoscript

# inventory.py needs osxphotos, so it runs with that interpreter
~/.local/pipx/venvs/osxphotos/bin/python inventory.py
python 01_embed.py
python 02_nsfw.py
python 06_taxonomy.py
python 04_contact_sheets.py

python server.py        # http://127.0.0.1:8765/
```

Write the result to Photos.app:

```bash
python 05_write_albums.py --init      # creates metadata/renames.csv; edit it
python 05_write_albums.py --dry-run
python 05_write_albums.py --write
```

Later:

| Command | Purpose |
|---|---|
| `python 07_incremental.py --all` | Detect and classify new photos |
| `python 06_retrain.py` | Retrain on your corrections |
| `python 08_import_photos_albums.py --dry-run` | Import album memberships from Photos.app as corrections |

`run_pipeline.sh` is the older unattended variant: it waits for `01_embed.py` to finish, then runs `02_nsfw.py`, `03_classify_cluster.py` (seed categories plus clustering, replaced by `06_taxonomy.py`) and `04_contact_sheets.py`.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `PIXEL_ROOT` | `~/photo-sort` | Data directory: `embeddings/`, `metadata/`, `review/`, `logs/` |
| `PIXEL_OSXPHOTOS_PYTHON` | pipx venv of osxphotos | Interpreter for the Photos.app helpers |
| `PIXEL_PORT` | `8765` | Review server port |
| `PIXEL_PYTHON` | `venv/bin/python` next to the scripts | Interpreter used by `run_pipeline.sh` |

`PIXEL_ROOT` holds your data, including file names and face-derived names. Keep it out of version control.

## Development

```bash
pip install --require-hashes -r requirements-ci.txt
ruff check .
python -m pytest tests/ -q
```

`tests/test_ml_smoke.py` needs the packages from `requirements.txt` and runs in the `ML smoke test` workflow.

Security reports: [SECURITY.md](SECURITY.md). Licence: [MIT](LICENSE).
