#!/usr/bin/env python3
"""Stage 7: Detect and process new photos added since last scan.

Modes:
  --detect         Scan Photos.app for new UUIDs not in inventory.csv.
                   Writes metadata/inbox.csv. Fast (~30s).
  --process        Embed + classify photos in inbox.csv.
                   Appends to inventory.csv, assignments.csv, embeddings.
                   Clears inbox.csv on success. Slow (~2-3 min).
  --all            --detect then --process.

After --detect: server reloads inbox paths so thumbnails are immediately
  accessible and Inbox.html can be browsed manually.
After --process: photos appear in their assigned albums on next retrain
  or are directly added to assignments.csv with ML predictions.
"""
import argparse
import csv
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import atomic_io
import config
import corrections_log
import model_tag
import nsfw_labels
import persons

ROOT = config.pixel_root()
INV_CSV = ROOT / "metadata" / "inventory.csv"
INBOX_CSV = ROOT / "metadata" / "inbox.csv"
ASSIGN_CSV = ROOT / "metadata" / "assignments.csv"
CORRECTIONS_CSV = ROOT / "metadata" / "corrections.csv"
NSFW_CSV = ROOT / "metadata" / "nsfw_scores.csv"
EMB_NPY = ROOT / "embeddings" / "clip_vitb32.npy"
EMB_IDX = ROOT / "embeddings" / "clip_vitb32_uuids.json"

CONF_MAIN = 0.80
CONF_UNSURE = 0.50
SKIP_ALBUMS = corrections_log.SKIP_ALBUMS
MIN_CORR = 3
WEAK_THRESHOLD = 0.80   # was 0.92 — lowered to match 06_retrain.py

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("incremental")


def _check_aligned(emb, uuids) -> None:
    """Refuse to continue on a misaligned embeddings/index pair."""
    try:
        atomic_io.check_index_aligned(len(emb), len(uuids), str(EMB_NPY))
    except atomic_io.MisalignedEmbeddings as e:
        log.error(str(e))
        sys.exit(3)

def split_already_embedded(rows, known_uuids):
    """Split inbox rows into (to_embed, already_embedded).

    A crash after the embedding write but before the inventory append leaves
    uuids in the embedding index that the next --detect reports as new again.
    Those must not be embedded/appended a second time (duplicate rows).
    Duplicate uuids inside one batch are collapsed (first row wins).
    """
    known = set(known_uuids)
    seen: set = set()
    to_embed, already = [], []
    for r in rows:
        u = r["uuid"]
        if u in seen:
            continue
        seen.add(u)
        (already if u in known else to_embed).append(r)
    return to_embed, already


def append_new_embeddings(old_emb, old_uuids, new_emb, new_uuids):
    """Append embeddings, dropping uuids already indexed or repeated in the batch.

    Returns (combined_emb, combined_uuids, added_uuids). The existing row
    wins for a uuid that is already indexed.
    """
    seen = set(old_uuids)
    keep, added = [], []
    for i, u in enumerate(new_uuids):
        if u in seen:
            continue
        seen.add(u)
        keep.append(i)
        added.append(u)
    if not keep:
        return old_emb, list(old_uuids), []
    return (np.vstack([old_emb, np.asarray(new_emb)[keep]]),
            list(old_uuids) + added, added)


def _load_index_uuids() -> list:
    if not EMB_IDX.exists():
        return []
    return atomic_io.load_pair(EMB_NPY, lambda _: None, EMB_IDX)[1]


# ── detect helper (runs in osxphotos venv) ────────────────────────────────────

_DETECT_HELPER_SRC = r'''#!/usr/bin/env python3
"""Scan Photos.app for UUIDs not yet in inventory.csv. Writes inbox.csv."""
import csv, json, sys
from pathlib import Path
import osxphotos

root = Path(sys.argv[1])
inv = root / "metadata" / "inventory.csv"
out = root / "metadata" / "inbox.csv"

known = set()
if inv.exists():
    with inv.open() as f:
        for r in csv.DictReader(f):
            known.add(r["uuid"])

print(f"Known UUIDs in inventory: {len(known)}", flush=True)
print("Loading PhotosDB…", flush=True)
db = osxphotos.PhotosDB()
all_photos = db.photos(images=True, intrash=False)
total = len(all_photos)
print(f"Total photos in library: {total}", flush=True)

FIELDS = ["uuid", "original_filename", "date", "derivative_path", "has_local_derivative"]
new_photos = []
found_persons = {}
for idx, p in enumerate(all_photos):
    if p.uuid in known:
        continue
    path = p.path
    if not path:
        continue
    found_persons[p.uuid] = p.persons
    new_photos.append({
        "uuid": p.uuid,
        "original_filename": p.original_filename or "",
        "date": str(p.date.date()) if p.date else "",
        "derivative_path": path,
        "has_local_derivative": "True",
    })
    if idx % 1000 == 0:
        print(f"PROGRESS:{idx}:{total}", flush=True)
print(f"PROGRESS:{total}:{total}", flush=True)

with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    w.writerows(new_photos)

(root / "metadata" / "inbox_persons.json").write_text(json.dumps(found_persons))

print(f"RESULT:{len(new_photos)}")
'''


def run_detect():
    log.info("=== Phase 1: Detect new photos ===")
    try:
        osx_python = config.osxphotos_python()
    except config.ConfigError as e:
        log.error(str(e))
        sys.exit(2)
    helper = ROOT / "_inbox_detect_helper.py"
    helper.write_text(_DETECT_HELPER_SRC)
    proc = subprocess.Popen(
        [osx_python, str(helper), str(ROOT)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    count = 0
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        # Pass RESULT: and PROGRESS: through raw so server.py can parse them.
        # Other lines get logged with timestamp prefix.
        if line.startswith("RESULT:") or line.startswith("PROGRESS:"):
            print(line, flush=True)
        else:
            log.info(f"  {line}")
        if line.startswith("RESULT:"):
            count = int(line.split(":")[1])
    proc.wait()
    if proc.returncode != 0:
        log.error(f"Detection helper failed (exit {proc.returncode})")
        sys.exit(proc.returncode)
    found = ROOT / "metadata" / "inbox_persons.json"
    if found.exists():
        persons.save(ROOT / "metadata" / persons.FILE_NAME,
                     json.loads(found.read_text(encoding="utf-8")), merge=True)
        found.unlink()
    log.info(f"=== Detect complete: {count} new photos written to inbox.csv ===")
    return count


def score_nsfw(rows, detector):
    """NudeNet-score `rows` and append them to nsfw_scores.csv like 02_nsfw.py.

    Returns uuid -> NSFW album for the photos whose score overrides the topic.
    A photo that cannot be scored is recorded as "error" and keeps its topic.
    """
    overrides = {}
    scored = []
    for r in rows:
        try:
            detections = detector.detect(r["derivative_path"])
        except Exception as e:
            log.warning(f"  NSFW scoring failed for {r['uuid'][:8]}: {e}")
            scored.append([r["uuid"], "error", "0", "0", "0", str(e)[:80]])
            continue
        label, conf, explicit, nude = nsfw_labels.classify(detections)
        detected = ",".join(
            f"{d.get('class', '')}:{float(d.get('score', 0.0)):.2f}"
            for d in detections if float(d.get("score", 0.0)) >= 0.3)
        scored.append([r["uuid"], label, f"{conf:.4f}", f"{explicit:.4f}",
                    f"{nude:.4f}", detected])
        album = nsfw_labels.album_for(label, conf, CONF_MAIN, CONF_UNSURE)
        if album:
            overrides[r["uuid"]] = (album, conf)
    atomic_io.append_csv_rows(NSFW_CSV, scored, header=[
        "uuid", "nsfw_label", "nsfw_confidence", "explicit_max", "nude_max", "detected"])
    return overrides


def _stage_embedding(clip_model):
    model, open_clip, device = clip_model
    import torch

    tokens = open_clip.get_tokenizer(model_tag.MODEL_NAME)(persons.STAGE_PROMPTS).to(device)
    with torch.no_grad():
        feats = model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    mean = feats.mean(0).cpu().numpy().astype(np.float32)
    return mean / (np.linalg.norm(mean) + 1e-9)


def _person_albums(uuids, emb, uuid_to_idx, clip_model):
    """uuid -> (album, source, confidence) for photos with a matching person.

    Without a loaded model (nothing new to embed) the concert-stage rule is
    skipped; a band member on the photo still counts."""
    named = persons.load(ROOT / "metadata" / persons.FILE_NAME)
    with_names = [u for u in uuids if u in named]
    if not with_names:
        return {}
    person_config = persons.load_config(ROOT / "metadata" / persons.CONFIG_NAME, log)
    owner = person_config[0]
    stage = None
    if clip_model and any(owner in named[u] for u in with_names):
        stage = _stage_embedding(clip_model)
    found = {}
    for u in with_names:
        vec = emb[uuid_to_idx[u]]
        sim = float(vec @ stage / (np.linalg.norm(vec) + 1e-9)) if stage is not None else 0.0
        album = persons.primary(named[u], person_config, sim)
        if album:
            found[u] = album
    return found


# ── process (embed + classify) ────────────────────────────────────────────────

def run_process(regen: bool = True):
    log.info("=== Phase 2: Process inbox photos ===")

    if not INBOX_CSV.exists():
        log.error("inbox.csv not found — run --detect first")
        sys.exit(1)

    inbox_rows = list(csv.DictReader(INBOX_CSV.open()))
    all_with_path = [r for r in inbox_rows
                     if r.get("has_local_derivative") == "True" and r.get("derivative_path")]

    # Load corrections so we can separate manually sorted from ML-todo
    # (shared replay: last entry wins, tombstones remove earlier entries)
    manual_album: dict[str, str] = corrections_log.replay(CORRECTIONS_CSV)

    # Split: manually sorted → commit; Thrash → skip (wait for Empty Trash); rest → ML
    manual_rows = [r for r in all_with_path
                   if r["uuid"] in manual_album and manual_album[r["uuid"]] not in SKIP_ALBUMS]
    thrash_rows = [r for r in all_with_path
                   if manual_album.get(r["uuid"]) in SKIP_ALBUMS]
    # Manually sorted photos are embedded and NSFW-scored like every other
    # photo (they are training samples); only the classifier skips them.
    todo_all = [r for r in all_with_path
                if manual_album.get(r["uuid"]) not in SKIP_ALBUMS]
    # Dedupe against the embedding index: a crash between the embedding write
    # and the inventory append must not re-embed (and duplicate) the uuid.
    todo, already_embedded = split_already_embedded(todo_all, _load_index_uuids())
    if already_embedded:
        log.info(f"  {len(already_embedded)} already embedded (crash recovery) — "
                 "reusing stored embeddings")
    # A manually sorted photo is committed even if its preview cannot be read.
    todo = [r for r in todo
            if r["uuid"] not in manual_album or Path(r["derivative_path"]).exists()]
    ml_todo = any(r["uuid"] not in manual_album for r in todo)
    log.info(f"  {len(manual_rows)} manually sorted (keeping user assignment)")
    log.info(f"  {len(thrash_rows)} trashed (skipped — use Empty Trash to delete)")
    log.info(f"  {len(todo)} photos to embed")
    if not manual_rows and not todo and not already_embedded:
        log.info("  Nothing to commit.")
        return

    # Load CLIP model + embed
    clip_model = None
    new_emb_arr = None
    new_uuids: list = []
    if todo:
        try:
            import torch
            import open_clip
            from PIL import Image
        except ImportError as e:
            if ml_todo:
                log.error(f"Missing dependency: {e}. Run inside the venv.")
                sys.exit(2)
            # Nothing to classify: commit now, 01_embed.py embeds them later.
            log.warning(f"  Missing dependency: {e}. Committing without embeddings.")
            todo = []

    if todo:
        # Guard BEFORE loading CLIP: this path appends to the existing .npy,
        # so a stored space from a different model config must hard-fail here,
        # not silently mix spaces (#38).
        model_tag.check_tag(EMB_NPY)

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        log.info(f"  Loading CLIP {model_tag.MODEL_NAME} (device={device})…")
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_tag.MODEL_NAME, pretrained=model_tag.PRETRAINED
        )
        model = model.to(device).eval()
        clip_model = (model, open_clip, device)
        log.info("  CLIP ready")

        BATCH = 64
        new_embs = []
        failed = 0
        t0 = time.time()
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            imgs, uids = [], []
            for r in batch:
                try:
                    img = preprocess(Image.open(r["derivative_path"]).convert("RGB"))
                    imgs.append(img)
                    uids.append(r["uuid"])
                except Exception as e:
                    log.warning(f"  skip {r['uuid'][:8]}: {e}")
                    failed += 1
            if not imgs:
                continue
            with torch.no_grad():
                t = torch.stack(imgs).to(device)
                emb = model.encode_image(t)
                emb = emb / emb.norm(dim=-1, keepdim=True)
                new_embs.append(emb.cpu().float().numpy())
                new_uuids.extend(uids)
            if (i // BATCH) % 5 == 0:
                elapsed = time.time() - t0
                log.info(f"  embedded {len(new_uuids)}/{len(todo)} ({elapsed:.0f}s, {failed} failed)")

        if new_embs:
            new_emb_arr = np.vstack(new_embs)
            log.info(f"  Embedded {len(new_uuids)} photos ({failed} failed)")
        else:
            log.warning("  No ML embeddings generated")

    # Load existing embeddings + append new ML embeddings (deduped)
    if new_emb_arr is not None:
        log.info("  Appending to embeddings…")
        combined_emb = combined_uuids = None

        def append(old_emb, old_uuids):
            nonlocal combined_emb, combined_uuids
            _check_aligned(old_emb, old_uuids)
            combined_emb, combined_uuids, added = append_new_embeddings(
                old_emb, old_uuids, new_emb_arr, new_uuids)
            log.info(f"  Embeddings: {len(old_uuids)} → {len(combined_uuids)}")
            if not added:
                return None
            model_tag.write_tag(EMB_NPY)
            return (lambda f: np.save(f, combined_emb)), json.dumps(combined_uuids)

        atomic_io.update_pair(EMB_NPY, np.load, EMB_IDX, append)
    else:
        combined_emb, combined_uuids = atomic_io.load_pair(EMB_NPY, np.load, EMB_IDX)
        _check_aligned(combined_emb, combined_uuids)

    # Photos to classify: freshly embedded + recovered (already embedded) ones.
    # Embeddings are read back from the combined matrix so both are uniform.
    uuid_to_idx = {u: i for i, u in enumerate(combined_uuids)}
    new_uuids = list(dict.fromkeys(
        list(new_uuids) + [r["uuid"] for r in already_embedded
                           if r["uuid"] in uuid_to_idx]))
    new_uuids = [u for u in new_uuids if u not in manual_album]  # ML photos only
    new_emb_arr = (combined_emb[[uuid_to_idx[u] for u in new_uuids]]
                   if new_uuids else None)

    # Train classifier + classify ML photos (only if ML photos were embedded)
    preds: list = []
    confs: list = []
    if new_emb_arr is not None and new_uuids:
        log.info("  Training classifier…")
        try:
            from sklearn.linear_model import LogisticRegression
        except ImportError:
            log.error("scikit-learn not installed")
            sys.exit(2)

        # Shared replay with the SKIP_ALBUMS post-filter on the FINAL state.
        # The previous inline copy filtered row-by-row -- the same divergence
        # that made 06_retrain resurrect tombstoned/trashed corrections (#34):
        # a tombstone or a later Thrash entry did not remove the earlier
        # album, so the classifier trained on corrections the user had
        # explicitly taken back.
        corrections_cl = corrections_log.replay_excluding_skip_albums(CORRECTIONS_CSV)

        assigned = {}
        with ASSIGN_CSV.open() as f:
            for r in csv.DictReader(f):
                assigned[r["uuid"]] = (r["album"], float(r["confidence"]))

        from collections import Counter
        corr_counts = Counter(corrections_cl.values())
        valid_corr = {a for a, n in corr_counts.items() if n >= MIN_CORR}

        X_tr, y_tr, w_tr = [], [], []
        for uid, alb in corrections_cl.items():
            if alb not in valid_corr or uid not in uuid_to_idx:
                continue
            X_tr.append(combined_emb[uuid_to_idx[uid]])
            y_tr.append(alb)
            w_tr.append(2.0)
        for uid, (alb, conf) in assigned.items():
            if uid in corrections_cl or conf < WEAK_THRESHOLD or alb.endswith("-unsure") or alb in SKIP_ALBUMS:
                continue
            if uid not in uuid_to_idx:
                continue
            X_tr.append(combined_emb[uuid_to_idx[uid]])
            y_tr.append(alb)
            w_tr.append(1.0)

        if not X_tr:
            log.warning("No training data — using Diverses as fallback for ML photos")
            preds = ["Diverses"] * len(new_uuids)
            confs = [0.0] * len(new_uuids)
        else:
            def _norm(X):
                n = np.linalg.norm(X, axis=1, keepdims=True)
                return X / np.where(n == 0, 1.0, n)
            X_arr = _norm(np.array(X_tr, dtype=np.float32))
            clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs",
                                     class_weight="balanced", n_jobs=-1)
            clf.fit(X_arr, y_tr, sample_weight=np.array(w_tr))
            log.info(f"  Classifier: {len(clf.classes_)} classes, {len(X_tr)} training samples")
            new_emb_norm = new_emb_arr / np.linalg.norm(new_emb_arr, axis=1, keepdims=True)
            probs = clf.predict_proba(new_emb_norm)
            preds = list(clf.predict(new_emb_norm))
            confs = list(probs.max(axis=1))

    # ── Write to inventory.csv and assignments.csv ───────────────────────────
    # Include BOTH manually sorted and ML-classified photos
    ml_uuids_set = set(new_uuids)
    ml_inv_rows = list({r["uuid"]: r for r in inbox_rows
                        if r["uuid"] in ml_uuids_set}.values())
    # Idempotent appends: never write a uuid twice into inventory/assignments
    # (a rerun after a partial write would otherwise duplicate rows).
    def _csv_uuids(path):
        if not path.exists():
            return set()
        with path.open(newline="") as fh:
            return {r["uuid"] for r in csv.DictReader(fh)}
    inv_known = _csv_uuids(INV_CSV)
    asg_known = _csv_uuids(ASSIGN_CSV)
    manual_rows = list({r["uuid"]: r for r in manual_rows}.values())
    all_inv_rows = [r for r in manual_rows + ml_inv_rows if r["uuid"] not in inv_known]

    inv_fields = ["uuid", "original_filename", "date", "ismissing",
                  "has_local_original", "has_local_derivative", "derivative_path",
                  "derivative_size_bytes", "uti_original", "isphoto", "ismovie"]
    for r in all_inv_rows:
        r.setdefault("ismissing", "False")
        r.setdefault("has_local_original", "False")
        r.setdefault("derivative_size_bytes", "0")
        r.setdefault("uti_original", "")
        r.setdefault("isphoto", "True")
        r.setdefault("ismovie", "False")
    atomic_io.append_csv_rows(
        INV_CSV, [[r.get(k, "") for k in inv_fields] for r in all_inv_rows])

    # NSFW wins over a person album, which wins over the CLIP topic, as in
    # 06_taxonomy.py. Manually sorted photos keep the user's album.
    person_albums = _person_albums([u for u in new_uuids if u not in asg_known],
                                   combined_emb, uuid_to_idx, clip_model)
    overrides = {}
    to_score = [r for r in ml_inv_rows if r["uuid"] not in asg_known]
    needs_score = bool(to_score)
    to_score += [r for r in manual_rows
                 if r["uuid"] not in asg_known and Path(r["derivative_path"]).exists()]
    if to_score:
        try:
            from nudenet import NudeDetector
        except ImportError as e:
            if needs_score:
                log.error(f"Missing dependency: {e}. Run inside the venv.")
                sys.exit(2)
            log.warning(f"  Missing dependency: {e}. Manually sorted photos not NSFW-scored.")
        else:
            log.info(f"  NSFW-scoring {len(to_score)} photos…")
            overrides = score_nsfw(to_score, NudeDetector())

    new_rows = []
    # Manually sorted: commit with their chosen album, conf=1.0
    for r in manual_rows:
        if r["uuid"] in asg_known:
            continue
        album = manual_album[r["uuid"]]
        new_rows.append([r["uuid"], album, "1.0000", "manual_inbox"])
    # ML-classified:
    for uid, pred, conf in zip(new_uuids, preds, confs):
        if uid in asg_known:
            continue
        if conf >= CONF_MAIN:
            album = pred
        elif conf >= CONF_UNSURE:
            album = f"{pred}-unsure"
        else:
            album = "Diverses"
        source = "incremental"
        if uid in person_albums:
            album, source, conf = person_albums[uid]
        if uid in overrides:
            (album, conf), source = overrides[uid], "nsfw"
        new_rows.append([uid, album, f"{conf:.4f}", source])
    atomic_io.append_csv_rows(ASSIGN_CSV, new_rows)
    added = len(new_rows)

    log.info(f"  Appended {added} photos to assignments.csv")

    # Clear inbox.csv — keep Thrash-corrected rows (they wait for Empty Trash)
    thrash_uuids = {r["uuid"] for r in thrash_rows}
    with atomic_io.locked(INBOX_CSV):
        if thrash_uuids:
            with INBOX_CSV.open(newline="") as f:  # re-read: the server may have edited it
                remaining = [r for r in csv.DictReader(f) if r["uuid"] in thrash_uuids]
            with atomic_io.atomic_write(INBOX_CSV, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["uuid","original_filename","date",
                                                   "derivative_path","has_local_derivative"])
                w.writeheader()
                w.writerows(remaining)
            log.info(f"  inbox.csv: kept {len(remaining)} trashed photo(s), cleared the rest")
        else:
            atomic_io.atomic_write_text(
                INBOX_CSV, "uuid,original_filename,date,derivative_path,has_local_derivative\n")
            log.info("  inbox.csv cleared")

    # Regenerate contact sheets (skip in test mode via --no-regen)
    if regen:
        log.info("  Regenerating contact sheets…")
        subprocess.run([sys.executable, config.script("04_contact_sheets.py")], check=True)
    log.info("=== Process complete ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detect", action="store_true")
    ap.add_argument("--process", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--no-regen", action="store_true",
                    help="Skip contact-sheet regeneration after --process (for tests)")
    args = ap.parse_args()

    if args.all or (not args.detect and not args.process):
        run_detect()
        run_process(regen=not args.no_regen)
    elif args.detect:
        run_detect()
    elif args.process:
        run_process(regen=not args.no_regen)


if __name__ == "__main__":
    main()
