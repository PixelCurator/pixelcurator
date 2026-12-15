#!/usr/bin/env python3
"""Localhost review server: serves contact sheets + images + reassign API.

Endpoints:
  GET  /                          — index.html
  GET  /<album>.html              — album sheet
  GET  /img/<uuid>                — JPEG bytes
  GET  /api/albums                — JSON list of current album names
  GET  /api/current?uuid=X        — current album for one photo
  GET  /api/similar?uuid=X&n=20   — top-N similar uuids by CLIP cosine
  POST /api/reassign              — body {uuid, new_album} or {uuids:[...], new_album}
  GET  /api/corrections           — JSON map uuid -> corrected album
"""
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np

import atomic_io
import config
import corrections_log

ROOT = config.pixel_root()
REVIEW = ROOT / "review"
INV = ROOT / "metadata" / "inventory.csv"
ASSIGN = ROOT / "metadata" / "assignments.csv"
MULTI = ROOT / "metadata" / "multi_assignments.csv"
EMPTY_TXT = ROOT / "metadata" / "empty_albums.txt"
CORRECTIONS = ROOT / "metadata" / "corrections.csv"
EMB = ROOT / "embeddings" / "clip_vitb32.npy"
IDX = ROOT / "embeddings" / "clip_vitb32_uuids.json"

PORT = int(os.environ.get("PIXEL_PORT", "8765"))
BIND = "127.0.0.1"

# uuid -> derivative path
path_by_uuid = {}
with INV.open() as f:
    for r in csv.DictReader(f):
        if r["has_local_derivative"] == "True":
            path_by_uuid[r["uuid"]] = r["derivative_path"]

# uuid -> primary assigned album
assigned = {}
with ASSIGN.open() as f:
    for r in csv.DictReader(f):
        assigned[r["uuid"]] = r["album"]

# uuid -> list of all album memberships (multi)
multi_memberships = {}
if MULTI.exists():
    from collections import defaultdict
    _mm = defaultdict(list)
    with MULTI.open() as f:
        for r in csv.DictReader(f):
            _mm[r["uuid"]].append(r["album"])
    multi_memberships = dict(_mm)

# Empty seed albums (created always, populated by user via UI)
empty_seeds = []
if EMPTY_TXT.exists():
    empty_seeds = [line.strip() for line in EMPTY_TXT.read_text().splitlines() if line.strip()]

# Initialize corrections file
if not CORRECTIONS.exists():
    atomic_io.append_csv_rows(CORRECTIONS, [], header=["uuid", "new_album", "timestamp", "source"])

# Shared by the boot path below and the /api/test-reset handler -- these used
# to be two hand-maintained copies of the same replay loop (unified by #32),
# now the repo-wide single implementation in corrections_log.py (#41).
# tests/test_server_boot.py pins the boot path through it.
load_corrections_from_csv = corrections_log.replay

corrections = load_corrections_from_csv(CORRECTIONS)
# Emptied from Thrash: still in the embedding index, never shown again.
deleted_uuids = corrections_log.deleted(CORRECTIONS)

# Inbox: load derivative paths for photos not yet in inventory
INBOX = ROOT / "metadata" / "inbox.csv"
if INBOX.exists():
    with INBOX.open() as f:
        for r in csv.DictReader(f):
            if r.get("has_local_derivative") == "True" and r.get("derivative_path"):
                path_by_uuid[r["uuid"]] = r["derivative_path"]

# Embeddings for similarity
print("Loading embeddings...", flush=True)
emb, uuids_emb = atomic_io.load_pair(EMB, np.load, IDX)
uuid_to_idx = {u: i for i, u in enumerate(uuids_emb)}
print(f"  {emb.shape} loaded", flush=True)

# Guards corrections.csv / assignments.csv: appends AND whole-file rewrites
# take it. Not re-entrant: never call apply_correction/_rewrite_csv while
# already holding it (no call path nests it).
_lock = threading.Lock()
# One work-starting pipeline operation at a time (retrain, inbox detect /
# process, merge, rename, empty-trash, undo/redo of merge+rename): each
# rewrites assignments.csv and/or inbox.csv. Taken non-blocking; busy -> 409.
_pipeline_lock = threading.Lock()
_undo_stack = deque(maxlen=1)
_redo_stack = deque(maxlen=1)


def current_album(uid: str) -> str:
    return corrections.get(uid, assigned.get(uid, ""))


def all_albums() -> list:
    s = set(assigned.values()) | set(corrections.values()) | set(empty_seeds)
    for mems in multi_memberships.values():
        s.update(mems)
    return sorted(s, key=lambda a: a.lower())


def find_similar(uid: str, n: int = 20) -> list:
    """Top-n cosine neighbours of `uid` (embeddings are L2-normalised, so the
    dot product IS the cosine). argpartition selects the n+1 best in O(N)
    before sorting only that slice -- a full argsort of the whole library
    costs ~44 ms per query at 81.5k photos vs ~21 ms this way (measured,
    Apple M-series; the remaining time is the matmul itself)."""
    if uid not in uuid_to_idx:
        return []
    target = emb[uuid_to_idx[uid]]
    sims = emb @ target
    gone = [uuid_to_idx[u] for u in deleted_uuids if u in uuid_to_idx]
    sims[gone] = -np.inf
    k = min(n + 1, sims.shape[0])
    part = np.argpartition(-sims, k - 1)[:k]
    top = part[np.argsort(-sims[part])]
    return [(uuids_emb[int(j)], float(sims[int(j)])) for j in top
            if uuids_emb[int(j)] != uid and np.isfinite(sims[int(j)])][:n]


def apply_corrections(uids: list, album: str, source: str = "manual") -> list:
    """Append one correction row per uuid (one file write for the whole batch)
    and update the in-memory map; returns each uuid's album BEFORE this
    correction (for undo entries). An empty album is a tombstone.

    The prev read happens inside the lock: two concurrent reassigns of the
    same uuid (ThreadingHTTPServer spawns a thread per request) could
    otherwise both read the same prev and produce an undo entry that
    restores a stale album."""
    with _lock:
        prevs = [current_album(u) for u in uids]
        ts = dt.datetime.now(dt.UTC).isoformat()
        atomic_io.append_csv_rows(CORRECTIONS, [[u, album, ts, source] for u in uids])
        for u in uids:
            if album:
                corrections[u] = album
            else:
                corrections.pop(u, None)
    return prevs


def apply_correction(uid: str, album: str, source: str = "manual") -> str:
    return apply_corrections([uid], album, source)[0]


def _rewrite_csv(path: Path, mutate):
    """Read `path`, let `mutate(rows)` edit the DictReader rows in place, and
    atomically write the result back -- all under _lock, so a concurrent
    apply_correction append cannot be lost between the read and the rename.
    Returns whatever `mutate` returns."""
    with _lock, atomic_io.locked(path):
        with path.open() as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = list(reader)
        result = mutate(rows)
        with atomic_io.atomic_write(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    return result


def _remap_albums(path: Path, col: str, name_map: dict, only_uuids=None) -> list:
    """Rename albums in column `col` of `path` via name_map (optionally only
    for `only_uuids`). Returns the uuids of the rows that changed."""
    def mutate(rows):
        changed = []
        for r in rows:
            if r[col] in name_map and (only_uuids is None or r["uuid"] in only_uuids):
                r[col] = name_map[r[col]]
                changed.append(r["uuid"])
        return changed
    return _rewrite_csv(path, mutate)


def _safe_fn(name: str) -> str:
    """Same logic as safe_album_filename in 04_contact_sheets.py."""
    return (name.replace("/", "_").replace(" ", "_")
            .replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss"))


def reload_state():
    """Reload assigned dict from assignments.csv after a retrain."""
    global assigned
    new_assigned = {}
    with ASSIGN.open() as f:
        for r in csv.DictReader(f):
            new_assigned[r["uuid"]] = r["album"]
    with _lock:
        assigned.clear()
        assigned.update(new_assigned)
    return len(new_assigned)


def reload_corrections():
    with _lock:
        corrections.clear()
        corrections.update(load_corrections_from_csv(CORRECTIONS))


_sheets_lock = threading.Lock()


def _run_sheets():
    """Run 04_contact_sheets.py. Returns None on success, else an error string.

    Serialised: two regenerations (the background one after a move to Thrash
    plus a request-driven one) must not write the same files at once."""
    with _sheets_lock:
        try:
            proc = subprocess.run([sys.executable, config.script("04_contact_sheets.py")],
                                  capture_output=True, text=True, timeout=120)
        except (subprocess.TimeoutExpired, OSError) as e:
            err = f"contact sheet regeneration failed: {e}"
        else:
            if proc.returncode == 0:
                return None
            tail = (proc.stderr or "").strip().splitlines()[-1:] or [""]
            err = f"contact sheet regeneration failed (exit {proc.returncode}): {tail[0]}"
    sys.stderr.write(err + "\n")
    return err


def _regenerate_sheets(stale_albums=()):
    for name in stale_albums:
        stale = REVIEW / (_safe_fn(name) + ".html")
        if stale.exists():
            stale.unlink()
    return _run_sheets()


def _merge_map(source: str, target: str) -> dict:
    return {source: target, source + "-unsure": target + "-unsure"}


def merge_albums(source: str, target: str) -> dict:
    """Move `source` (and `source-unsure`) into `target`. Returns the undo
    data: exactly which assignment uuids and correction rows changed, so an
    undo cannot touch photos that were in `target` before the merge."""
    name_map = _merge_map(source, target)
    uuids = _remap_albums(ASSIGN, "album", name_map)

    def mutate(rows):
        changed = []
        for i, r in enumerate(rows):
            if r["new_album"] in name_map:
                r["new_album"] = name_map[r["new_album"]]
                changed.append(i)
        return changed
    # corrections.csv is append-only and every rewrite keeps row order, so row
    # numbers stay valid until the undo.
    rows = _rewrite_csv(CORRECTIONS, mutate)
    reload_state()
    reload_corrections()
    err = _regenerate_sheets(name_map)
    data = {"source": source, "target": target,
            "affected_uuids": uuids, "correction_rows": rows}
    if err:
        data["sheets_error"] = err  # reported to the caller, not part of the undo entry
    return data


def unmerge_albums(data: dict):
    inverse = {v: k for k, v in _merge_map(data["source"], data["target"]).items()}
    _remap_albums(ASSIGN, "album", inverse, set(data["affected_uuids"]))
    indices = set(data["correction_rows"])

    def mutate(rows):
        for i, r in enumerate(rows):
            if i in indices and r["new_album"] in inverse:
                r["new_album"] = inverse[r["new_album"]]
    _rewrite_csv(CORRECTIONS, mutate)
    reload_state()
    reload_corrections()
    return _regenerate_sheets()


def _merge_entry(data: dict, prefix: str = "") -> dict:
    return {
        "type": "merge",
        "desc": (f"{prefix}Merged '{data['source']}' → '{data['target']}' "
                 f"({len(data['affected_uuids'])} photos)"),
        "data": {k: v for k, v in data.items() if k != "sheets_error"},
    }


def _with_sheets_error(payload: dict, err) -> dict:
    """Add `sheets_error` to a JSON response when sheet regeneration failed."""
    if err:
        payload["sheets_error"] = err
    return payload


class Handler(BaseHTTPRequestHandler):
    def _cors(self):
        """No CORS headers: the review UI is served by this server itself, so
        every legitimate request is same-origin. The previous wildcard
        (Access-Control-Allow-Origin: *) let any web page in the user's
        browser read personal photo bytes / album data from 127.0.0.1 and
        POST state-changing requests (reassign, retrain, commit-inbox).
        Kept as a no-op hook so the call sites stay in place."""

    def _allowed_hosts(self) -> set:
        """Host header values accepted for this server: loopback names with
        the port the socket is actually bound to (port 0 -> kernel-picked)."""
        port = self.server.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}

    def _guard(self) -> bool:
        """Request guard run at the top of every do_* method. Returns True if
        the request may proceed; otherwise it has already sent the error
        response and the caller must return immediately.

        Checks, in order:
        1. Host must be a loopback name with the bound port (DNS-rebinding
           defence: a rebound hostname resolves to 127.0.0.1 but keeps its
           own Host header) -> 403.
        2. Sec-Fetch-Site, when sent by the browser, must not be cross-site
           or same-site (protects the work-starting GET stream endpoints
           that the page drives via EventSource) -> 403.
        3. Non-GET/HEAD requests must carry an Origin equal to
           http://<allowed host>. Browsers send Origin on all such requests,
           so the same-origin page keeps working; curl/tests must set it
           explicitly -> 403.
        4. A non-empty request body must be declared application/json
           (optionally with a charset suffix) -> 415.

        Rejections are logged with method, path and reason (never bodies).
        No CORS headers are ever added."""
        allowed = self._allowed_hosts()
        reason = None
        status = 403
        if self.headers.get("Host", "") not in allowed:
            reason = "host not allowed"
        elif self.headers.get("Sec-Fetch-Site", "").lower() in ("cross-site", "same-site"):
            reason = "cross-site fetch"
        elif self.command not in ("GET", "HEAD"):
            origin = self.headers.get("Origin")
            if origin is None:
                reason = "missing Origin"
            elif origin not in {f"http://{h}" for h in allowed}:
                reason = "cross-origin request"
            elif self.headers.get("Content-Length", "0").strip() not in ("", "0"):
                mime = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                if mime != "application/json":
                    reason, status = "unsupported content type", 415
        if reason is None:
            return True
        sys.stderr.write(f"REJECTED {self.command} {self.path.split('?')[0]}: {reason}\n")
        sys.stderr.flush()
        self.send_error(status, reason)
        return False

    def do_OPTIONS(self):
        if not self._guard():
            return
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _json(self, payload, code=200):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _serve_bytes(self, data: bytes, ctype: str, cache: bool = False):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if cache:
            self.send_header("Cache-Control", "max-age=86400")
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n else b""
        try:
            return json.loads(raw.decode())
        except Exception:
            return {}

    def _take_pipeline(self, on_busy=None) -> bool:
        """Non-blocking acquire of the global pipeline lock for this request.
        On success the lock is released by do_GET/do_POST's finally (so
        streaming endpoints hold it until the stream ends or the client
        disconnects). On failure answers 409 JSON and returns False."""
        if self._holds_pipeline:
            return True
        if not _pipeline_lock.acquire(blocking=False):
            if on_busy:
                on_busy()  # before replying, so the client never sees a stale state
            self._json({"ok": False, "error": "Another pipeline operation "
                        "(retrain, inbox processing, merge or rename) is already "
                        "running; try again when it has finished."}, 409)
            return False
        self._holds_pipeline = True
        return True

    def _run_guarded(self, handler):
        self._holds_pipeline = False
        self._child = None
        try:
            handler()
        finally:
            # A disconnected client must not leave a running child behind
            # while the lock is released: drain it, then wait for it.
            child = self._child
            if child is not None and child.poll() is None:
                try:
                    for _ in child.stdout:
                        pass
                except Exception:
                    pass
                child.wait()
            if self._holds_pipeline:
                self._holds_pipeline = False
                _pipeline_lock.release()

    def do_GET(self):
        if not self._guard():
            return
        self._run_guarded(self._do_GET)

    def _do_GET(self):
        path = self.path.split("?")[0]
        qs = self.path.split("?", 1)[1] if "?" in self.path else ""
        query = dict(p.split("=", 1) for p in qs.split("&") if "=" in p)

        # API
        if path == "/api/albums":
            self._json(all_albums())
            return
        if path == "/api/current":
            uid = query.get("uuid", "")
            self._json({
                "uuid": uid,
                "album": current_album(uid),
                "corrected": uid in corrections,
                "all_memberships": multi_memberships.get(uid, []),
            })
            return
        if path == "/api/similar":
            uid = query.get("uuid", "")
            try:
                n = int(query.get("n", "20"))
            except ValueError:
                n = 0
            if n < 1:
                self._json({"error": "n must be a positive integer"}, 400)
                return
            res = find_similar(uid, n)
            self._json({"uuid": uid, "similar": [{"uuid": u, "score": s, "album": current_album(u)} for u, s in res]})
            return
        if path == "/api/corrections":
            self._json(corrections)
            return
        if path == "/api/thrash-count":
            n = sum(1 for v in corrections.values() if v == "Thrash")
            self._json({"count": n})
            return
        if path == "/api/undo-status":
            self._json({
                "can_undo": bool(_undo_stack),
                "undo_desc": _undo_stack[-1]["desc"] if _undo_stack else None,
                "can_redo": bool(_redo_stack),
                "redo_desc": _redo_stack[-1]["desc"] if _redo_stack else None,
                "undo_count": len(_undo_stack),
                "redo_count": len(_redo_stack),
            })
            return
        if path == "/api/retrain-status":
            _skip = {"Thrash", "_test_"}
            total = sum(1 for v in corrections.values() if v not in _skip)
            last_file = ROOT / "metadata" / "last_retrain.json"
            if last_file.exists():
                import json as _json
                info = _json.loads(last_file.read_text())
                used = info.get("corrections_count", 0)
                ts = info.get("timestamp")
            else:
                used, ts = 0, None
            self._json({"total": total, "new_since_retrain": max(0, total - used), "last_retrain": ts})
            return

        if path == "/api/inbox-count":
            inbox = ROOT / "metadata" / "inbox.csv"
            total = 0
            unsorted = 0
            if inbox.exists():
                with inbox.open() as f:
                    for r in csv.DictReader(f):
                        if r.get("has_local_derivative") != "True":
                            continue
                        uid = r.get("uuid", "")
                        if corrections.get(uid) == "Thrash":
                            continue  # trashed inbox photos don't count — removed on empty-trash
                        total += 1
                        if uid not in corrections:
                            unsorted += 1
            self._json({"count": unsorted, "total": total,
                        "sorted": total - unsorted})
            return

        if path in ("/api/inbox-detect-stream", "/api/inbox-process-stream"):
            mode = "--detect" if path == "/api/inbox-detect-stream" else "--process"
            cmd = [sys.executable, config.script("07_incremental.py"), mode]
            if not self._take_pipeline():
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self._cors()
            self.end_headers()
            try:
                proc = self._child = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1)
                count = 0
                for line in proc.stdout:
                    line = line.rstrip()
                    if not line:
                        continue
                    if line.startswith("RESULT:"):
                        count = int(line.split(":")[1])
                        payload = json.dumps({"type": "log", "msg": line})
                    elif line.startswith("PROGRESS:") and mode == "--detect":
                        pp = line.split(":")
                        payload = json.dumps({"type": "progress",
                                              "current": int(pp[1]),
                                              "total": int(pp[2])})
                    else:
                        payload = json.dumps({"type": "log", "msg": line})
                    self.wfile.write(f"data: {payload}\n\n".encode())
                    self.wfile.flush()
                proc.wait()
                if proc.returncode == 0:
                    # Reload paths from inbox.csv so thumbnails are immediately servable
                    inbox = ROOT / "metadata" / "inbox.csv"
                    if inbox.exists():
                        with inbox.open() as f:
                            for r in csv.DictReader(f):
                                if r.get("has_local_derivative") == "True" and r.get("derivative_path"):
                                    path_by_uuid[r["uuid"]] = r["derivative_path"]
                    if mode == "--process":
                        reload_state()
                    if mode == "--detect" and count > 0:
                        # Regenerate index.html so inline inbox grid reflects new photos
                        sheets_err = _run_sheets()
                    else:
                        sheets_err = None
                    payload = json.dumps(_with_sheets_error({"type": "done", "count": count}, sheets_err))
                else:
                    payload = json.dumps({"type": "error", "msg": f"exit {proc.returncode}"})
                self.wfile.write(f"data: {payload}\n\n".encode())
                self.wfile.flush()
            except BrokenPipeError:
                pass
            except Exception as e:
                try:
                    self.wfile.write(f"data: {json.dumps({'type':'error','msg':str(e)})}\n\n".encode())
                    self.wfile.flush()
                except Exception:
                    pass
            return

        if path == "/api/retrain-stream":
            if not self._take_pipeline():
                return
            regen = query.get("regen", "1") != "0"
            cmd = [sys.executable, config.script("06_retrain.py")]
            if not regen:
                cmd.append("--no-regen")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self._cors()
            self.end_headers()
            try:
                proc = self._child = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1
                )
                for line in proc.stdout:
                    line = line.rstrip()
                    if line:
                        payload = json.dumps({"type": "log", "msg": line})
                        self.wfile.write(f"data: {payload}\n\n".encode())
                        self.wfile.flush()
                proc.wait()
                if proc.returncode == 0:
                    n = reload_state()
                    payload = json.dumps({"type": "done", "loaded": n})
                else:
                    payload = json.dumps({"type": "error", "msg": f"exit code {proc.returncode}"})
                self.wfile.write(f"data: {payload}\n\n".encode())
                self.wfile.flush()
            except BrokenPipeError:
                pass
            except Exception as e:
                try:
                    payload = json.dumps({"type": "error", "msg": str(e)})
                    self.wfile.write(f"data: {payload}\n\n".encode())
                    self.wfile.flush()
                except Exception:
                    pass
            return

        # Images
        if path.startswith("/img/"):
            uid = path[5:]
            p = path_by_uuid.get(uid)
            if not p:
                self.send_error(404)
                return
            try:
                self._serve_bytes(Path(p).read_bytes(), "image/jpeg", cache=True)
            except Exception:
                self.send_error(404)
            return

        # Static review files
        if path == "/" or path == "":
            target = REVIEW / "index.html"
        else:
            # Album names become file names, so links arrive percent-encoded.
            # Strip the slashes after decoding: "%2F..." must stay inside REVIEW.
            rel = unquote(path).lstrip("/")
            if ".." in rel:
                self.send_error(403)
                return
            target = REVIEW / rel
            if not target.exists() and target.suffix == "":
                target = target.with_suffix(".html")

        # Thrash.html / Inbox.html: regenerate on-demand if missing
        if not target.exists() and target.name in ("Thrash.html", "Inbox.html"):
            _run_sheets()
            # If still missing after regen (Thrash empty / inbox empty), redirect to index
            if not target.exists():
                self.send_response(302)
                self.send_header("Location", "/")
                self.end_headers()
                return

        if target.exists():
            ctype = "text/html; charset=utf-8" if target.suffix == ".html" else (
                "text/javascript; charset=utf-8" if target.suffix == ".js" else
                "text/css; charset=utf-8" if target.suffix == ".css" else
                "application/octet-stream"
            )
            self._serve_bytes(target.read_bytes(), ctype)
        else:
            self.send_error(404, f"no such file: {target.name}")

    # POST endpoints that start work rewriting assignments.csv / inbox.csv.
    # Undo/redo of a merge or rename takes the pipeline lock inside the
    # handler (the action type is only known after the pop).
    _PIPELINE_POSTS = ("/api/retrain", "/api/merge-album", "/api/rename-album",
                       "/api/empty-thrash")

    def do_POST(self):
        if not self._guard():
            return
        self._run_guarded(self._do_POST)

    def _do_POST(self):
        if self.path in self._PIPELINE_POSTS and not self._take_pipeline():
            return
        if self.path in ("/api/undo", "/api/redo"):
            is_undo = self.path == "/api/undo"
            src_stack = _undo_stack if is_undo else _redo_stack
            dst_stack = _redo_stack if is_undo else _undo_stack
            try:
                # Atomic pop instead of check-then-pop: with two concurrent
                # requests the emptiness check is a TOCTOU and the second
                # pop() of the maxlen-1 deque raises into a 500.
                action = src_stack.pop()
            except IndexError:
                self._json({"ok": False, "error": "Nothing to " + ("undo" if is_undo else "redo")})
                return
            if action["type"] in ("rename", "merge") and not self._take_pipeline(
                    on_busy=lambda: src_stack.append(action)):  # busy: put it back untouched
                return
            tag = "undo" if is_undo else "redo"

            if action["type"] == "reassign":
                # Keep original prev/new semantics so the reverse action (redo
                # after undo, or undo after redo) applies the right album.
                rev_changes = [{"uuid": ch["uuid"], "prev": ch["prev"], "new": ch["new"]}
                               for ch in action["changes"]]
                # One batch per target album. An empty target (inbox photo with
                # no prior album) is a tombstone = back to unsorted.
                targets: dict = {}
                for ch in action["changes"]:
                    targets.setdefault(ch["prev"] if is_undo else ch["new"], []).append(ch["uuid"])
                for target_album, batch in targets.items():
                    apply_corrections(batch, target_album or "", tag)
                dst_stack.append({
                    "type": "reassign",
                    "desc": ("↩ " if is_undo else "↪ ") + action["desc"],
                    "changes": rev_changes,
                })
                self._json({"ok": True, "type": "reassign", "reverted": len(rev_changes)})
                return

            elif action["type"] == "rename":
                rev_old = action["data"]["new_name"] if is_undo else action["data"]["old_name"]
                rev_new = action["data"]["old_name"] if is_undo else action["data"]["new_name"]
                name_map = {rev_old: rev_new}
                if not rev_old.endswith("-unsure"):
                    name_map[rev_old + "-unsure"] = rev_new + "-unsure"
                _remap_albums(ASSIGN, "album", name_map)
                _remap_albums(CORRECTIONS, "new_album", name_map)
                with _lock:
                    for uid in list(assigned):
                        if assigned[uid] in name_map:
                            assigned[uid] = name_map[assigned[uid]]
                    for uid in list(corrections):
                        if corrections[uid] in name_map:
                            corrections[uid] = name_map[corrections[uid]]
                for old in name_map:
                    stale = REVIEW / (_safe_fn(old) + ".html")
                    if stale.exists():
                        stale.unlink()
                sheets_err = _run_sheets()
                dst_stack.append({
                    "type": "rename",
                    "desc": ("↩ " if is_undo else "↪ ") + action["desc"],
                    "data": action["data"],
                })
                self._json(_with_sheets_error(
                    {"ok": True, "type": "rename", "map": name_map}, sheets_err))
                return

            elif action["type"] == "merge":
                data = action["data"]
                if is_undo:
                    sheets_err = unmerge_albums(data)
                    dst_stack.append(_merge_entry(data, "↩ "))
                    self._json(_with_sheets_error(
                        {"ok": True, "type": "merge_undo",
                         "restored": len(data["affected_uuids"])}, sheets_err))
                    return
                redone = merge_albums(data["source"], data["target"])
                dst_stack.append(_merge_entry(redone, "↪ "))
                self._json(_with_sheets_error(
                    {"ok": True, "type": "merge_redo"}, redone.get("sheets_error")))
                return

            self._json({"ok": False, "error": f"Unknown action type: {action['type']}"})
            return

        if self.path == "/api/reassign":
            body = self._read_body()
            album = body.get("new_album", "").strip()
            if not album:
                self._json({"error": "new_album required"}, 400)
                return
            uids = body.get("uuids") or ([body["uuid"]] if "uuid" in body else [])
            if not isinstance(uids, list) or not all(isinstance(u, str) for u in uids):
                self._json({"error": "uuids must be a list of strings"}, 400)
                return
            src = body.get("source", "manual")
            known = list(dict.fromkeys(u for u in uids if u in path_by_uuid))
            changes = [{"uuid": u, "prev": prev, "new": album}
                       for u, prev in zip(known, apply_corrections(known, album, src))]
            if changes and src not in ("undo", "redo"):
                _undo_stack.append({
                    "type": "reassign",
                    "desc": f"Moved {len(changes)} photo(s) → {album}",
                    "changes": changes,
                })
                _redo_stack.clear()
            # If trashed, regenerate sheets in background so Thrash.html is ready
            if album == "Thrash" and changes:
                threading.Thread(target=_run_sheets, daemon=True).start()
            self._json({"ok": True, "count": len(changes), "album": album})
            return

        # Test-only endpoint: reloads corrections from CSV + clears undo/redo.
        # Only available when PIXEL_TEST_MODE=1 is set in the environment.
        if self.path == "/api/test-reset" and os.environ.get("PIXEL_TEST_MODE") == "1":
            with _lock:
                corrections.clear()
                corrections.update(load_corrections_from_csv(CORRECTIONS))
                _undo_stack.clear()
                _redo_stack.clear()
            self._json({"ok": True, "corrections": len(corrections)})
            return

        if self.path == "/api/restore":
            body = self._read_body()
            uid = body.get("uuid", "").strip()
            if not uid:
                self._json({"error": "uuid required"}, 400)
                return
            with _lock:
                ts = dt.datetime.now(dt.UTC).isoformat()
                atomic_io.append_csv_rows(CORRECTIONS, [[uid, "", ts, "restore"]])
                corrections.pop(uid, None)
            self._json({"ok": True, "uuid": uid})
            return

        if self.path == "/api/retrain":
            body = self._read_body()
            regen = body.get("regenerate", True)
            cmd = [sys.executable, config.script("06_retrain.py")]
            if not regen:
                cmd.append("--no-regen")
            rc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if rc.returncode != 0:
                self._json({"ok": False, "error": rc.stderr[-1000:]}, 500)
                return
            n = reload_state()
            lines = [line for line in rc.stdout.splitlines() if line.strip()]
            self._json({"ok": True, "loaded": n, "log": lines[-30:]})
            return

        if self.path == "/api/merge-album":
            body = self._read_body()
            source = body.get("source", "").strip()
            target = body.get("target", "").strip()
            if not source or not target or source == target:
                self._json({"error": "source and target required and must differ"}, 400)
                return
            data = merge_albums(source, target)
            _undo_stack.append(_merge_entry(data))
            _redo_stack.clear()
            self._json(_with_sheets_error(
                {"ok": True, "merged": len(data["affected_uuids"]),
                 "map": _merge_map(source, target)}, data.get("sheets_error")))
            return

        if self.path == "/api/rename-album":
            body = self._read_body()
            old_name = body.get("old_name", "").strip()
            new_name = body.get("new_name", "").strip()
            if not old_name or not new_name:
                self._json({"error": "old_name and new_name required"}, 400)
                return
            if old_name.strip().lower() == new_name.strip().lower():
                self._json({"ok": True, "renamed": 0})
                return
            # If new_name matches an existing album (case-insensitive), redirect to merge
            existing_lower = {a.lower(): a for a in all_albums()}
            canonical = existing_lower.get(new_name.lower())
            if canonical and canonical.lower() != old_name.lower():
                # Renaming onto an existing album is a merge, with the same undo.
                data = merge_albums(old_name, canonical)
                _undo_stack.append(_merge_entry(data))
                _redo_stack.clear()
                self._json(_with_sheets_error(
                    {"ok": True, "action": "merged", "target": canonical,
                     "merged": len(data["affected_uuids"])}, data.get("sheets_error")))
                return
            # Record undo BEFORE applying the rename
            _undo_stack.append({
                "type": "rename",
                "desc": f"Renamed '{old_name}' → '{new_name}'",
                "data": {"old_name": old_name, "new_name": new_name},
            })
            _redo_stack.clear()
            # Build mapping: also rename the -unsure variant
            name_map = {old_name: new_name}
            if not old_name.endswith("-unsure"):
                name_map[old_name + "-unsure"] = new_name + "-unsure"
            # Rewrite assignments.csv
            renamed = len(_remap_albums(ASSIGN, "album", name_map))
            _remap_albums(CORRECTIONS, "new_album", name_map)
            # Update in-memory state
            with _lock:
                for uid in list(assigned):
                    if assigned[uid] in name_map:
                        assigned[uid] = name_map[assigned[uid]]
                for uid in list(corrections):
                    if corrections[uid] in name_map:
                        corrections[uid] = name_map[corrections[uid]]
            # Remove stale HTML files, regenerate all sheets
            for old in name_map:
                stale = REVIEW / (_safe_fn(old) + ".html")
                if stale.exists():
                    stale.unlink()
            sheets_err = _run_sheets()
            self._json(_with_sheets_error(
                {"ok": True, "renamed": renamed, "map": name_map}, sheets_err))
            return

        if self.path == "/api/empty-thrash":
            body = self._read_body()
            if body.get("confirm") != "DELETE":
                self._json({"error": "confirm=DELETE required"}, 400)
                return
            thrash_uids = [u for u, v in corrections.items() if v == "Thrash"]
            if not thrash_uids:
                self._json({"ok": True, "deleted": 0, "message": "Thrash is already empty"})
                return
            try:
                osx_python = config.osxphotos_python()
            except config.ConfigError as e:
                self._json({"ok": False, "error": str(e)}, 500)
                return
            # photoscript runs in the osxphotos venv, so the helper is a separate script.
            helper = ROOT / "_delete_helper.py"
            helper.write_text(_DELETE_HELPER_SRC)
            tmp = ROOT / "logs" / "_thrash_uuids.txt"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text("\n".join(thrash_uids))
            try:
                rc = subprocess.run(
                    [osx_python, str(helper), str(tmp)],
                    capture_output=True, text=True, timeout=120
                )
            except (OSError, subprocess.TimeoutExpired) as e:
                self._json({"ok": False, "error": f"delete helper did not run: {e}"[:500]}, 500)
                return
            if rc.returncode != 0:
                self._json({"ok": False, "error": rc.stderr[:500]})
                return
            # Only what Photos.app really deleted leaves our state; the rest
            # stays in Thrash.
            lines = rc.stdout.splitlines()
            reported = {line[len("DELETED:"):].strip() for line in lines if line.startswith("DELETED:")}
            failed = len(thrash_uids) - len(reported.intersection(thrash_uids))
            thrash_uids = [u for u in thrash_uids if u in reported]
            message = " ".join(line for line in lines if not line.startswith("DELETED:")).strip()
            if not thrash_uids:
                self._json({"ok": False, "error": rc.stderr[:500] or message
                            or "no photo was deleted"})
                return
            # Write tombstone entries so Thrash doesn't reappear after server restart,
            # then remove from in-memory corrections dict
            with _lock:
                ts = dt.datetime.now(dt.UTC).isoformat()
                atomic_io.append_csv_rows(  # empty new_album = tombstone
                    CORRECTIONS, [[u, "", ts, "emptied"] for u in thrash_uids])
                for u in thrash_uids:
                    corrections.pop(u, None)
                    path_by_uuid.pop(u, None)
                    assigned.pop(u, None)
                    deleted_uuids.add(u)
                # Empty Trash is irreversible — clear undo/redo so bar disappears
                _undo_stack.clear()
                _redo_stack.clear()
            gone = set(thrash_uids)

            def drop_deleted(rows):
                rows[:] = [r for r in rows if r["uuid"] not in gone]
            _rewrite_csv(ASSIGN, drop_deleted)
            # Remove trashed UUIDs from inbox.csv (they're deleted, shouldn't reappear)
            inbox_path = ROOT / "metadata" / "inbox.csv"
            thrash_set = set(thrash_uids)
            trashed_inbox_rows: list = []
            if inbox_path.exists():
                with atomic_io.locked(inbox_path):
                    with inbox_path.open() as f:
                        rdr = csv.DictReader(f)
                        fields = rdr.fieldnames or []
                        all_rows = list(rdr)
                    trashed_inbox_rows = [r for r in all_rows if r.get("uuid") in thrash_set]
                    remaining = [r for r in all_rows if r.get("uuid") not in thrash_set]
                    with atomic_io.atomic_write(inbox_path, "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=fields)
                        w.writeheader()
                        w.writerows(remaining)
            # Add trashed inbox photos to inventory.csv so detect never re-finds them
            inv_path = ROOT / "metadata" / "inventory.csv"
            if inv_path.exists() and trashed_inbox_rows:
                inv_fields = ["uuid","original_filename","date","ismissing",
                              "has_local_original","has_local_derivative","derivative_path",
                              "derivative_size_bytes","uti_original","isphoto","ismovie"]
                new_rows = [{
                    "uuid": r["uuid"],
                    "original_filename": r.get("original_filename", ""),
                    "date": r.get("date", ""),
                    "ismissing": "True",
                    "has_local_original": "False",
                    "has_local_derivative": "False",
                    "derivative_path": r.get("derivative_path", ""),
                    "derivative_size_bytes": "0",
                    "uti_original": "",
                    "isphoto": "True",
                    "ismovie": "False",
                } for r in trashed_inbox_rows]
                atomic_io.append_csv_rows(inv_path, [[r[k] for k in inv_fields] for r in new_rows])
            # Regenerate sheets to remove deleted photos from all views
            sheets_err = _run_sheets()
            self._json(_with_sheets_error(
                {"ok": True, "deleted": len(thrash_uids), "failed": failed,
                 "message": message}, sheets_err))
            return

        self.send_error(404)

    def log_message(self, fmt, *args):
        sys.stderr.write(f"{self.address_string()} {fmt % args}\n")
        sys.stderr.flush()


_DELETE_HELPER_SRC = '''#!/usr/bin/env python3
"""Move Photos.app photos by UUID to the Recently Deleted album (trash)."""
import sys
from pathlib import Path
try:
    import photoscript
except ImportError:
    print("ERROR: photoscript not installed. Run: pipx inject osxphotos photoscript")
    sys.exit(2)

uuid_file = Path(sys.argv[1])
uuids = [u.strip() for u in uuid_file.read_text().splitlines() if u.strip()]
lib = photoscript.PhotosLibrary()
deleted = 0
errors = 0
for u in uuids:
    try:
        photo = photoscript.Photo(u)
        lib.delete([photo])
        deleted += 1
        print(f"DELETED:{u}", flush=True)
    except Exception as e:
        errors += 1
        print(f"  skip {u}: {e}", file=sys.stderr)
print(f"Moved {deleted}/{len(uuids)} to Recently Deleted (errors: {errors})")
'''

if __name__ == "__main__":
    httpd = ThreadingHTTPServer((BIND, PORT), Handler)
    # With PIXEL_PORT=0 the kernel picks a free ephemeral port; announce the
    # actual bound port so callers (the test suite) can parse it instead of
    # hardcoding fixed ports that collide across parallel pytest runs.
    print(f"Serving review on http://{BIND}:{httpd.server_address[1]}/", flush=True)
    httpd.serve_forever()
