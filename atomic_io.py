"""Crash-safe file writes shared by the pipeline scripts and the review server.

Every helper writes to a temp file in the SAME directory as the target (so
os.replace is an atomic rename on one filesystem), flushes + fsyncs it, then
renames it over the target. On any error the temp file is removed and the
previous target is left byte-identical. Readers therefore see either the old
or the new file, never a torn one.

`append_csv_rows` appends the same way (rewrite + rename) under an
inter-process lock, so a crash leaves all of the new rows or none of them.
`write_pair` / `load_pair` keep two files that must match (the embeddings .npy
and its uuid index) consistent across a crash between their two renames.

Dependency-free (stdlib only) like corrections_log.py. POSIX only (flock).
"""
import contextlib
import csv
import fcntl
import io
import json
import os
import stat
import tempfile
from pathlib import Path


class MisalignedEmbeddings(RuntimeError):
    """embeddings .npy and uuid index disagree in length."""


def _target_mode(path: Path) -> int:
    """Mode of the file being replaced, or what a plain open() would give."""
    try:
        return stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        return 0o666 & ~umask


@contextlib.contextmanager
def atomic_write(path, mode: str = "wb", **open_kwargs):
    """Yield a file object; on clean exit atomically replace `path` with it.

    `mode` is "wb" (default, e.g. np.save) or "w" (pass newline="" etc. via
    open_kwargs for csv writers)."""
    path = Path(os.path.realpath(path))  # keep a symlinked file a symlink
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, mode, **open_kwargs) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, _target_mode(path))  # mkstemp creates 0600
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def atomic_write_bytes(path, data: bytes) -> None:
    with atomic_write(path, "wb") as f:
        f.write(data)


def atomic_write_text(path, text: str, encoding: str = "utf-8") -> None:
    with atomic_write(path, "w", encoding=encoding, newline="") as f:
        f.write(text)


@contextlib.contextmanager
def locked(path):
    """Hold an exclusive inter-process lock for `path` (sidecar `<name>.lock`).

    Every process that appends to or rewrites a shared CSV must take it: a
    rename-based rewrite would otherwise drop another writer's rows. Not
    re-entrant."""
    path = Path(path)
    with open(path.with_name(path.name + ".lock"), "a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def append_csv_rows(path, rows, header=None) -> None:
    """Append `rows` to a CSV so that a crash leaves either all or none of them.

    `header` is written first if the file is missing or empty."""
    path = Path(path)
    rows = list(rows)
    if not rows and (header is None or path.exists()):
        return
    with locked(path):
        try:
            old = path.read_bytes()
        except FileNotFoundError:
            old = b""
        buf = io.StringIO(newline="")
        writer = csv.writer(buf)
        if header and not old:
            writer.writerow(header)
        writer.writerows(rows)
        if old and not old.endswith(b"\n"):
            old += b"\r\n"  # keep a hand-edited last line separate
        atomic_write_bytes(path, old + buf.getvalue().encode("utf-8"))


def _staged(path: Path) -> Path:
    return path.with_name(f".{path.name}.staged")


def _commit_marker(first: Path) -> Path:
    return first.with_name(f".{first.name}.commit")


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _finish_pair(first: Path, second: Path) -> None:
    """Roll a committed pair write forward, or drop an uncommitted one.
    Call with the lock held."""
    marker = _commit_marker(first)
    committed = marker.exists()
    for target in (first, second):
        staged = _staged(target)
        if not staged.exists():
            continue
        if committed:
            os.replace(staged, target)
        else:
            staged.unlink()
    if committed:
        for parent in {first.parent, second.parent}:
            _fsync_dir(parent)  # the renames must be durable before the marker goes
        marker.unlink()


def write_pair(first, write_first, second, second_text: str) -> None:
    """Replace two files as one unit.

    `write_first(file)` writes the binary content of `first`. Both new files are
    staged, then a commit marker is created: a crash before the marker keeps the
    old pair, a crash after it is completed by the next write_pair/load_pair."""
    first, second = Path(first), Path(second)
    with locked(first):
        _finish_pair(first, second)
        _commit_pair(first, write_first, second, second_text)


def update_pair(first, load_first, second, update):
    """Read, change and replace the pair without letting another writer in.

    `update(first_data, second_data)` returns (write_first, second_text), or
    None to leave the files alone."""
    first, second = Path(first), Path(second)
    with locked(first):
        _finish_pair(first, second)
        changed = update(load_first(first), json.loads(second.read_text()))
        if changed:
            _commit_pair(first, changed[0], second, changed[1])


def _commit_pair(first: Path, write_first, second: Path, second_text: str) -> None:
    with atomic_write(_staged(first)) as f:
        write_first(f)
    atomic_write_text(_staged(second), second_text)
    atomic_write_text(_commit_marker(first), "")
    _fsync_dir(first.parent)
    _finish_pair(first, second)


def load_pair(first, load_first, second):
    """Return (load_first(first), parsed JSON of second), finishing an
    interrupted write_pair first."""
    first, second = Path(first), Path(second)
    with locked(first):
        _finish_pair(first, second)
        return load_first(first), json.loads(second.read_text())


def check_index_aligned(emb_len: int, idx_len: int, what: str = "embeddings") -> None:
    """Raise MisalignedEmbeddings unless the .npy row count equals the uuid
    index length (a crash between the two writes, or a hand edit, would
    otherwise silently mis-index every photo after the first gap)."""
    if emb_len != idx_len:
        raise MisalignedEmbeddings(
            f"{what}: {emb_len} embedding rows but {idx_len} index entries — "
            "the .npy and the uuid index are out of sync; refusing to continue. "
            "Restore a consistent pair or re-run the embedding from scratch."
        )
