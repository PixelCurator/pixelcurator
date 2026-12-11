"""Crash-safe file writes shared by the pipeline scripts and the review server.

Every helper writes to a temp file in the SAME directory as the target (so
os.replace is an atomic rename on one filesystem), flushes + fsyncs it, then
renames it over the target. On any error the temp file is removed and the
previous target is left byte-identical. Readers therefore see either the old
or the new file, never a torn one.

Dependency-free (stdlib only) like corrections_log.py.
"""
import contextlib
import os
import tempfile
from pathlib import Path


class MisalignedEmbeddings(RuntimeError):
    """embeddings .npy and uuid index disagree in length."""


@contextlib.contextmanager
def atomic_write(path, mode: str = "wb", **open_kwargs):
    """Yield a file object; on clean exit atomically replace `path` with it.

    `mode` is "wb" (default, e.g. np.save) or "w" (pass newline="" etc. via
    open_kwargs for csv writers)."""
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, mode, **open_kwargs) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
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
