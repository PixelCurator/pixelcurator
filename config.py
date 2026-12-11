"""Where the pipeline finds its data, its scripts and the osxphotos Python.

Stdlib only: inventory.py runs under the osxphotos interpreter, which has none
of the packages from requirements.txt.

Environment variables:
  PIXEL_ROOT              data directory (default: ~/photo-sort)
  PIXEL_OSXPHOTOS_PYTHON  Python with osxphotos and photoscript installed
                          (default: the pipx venv of osxphotos)
"""
import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent


class ConfigError(RuntimeError):
    """A required external tool is not where it is configured to be."""


def pixel_root() -> Path:
    """Data directory. Read on every call so a changed env var takes effect."""
    configured = os.environ.get("PIXEL_ROOT")
    return Path(configured).expanduser() if configured else Path.home() / "photo-sort"


def script(name: str) -> str:
    """Path of a sibling pipeline script. Code lives next to this file, not in
    PIXEL_ROOT."""
    return str(CODE_DIR / name)


def osxphotos_python() -> str:
    """Interpreter for the Photos.app helpers; ConfigError if it is missing."""
    configured = os.environ.get("PIXEL_OSXPHOTOS_PYTHON")
    path = (Path(configured).expanduser() if configured else
            Path.home() / ".local" / "pipx" / "venvs" / "osxphotos" / "bin" / "python")
    if not path.is_file():
        raise ConfigError(
            f"osxphotos Python not found at {path}. Run `pipx install osxphotos && "
            "pipx inject osxphotos photoscript`, or set PIXEL_OSXPHOTOS_PYTHON."
        )
    return str(path)
