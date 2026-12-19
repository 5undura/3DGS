"""Names that carry the product name, and how the pre-rename spellings are still read.

The public release is renamed mechanically when it is exported (ROADMAP R1, FABLE_QUEUE P39). The OLD_* spellings
below are split so that pass leaves them as they are: a project made before the rename keeps its LingBot poses and
depth (hours of work), and a PC keeps its trust list, GUI token and environment variables. Files are always written
under the current name; only reading falls back. Before the rename both spellings are the same and nothing changes.
"""
from __future__ import annotations

import os
from pathlib import Path

NAME = "indoorgs"
OLD_NAME = "indoor" + "gs"
ENV_PREFIX = "INDOORGS_"
OLD_ENV_PREFIX = "INDOOR" + "GS_"


def env_var(key: str) -> str | None:
    """Name of the set environment variable for `key` (current spelling first), None if neither is set."""
    for name in (ENV_PREFIX + key, OLD_ENV_PREFIX + key):
        if os.environ.get(name, "").strip():
            return name
    return None


def env(key: str) -> str:
    """Value of <PREFIX>_<key> (current spelling, then the old one), stripped; "" if neither is set."""
    name = env_var(key)
    return os.environ[name].strip() if name else ""


def home_dir() -> Path:
    """Per-user folder (trust list, GUI token): <PREFIX>_HOME, else ~/.<name>; the old ~/.<old name> if only it exists."""
    base = env("HOME")
    if base:
        return Path(base)
    new, old = Path.home() / f".{NAME}", Path.home() / f".{OLD_NAME}"
    return old if old.exists() and not new.exists() else new


def existing(folder: Path, filename: str) -> Path:
    """folder/filename, or the same file under the old product name if only that one exists (for reading)."""
    p = Path(folder) / filename
    if p.exists() or NAME not in filename:
        return p
    old = Path(folder) / filename.replace(NAME, OLD_NAME, 1)
    return old if old.exists() else p
