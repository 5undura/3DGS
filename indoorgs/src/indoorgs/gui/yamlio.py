"""project.yaml writes from the GUI: one at a time, and atomic (review 12-19: a settings save and a section add at
the same moment could lose one change, and both used the same .tmp name)."""
from __future__ import annotations

import functools
import os
import tempfile
import threading
from pathlib import Path

from ..fsutil import replace_retry

LOCK = threading.RLock()


def locked(fn):
    """Run fn's whole read-modify-write under LOCK."""
    @functools.wraps(fn)
    def wrap(*a, **kw):
        with LOCK:
            return fn(*a, **kw)
    return wrap


def write_atomic(path: Path, text: str) -> None:
    """Write next to path under a unique name, flush to disk, then replace path."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        replace_retry(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
