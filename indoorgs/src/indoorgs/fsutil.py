"""Small filesystem helpers shared by stages that must behave the same on Windows and POSIX.

- replace_retry: atomic replace that waits briefly when Windows reports the target as in use.
- is_dir_link: symlink or Windows junction (junctions are invisible to os.path on Python < 3.12).
- rmtree_force: rmtree that also removes read-only entries.
"""
from __future__ import annotations

import os
import shutil
import stat
import sys
import time
from pathlib import Path

REPLACE_TRIES = 6
REPLACE_WAIT_S = 0.05


def _retry(fn, tries: int | None, wait_s: float | None):
    tries = REPLACE_TRIES if tries is None else max(1, int(tries))
    wait_s = REPLACE_WAIT_S if wait_s is None else wait_s
    for i in range(tries):
        try:
            return fn()
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(wait_s * (i + 1))


def replace_retry(src, dst, tries: int | None = None, wait_s: float | None = None) -> None:
    """Path(src).replace(dst), retried on PermissionError (Windows: a reader such as the GUI poll, an editor or a
    virus scanner holding dst open blocks the replace briefly). Raises the last PermissionError."""
    _retry(lambda: Path(src).replace(dst), tries, wait_s)


def rename_retry(src, dst, tries: int | None = None, wait_s: float | None = None) -> None:
    """Path(src).rename(dst) (never overwrites), retried on PermissionError like replace_retry (Windows: a file open
    inside a folder blocks renaming the folder)."""
    _retry(lambda: Path(src).rename(dst), tries, wait_s)


def is_dir_link(p) -> bool:
    """Symlink or Windows junction (deleting it removes only the link, not the target)."""
    p = Path(p)
    if p.is_symlink():
        return True
    isj = getattr(os.path, "isjunction", None)          # 3.12+
    if isj is not None and isj(p):
        return True
    try:
        attrs = getattr(os.lstat(p), "st_file_attributes", 0)   # Windows only
    except OSError:
        return False
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def rmtree_force(path) -> None:
    """rmtree that also removes read-only entries. Only an entry that failed with a permission error *and* is
    read-only gets its write bit set, then the removal is retried; anything else re-raises.
    Note: on Windows a hard link shares the read-only flag with its original, so clearing it on the link also
    clears it on the original (only the link is removed)."""
    def again(func, p, exc):
        err = exc if isinstance(exc, BaseException) else exc[1]
        try:
            mode = os.lstat(p).st_mode
        except OSError:
            raise err
        if not isinstance(err, PermissionError) or mode & stat.S_IWRITE:
            raise err
        os.chmod(p, mode | stat.S_IWRITE)
        func(p)
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=again)
    else:
        shutil.rmtree(path, onerror=again)
