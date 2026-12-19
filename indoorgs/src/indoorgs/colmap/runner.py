"""All external programs (COLMAP, Brush, LichtFeld) are run through this single run().

Tests monkeypatch this module's run to check command order, arguments and failure handling.
Callers should import `from ..colmap import runner` and call `runner.run(...)` via the module name
(so monkeypatch takes effect).
"""
from __future__ import annotations

import collections
import contextlib
import datetime as dt
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..fsutil import rename_retry


@dataclass
class ToolResult:
    code: int
    tail: list[str] = field(default_factory=list)   # last output lines (stdout+stderr combined)
    cancelled: bool = False                          # stopped by cancel (cancel_scope Event)

    @property
    def ok(self) -> bool:
        return self.code == 0

    @property
    def text(self) -> str:
        return "\n".join(self.tail)


# Cancel: when run_all sets an Event via cancel_scope, a running run() kills the process once the Event is set.
# (Module-global so stage code need not pass it to runner.run. Only one run at a time, so this suffices)
_cancel: threading.Event | None = None


class Cancelled(Exception):
    """User cancelled the run (raised by check_cancel inside long Python loops; run_all stops there)."""


def check_cancel() -> None:
    """Raise Cancelled once the cancel_scope Event is set. Long Python-only loops (frame extraction, ...) call it, so
    GUI Cancel does not wait for the stage to finish (review 12-17: a 4K extract ran on for its whole 10-30 min)."""
    if _cancel is not None and _cancel.is_set():
        raise Cancelled


@contextlib.contextmanager
def cancel_scope(ev: threading.Event | None):
    global _cancel
    old, _cancel = _cancel, ev
    try:
        yield
    finally:
        _cancel = old


def _popen_kw() -> dict:
    """So children can be killed together. POSIX: new session (process group) -> killpg. Windows: taskkill /T finds and
    kills children (CREATE_NEW_PROCESS_GROUP is not used: it ignores Ctrl+C and may leave COLMAP.bat behind)."""
    return {} if os.name == "nt" else {"start_new_session": True}


def which_on_path(name: str) -> str | None:
    """Like shutil.which(name) but from absolute PATH entries only, never the current folder: on Windows which() and
    a bare program name in subprocess look in the current folder first, so a dataset folder with its own
    nvidia-smi.exe or taskkill.bat would run (12-17 review). On Windows name gets .exe."""
    cwd = os.path.normcase(os.path.realpath(os.getcwd()))
    f = name + ".exe" if os.name == "nt" and not name.lower().endswith(".exe") else name
    for d in os.environ.get("PATH", "").split(os.pathsep):
        d = d.strip().strip('"')
        if not d or not os.path.isabs(d) or os.path.normcase(os.path.realpath(d)) == cwd:
            continue
        q = os.path.join(d, f)
        if os.path.isfile(q) and (os.name == "nt" or os.access(q, os.X_OK)):
            return q
    return None


def _taskkill() -> str:
    root = os.environ.get("SystemRoot") or os.environ.get("windir") or r"C:\Windows"
    q = os.path.join(root, "System32", "taskkill.exe")
    return q if os.path.isfile(q) else (which_on_path("taskkill") or q)


def _kill_tree(p: subprocess.Popen) -> None:
    """Kill the process, children included: Windows COLMAP.bat -> colmap.exe (taskkill /T), POSIX the whole process
    group. Surviving children keep the output pipe open and reading never ends, so they must be killed too."""
    try:
        if os.name == "nt":
            subprocess.run([_taskkill(), "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            if p.poll() is None:
                p.kill()
        else:
            import signal
            try:
                os.killpg(p.pid, signal.SIGTERM)       # start_new_session, so pgid == pid
            except (ProcessLookupError, PermissionError):
                if p.poll() is None:
                    p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(p.pid, signal.SIGKILL)       # remaining children
            except (ProcessLookupError, PermissionError):
                pass
            if p.poll() is None:
                p.kill()
    except OSError:
        pass


def _watch(p: subprocess.Popen, ev: threading.Event | None, deadline: float | None, hit: list,
           done: threading.Event) -> None:
    """Kill the process tree on cancel (ev) or timeout (deadline, time.monotonic). hit[0]=cancel, hit[1]=timeout.
    Watches until done (output reading finished): even if the direct child exits, a grandchild holding the pipe keeps
    reading open."""
    while not done.is_set():
        if ev is not None and ev.is_set():
            hit[0] = True
            _kill_tree(p)
            return
        if deadline is not None and time.monotonic() >= deadline:
            hit[1] = True
            _kill_tree(p)
            return
        done.wait(0.1)


def run(cmd: list[str], log_file: Path | None = None, echo: Callable[[str], None] | None = None,
        timeout: float | None = None, keep: int = 400, env: dict | None = None,
        cwd: Path | None = None) -> ToolResult:
    """Run a command. Output (stdout+stderr) is appended to log_file; returns the last keep lines.
    code=127 if the executable is missing. COLMAP writes results to stderr (glog), so both are merged.
    If the cancel_scope Event is set, kill the process (and children) and set cancelled=True.
    After timeout (seconds), kill the process (and children) even if output continues; code=-9 ("stopped: timeout").
    env, cwd: passed to Popen as is (LingBot: flashinfer stub module on PYTHONPATH, run from the repo folder)."""
    cmd = [str(c) for c in cmd]
    ev = _cancel
    if ev is not None and ev.is_set():
        return ToolResult(-15, ["not run: cancelled"], cancelled=True)
    bad = bat_unsafe(cmd)
    if bad is not None:
        return ToolResult(2, [f"not run: {Path(cmd[0]).name} goes through cmd.exe, which would misread one of "
                              f"& | < > ^ % ! \" in {bad!r}. Rename that folder (or point the tool path to colmap.exe in COLMAP's bin folder)"])
    tail: collections.deque[str] = collections.deque(maxlen=keep)
    f = None
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        # line buffering (buffering=1) + flush per line: so hours-long COLMAP progress shows in the log immediately
        # (corridor 1, 2 runs were written late with the default 8 KB buffer, RESULT_5070_CORRIDOR12.md sec. 5 item 7).
        # On Windows, text-mode buffering=1 is line-based too
        f = log_file.open("a", encoding="utf-8", buffering=1)
        f.write(f"\n[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] $ {subprocess.list2cmdline(cmd)}\n")
        f.flush()
    try:
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                 cwd=str(cwd) if cwd else None, **_popen_kw())
        except (FileNotFoundError, PermissionError, OSError) as e:
            msg = f"failed to run: {cmd[0]} ({e})"
            if f:
                f.write(msg + "\n")
            return ToolResult(127, [msg])
        assert p.stdout is not None
        hit = [False, False]
        done = threading.Event()
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        if ev is not None or deadline is not None:
            threading.Thread(target=_watch, args=(p, ev, deadline, hit, done), daemon=True).start()
        try:
            for raw in p.stdout:
                line = decode_line(raw).rstrip("\r\n")
                tail.append(line)
                if f:
                    f.write(line + "\n")
                    f.flush()
                if echo:
                    echo(line)
            code = p.wait()
        except BaseException:
            _kill_tree(p)          # Ctrl+C etc.: children in a new session do not get the signal -> kill directly
            raise
        finally:
            done.set()
        if hit[1] and not hit[0]:
            code = -9
            tail.append("stopped: timeout")
            if f:
                f.write("stopped: timeout\n")
        if hit[0]:
            tail.append("stopped: cancelled")
            if f:
                f.write("stopped: cancelled\n")
        if f:
            f.write(f"[exit code {code}]\n")
        return ToolResult(code, list(tail), cancelled=hit[0])
    finally:
        if f:
            f.close()


def overlaps(a: Path, b: Path) -> bool:
    """a and b are the same folder or one is inside the other (resolved). Used before moving a work folder aside
    so a user's input folder placed there is never moved."""
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


# cmd.exe metacharacters: a .bat/.cmd always runs through cmd.exe, and list2cmdline does not escape these
_BAT_UNSAFE = set('&|<>^%!"\n\r')


def bat_unsafe(cmd: list[str]) -> str | None:
    """First argument cmd.exe would misread when cmd[0] is a .bat/.cmd (COLMAP.bat on Windows), else None."""
    if not str(cmd[0]).lower().endswith((".bat", ".cmd")):
        return None
    for c in cmd:                             # the .bat path itself goes through cmd.exe too (review 12-17)
        if any(ch in _BAT_UNSAFE for ch in str(c)):
            return str(c)
    return None


def stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def decode_line(raw: bytes) -> str:
    """Tool output line: UTF-8, else the locale code page (Windows console programs may write CP949/CP1252)."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        import locale
        enc = locale.getpreferredencoding(False) or "utf-8"
        try:
            return raw.decode(enc, errors="replace")
        except LookupError:
            return raw.decode("utf-8", errors="replace")


def move_aside(path: Path, tag: str = "failed") -> Path | None:
    """Failed outputs are not deleted but moved aside to <name>_<tag>_<time> (CONTRACT sec. 2). For files, the tag goes
    before the extension."""
    path = Path(path)
    if not path.exists():
        return None
    s = stamp()
    if path.is_file():
        new = path.with_name(f"{path.stem}_{tag}_{s}{path.suffix}")
    else:
        new = path.with_name(f"{path.name}_{tag}_{s}")
    i = 1
    while new.exists():
        new = new.with_name(new.name + f"_{i}")
        i += 1
    rename_retry(path, new)          # Windows: briefly held files (viewer, scanner) block the rename
    return new
