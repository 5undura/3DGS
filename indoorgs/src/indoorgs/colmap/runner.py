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
    timed_out: bool = False                          # stopped by run(timeout=) (code -9; -9 alone may be the OOM killer)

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
    kills children (CREATE_NEW_PROCESS_GROUP is not used: it ignores Ctrl+C and may leave COLMAP.bat behind).
    Linux also gets preexec_fn = parent-death signal (_pdeathsig), so a trainer does not run on for hours when
    IndoorGS itself is killed (12-20 review). subprocess runs setsid (start_new_session) before preexec_fn in the
    child; the two do not interfere (the death signal follows the parent process, not the session)."""
    if os.name == "nt":
        return {}
    kw: dict = {"start_new_session": True}
    fn = _pdeathsig_fn()
    if fn is not None:
        kw["preexec_fn"] = fn
    return kw


_PR_SET_PDEATHSIG = 1


def _pdeathsig_fn():
    """Linux only: a preexec_fn asking the kernel to send SIGTERM to the child when this process dies. None elsewhere
    or when libc's prctl cannot be loaded (the child then runs as before). libc and prctl are looked up here in the
    parent, so the child runs only the one call (no imports between fork and exec). The parent-death signal follows
    the thread that started the child; runner.run waits in that thread until the child exits."""
    import sys
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes
        import signal
        prctl = ctypes.CDLL(None, use_errno=True).prctl
        prctl.restype = ctypes.c_int
        prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        sig, parent, getppid, kill, getpid = int(signal.SIGTERM), os.getpid(), os.getppid, os.kill, os.getpid
    except (OSError, AttributeError, ImportError):
        return None

    def child() -> None:
        try:
            prctl(_PR_SET_PDEATHSIG, sig, 0, 0, 0)
            if getppid() != parent:          # the parent died before prctl: the signal would never come
                kill(getpid(), sig)
        except Exception:  # noqa: BLE001  (never stop the program from starting)
            pass
    return child


_job = None          # Windows: one job object per IndoorGS process, children assigned to it (_assign_job)


def _win_job():
    """Windows job object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: when IndoorGS exits or is killed, Windows closes
    its handle and kills every process assigned to it (trainer, COLMAP.bat -> colmap.exe started after assignment).
    None if it cannot be made (then children run as before). Cached per process."""
    global _job
    if _job is not None:
        return _job or None
    _job = 0
    try:
        import ctypes
        from ctypes import c_uint32, c_void_p
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = c_void_p
        k32.CreateJobObjectW.argtypes = [c_void_p, c_void_p]
        k32.SetInformationJobObject.restype = ctypes.c_int
        k32.SetInformationJobObject.argtypes = [c_void_p, ctypes.c_int, c_void_p, c_uint32]
        h = k32.CreateJobObjectW(None, None)
        if not h:
            return None
        info = _job_limit_info()()
        info.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(h, _JOB_EXTENDED_LIMIT_INFO, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(c_void_p(h))
            return None
        _job = h
        return h
    except Exception:  # noqa: BLE001  (not Windows, old Windows, restricted token: run as before)
        return None


_KILL_ON_JOB_CLOSE = 0x2000           # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
_JOB_EXTENDED_LIMIT_INFO = 9          # JobObjectExtendedLimitInformation


def _job_limit_info():
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION as a ctypes structure (144 bytes on 64-bit Windows). Plain ctypes types
    only (no ctypes.wintypes), so it can be built and size-checked on any OS."""
    import ctypes
    from ctypes import c_int64, c_size_t, c_uint32, c_uint64

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", c_int64), ("PerJobUserTimeLimit", c_int64),
                    ("LimitFlags", c_uint32), ("MinimumWorkingSetSize", c_size_t),
                    ("MaximumWorkingSetSize", c_size_t), ("ActiveProcessLimit", c_uint32),
                    ("Affinity", c_size_t), ("PriorityClass", c_uint32), ("SchedulingClass", c_uint32)]

    class Io(ctypes.Structure):
        _fields_ = [(n, c_uint64) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", Io), ("ProcessMemoryLimit", c_size_t),
                    ("JobMemoryLimit", c_size_t), ("PeakProcessMemoryLimit", c_size_t),
                    ("PeakJobMemoryLimit", c_size_t)]
    return Extended


def _assign_job(p: subprocess.Popen) -> bool:
    """Windows: put the child in the kill-on-close job. Any failure is ignored (Windows 8+ allows nested jobs, so a
    console or IDE that already runs IndoorGS in a job is fine; older Windows may refuse: the child runs as before).
    A grandchild started before the assignment (within milliseconds) is not in the job; taskkill /T still covers
    cancel and Ctrl+C."""
    if os.name != "nt":
        return False
    h = _win_job()
    handle = getattr(p, "_handle", None)
    if not h or handle is None:
        return False
    try:
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.AssignProcessToJobObject.restype = ctypes.c_int
        k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        return bool(k32.AssignProcessToJobObject(ctypes.c_void_p(h), ctypes.c_void_p(int(handle))))
    except Exception:  # noqa: BLE001
        return False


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
    After timeout (seconds), kill the process (and children) even if output continues; code=-9 ("stopped: timeout"), timed_out=True.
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
        _assign_job(p)             # Windows: killed with IndoorGS (no-op elsewhere)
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
        return ToolResult(code, list(tail), cancelled=hit[0], timed_out=bool(hit[1] and not hit[0]))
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
