"""Stage spec and execution order (CONTRACT.md section 5)."""
from __future__ import annotations

import datetime as dt
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from ..project import Project, SectionPaths
from ..config import Section
from .. import schemas


def settings_record(cfg, prefix: str, skip: tuple[str, ...] = ()) -> dict:
    """A config section as plain JSON values, keyed '<prefix>.<field>', for a result file's "settings" (review 13:
    changed train/fill/link/joint settings were silently ignored by a finished stage)."""
    import dataclasses
    import json
    d = dataclasses.asdict(cfg)
    return json.loads(json.dumps({f"{prefix}.{k}": v for k, v in d.items() if k not in skip}, default=str))


def settings_diff(old, new: dict) -> str | None:
    """Which settings differ, or None (also None when the result has no record: made by an older version)."""
    if not isinstance(old, dict):
        return None
    ks = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    return ", ".join(ks) or None


def kept_note(moved: Path | None) -> str:
    """' (kept for inspection in <folder>)' for a failed run's work folder that was moved aside, '' when nothing was
    kept (review: "(partial results -)")."""
    return f" (kept for inspection in {moved.name})" if moved is not None else ""


def failure_line(stage: str, message: str) -> str:
    """'<stage>: failed <message>' without a doubled word ("extract: failed extraction failed: ..."). The format is
    read by runlog.failed_stages and the GUI's notices."""
    import re
    msg = re.sub(r"^(?:failed\b[:,]?\s*)", "", (message or "").strip(), flags=re.I)
    return f"{stage}: failed {msg}".rstrip()


@dataclass
class StageResult:
    ok: bool
    message: str = ""
    outputs: list[Path] = field(default_factory=list)
    skipped: bool = False


@dataclass
class StageContext:
    project: Project
    section: Section | None          # None for project-scope stages
    paths: SectionPaths | None
    log: Callable[[str], None]
    rerun: bool = False              # rerunning a finished stage via --rerun (train uses a new numbered folder)


class Stage:
    name: str = "?"
    scope: Literal["section", "project"] = "section"
    uses_gpu: bool = False

    def applies(self, ctx: StageContext) -> bool:
        """Whether this stage applies to this section (e.g. prior only with a space and a path)."""
        return True

    def outputs(self, ctx: StageContext) -> list[Path]:
        raise NotImplementedError

    def is_done(self, ctx: StageContext) -> bool:
        outs = self.outputs(ctx)
        return bool(outs) and all(p.exists() for p in outs)

    def run(self, ctx: StageContext) -> StageResult:
        raise NotImplementedError

    def stale_settings(self, ctx: StageContext) -> str | None:
        """Settings that changed since the finished result was made (None = none or unknown). is_done only looks at
        result files, so a done stage is skipped anyway; run_all then warns to use --rerun."""
        return None

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        """Previous results moved to _prev_<time> on --rerun (default: outputs). [] for stages writing to a new
        folder."""
        return self.outputs(ctx)

    # If True, when --rerun starts from an earlier stage, leftover prev_targets are moved to _prev_ even if this stage
    # doesn't apply now
    invalidate_when_skipped: bool = False


from ..colmap.runner import Cancelled  # noqa: E402,F401  (user cancelled the run; also raised by runner.check_cancel)


class PrevMoveError(Exception):
    """move_prev could not move a previous result aside (Windows: a file in it held open). What was already moved has
    been put back."""


def move_prev(st: Stage, ctx: StageContext) -> list[tuple[Path, Path]]:
    """Move previous results to <name>_prev_<time> before rerunning (never deletes). Returns [(old path, moved to)].
    If one cannot be moved (OSError, e.g. a file in it open in a viewer), the ones already moved are moved back and
    PrevMoveError is raised (run_one turns it into a failed StageResult)."""
    from ..colmap.runner import move_aside
    from ..fsutil import rename_retry
    moved = []
    for p in st.prev_targets(ctx):
        try:
            new = move_aside(p, "prev")
        except OSError as e:
            for old, nw in reversed(moved):
                try:
                    rename_retry(nw, old)
                    ctx.log(f"{st.name}: {nw.name} -> {old.name} put back")
                except OSError as e2:
                    ctx.log(f"{st.name}: could not put {nw.name} back to {old.name}: {e2}")
            raise PrevMoveError(f"could not move previous result {Path(p).name} aside ({e}); close programs using "
                                f"files in {p} (viewer, editor, explorer) and run again") from e
        if new is not None:
            ctx.log(f"{st.name}: previous result {p.name} -> {new.name}")
            moved.append((Path(p), new))
    return moved


def restore_prev(st: Stage, ctx: StageContext, moved: list[tuple[Path, Path]]) -> None:
    """A --rerun that failed (not cancelled) before writing anything new: put the moved results back (e.g. extract with the video
    gone must not leave the section without frames/). Nothing is restored once the failed run wrote any of them (a
    stage may have moved an old result aside on purpose, e.g. diagnose on a flipped model)."""
    if any(old.exists() for old, _ in moved):
        return
    for old, new in moved:
        if new.exists():
            try:
                new.rename(old)
                ctx.log(f"{st.name}: rerun failed; previous result {new.name} -> {old.name} restored")
            except OSError:
                pass


def file_logger(path: Path, echo: Callable[[str], None] | None = print) -> Callable[[str], None]:
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str):
        line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        if echo:
            echo(line)
    return log


def all_stages() -> list[Stage]:
    from . import extract, prior, poses, register, diagnose, walls, train, snap, fill, finetune, merge, link, joint, \
        qa, report
    return [extract.Extract(), prior.Prior(), poses.Poses(), register.Register(), diagnose.Diagnose(), walls.Walls(),
            train.Train(), snap.Snap(), snap.Cleanup(), snap.Repair(), fill.Fill(), finetune.Finetune(),
            merge.Merge(), link.Link(), joint.Joint(), qa.Qa(), report.Report()]


def status(project: Project) -> list[tuple[str, str, str]]:
    """List of (section, stage, state). state: done | todo | skip"""
    rows = []
    for st in all_stages():
        targets = ([(s, p) for s, p in project.sections()] if st.scope == "section" else [(None, None)])
        for sec, paths in targets:
            ctx = StageContext(project, sec, paths, lambda m: None)
            state = "skip" if not st.applies(ctx) else ("done" if st.is_done(ctx) else "todo")
            rows.append((sec.name if sec else "*", st.name, state))
    return rows


def stale_results(project: Project, rows: list[tuple[str, str, str]] | None = None) -> dict[tuple[str, str], str]:
    """{(section, stage): what changed} for done stages whose settings changed since their result was made. Those
    stay done (run skips them, with a warning); `--rerun <stage>` redoes them. Errors in a check are ignored."""
    rows = status(project) if rows is None else rows
    done = {(a, b) for a, b, c in rows if c == "done"}
    out = {}
    for st in all_stages():
        targets = ([(s, p) for s, p in project.sections()] if st.scope == "section" else [(None, None)])
        for sec, paths in targets:
            key = (sec.name if sec else "*", st.name)
            if key not in done:
                continue
            try:
                why = st.stale_settings(StageContext(project, sec, paths, lambda m: None))
            except Exception:  # noqa: BLE001 - status must not fail on an odd old record
                why = None
            if why:
                out[key] = why
    return out


class AlreadyRunning(ValueError):
    """Another indoorgs process is running this project (logs/run.lock)."""


def _pid_alive(pid: int) -> bool:
    import os
    if pid <= 0:
        return False
    if os.name == "nt":                     # os.kill(pid, 0) would terminate the process on Windows
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok) and code.value == 259                             # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_holder(project: Project) -> str:
    """'' or who holds logs/run.lock (another live process)."""
    import json
    import os
    try:
        old = json.loads((project.logs / "run.lock").read_text(encoding="utf-8"))
        pid = int(old.get("pid") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return ""
    if pid and pid != os.getpid() and _pid_alive(pid):
        return f"pid {pid}, since {old.get('started', '?')}"
    return ""


_HELD_LOCKS: set[str] = set()        # run.lock files this process holds (same-program double run)
_HELD_GUARD = threading.Lock()


@contextmanager
def run_lock(project: Project):
    """Exclusive logs/run.lock while stages run (review 12-17: `indoorgs run` in a terminal and Build in the GUI wrote
    the same frames/, db.db and train folders at once). A lock left by a process that is gone is taken over."""
    import os
    lock = project.logs / "run.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    key = os.path.normcase(str(lock.resolve()))
    with _HELD_GUARD:
        if key in _HELD_LOCKS:
            raise AlreadyRunning("this project is already running in this program")
        _HELD_LOCKS.add(key)
    try:
        _take_lock(lock)
    except BaseException:
        with _HELD_GUARD:
            _HELD_LOCKS.discard(key)
        raise
    try:
        yield
    finally:
        try:
            lock.unlink()
        except OSError:
            pass
        with _HELD_GUARD:
            _HELD_LOCKS.discard(key)


def _take_lock(lock: Path) -> None:
    """Create lock with this process's pid. A lock with our own pid that this process does not hold (_HELD_LOCKS)
    is stale: PID reuse after a hard kill (e.g. pid 1 in a container)."""
    import json
    import os
    me = {"pid": os.getpid(), "started": dt.datetime.now().isoformat(timespec="seconds")}
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                old = json.loads(lock.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                old = {}
            pid = int(old.get("pid") or 0)
            if pid and pid != os.getpid() and _pid_alive(pid):
                raise AlreadyRunning(f"this project is already running (pid {pid}, since {old.get('started', '?')}). "
                                     f"Wait for it or stop it; if no IndoorGS is running, delete {lock}")
            try:
                lock.unlink()                            # stale: its process is gone
            except FileNotFoundError:
                pass
            except OSError as e:                         # Windows: held open / no permission -> treat as running
                raise AlreadyRunning(f"could not remove the old lock {lock} ({e}). If no IndoorGS is running, "
                                     f"delete it by hand") from e
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(me, f)
        return
    raise AlreadyRunning(f"could not take {lock}")


def run_all(project: Project, only_section: str | None = None, until: str | None = None,
            echo: Callable[[str], None] | None = print, rerun: str | None = None,
            cancel: threading.Event | None = None) -> bool:
    """Run stages in order per section, skipping finished ones. GPU stages run one at a time here, so sequential is
    enough. On failure the section's remaining stages stop; other sections continue. True if all succeed.
    rerun: rerun from this stage including finished ones (train -> new numbered folder, others -> previous results
        moved to _prev_<time>).
    cancel: when set, stop between stages and terminate the running external program (runner.run). False if
        cancelled."""
    from ..colmap import runner
    stages = all_stages()
    names = [s.name for s in stages]
    for nm in (until, rerun):
        if nm and nm not in names:
            raise ValueError(f"unknown stage {nm} (available: {names})")
    if until:
        stages = stages[: names.index(until) + 1]
    first_rerun = names.index(rerun) if rerun else len(names)
    ok_all = True
    last_log: list[Callable[[str], None]] = [file_logger(project.logs / "run.log", echo)]

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise Cancelled

    def run_one(st: Stage, ctx: StageContext) -> StageResult | None:
        """None = skipped"""
        last_log[0] = ctx.log
        check_cancel()
        if not st.applies(ctx):
            # When an earlier stage is being rerun, old results of stages that don't apply now are stale too -> _prev_
            # (e.g. rerunning register so it is no longer in floor plan coords would leave walls/ and data_seed for
            # train to use)
            if (names.index(st.name) >= first_rerun and getattr(st, "invalidate_when_skipped", False)
                    and any(p.exists() for p in st.prev_targets(ctx))):
                ctx.log(f"{st.name}: not applicable; old results stale after rerun of an earlier stage")
                try:
                    move_prev(st, ctx)
                except PrevMoveError as e:
                    ctx.log(failure_line(st.name, str(e)))
                    return StageResult(False, str(e))
            return None
        ctx.rerun = names.index(st.name) >= first_rerun
        if not ctx.rerun and st.is_done(ctx):
            if st.scope == "section":
                ctx.log(f"{st.name}: already done (skipped)")
            why = st.stale_settings(ctx)
            if why:
                ctx.log(f"warning: {st.name} settings changed since it ran ({why}); the old result is used. "
                        f"To apply them: indoorgs run --rerun {st.name}")
            return None
        moved: list[tuple[Path, Path]] = []
        if ctx.rerun:
            ctx.log(f"{st.name}: rerun (--rerun)")
            if st.is_done(ctx):
                try:
                    moved = move_prev(st, ctx)
                except PrevMoveError as e:
                    ctx.log(failure_line(st.name, str(e)))
                    return StageResult(False, str(e))
        if st.scope == "section":
            ctx.log(f"{st.name}: start")      # parsed by cli.progress_echo, gui/server.py, gui/workspace.py, app.js
        try:
            res = st.run(ctx)
        except NotImplementedError:
            res = StageResult(False, f"{st.name}: not implemented yet")
        except Cancelled:          # not restored: the next plain run redoes the stage the user asked to rerun
            raise
        except schemas.PlanError as e:     # a plan.json 0.2.0 accepted and this version refuses: not a bug
            res = StageResult(False, schemas.plan_invalid_message(e))
        except Exception as e:  # noqa: BLE001 - a bug in one stage must not stop the other sections (docstring)
            import traceback
            for line in traceback.format_exc().rstrip().splitlines():
                ctx.log(f"  {line}")
            res = StageResult(False, f"unexpected error {type(e).__name__}: {e} (traceback above; please report it)")
        if not res.ok:
            restore_prev(st, ctx, moved)
        # parsed by gui and runlog (old logs: 끝 / 실패)
        ctx.log(f"{st.name}: done {res.message}" if res.ok else failure_line(st.name, res.message))
        check_cancel()                      # external program stopped by cancel
        return res

    try:
        with run_lock(project), runner.cancel_scope(cancel):
            for sec, paths in project.sections():
                if only_section and sec.name != only_section:
                    continue
                for st in [s for s in stages if s.scope == "section"]:
                    log = file_logger(project.logs / f"{sec.name}_{st.name}.log", echo)
                    res = run_one(st, StageContext(project, sec, paths, log))
                    if res is not None and not res.ok:
                        ok_all = False
                        break
            if not ok_all:          # still rebuild the report so it shows this run, not the last good one
                for st in [s for s in stages if s.name == "report"]:
                    run_one(st, StageContext(project, None, None,
                                             file_logger(project.logs / "project_report.log", echo)))
            if only_section is None and ok_all:
                failed: set[str] = set()
                for st in [s for s in stages if s.scope == "project"]:
                    log = file_logger(project.logs / f"project_{st.name}.log", echo)
                    if st.name == "joint" and "link" in failed:   # would train hours on merge's placement
                        log("joint: skipped because link failed (fix link, then run again)")
                        continue
                    res = run_one(st, StageContext(project, None, None, log))
                    if res is not None:
                        ok_all &= res.ok
                        if not res.ok:
                            failed.add(st.name)
    except Cancelled:
        last_log[0]("cancelled: stopped by user (remaining stages continue on the next run)")
        return False
    return ok_all
