"""Read stage logs: which stages failed on their last run, and why (used by `indoorgs status` and `run`).

Same rule as the web UI's notices (gui/workspace.py): a stage failed when the last line of its log
logs/<section>_<stage>.log (logs/project_<stage>.log for building stages) is "<stage>: failed ..."
("실패" in logs written by old versions).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Failure:
    section: str          # section name, or "*" for a building (project-scope) stage
    stage: str
    reason: str           # text after "failed" on the last log line ("" = none given)
    log: Path


def last_line(f: Path) -> str:
    """Last line of a text file (reads only its tail)."""
    with f.open("rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - 4096))
        lines = fh.read().decode("utf-8", errors="replace").splitlines()
    return lines[-1] if lines else ""


def failure_reason(f: Path, stage: str) -> str | None:
    """The reason on the stage's failure line when it is the log's last line, else None (not failed)."""
    try:
        m = re.search(rf"{re.escape(stage)}: (?:failed|실패)\s*(.*)$", last_line(f))
    except OSError:
        return None
    return m.group(1).strip() if m else None


def failed_stages(project, stage_names: list[str]) -> list[Failure]:
    """Failures whose log is the stage's current log, newest first. Logs of removed / renamed sections are ignored."""
    names = {s.name for s in project.cfg.sections}
    out: list[Failure] = []
    if not project.logs.is_dir():
        return out
    for f in sorted(project.logs.glob("*.log"), key=lambda x: x.stat().st_mtime, reverse=True):
        sec, _, stage = f.stem.rpartition("_")
        if stage not in stage_names or (sec != "project" and sec not in names):
            continue
        why = failure_reason(f, stage)
        if why is not None:
            out.append(Failure("*" if sec == "project" else sec, stage, why, f))
    return out
