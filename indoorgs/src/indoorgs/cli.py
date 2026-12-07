"""indoorgs init / check / status / run"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from . import config as config_mod
from .project import Project
from .stages.base import all_stages, run_all, status
from .colmap import runner
from .trainers import REGISTRY

COLMAP_WANT = "4.2.1"   # version verified for the pose_priors schema and pose_prior_mapper options


def colmap_version(exe: str) -> tuple[str, bool]:
    """(version, has pose_prior_mapper). First line of `colmap help`: 'COLMAP 4.2.1 (Commit ...)'.
    Verified on PC (11-29): Windows COLMAP.bat help shows "4.2.1" and pose_prior_mapper"""
    r = runner.run([exe, "help"], timeout=60)
    m = re.search(r"COLMAP\s+(\d+\.\d+(?:\.\d+)?)", r.text)
    return (m.group(1) if m else ""), ("pose_prior_mapper" in r.text)

TEMPLATE = """\
# IndoorGS project settings. Format: indoorgs/CONTRACT.md
tools:
  colmap: C:/tools/colmap/COLMAP.bat
  brush: C:/tools/brush/brush_app.exe
  lichtfeld: null            # path if built. Enables train.trainer: lichtfeld
gpu_profile: 8gb             # 8gb / 12gb
sections:
  - name: section1           # letters, digits, _ and - (folder name)
    video: D:/capture/1.MP4
extract: {min_diff: 4, sharp_ratio: 0.8, max_frames: 1100}   # max_frames: frame limit (0 = no limit)
register: {matcher: sequential, mapper: incremental, use_floorplan_prior: true}
train: {trainer: brush, preset: default}
fill: {holes_only: true}
"""


def cmd_init(a) -> int:
    root = Path(a.folder)
    cfg = root / "project.yaml"
    if cfg.exists():
        print(f"already exists: {cfg}")
        return 1
    for d in ("floorplan", "sections", "merged", "logs"):
        (root / d).mkdir(parents=True, exist_ok=True)
    from . import tools_detect as td   # tool auto-detection (PATH, C:/tools, --search folders)
    found = td.best(td.find_tools(getattr(a, "search", None) or []))
    text = TEMPLATE
    for name, line in (("colmap", "  colmap: C:/tools/colmap/COLMAP.bat"), ("brush", "  brush: C:/tools/brush/brush_app.exe"),
                       ("lichtfeld", "  lichtfeld: null")):
        if found[name]:
            text = text.replace(line, f"  {name}: {td.yaml_path(found[name])}", 1)
        print(f"{name:9}: {'found ' + found[name] if found[name] else 'not found (set it in project.yaml)'}")
    from . import lingbot as lb       # LingBot-Map 2.0 (optional, non-commercial): C:/3DGS/lingbot etc. + --search
    lbf = lb.discover(getattr(a, "search", None) or [])
    text = lb.add_to_yaml(text, lbf)
    if any(lbf.values()):
        print(f"LingBot  : found {', '.join(f'{k}={v}' for k, v in lbf.items() if v)} "
              f"({lb.LICENSE}, register.mode: external only)")
    cfg.write_text(text, encoding="utf-8")
    print(f"created: {cfg}  -> edit tool paths and sections, then run `indoorgs check {root}`")
    return 0


def cmd_check(a) -> int:
    p = Project(a.folder)
    bad = 0
    for w in p.warnings():
        print("warning:", w)
    t = p.cfg.tools
    has_colmap = bool(t.colmap and Path(t.colmap).exists())
    extra = ""
    if has_colmap:
        ver, ppm = colmap_version(t.colmap)
        extra = f" version {ver or '?'}"
        if ver and ver != COLMAP_WANT:
            extra += f" (verified version is {COLMAP_WANT}; pose_priors format may differ)"
        if not ppm:
            extra += " / pose_prior_mapper not found (floor plan position priors fall back to mapper)"
    print(f"COLMAP   : {'ok' if has_colmap else 'missing'}  {t.colmap}{extra}")
    bad += not has_colmap
    for name, ad in REGISTRY.items():
        info = ad.detect(getattr(t, name))
        mark = "ok" if info.found and not info.missing_options else ("missing options" if info.found else "missing")
        ver = f" (version {info.version})" if info.version else ""
        print(f"{name:9}: {mark}{ver}  {getattr(t, name)}  {info.message}")
        if name == p.cfg.train.trainer and mark != "ok":
            bad += 1
    if p.cfg.train.preset not in REGISTRY[p.cfg.train.trainer].presets():
        print(f"unknown preset: {p.cfg.train.preset} (available: {list(REGISTRY[p.cfg.train.trainer].presets())})")
        bad += 1
    for sec, _ in p.sections():
        ok = Path(sec.video).exists()
        bad += not ok
        print(f"video {sec.name:12}: {'ok' if ok else 'missing'}  {sec.video}")
    print(f"space (plan.json): {'ok' if p.has_space else 'missing (space features off)'}")
    bad += check_lingbot(p)
    from . import tools_detect as td
    conf = {n: getattr(t, n) for n in td.TOOL_FILES}
    roots = (getattr(a, "search", None) or []) + td.roots_from_config(conf.values())
    for n, others in td.other_candidates(td.find_tools(roots), conf).items():
        for o in others:
            print(f"other detected candidate {n:9}: {o}")
    return 1 if bad else 0


def check_lingbot(p: Project, out=print) -> int:
    """LingBot-Map 2.0 check lines. Returns problem count
    (counted only if register.mode is external and the poses stage must run LingBot)."""
    from . import lingbot as lb
    from .stages.base import StageContext
    from .stages.poses import Poses
    needed = p.cfg.register.mode == "external" and any(
        Poses().applies(StageContext(p, s, sp, lambda m: None)) for s, sp in p.sections())
    c = lb.check(p.cfg.tools, run_probe=True)
    if not c["configured"] and not needed:
        out(f"LingBot  : not configured (optional: fast registration, register.mode external, {lb.LICENSE})")
        return 0
    out(f"LingBot  : {c['summary']}  [{lb.LICENSE}: research/testing only, no commercial use of results]")
    for k, v in c["paths"].items():
        if v:
            out(f"  {k:8}: {v}")
    for w in c["warnings"]:
        out(f"  warning: {w}")
    if needed and not c["ok"]:
        out("  register.mode is external but LingBot is unusable -> poses stage fails (or use register.external_poses)")
        return 1
    if p.cfg.register.mode != "external" and c["ok"]:
        out("  to use: project.yaml register.mode: external (GUI post-processing settings: 'fast registration')")
    return 0


def cmd_status(a) -> int:
    p = Project(a.folder)
    rows = status(p)
    secs = list(dict.fromkeys(r[0] for r in rows))
    names = [s.name for s in all_stages()]
    table = {(r[0], r[1]): r[2] for r in rows}
    mark = {"done": "done", "todo": "-", "skip": "skipped"}
    print("section".ljust(14) + "".join(n.ljust(10) for n in names))
    for s in secs:
        print(s.ljust(14) + "".join(mark.get(table.get((s, n), ""), "").ljust(10) for n in names))
    return 0


def _todo(p: Project, section: str | None, until: str | None) -> list[tuple[str, str]]:
    names = [s.name for s in all_stages()]
    last = names.index(until) if until else len(names) - 1
    return [(sec, st) for sec, st, state in status(p)
            if state == "todo" and names.index(st) <= last and (section is None or sec in (section,))]


def progress_echo(total: int, out=print):
    """Prefix run_all log lines with '[2/7 +00:12:34]'. Counter advances on each '<stage>: start' line."""
    t0 = time.time()
    n = [0]
    pat = re.compile(r"\] (\w+): (?:start|시작)$")  # stage start line from stages/base.py (시작 = old logs)

    def echo(line: str):
        if pat.search(line):
            n[0] += 1
        el = int(time.time() - t0)
        out(f"[{min(n[0], total) if total else n[0]}/{total} +{el // 3600:02d}:{el % 3600 // 60:02d}:{el % 60:02d}] {line}")
    return echo


def cmd_run(a) -> int:
    p = Project(a.folder)
    for w in p.warnings():
        print("warning:", w)
    todo = _todo(p, a.section, a.until)
    print(f"stages to run ({len(todo)}): " + (", ".join(f"{s}/{st}" for s, st in todo) or "none"))
    ok = run_all(p, only_section=a.section, until=a.until, echo=progress_echo(len(todo)), rerun=getattr(a, "rerun", None))
    print()
    cmd_status(a)
    print("result:", "ok" if ok else "FAILED (see logs/)")
    return 0 if ok else 1


def cmd_gui(a) -> int:
    from .gui.server import serve      # fastapi is an optional gui install ([gui])
    serve(a.folder, port=a.port, open_browser=a.open)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="indoorgs", description="One-click 3DGS for indoor spaces")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init", help="create a project folder and project.yaml"); s.add_argument("folder"); s.set_defaults(f=cmd_init)
    s.add_argument("--search", action="extend", nargs="+", default=[], help="folders to search for tools (e.g. F:/Sample/tools), depth 4")
    s = sub.add_parser("check", help="check tools, videos and settings"); s.add_argument("folder"); s.set_defaults(f=cmd_check)
    s.add_argument("--search", action="extend", nargs="+", default=[], help="folders to search for other candidates")
    s = sub.add_parser("status", help="section x stage progress"); s.add_argument("folder"); s.set_defaults(f=cmd_status)
    s = sub.add_parser("run", help="run unfinished stages in order")
    s.add_argument("folder"); s.add_argument("--section"); s.add_argument("--until", help="stop after this stage")
    s.add_argument("--rerun", metavar="STAGE", help="rerun from this stage, including finished ones "
                   "(previous results kept: train -> new _2 folder, others -> _prev_<time>)")
    s.set_defaults(f=cmd_run)
    s = sub.add_parser("gui", help="local web UI (127.0.0.1)"); s.add_argument("folder"); s.add_argument("--port", type=int, default=8765); s.add_argument("--open", action="store_true", help="open browser"); s.set_defaults(f=cmd_gui)
    a = ap.parse_args(argv)
    try:
        return a.f(a)
    except (config_mod.ConfigError, FileNotFoundError, KeyError, ValueError) as e:
        print("error:", e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
