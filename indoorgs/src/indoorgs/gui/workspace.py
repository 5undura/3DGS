"""Helpers for the single-screen (Photoshop-style) GUI: add video (create section), new project, notices, result PLY points, registered cameras.

- Videos are read only. A dropped video is **copied** into <project>/videos/ (new name, never overwrites);
  adding by path only writes that path into project.yaml (original untouched).
- project.yaml is edited by appending lines to the sections block, keeping other lines and comments; checked with config.parse, then written atomically.
- A new project has no video yet, so it is created with one placeholder section (video: "") (config needs at least one section).
  Adding the first video replaces that placeholder section.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import yaml

from .. import config as config_mod
from .. import schemas
from .yamlio import locked, write_atomic

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".mts", ".m2ts", ".webm"}
PLACEHOLDER = "video1"

NEW_TEMPLATE = """\
# IndoorGS project settings (created by the GUI). Format: CONTRACT_EN.md, docs/SETTINGS.md
tools:
  colmap: null               # path to COLMAP 4.2.1 (set it if auto-detection did not find it)
  brush: null                # path to Brush 0.3.0
  lichtfeld: null
gpu_profile: auto
sections:
  - name: video1             # placeholder: replaced when the first video is added
    video: ""
extract: {min_diff: 4, sharp_ratio: 0.8}
register: {matcher: sequential, mapper: incremental, use_floorplan_prior: true}
train: {trainer: brush, preset: default}
fill: {holes_only: true}
"""


class WorkspaceError(ValueError):
    """Error shown to the user (400)."""


# ---------- names ----------
def section_name_from(filename: str, taken: set[str], prefix: str = "video") -> str:
    """File name -> section name (ASCII letters, digits, _, -). '1.MP4' -> 'video1', '복도 1.mp4' (Korean "corridor 1") -> 'video1', 'corridor A.mp4' -> 'corridor_A'."""
    stem = Path(str(filename).replace("\\", "/")).stem
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_-")
    s = re.sub(r"_+", "_", s)[:40]
    if not s or s.isdigit() or not re.search(r"[A-Za-z]", s):
        digits = "".join(ch for ch in stem if ch.isdigit())[:6]
        s = f"{prefix}{digits}" if digits else prefix
    base, n, out = s, 2, s
    while out in taken:
        out = f"{base}_{n}"
        n += 1
    return out


def safe_file_name(filename: str) -> str:
    """Name for the video copy: ASCII paths recommended (COLMAP, OpenCV)."""
    p = Path(str(filename).replace("\\", "/"))
    ext = p.suffix.lower() if p.suffix.lower() in VIDEO_EXT else ".mp4"
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", p.stem).strip("_-") or "video"
    return stem[:60] + ext


def unique_path(d: Path, name: str) -> Path:
    f = d / name
    n = 2
    while f.exists():
        f = d / f"{Path(name).stem}_{n}{Path(name).suffix}"
        n += 1
    return f


def is_placeholder(sec) -> bool:
    return not str(sec.video or "").strip() and not getattr(sec, "import_model", None) \
        and not getattr(sec, "images", None)


# ---------- add a section to project.yaml ----------
def _yaml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)        # JSON string = YAML quoted string


@locked
def add_section(config_path: Path, video: str, name: str | None = None, root: Path | None = None,
                images: bool = False) -> dict:
    """Add {name, video} ({name, images} for a photo folder) to project.yaml sections (replaces the placeholder
    section if there is one). Returns {name, video, replaced}."""
    text = config_path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text) or {}
    if not isinstance(raw, dict):
        raise WorkspaceError("project.yaml top level is not a mapping")
    secs = list(raw.get("sections") or [])
    taken = {str(s.get("name")) for s in secs if isinstance(s, dict)}
    ph = next((i for i, s in enumerate(secs) if isinstance(s, dict) and not str(s.get("video") or "").strip()
               and not str(s.get("images") or "").strip() and not s.get("import_model")
               and not (root and (root / "sections" / str(s.get("name")) / "frames").exists())), None)
    if ph is not None:
        taken.discard(str(secs[ph].get("name")))
    nm = name or section_name_from(video if not images else Path(video).name, taken,
                                   "photos" if images else "video")
    if nm in taken:
        raise WorkspaceError(f"section name already exists: {nm}")
    item = {"name": nm, "images": video} if images else {"name": nm, "video": video}
    want = dict(raw)
    if ph is not None:
        secs[ph] = {k: v for k, v in {**secs[ph], **item}.items() if not (images and k == "video")}
    else:
        secs.append(item)
    want["sections"] = secs
    try:
        config_mod.parse(want)
    except config_mod.ConfigError as e:
        raise WorkspaceError(str(e))
    new = _edit_sections(text, want["sections"], ph, item)
    if new is None or yaml.safe_load(new) != want:
        new = _rewrite_sections(text, want["sections"])
        if yaml.safe_load(new) != want:
            raise WorkspaceError("could not safely edit project.yaml (please edit sections by hand)")
    note = None
    if images and all(isinstance(s, dict) and s.get("images") and not s.get("video") for s in secs):
        # like `indoorgs init --images` (review 12-17): photos have no walking order -> exhaustive up to 300
        from ..cli import photo_matcher_note
        got = photo_matcher_note([("images", Path(str(s["images"]))) for s in secs])
        seq = "register: {matcher: sequential,"
        if got and got[0] != "sequential" and seq in new:
            new = new.replace(seq, f"register: {{matcher: {got[0]},", 1)
        note = got[1] if got else None
    config_mod.parse(yaml.safe_load(new))
    write_atomic(config_path, new)
    out = {"name": nm, "video": video, "replaced": ph is not None}
    if note:
        out["note"] = note
    return out


def _sections_block(lines: list[str]) -> tuple[int, int] | None:
    s = next((i for i, ln in enumerate(lines) if re.match(r"^sections\s*:\s*(#.*)?$", ln)), None)
    if s is None:
        return None
    e = s + 1
    while e < len(lines) and (lines[e].strip() == "" or lines[e][:1] in (" ", "\t", "-")):
        e += 1
    while e > s + 1 and lines[e - 1].strip() == "":
        e -= 1
    return s, e


def _edit_sections(text: str, secs: list, ph: int | None, item: dict) -> str | None:
    """Append item lines to a block-style sections list (or replace the placeholder item lines). None if the layout is unrecognized."""
    lines = text.splitlines()
    blk = _sections_block(lines)
    if blk is None:
        return None
    s, e = blk
    items = [i for i in range(s + 1, e) if re.match(r"^\s*-\s", lines[i])]
    if not items:
        return None
    ind = re.match(r"^(\s*)-\s", lines[items[0]]).group(1)
    key = "images" if "images" in item else "video"
    new_item = [f"{ind}- name: {item['name']}", f"{ind}  {key}: {_yaml_str(item[key])}"]
    if ph is not None:
        if ph >= len(items):
            return None
        a = items[ph]
        b = items[ph + 1] if ph + 1 < len(items) else e
        old = yaml.safe_load("\n".join(x[len(ind):] if x.startswith(ind) else x for x in lines[a:b])) or [{}]
        extra = {k: v for k, v in (old[0] if isinstance(old, list) and old and isinstance(old[0], dict) else {}).items()
                 if k not in ("name", "video", "images")}
        new_item += [f"{ind}  {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in extra.items()]
        lines[a:b] = new_item
    else:
        lines[e:e] = new_item
    return "\n".join(lines) + "\n"


def _rewrite_sections(text: str, secs: list) -> str:
    lines = text.splitlines()
    body = ["sections:"]
    for sc in secs:
        first = True
        for k, v in sc.items():
            body.append(f"  {'- ' if first else '  '}{k}: {json.dumps(v, ensure_ascii=False)}")
            first = False
    blk = _sections_block(lines)
    if blk is None:
        s = next((i for i, ln in enumerate(lines) if re.match(r"^sections\s*:", ln)), None)
        if s is None:
            return "\n".join(lines + body) + "\n"
        blk = (s, s + 1)
    lines[blk[0]:blk[1]] = body
    return "\n".join(lines) + "\n"


# ---------- remove / rename a section (GUI row menu) ----------
def _mentions(obj, name: str) -> bool:
    """name used as a key or a string value anywhere in obj (outside the sections list)."""
    if isinstance(obj, dict):
        return any(str(k) == name or _mentions(v, name) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_mentions(v, name) for v in obj)
    return isinstance(obj, str) and obj == name


def _write_sections(config_path: Path, text: str, raw: dict, secs: list) -> None:
    want = dict(raw)
    want["sections"] = secs
    try:
        config_mod.parse(want)
    except config_mod.ConfigError as e:
        raise WorkspaceError(str(e))
    new = _rewrite_sections(text, secs)
    if yaml.safe_load(new) != want:
        raise WorkspaceError("could not safely edit project.yaml (please edit sections by hand)")
    write_atomic(config_path, new)


def _read_sections(config_path: Path, name: str) -> tuple[str, dict, list, int]:
    text = config_path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text) or {}
    if not isinstance(raw, dict):
        raise WorkspaceError("project.yaml top level is not a mapping")
    secs = [dict(s) for s in (raw.get("sections") or []) if isinstance(s, dict)]
    i = next((k for k, s in enumerate(secs) if str(s.get("name")) == name), None)
    if i is None:
        raise WorkspaceError(f"no section named {name}")
    return text, raw, secs, i


def _skip_folder(d: Path) -> Path:
    out, n = d.with_name(d.name + "_skip"), 2
    while out.exists():
        out = d.with_name(f"{d.name}_skip{n}")
        n += 1
    return out


def _section_logs(root: Path, name: str) -> list[Path]:
    """logs/<name>_<stage>.log of one section (by stage name, so section "a" does not catch "a_b"'s logs)."""
    from ..stages.base import all_stages
    return [f for f in (root / "logs" / f"{name}_{st.name}.log" for st in all_stages()) if f.is_file()]


def _move_logs(root: Path, name: str, to_dir: Path | None = None, new: str | None = None) -> None:
    """Old logs follow the section (review 12-19: a removed section's "failed" notice stayed, and a new section of
    that name started as failed). Best effort: a log that cannot move stays."""
    for f in _section_logs(root, name):
        try:
            if to_dir is not None:
                to_dir.mkdir(parents=True, exist_ok=True)
                f.rename(to_dir / f.name)
            elif new:
                dst = f.with_name(new + f.name[len(name):])
                if not dst.exists() or _same_entry(f, dst):     # case-only rename on a case-insensitive disk
                    f.rename(dst)
        except OSError:
            pass


def _same_entry(a: Path, b: Path) -> bool:
    """a and b name the same file/folder (case-insensitive file systems: room1 vs Room1)."""
    try:
        return a.exists() and b.exists() and a.samefile(b)
    except OSError:
        return False


def _busy_folder(e: OSError, d: Path) -> WorkspaceError:
    return WorkspaceError(f"could not move {d.name}: {e.strerror or e}. Close programs that use files in it "
                          "(Explorer, a viewer) and try again")


@locked
def remove_section(config_path: Path, root: Path, name: str) -> dict:
    """Take a section out of project.yaml. Nothing is deleted: its video stays where it is and sections/<name> moves
    to sections/<name>_skip (the project's rule for data you take out). The last section becomes the empty
    placeholder, since a project needs one section. Returns {name, moved_to}."""
    text, raw, secs, i = _read_sections(config_path, name)
    rest = {k: v for k, v in raw.items() if k != "sections"}
    if _mentions(rest, name):
        raise WorkspaceError(f"{name} is also used elsewhere in project.yaml (merge or layout settings): "
                             "remove it there first")
    del secs[i]
    if not secs:
        secs = [{"name": PLACEHOLDER, "video": ""}]     # its old folder moves to *_skip below
    d = root / "sections" / name
    moved = None
    if d.exists():
        moved = _skip_folder(d)
        try:
            d.rename(moved)
        except OSError as e:
            raise _busy_folder(e, d) from e
    try:
        _write_sections(config_path, text, raw, secs)
    except Exception:
        if moved:
            moved.rename(d)                       # put the folder back: project.yaml was not changed
        raise
    _move_logs(root, name, to_dir=root / "logs" / (moved.name if moved else f"{name}_skip"))
    return {"name": name, "moved_to": moved.relative_to(root).as_posix() if moved else None}


@locked
def rename_section(config_path: Path, root: Path, name: str, new: str) -> dict:
    """Rename a section in project.yaml and its sections/<name> folder (merge notices the change and runs again)."""
    new = str(new or "").strip()
    if not new or not new.isascii() or not new.replace("_", "").replace("-", "").isalnum():
        raise WorkspaceError("use English letters, digits, _ and - only (the name becomes a folder name)")
    text, raw, secs, i = _read_sections(config_path, name)
    if new == name:
        return {"name": name}
    if any(str(s.get("name")).casefold() == new.casefold() for j, s in enumerate(secs) if j != i):
        raise WorkspaceError(f"a section named {new} already exists")
    rest = {k: v for k, v in raw.items() if k != "sections"}
    if _mentions(rest, name):
        raise WorkspaceError(f"{name} is also used elsewhere in project.yaml (merge or layout settings): "
                             "rename it there by hand")
    src, dst = root / "sections" / name, root / "sections" / new
    case_only = name.casefold() == new.casefold()
    if dst.exists() and not (case_only and _same_entry(src, dst)):
        raise WorkspaceError(f"the folder sections/{new} already exists: choose another name")
    secs[i]["name"] = new
    moved = src.exists()
    if moved:
        try:
            if case_only:                         # room1 -> Room1: via a temp name (case-insensitive disks)
                tmp = src.with_name(f"{name}_renaming_{os.getpid()}")
                src.rename(tmp)
                try:
                    tmp.rename(dst)
                except OSError:
                    tmp.rename(src)
                    raise
            else:
                src.rename(dst)
        except OSError as e:
            raise _busy_folder(e, src) from e
    try:
        _write_sections(config_path, text, raw, secs)
    except Exception:
        if moved:
            dst.rename(src)                       # put the folder back: project.yaml was not changed
        raise
    _move_logs(root, name, new=new)
    return {"name": new, "old": name}


# ---------- folder browser (open / new project) ----------
def list_folders(path: str | None) -> dict:
    """Subfolders of path for the GUI folder picker (no files). Empty path = home folder plus drive roots."""
    import os
    import string
    roots = []
    if os.name == "nt":
        roots = [f"{d}:\\" for d in string.ascii_uppercase if Path(f"{d}:\\").exists()]
    else:
        roots = ["/"]
    p = Path(path).expanduser() if path else Path.home()
    if not p.is_dir():
        raise WorkspaceError(f"folder not found: {p}")
    dirs = []
    try:
        for c in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            try:
                if c.is_dir() and not c.name.startswith((".", "$")):
                    dirs.append({"name": c.name, "project": (c / "project.yaml").is_file()})
            except OSError:
                continue
    except OSError as e:
        raise WorkspaceError(f"cannot read {p}: {e}")
    parent = str(p.parent) if p.parent != p else None
    return {"path": str(p), "parent": parent, "dirs": dirs[:500], "project": (p / "project.yaml").is_file(),
            "empty": not any(True for _ in p.iterdir()), "roots": roots, "home": str(Path.home())}


# ---------- new project ----------
def new_project(folder: Path) -> Path:
    folder = Path(folder)
    cfg = folder / "project.yaml"
    if cfg.exists():
        return cfg
    if folder.exists() and any(folder.iterdir()):
        raise WorkspaceError(f"folder is not empty and has no project.yaml: {folder}")
    for d in ("floorplan", "sections", "merged", "logs", "videos"):
        (folder / d).mkdir(parents=True, exist_ok=True)
    text = NEW_TEMPLATE
    try:                                   # auto-detect tools (same way as cli init)
        from .. import tools_detect as td
        found = td.best(td.find_tools([]))
        for name in ("colmap", "brush", "lichtfeld"):
            if found.get(name):
                text = td.set_tool_line(text, name, found[name])
        from .. import lingbot as lb
        for ver in (1, 2):             # 2.0 ends up above 1.0 (same as cli init)
            text = lb.add_to_yaml(text, lb.discover(version=ver))
    except Exception:  # noqa: BLE001  (defaults if not found)
        pass
    cfg.write_text(text, encoding="utf-8")
    return cfg


# ---------- notices ----------
STAGE_KO = {"extract": "Extract Frames", "prior": "Route Prior", "poses": "Fast Poses (LingBot)", "register": "Registration", "diagnose": "Drop Bad Frames",
            "walls": "Fit Walls", "train": "Training", "snap": "Snap to Walls", "cleanup": "Cleanup", "repair": "Fill Holes",
            "fill": "Fill Gaps", "finetune": "Finetune", "merge": "Merge", "link": "Link Sections",
            "joint": "Joint Training", "qa": "Quality Check", "report": "Report"}


DEMO_MARKER = "DEMO"      # file in a shipped example project (examples/demo): its videos are absent on purpose


def is_demo(project) -> bool:
    """An example project whose videos are left out on purpose (a DEMO file next to project.yaml). The GUI shows one
    banner instead of a "video not found" notice per section."""
    return (Path(project.root) / DEMO_MARKER).is_file()


def notices(project) -> list[dict]:
    """Plain-language notice list: {level: info|warn|error, text, section?}."""
    out = [{"level": "warn", "text": w} for w in project.warnings()]
    demo = is_demo(project)
    from ..runlog import failed_stages            # same rule as `indoorgs status`
    for f in failed_stages(project, list(STAGE_KO)):
        who = "All" if f.section == "*" else f.section
        sec = "project" if f.section == "*" else f.section
        out.append({"level": "error", "section": sec, "text": f"{who}: {STAGE_KO[f.stage]} failed: {f.reason or 'see log'}"})
    for s, sp in project.sections():
        if is_placeholder(s):
            continue
        src = getattr(s, "import_model", None) or getattr(s, "images", None)
        if src:                                   # photo folder / imported registration: no video to look for
            q = Path(src.replace("{section}", s.name)) if "{section}" in src else Path(src)
            if not q.is_absolute():
                q = project.root / q
            if not q.exists():
                kind = "imported model" if getattr(s, "import_model", None) else "photo folder"
                out.append({"level": "error", "section": s.name, "text": f"{s.name}: {kind} not found ({src})"})
        else:
            v = Path(s.video)
            if not v.is_absolute():
                v = project.root / v
            if not v.is_file() and not demo:
                out.append({"level": "error", "section": s.name, "text": f"{s.name}: video not found ({s.video})"})
        pw = sp.colmap / "priors_warnings.json"
        if pw.is_file():
            try:
                for w in (schemas.read_json(pw).get("warnings") or [])[:5]:
                    out.append({"level": "warn", "section": s.name, "text": f"{s.name}: {w}"})
            except Exception:  # noqa: BLE001
                pass
        if sp.diagnose.is_file():
            try:
                d = schemas.read_json(sp.diagnose)
                reg, tot = d.get("registered"), d.get("total")
                if reg is not None and tot:
                    lvl = "warn" if reg / tot < 0.8 else "info"
                    out.append({"level": lvl, "section": s.name,
                                "text": f"{s.name}: {reg}/{tot} frames registered" + (". Low; consider re-shooting slower." if lvl == "warn" else "")})
                n_tp = len(d.get("teleports") or [])
                if n_tp:
                    out.append({"level": "warn", "section": s.name, "text": f"{s.name}: {n_tp} pose jumps removed"})
                for w in (d.get("warnings") or [])[:3]:
                    out.append({"level": "warn", "section": s.name, "text": f"{s.name}: {w}"})
            except Exception:  # noqa: BLE001
                pass
    out += qa_notices(project)
    out += fix_notices(project)
    return out


def qa_notices(project) -> list[dict]:
    """Quality check of the final file in plain words: one notice per failed check with its fix, or one that the
    check is out of date (same rule as the qa stage, Qa.is_done)."""
    from ..cli import shell_path
    from ..stages.qa import QA_OLD_VERSION, gate_info, qa_state
    try:
        q = qa_state(project)
    except Exception:  # noqa: BLE001
        return []
    folder = shell_path(project.root)
    if q["state"] == "stale" and q.get("legacy"):
        return [{"level": "info", "section": "project", "kind": "qa",
                 "text": f"{QA_OLD_VERSION}. Run `indoorgs run {folder}` or Build."}]
    if q["state"] == "stale":
        return [{"level": "warn", "section": "project", "kind": "qa",
                 "text": f"Quality check is out of date (the final file changed since). Run `indoorgs run {folder}` "
                         "or Build to re-check."}]
    if q["state"] != "current":
        return []
    info = gate_info(project, q["rec"], folder)
    out = []
    for k in q["failed"]:
        i = info.get(k) or {}
        out.append({"level": "warn", "section": "project", "kind": "qa", "gate": k,
                    "text": f"Quality check failed: {i.get('title', k)} ({i.get('value', '-')}, needs "
                            f"{i.get('limit', '-')}). {i.get('hint', '')}"})
    return out


# ---------- manual fixes (12-02): folded section -> add a checkpoint, seam not aligned -> Adjust position ----------
RANGE = re.compile(r"#?(\d+)\s*~\s*#?(\d+)")


def _done(sp) -> dict:
    try:
        d = schemas.read_json(sp.frames_done)
        return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def frame_time(sp, name: str | None = None, seq: int | None = None) -> float | None:
    """Frame -> video time (s), the same rule the pipeline uses (pathing.frame_time): the recorded timestamp
    (frames/done.json "times_s", variable frame rate safe), else source frame number / fps.
    Without a name, look it up in frames/ by index (#)."""
    from ..pathing import done_times, frame_time as path_time
    d = _done(sp)
    try:
        fps = float(d.get("fps") or 0)
    except (TypeError, ValueError):
        fps = 0.0
    times = done_times(d)
    if not fps and not times:
        return None
    if not name and seq is not None and sp.frames.is_dir():
        hit = sorted(sp.frames.glob(f"f_{int(seq):05d}_*.jpg"))
        name = hit[0].name if hit else None
    if not name:
        return None
    try:
        return round(path_time(Path(str(name)).name, fps, times), 2)
    except ValueError:
        return None


def _chosen_fold(rj: dict) -> tuple[dict | None, bool | None]:
    """Fold record of the chosen 2nd-pass attempt in register.json (+ fold verdict). Top-level fold if present."""
    if isinstance(rj.get("fold"), dict):
        return rj["fold"], rj.get("folded", True)
    atts = [a for a in (rj.get("pass2_attempts") or []) if isinstance(a, dict) and "failed" not in a]
    att = next((a for a in atts if a.get("chosen")), atts[-1] if atts else None)
    if not att:
        return None, None
    return att.get("fold"), att.get("folded")


def _seg_fix(sp, sec: str, kind: str, rng: str, name0=None, name1=None, **extra) -> dict | None:
    m = RANGE.search(str(rng or ""))
    a, b = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    t0 = frame_time(sp, name0, a)
    t1 = frame_time(sp, name1, b)
    path_changed = bool(sp.path_json.exists() and (sp.colmap / "register.json").exists()
                        and sp.path_json.stat().st_mtime > (sp.colmap / "register.json").stat().st_mtime)
    return {"kind": kind, "section": sec, "range": f"#{a}~#{b}" if m else str(rng), "first": a, "last": b,
            "t0": t0, "t1": t1, "path_changed": path_changed, **extra}


def fix_items(project) -> list[dict]:
    """Manual fixes: folded segments (fold.segments of the chosen attempt in register.json, when judged folded),
    revisit mismatch (diagnose.json revisit.blocks, when warn, later block), sections whose seam was not aligned (layout.json seam.shift)."""
    out = []
    for s, sp in project.sections():
        rjf = sp.colmap / "register.json"
        if rjf.exists():
            try:
                fm, folded = _chosen_fold(schemas.read_json(rjf))
            except Exception:  # noqa: BLE001
                fm, folded = None, None
            if folded and fm:
                for g in (fm.get("segments") or [])[:3]:
                    it = _seg_fix(sp, s.name, "fold", g.get("range"), g.get("from"), g.get("to"),
                                  resid_m=g.get("resid_median_m"), images=g.get("images"))
                    if it:
                        out.append(it)
        if sp.diagnose.exists():
            try:
                rv = schemas.read_json(sp.diagnose).get("revisit") or {}
            except Exception:  # noqa: BLE001
                rv = {}
            if rv.get("warn"):
                for b in (rv.get("blocks") or [])[:2]:
                    it = _seg_fix(sp, s.name, "revisit", b.get("b"), other=b.get("a"), off_m=b.get("off_median_m"))
                    if it:
                        out.append(it)
    if project.layout_json.exists():
        try:
            lay = schemas.read_json(project.layout_json).get("sections") or {}
        except Exception:  # noqa: BLE001
            lay = {}
        t_lay = project.layout_json.stat().st_mtime
        names = {s.name for s in project.cfg.sections}
        for n, e in lay.items():
            if n not in names:
                continue                          # a section removed or renamed since the last merge
            sh = ((e or {}).get("seam") or {}).get("shift") or {}
            mo = project.root / "sections" / n / OFFSET_FILE
            if mo.exists() and mo.stat().st_mtime > t_lay:      # manual position saved -> no notice until merge runs again
                continue
            if sh and not sh.get("applied") and "2 cm" not in str(sh.get("reason", "")):
                out.append({"kind": "seam", "section": n, "reason": sh.get("reason")})
    return out


def fix_notices(project) -> list[dict]:
    out = []
    for f in fix_items(project):
        n = f["section"]
        if f["kind"] == "fold":
            t = f"{n}: frames {f['range']} misaligned. Add a checkpoint there."
        elif f["kind"] == "revisit":
            t = f"{n}: frames {f['range']} do not match revisit {f.get('other')}. Add a checkpoint near {f['range']}."
        else:
            t = f"{n}: seam with previous section not auto-aligned. Use 'Adjust position in the building' if needed."
        out.append({"level": "warn", "section": n, "text": t, "fix": f})
    return out


# ---------- manual position (sections/<section>/manual_offset.json, merge applies it before auto alignment) ----------
OFFSET_FILE = "manual_offset.json"
OFFSET_MAX_M = 50.0


def read_offset(sp) -> dict:
    f = sp.root / OFFSET_FILE
    d = schemas.read_json(f) if f.exists() else {}
    return {"dx": float(d.get("dx", 0.0)), "dy": float(d.get("dy", 0.0)), "yaw_deg": float(d.get("yaw_deg", 0.0)),
            "pivot": [float(v) for v in (d.get("pivot") or [0.0, 0.0])[:2]], "exists": f.exists()}


def write_offset(sp, data: dict) -> dict:
    """Save dx, dy, yaw_deg, pivot (kept as given, to 1 mm / 0.001°: the page rounds only what it shows). Other keys
    of an existing file (e.g. a hand-set "scale") are kept, and an unchanged file is not rewritten (its time tells
    the notices whether merge ran since). "changed" in the answer. WorkspaceError if invalid."""
    try:
        dx, dy, yaw = (float(data.get(k, 0.0)) for k in ("dx", "dy", "yaw_deg"))
        piv = [float(v) for v in (data.get("pivot") or [0.0, 0.0])]
    except (TypeError, ValueError, AttributeError):
        raise WorkspaceError("dx, dy, yaw_deg, pivot must be numbers")
    if len(piv) != 2 or not all(np.isfinite([dx, dy, yaw, *piv])):
        raise WorkspaceError("pivot must be [x, y] with finite numbers")
    if abs(dx) > OFFSET_MAX_M or abs(dy) > OFFSET_MAX_M:
        raise WorkspaceError(f"move is limited to {OFFSET_MAX_M:g} m")
    yaw = ((yaw + 180.0) % 360.0) - 180.0
    f = sp.root / OFFSET_FILE
    try:
        old = schemas.read_json(f) if f.exists() else None
    except (OSError, ValueError):
        old = None                                   # damaged: replaced by the values just given
    old = old if isinstance(old, dict) else None
    vals = {"dx": round(dx, 3) + 0.0, "dy": round(dy, 3) + 0.0, "yaw_deg": round(yaw, 3) + 0.0,
            "pivot": [round(v, 3) + 0.0 for v in piv]}
    out = {"version": schemas.VERSION} | (old or {}) | vals
    if old is not None and out == ({"version": schemas.VERSION} | old):
        return vals | {"changed": False}
    sp.root.mkdir(parents=True, exist_ok=True)
    schemas.write_json(f, out)
    return vals | {"changed": True}


# ---------- result PLYs ----------
def result_plys(project) -> list[dict]:
    """Viewable result PLYs: the final one first (project.final_ply(): joint/building.ply when joint applies and is
    current, else merged/building.ply), the merged one next if it is not the final one, then per section the most
    refined file in the latest training folder."""
    out = []
    final = project.final_ply()
    if final.is_file():
        rel = final.relative_to(project.root).as_posix()
        out.append({"id": "final", "label": "Final (whole building)", "path": rel, "final": True})
    if project.building_ply.is_file() and project.building_ply != final:
        out.append({"id": "building", "label": "Merged (all, before joint training)", "path": "merged/building.ply"})
    from . import post
    for s, sp in project.sections():
        runs = post.train_runs(sp)
        for run in reversed(runs):
            for f, lbl in (("finetune/splat_ft.ply", "Refined"), ("splat_repaired.ply", "Holes Filled"), ("splat_clean.ply", "Cleaned"),
                           ("splat_walls.ply", "Wall-Snapped"), ("splat.ply", "Trained")):
                if (run / f).is_file():
                    out.append({"id": f"{s.name}:{run.name}:{f}", "label": f"{s.name} ({lbl})",
                                "path": (run / f).relative_to(project.root).as_posix()})
                    break
            else:
                continue
            break
    return out


def ply_points(project, path_rel: str, n: int = 150_000) -> bytes:
    """PLY -> n points (float32 x,y,z + uint8 r,g,b,pad) binary. Only paths listed by result_plys."""
    allowed = {p["path"] for p in result_plys(project)}
    if path_rel not in allowed:
        raise WorkspaceError("file not in the results list")
    from ..stages.train import read_ply_fields
    f = project.root / path_rel
    names = ["x", "y", "z"]
    d = read_ply_fields(f, names)
    try:
        c = read_ply_fields(f, ["f_dc_0", "f_dc_1", "f_dc_2", "opacity"])
        rgb = np.clip(0.5 + 0.28209479 * np.stack([c["f_dc_0"], c["f_dc_1"], c["f_dc_2"]], 1), 0, 1)
        keep = 1 / (1 + np.exp(-c["opacity"])) > 0.3
    except ValueError:
        try:
            c = read_ply_fields(f, ["red", "green", "blue"])
            rgb = np.stack([c["red"], c["green"], c["blue"]], 1) / 255.0
        except ValueError:
            rgb = np.full((len(d["x"]), 3), 0.8)
        keep = np.ones(len(d["x"]), bool)
    xyz = np.stack([d[k] for k in names], 1)
    idx = np.flatnonzero(keep & np.isfinite(xyz).all(1))
    if len(idx) > n:
        idx = np.random.default_rng(0).choice(idx, n, replace=False)
    pts = xyz[idx].astype("<f4")
    col = np.zeros((len(idx), 4), np.uint8)
    col[:, :3] = (rgb[idx] * 255).astype(np.uint8)
    return len(idx).to_bytes(4, "little") + pts.tobytes() + col.tobytes()


def cameras_xy(sp, n: int = 400) -> list[list[float]]:
    """Registered camera positions (floor plan x, y), thinned if many. [] if there is no model."""
    from .. import scope
    try:
        c = scope.camera_centers(sp)
    except Exception:  # noqa: BLE001
        return []
    if c is None or not len(c):
        return []
    step = max(1, len(c) // n)
    return [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in c[::step]]


# ---------- pre-run check (12-01: pressing Build on a section with interrupted registration silently restarted hours of registration) ----------
# rough time per stage (minutes, min~max). Based on 1100 real-video frames on an RTX 5070 (docs/RESULT_5070_CORRIDOR12.md): extraction 17 min,
# registration 2.5~6.6 h (one 2nd-pass registration about 3 h + fold retries), training Brush 21~24 min / LichtFeld 46~52 min.
STAGE_MINUTES = {"extract": (10, 30), "prior": (0, 1), "poses": (3, 15), "register": (120, 420), "diagnose": (1, 10), "walls": (1, 10),
                 "train": (20, 60), "snap": (1, 5), "cleanup": (1, 5), "repair": (1, 10), "fill": (2, 15),
                 "finetune": (5, 20), "merge": (1, 10), "link": (60, 480), "joint": (20, 60), "qa": (0, 2),
                 "report": (0, 2)}
LONG_STAGES = ("register", "train", "link", "joint")
REF_IMAGES = 1100        # the frame count the times above were measured with
# register.mode external (fast registration): LingBot on a 5090, 1,100 frames 3~5 min (poses) + registration/diagnosis 40 min (12-04 corridor 1, experiments/lingbot/README.md section 4).
# longer on slow GPUs or with long revisit correction
REGISTER_MINUTES_EXTERNAL = (30, 90)


def stage_minutes(project, stage: str, images: int | None = None) -> tuple[float, float]:
    """Rough stage time (minutes). register depends on the registration mode and, with images (the section's frame
    or photo count), scales with it (review 12-17: a 6-photo folder was quoted 2 h~7 h)."""
    if stage == "register" and project.cfg.register.mode in ("external", "self"):
        lo, hi = REGISTER_MINUTES_EXTERNAL
    else:
        lo, hi = STAGE_MINUTES.get(stage, (1, 10))
    if images and stage in ("extract", "register", "diagnose"):
        f = min(3.0, max(0.01, images / REF_IMAGES))
        lo, hi = lo * f, hi * f
    elif images and stage in ("link", "joint"):
        # whole-building stages: images = all sections' frames; measured on ~2 sections of REF_IMAGES (newcomer
        # test 12-19: two clips of 8 s and 6 s were quoted 2.7 h~14 h)
        f = min(3.0, max(0.02, images / (2 * REF_IMAGES)))
        lo, hi = lo * f, hi * f
    return lo, hi


def _section_images(project, sec: str) -> int | None:
    try:
        from ..preflight import section_images
        for s, sp in project.sections():
            if s.name == sec:
                return section_images(s, sp, project.cfg.extract.max_frames, project.root,
                                      int(getattr(project.cfg.extract, "max_photos", 0) or 0))
    except Exception:  # noqa: BLE001  (estimate only)
        return None
    return None


def _fmt_minutes(lo: float, hi: float) -> str:
    def one(m):
        return f"{m / 60:.0f} h" if m >= 90 else f"{m:.0f} min"
    if hi < 5:
        return "a few min"
    return f"{one(lo)}~{one(hi)}" if one(lo) != one(hi) else one(hi)


def run_plan(project, section: str | None = None, until: str | None = None) -> dict:
    """Stages that run when Build is pressed (todo in stages.base.status) and rough time. Unfinished stages with a log (logs/<section>_<stage>.log)
    are marked 'restart from scratch' (registration does not resume). Returns {sections: [{section, stages: [{stage, label, again,
    minutes}], minutes, text}], minutes, long, text}."""
    from ..stages.base import all_stages, status
    names = [s.name for s in all_stages()]
    if until and until not in names:
        raise KeyError(f"unknown stage {until}")
    upto = names[: names.index(until) + 1] if until else names
    by: dict[str, list] = {}
    imgs: dict[str, int | None] = {}
    for sec, stage, state in status(project):
        if state != "todo" or stage not in upto or (section and sec not in (section, "*")):
            continue
        if section and sec == "*":
            continue                              # running a single section skips merge and report (run_all)
        log = project.logs / f"{'project' if sec == '*' else sec}_{stage}.log"
        again = log.is_file() and log.stat().st_size > 0
        if sec not in imgs:
            if sec == "*":
                ns = [_section_images(project, s.name) for s, _ in project.sections()]
                imgs[sec] = sum(ns) if ns and all(ns) else None
            else:
                imgs[sec] = _section_images(project, sec)
        lo, hi = stage_minutes(project, stage, imgs[sec])
        by.setdefault(sec, []).append({"stage": stage, "label": STAGE_KO.get(stage, stage), "again": again,
                                       "minutes": [lo, hi]})
    out, tlo, thi, long_ = [], 0, 0, False
    order = {s.name: i for i, (s, _) in enumerate(project.sections())}      # walking order, as in the layers panel
    for sec, rows in sorted(by.items(), key=lambda kv: order.get(kv[0], len(order))):
        lo, hi = sum(r["minutes"][0] for r in rows), sum(r["minutes"][1] for r in rows)
        tlo, thi = tlo + lo, thi + hi
        parts = []
        for r in rows:
            if r["stage"] in LONG_STAGES or r["again"]:
                parts.append(f"{r['label']} {'restart' if r['again'] else 'full run'} "
                             f"({_fmt_minutes(*r['minutes'])})")
        short = [r["label"] for r in rows if not (r["stage"] in LONG_STAGES or r["again"])]
        if short:
            parts.append(", ".join(short) + " (a few min each)")
        long_ |= any(r["stage"] == "register" for r in rows)
        who = "All" if sec == "*" else sec
        out.append({"section": sec, "stages": rows, "minutes": [lo, hi], "text": f"{who}: " + "; ".join(parts)})
    head = f"About {_fmt_minutes(tlo, thi)}" if out else "Nothing to do (all done)"
    return {"sections": out, "minutes": [tlo, thi], "long": long_,
            "text": "\n".join([o["text"] for o in out] + [head])}
