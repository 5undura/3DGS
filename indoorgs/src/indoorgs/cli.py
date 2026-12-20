"""indoorgs init / check / status / run"""
from __future__ import annotations

import argparse
import errno
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

from . import __version__
from . import config as config_mod
from .project import Project
from .stages.base import all_stages, run_all, status
from .colmap import runner
from .trainers import REGISTRY

COLMAP_WANT = "4.2.1"   # version verified for the pose_priors schema and pose_prior_mapper options
BRUSH_WANT = "0.3.0"    # version whose --help option names are used (trainers/brush.py)
MIN_PHOTOS = 30         # check: fewer photos in a photo folder -> warning (P17-7)


def shell_path(p) -> str:
    """A path as it can be pasted into a command line: in double quotes when it has spaces or shell characters."""
    s = str(p)
    return f'"{s}"' if any(c in s for c in " &()';") else s


STAGE_HELP = {      # one line per stage for `run --help` (order = run order)
    "extract": "pick sharp frames from the video (or import the photo folder)",
    "prior": "camera position hints from the floor plan + route (only with floorplan/plan.json)",
    "poses": "fast camera poses with LingBot (register.mode: external only)",
    "register": "COLMAP: find where every frame was taken",
    "diagnose": "drop frames with bad camera poses",
    "walls": "fit wall / floor / ceiling planes",
    "train": "train the splats (Brush or LichtFeld)",
    "snap": "pull splats onto the fitted walls (walls.snap)",
    "cleanup": "remove floaters after training",
    "repair": "fill holes on the fitted planes",
    "fill": "fill gaps behind walls with a backdrop layer",
    "finetune": "short retraining after the post-processing steps",
    "merge": "place all sections into merged/building.ply",
    "link": "align sections on shared COLMAP points (2+ sections)",
    "joint": "train the whole building at once (2+ sections)",
    "qa": "quality checks on the final PLY -> qa.json",
    "report": "report.html",
}

EXIT_CODES = """exit codes:
  0    ok
  1    a stage failed, or `check` found problems
  2    usage or settings error (bad option, project.yaml error, missing input or tool: nothing was run)
  3    not enough free disk (run --no-disk-check to try anyway)
  130  stopped with Ctrl+C"""


def missing_tool_hint(name: str, platform: str = sys.platform, machine: str | None = None) -> str:
    """What init says for a required tool it did not find: get-tools only where a pinned release exists (and the
    machine is x86-64, which is all get-tools downloads)."""
    import platform as _platform
    from . import get_tools
    arch = (machine if machine is not None else _platform.machine()).lower()
    if arch in ("", "amd64", "x86_64", "x64") and any(r.tool == name for r in get_tools.releases_for(platform)):
        return f"required: run `indoorgs get-tools`, then init again; or install it yourself and set tools: {name}"
    note = get_tools.NOTES.get("win32" if platform == "win32" else "linux" if platform.startswith("linux") else platform, "")
    return (f"required: install it yourself and set tools: {name}" + (f"; {note}" if note else ""))


def colmap_version(exe: str) -> tuple[str, bool]:
    """(version, has pose_prior_mapper). First line of `colmap help`: 'COLMAP 4.2.1 (Commit ...)'.
    Verified on PC (11-29): Windows COLMAP.bat help shows "4.2.1" and pose_prior_mapper"""
    r = runner.run([exe, "help"], timeout=60)
    m = re.search(r"COLMAP\s+(\d+\.\d+(?:\.\d+)?)", r.text)
    return (m.group(1) if m else ""), ("pose_prior_mapper" in r.text)

TEMPLATE = """\
# IndoorGS project settings. Format: CONTRACT_EN.md, docs/SETTINGS.md
tools:
  colmap: null               # path to COLMAP 4.2.1 (COLMAP.bat on Windows, colmap on Linux)
  brush: null                # path to Brush 0.3.0 (brush_app.exe / brush_app)
  lichtfeld: null            # optional (GPL, separate program). Enables train.trainer: lichtfeld
gpu_profile: auto            # auto (nvidia-smi) / 4gb / 6gb / 8gb / 12gb / 16gb / 24gb / 32gb
sections:
  - name: section1           # letters, digits, _ and - (folder name)
    video: videos/1.mp4      # replace: a video, or `images: <photo folder>` instead (docs/QUICKSTART.md)
extract: {min_diff: 4, sharp_ratio: 0.8, max_frames: 1100}   # video frame picking; max_frames: limit (0 = none). Photo folders: extract.max_photos (0 = all)
register: {matcher: sequential, mapper: incremental}   # a floor plan + route, if you add one, also guides registration
train: {trainer: brush, preset: default}
fill: {holes_only: true}
"""


EXHAUSTIVE_MAX = 300     # photo folders up to this many photos: exhaustive matching (pairs grow with n^2)


def photo_matcher_note(inputs: list[tuple[str, Path]]) -> tuple[str, str] | None:
    """init with photo folders only (P19): photos have no walking order, so sequential matching (20 neighbours by
    file name) misses pairs. Up to EXHAUSTIVE_MAX photos per folder -> exhaustive; larger -> keep sequential and say
    how to switch. None when a video is among the inputs (videos are in order)."""
    if not inputs or any(k != "images" for k, _ in inputs):
        return None
    from .stages.extract import list_photos
    try:
        n = max(len(list_photos(src)) for _, src in inputs)
    except (OSError, ValueError):
        return None
    if n == 0:                                   # nothing to match: init stops on an empty folder anyway
        return None
    if n <= EXHAUSTIVE_MAX:
        return "exhaustive", (f"register.matcher: exhaustive (photo folder, {n} photos: every pair is matched, "
                              "so file order does not matter)")
    return "sequential", (f"register.matcher: sequential ({n} photos; exhaustive is slow above {EXHAUSTIVE_MAX}). "
                          "If the photos are not named in walking order, set register: {matcher: exhaustive}")


def input_problems(kind: str, src: Path, others=()) -> tuple[list[str], list[str]]:
    """(errors, warnings) for a section input, in words a first-time user can act on (review 12-17: init accepted a
    missing path or an iPhone folder of .HEIC files silently). Errors make the input unusable (init stops)."""
    if not src.exists():
        return [f"{src} does not exist"], []
    if kind == "video":
        if src.is_dir():
            return [f"{src} is a folder: use --images for a photo folder"], []
        from .videoprobe import NOT_A_VIDEO, frame_count
        return [], ([] if frame_count(src) else [f"{src}: {NOT_A_VIDEO}"])
    if not src.is_dir():
        return [f"{src} is a file: use --video for a video, --images for a folder of photos"], []
    from .stages.extract import list_photos, unused_photos
    try:
        if list_photos(src):
            return [], unused_photos(src, exclude=others)
    except (OSError, ValueError):
        pass
    heic = [f for f in src.iterdir() if f.suffix.lower() in (".heic", ".heif") and not f.name.startswith(".")]
    if heic:
        return [f"{src}: {len(heic)} .heic photos and no JPG/PNG; convert them to JPG first"], []
    other = unused_photos(src, exclude=others)
    if other and not other[0].startswith("photos in sub-folders"):
        return [f"{src}: no JPG/PNG photos; " + other[0]], []
    if any(d.is_dir() for d in src.iterdir()):
        return [f"{src}: no photos directly in the folder (they are in sub-folders?); point --images at that "
                "folder"], []
    return [f"{src}: no JPG/PNG photos"], []


def input_warnings(kind: str, src: Path, others=()) -> list[str]:
    """Errors and warnings of input_problems in one list."""
    err, warn = input_problems(kind, src, others)
    return err + warn


TOOL_LINE = re.compile(r"^([ \t]+)(colmap|brush|lichtfeld):[ \t]*(?:null|~|''|\"\")?([ \t]*#[^\r\n]*)?(\r?\n)?$")


def fill_empty_tools(text: str, found: dict) -> tuple[str, list[str]]:
    """Existing project.yaml: set only the empty (null) colmap / brush / lichtfeld lines under the top-level tools:
    block to the found paths. Every other line, and any tool path already set, is kept byte for byte."""
    from .tools_detect import yaml_path
    lines = text.splitlines(keepends=True)
    in_tools, filled = False, []
    for i, ln in enumerate(lines):
        body = ln.rstrip("\r\n")
        if re.fullmatch(r"tools:[ \t]*(#.*)?", body):
            in_tools = True
            continue
        if not in_tools or not body.strip() or body.lstrip().startswith("#"):
            continue
        if body[0] not in " \t":            # next top-level key: the tools block ended
            in_tools = False
            continue
        m = TOOL_LINE.match(ln)
        if m and found.get(m.group(2)) and m.group(2) not in filled:
            lines[i] = (f"{m.group(1)}{m.group(2)}: {yaml_path(found[m.group(2)])}"
                        + (f"  {m.group(3).strip()}" if m.group(3) else "") + (m.group(4) or ""))
            filled.append(m.group(2))
    return "".join(lines), filled


def cmd_init(a) -> int:
    root = Path(a.folder)
    cfg = root / "project.yaml"
    if cfg.exists():                  # run again after get-tools: fill only the tool paths that are still empty
        from . import tools_detect as td
        found = td.best(td.find_tools(getattr(a, "search", None) or []))
        with open(cfg, encoding="utf-8", newline="") as f:
            old = f.read()
        text, filled = fill_empty_tools(old, found)
        if not filled:
            print(f"already exists: {cfg} (no empty tool path could be filled; nothing changed)")
            return 1
        with open(cfg, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        for name in filled:
            print(f"{name:9}: found {found[name]} (was empty, now set)")
        if getattr(a, "images", None) or getattr(a, "video", None):
            print("note: --images / --video are ignored for an existing project; edit sections: in project.yaml")
        print(f"updated: {cfg}  -> run `indoorgs check {shell_path(root)}`")
        return 0
    inputs = [("images", Path(x)) for x in (getattr(a, "images", None) or [])] + \
              [("video", Path(x)) for x in (getattr(a, "video", None) or [])]
    errors, warnings = [], {}
    for kind, src in inputs:              # unusable inputs stop init before anything is created
        err, warnings[(kind, src)] = input_problems(kind, src, [x for k2, x in inputs if k2 == "images" and x != src])
        errors += err
    if errors:
        for e in errors:
            print("error:", e, file=sys.stderr)
        print(f"nothing was created. Fix the path{'s' if len(errors) > 1 else ''} above and run init again.",
              file=sys.stderr)
        return 2
    for d in ("floorplan", "sections", "merged", "logs"):
        (root / d).mkdir(parents=True, exist_ok=True)
    from . import tools_detect as td   # tool auto-detection (PATH, C:/tools, --search folders)
    found = td.best(td.find_tools(getattr(a, "search", None) or []))
    text = TEMPLATE
    if inputs:
        names: set[str] = set()
        lines = []
        for k, (kind, src) in enumerate(inputs, 1):
            raw = src.stem if kind == "video" else src.name
            base = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_-]+", "_", raw)).strip("_")
            if not base or not raw.isascii():     # 거실 / 방 1 -> photos1 (review 12-17: became "section", "1")
                base = f"{'photos' if kind == 'images' else 'video'}{k}"
            name, i = base, 2
            while name.casefold() in names:     # sections/A and sections/a are one folder on Windows
                name, i = f"{base}_{i}", i + 1
            names.add(name.casefold())
            if name != raw:
                print(f"section {name}: {src}")
            for w in warnings[(kind, src)]:
                print("warning:", w)
            lines.append(f"  - name: {name}\n    {kind}: {td.yaml_path(src.resolve().as_posix())}\n")
        text = re.sub(r"(?ms)^sections:\n.*?(?=^\S)", "sections:\n" + "".join(lines), text)
        note = photo_matcher_note(inputs)
        if note:
            matcher, msg = note
            if matcher != "sequential":
                text = text.replace("register: {matcher: sequential,", f"register: {{matcher: {matcher},")
            print(msg)
    for name in ("colmap", "brush", "lichtfeld"):
        if found[name]:
            text = td.set_tool_line(text, name, found[name])
        why = "optional" if name == "lichtfeld" else missing_tool_hint(name)
        print(f"{name:9}: {'found ' + found[name] if found[name] else f'not found ({why})'}")
    from . import lingbot as lb       # LingBot-Map 2.0 (optional, non-commercial) and 1.0 (Apache-2.0): C:/3DGS/lingbot, C:/tools/lingbot, ~/lingbot etc. + --search
    for ver in (1, 2):                # 1.0 first: add_to_yaml inserts right after lichtfeld, so 2.0 ends up above it
        lbf = lb.discover(getattr(a, "search", None) or [], version=ver)
        text = lb.add_to_yaml(text, lbf)
        if any(lbf.values()):
            print(f"LingBot  : found {ver}.0 {', '.join(f'{k}={v}' for k, v in lbf.items() if v)} "
                  f"({lb.license_of(ver)}, register.mode: external only)")
    cfg.write_text(text, encoding="utf-8")
    from . import trust               # made here by this user: the GUI need not ask about these tool paths (P18-2)
    trust.mark_quiet(root)
    print(f"created: {cfg}  -> " + ("check tool paths" if inputs else "edit tool paths and sections (or use "
                                     "--images / --video)") + f", then run `indoorgs check {shell_path(root)}`")
    return 0


def project_trusted(p: Project) -> bool:
    """Whether this user confirmed the program paths project.yaml names (trust.py; also true when it names none)."""
    from . import trust
    return trust.is_trusted(p.root, p.cfg)


def show_programs(p: Project, out=print) -> dict[str, str]:
    """List the program paths a project names (and the ones that came inside it). Returns shipped_programs."""
    from . import trust
    out("this project names programs IndoorGS would run (project.yaml), not yet confirmed on this PC:")
    for k, v in trust.program_paths(p.cfg, p.root).items():
        out(f"  {k}: {v}")
    shipped = trust.shipped_programs(p.cfg, p.root)
    for why in shipped.values():
        out(f"  WARNING: {why}: this program is inside the project folder you received (or on another PC); "
            "whoever made the folder chose what it does")
    return shipped


def _yes(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _interactive() -> bool:
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def confirm_trust(p: Project, a, ask: bool = True) -> bool:
    """Trust gate for commands that run the project's programs. Trusted already -> True. Else list the paths;
    --trust marks them; on a terminal (ask) a y/N, plus a second y/N for programs inside the project folder; without a
    terminal: False (the caller refuses)."""
    if project_trusted(p):
        return True
    from . import trust
    shipped = show_programs(p)
    if getattr(a, "trust", False):
        trust.mark(p.root, p.cfg)
        print("trusted: these paths are now confirmed for this folder on this PC (changing one asks again)")
        return True
    if not (ask and _interactive()):
        return False
    if not _yes("Trust these programs for this folder on this PC? [y/N] "):
        return False
    if shipped and not _yes("Some of them are inside the project folder you received. Run them anyway? [y/N] "):
        return False
    trust.mark(p.root, p.cfg)
    return True


def cmd_check(a) -> int:
    p = Project(a.folder)
    problems: list[str] = []
    for w in p.warnings():
        print("warning:", w)
    t = p.cfg.tools
    # a project received from someone else names the programs: none of them runs until the user trusts it
    trusted = confirm_trust(p, a, ask=False)
    if not trusted:
        print(f"  -> programs were not run (files only). Check the paths above, then `indoorgs check "
              f"{shell_path(a.folder)} --trust` to confirm them and check their versions")
    not_run = "found (not run: project not trusted)"
    has_colmap = bool(t.colmap and Path(t.colmap).exists())
    extra = ""
    if has_colmap and not trusted:
        extra = f" {not_run}"
    elif has_colmap:
        ver, ppm = colmap_version(t.colmap)
        extra = f" version {ver or '?'}"
        if not ver and not ppm:
            extra += " (did not answer `help`: is this the COLMAP program?)"
        if ver and ver != COLMAP_WANT:
            extra += f" (verified version is {COLMAP_WANT}; pose_priors format may differ)"
        if not ppm:
            extra += " / pose_prior_mapper not found (floor plan position priors fall back to mapper)"
    unset = "(not set: add the path under tools: in project.yaml)"
    print(f"COLMAP   : {'ok' if has_colmap else 'missing'}  {t.colmap or unset}{extra}")
    if not has_colmap:
        problems.append("COLMAP missing")
    for name, ad in REGISTRY.items():
        exe = getattr(t, name)
        if not trusted and exe and Path(exe).exists():
            from .trainers.base import TrainerInfo
            info = TrainerInfo(True, message=not_run)
        else:
            info = ad.detect(exe)
        mark = "ok" if info.found and not info.missing_options else ("missing options" if info.found else "missing")
        ver = f" (version {info.version})" if info.version else ""
        if name == "brush" and info.found and info.version and info.version != BRUSH_WANT:
            ver += f" (verified version is {BRUSH_WANT}; option names may differ)"
        path = getattr(t, name)
        used_here = name == p.cfg.train.trainer
        if not path and not used_here:
            print(f"{name:9}: optional, not set")
            continue
        print(f"{name:9}: {mark}{ver}  {path or unset}" + (f"  {info.message}" if path else ""))
        if used_here and mark != "ok":
            problems.append(f"{name} (train.trainer) {mark}")
    if p.cfg.train.preset not in REGISTRY[p.cfg.train.trainer].presets():
        print(f"unknown preset: {p.cfg.train.preset} (available: {list(REGISTRY[p.cfg.train.trainer].presets())})")
        problems.append("unknown train.preset")
    for sec, _ in p.sections():
        if getattr(sec, "import_model", None):
            print(f"import {sec.name:11}: {sec.import_model} (registration imported, no video needed)")
            continue
        if getattr(sec, "images", None):
            from .stages.extract import list_photos
            n = len(list_photos(Path(sec.images))) if Path(sec.images).is_dir() else 0
            if not n:
                problems.append(f"photos of {sec.name}")
            print(f"photos {sec.name:11}: {f'{n} photos' if n else 'missing or empty'}  {sec.images}")
            if Path(sec.images).is_dir():
                from .stages.extract import unused_photos
                others = [Path(o.images) for o in p.cfg.sections if getattr(o, "images", None) and o.name != sec.name]
                for m in unused_photos(Path(sec.images), exclude=others):
                    print(f"  warning: {m}")
            if 0 < n < MIN_PHOTOS:
                print(f"  warning: only {n} photos; a room usually needs {MIN_PHOTOS}+ overlapping photos to register "
                      "(docs/CAPTURE.md)")
            continue
        ok = bool(sec.video) and Path(sec.video).is_file()
        why = "a folder (photo folders go under images:)" if sec.video and Path(sec.video).is_dir() else "missing"
        if ok:
            from .videoprobe import NOT_A_VIDEO, frame_count
            if not frame_count(sec.video):           # opened once here; e.g. a renamed non-video .mp4
                ok, why = False, NOT_A_VIDEO
        if not ok:
            problems.append(f"video of {sec.name}")
        print(f"video {sec.name:12}: {'ok' if ok else why}  {sec.video}")
    bad_plan = p.plan_problem()
    if bad_plan:
        problems.append("plan.json")
    print(f"space (plan.json): {bad_plan or ('ok' if p.has_space else 'missing (space features off)')}")
    from . import gpu
    vram = gpu.detect_vram_gb()
    used = gpu.resolve(p.cfg.gpu_profile, vram_gb=vram)
    jb, jused = gpu.joint_budget(p.cfg.gpu_profile)
    from . import legacy
    src = legacy.env_var("VRAM_GB") or "nvidia-smi"
    print(f"GPU      : {f'{vram} GB ({src})' if vram else 'not detected (nvidia-smi missing)'}, "
          f"gpu_profile {p.cfg.gpu_profile}: section cap {gpu.PROFILES[used]['section']:,} ({used}), "
          f"joint budget {jb:,} splats ({jused}" + (", detected GPU wins" if jused != used else "") + ")")
    if vram and vram < 8:
        w = gpu.max_width(used)
        print(f"warning  : {vram} GB GPU: profile {used} ({gpu.PROFILES[used]['section']:,} splats"
              + (f", {w} px" if w else "") + ") is below the 8 GB measurement and untested on real hardware. If "
              "training runs out of memory, lower train.extra_args --max-splats / --max-resolution (LichtFeld "
              "--max-cap / --max-width) or set gpu_profile: 4gb")
    if not vram:
        print("warning  : GPU memory unknown (nvidia-smi not found): splat budgets assume 8 GB. Set gpu_profile in "
              "project.yaml or INDOORGS_VRAM_GB if your GPU has more")
    if check_lingbot(p, run_probe=trusted):
        problems.append("LingBot (register.mode: external)")
    outside = outside_inputs(p)
    if outside:
        print("warning  : inputs outside the project folder (read from there; check you expect them):")
        for line in outside:
            print(f"  {line}")
    from . import tools_detect as td
    conf = {n: getattr(t, n) for n in td.TOOL_FILES}
    roots = (getattr(a, "search", None) or []) + td.roots_from_config(conf.values())
    for n, others in td.other_candidates(td.find_tools(roots), conf).items():
        for o in others:
            print(f"other detected candidate {n:9}: {o}")
    if getattr(a, "verify", False):
        from . import pins
        for n in ("colmap", "brush"):
            state, line = pins.verify(n, getattr(t, n))
            print(("verify   : " if state == "pinned" else "warning  : ") + line)
    print(f"\n{len(problems)} problem(s): {', '.join(problems)}" if problems else
          "\nall required items ok" if trusted else
          "\nall required files found (programs not run: project not trusted on this PC; see above)")
    return 1 if problems else 0


def outside_inputs(p: Project) -> list[str]:
    """Inputs the project reads from outside its folder (sections[].video / images / import_model, the PLYs named in
    merged/layout.json, register.external_poses outputs): a received folder can point anywhere (info only)."""
    root = p.root.resolve()
    out = []

    def note(what: str, v) -> None:
        if not v or not str(v).strip():
            return
        f = Path(str(v))
        f = f if f.is_absolute() else p.root / f
        try:
            f.resolve().relative_to(root)
        except ValueError:
            out.append(f"{what}: {v}")
        except OSError:
            pass
    for sec in p.cfg.sections:
        for k in ("video", "images", "import_model"):
            v = getattr(sec, k, None)
            note(f"sections[{sec.name}].{k}", str(v).replace("{section}", sec.name) if v else v)
    lay = p.root / "merged" / "layout.json"
    try:
        d = json.loads(lay.read_text(encoding="utf-8")) if lay.is_file() else {}
    except (OSError, ValueError):
        d = {}
    secs = d.get("sections") if isinstance(d, dict) else None
    items = secs.items() if isinstance(secs, dict) else enumerate(secs) if isinstance(secs, list) else \
        d.items() if isinstance(d, dict) else []            # layout_v4: one table per section at the top level
    for k, v in items:
        if isinstance(v, dict):
            note(f"merged/layout.json {v.get('name', k)}.ply", v.get("ply"))
    from .colmap.external_poses import LINGBOT_MANIFEST
    ext = getattr(p.cfg.register, "external_poses", None)
    for sec in p.cfg.sections:
        d = Path(ext.replace("{section}", sec.name)) if isinstance(ext, str) and ext.strip() else \
            Path("sections") / sec.name / "external"
        if ext:
            note(f"register.external_poses ({sec.name})", d)
        d = d if d.is_absolute() else p.root / d
        try:
            man = json.loads((d / LINGBOT_MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        files = man.get("completed_outputs") if isinstance(man, dict) else None
        for fn in files if isinstance(files, list) else []:
            if isinstance(fn, str):
                note(f"{sec.name} external poses completed_outputs", d / fn)
    return out


def check_lingbot(p: Project, out=print, run_probe: bool = True) -> int:
    """LingBot-Map check lines (the version the poses stage would run, lingbot.select). Returns problem count
    (counted only if register.mode is external and the poses stage must run LingBot)."""
    from . import lingbot as lb
    from .stages.base import StageContext
    from .stages.poses import Poses
    needed = p.cfg.register.mode == "external" and any(
        Poses().applies(StageContext(p, s, sp, lambda m: None)) for s, sp in p.sections())
    c = lb.check(p.cfg.tools, run_probe=run_probe, base=p.root)
    if not c["configured"] and not needed:
        out(f"LingBot  : not configured (optional: fast registration, register.mode external; LingBot-Map 2.0 "
            f"{lb.LICENSE}, or 1.0 {lb.license_of(1)})")
        return 0
    ver = c.get("version", 2)
    note = ("research/testing only, no commercial use of results" if ver == 2 else
            "commercial use allowed under Apache-2.0 terms, see docs/LINGBOT_V1.md")
    out(f"LingBot  : {c['summary']}  [{c['license']}: {note}]")
    if c["configured"]:
        out(f"  version : {ver}.0 will be used (tools.lingbot_version: {c.get('setting', 'auto')})"
            + (f"; {c['fallback']}" if c.get("fallback") else ""))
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
    from .stages.base import stale_results
    stale = stale_results(p, rows)
    for k in stale:
        table[k] = "stale"
    from .runlog import failed_stages
    fails = [f for f in failed_stages(p, names) if table.get((f.section, f.stage)) == "todo"]
    for f in fails:
        table[(f.section, f.stage)] = "failed"
    mark = {"done": "done", "todo": "todo", "stale": "done*", "failed": "FAILED"}
    # stages that apply somewhere (all-skipped columns hidden: off in project.yaml or not applicable to this data)
    sec_rows = [x for x in secs if x != "*"]
    cols = [n for n in names if any(table.get((x, n)) in mark for x in sec_rows)]
    w = max([len(x) for x in sec_rows] + [7]) + 2
    if sec_rows and cols:
        print("section".ljust(w) + "".join(n.ljust(max(len(n), 4) + 2) for n in cols))
        for x in sec_rows:
            print(x.ljust(w) + "".join(mark.get(table.get((x, n), ""), "-").ljust(max(len(n), 4) + 2) for n in cols))
    if "*" in secs:
        parts = [f"{n} {mark[table[('*', n)]]}" for n in names if table.get(("*", n)) in mark]
        if parts:
            print("building".ljust(w) + ", ".join(parts))
    skipped = [n for n in names if n not in cols and not table.get(("*", n)) in mark]
    print("(todo = will run, - = not for this section" + ("; done* = settings changed since" if stale else "")
          + ("; FAILED = failed on its last run" if fails else "")
          + (f"; off or not needed here: {', '.join(skipped)}" if skipped else "") + ")")
    folder = shell_path(a.folder)
    for f in fails:
        where = "building" if f.section == "*" else f.section
        print(f"failed {f.stage} ({where}): {f.reason or 'no reason given'}")
        print(f"  log: {f.log}")
    if fails:
        print(f"next: read the log above and fix the cause (docs/TROUBLESHOOTING.md), then `indoorgs run {folder}` "
              "continues from the failed stage")
    for (sec, st), why in stale.items():
        print(f"done* {st}{'' if sec == '*' else ' ' + sec}: {why}")
    first: dict[str, str] = {}                         # --rerun redoes the later stages too: the earliest is enough
    for (sec, st) in sorted(stale, key=lambda k: names.index(k[1])):
        first.setdefault(sec, st)
    for sec, st in first.items():
        if sec == "*":
            print(f"  to redo: indoorgs run {folder} --rerun {st}   (also redoes the later building stages)")
        else:
            print(f"  to redo: indoorgs run {folder} --section {sec} --rerun {st}   (also redoes its later stages; "
                  f"then indoorgs run {folder} to rebuild the building)")
    for line in qa_status_lines(p):
        print(line)
    return 0


def qa_status_lines(p: Project) -> list[str]:
    """Last lines of `indoorgs status`: one-line qa verdict (same freshness rule as the qa stage), the failed checks
    in plain words with their fix, and where the report is."""
    from .stages.qa import QA_OLD_VERSION, gate_info, qa_state
    folder = shell_path(p.root)
    q = qa_state(p)
    st, rec = q["state"], q["rec"]
    out = []
    if st == "off":
        out.append("qa: off (project.yaml qa.enabled: false)")
    elif st == "none":
        out.append("qa: not run yet (it runs at the end of `indoorgs run`)")
    elif st == "stale" and q.get("legacy"):
        out.append(f"qa: {QA_OLD_VERSION} - run `indoorgs run {folder}`")
    elif st == "stale":
        out.append(f"qa: out of date (the final PLY, its inputs or the qa settings changed since) - run "
                   f"`indoorgs run {folder}` to re-check")
    else:
        note = _qa_note(p)
        out.append("qa: " + (note.removeprefix(" - qa: ") if note else f"all {len(rec.get('gates') or {})} checks passed"))
        info = gate_info(p, rec, folder)
        for k in q["failed"]:
            i = info.get(k) or {}
            out.append(f"  failed: {i.get('title', k)} ({k}): {i.get('value', '-')}, needs {i.get('limit', '-')}. "
                       f"{i.get('hint', '')}")
    if p.report.exists():
        out.append(f"report: {p.report}")
    return out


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

    clock = re.compile(r"^\[\d\d:\d\d:\d\d\] ")   # file_logger's time of day: the log file keeps it

    def echo(line: str):
        if pat.search(line):
            n[0] += 1
        el = int(time.time() - t0)
        out(f"[{min(n[0], total) if total else n[0]}/{total} +{el // 3600:02d}:{el % 3600 // 60:02d}:{el % 60:02d}] "
            f"{clock.sub('', line)}")
    return echo


def _check_run_args(p: Project, a) -> None:
    """Typos in --until / --section fail early with the valid names (12-17 review: '--until trian' gave
    "'trian' is not in list", an unknown --section ran nothing and said ok)."""
    names = [s.name for s in all_stages()]
    for opt, v in (("--until", a.until), ("--rerun", getattr(a, "rerun", None))):
        if v and v not in names:
            raise ValueError(f"{opt} {v}: unknown stage (available: {', '.join(names)})")
    if a.section:
        secs = [sec.name for sec, _ in p.sections()]
        if a.section not in secs:
            raise ValueError(f"--section {a.section}: no such section in project.yaml (sections: {', '.join(secs)})")


def _qa_note(p: Project, since: float = 0.0) -> str:
    """', qa: N gates failed (...), M warnings -> qa.json' when the stages ran but qa found problems (P19 review: qa
    ok false while run printed only 'result: ok'). Empty when qa did not run or everything passed."""
    ply = p.final_ply()
    try:
        qt = p.qa_json.stat().st_mtime
        if qt < ply.stat().st_mtime or qt < since:     # qa older than the final PLY or than this run: not this result
            return ""
        q = json.loads(p.qa_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    bad = [k for k, v in (q.get("gates") or {}).items() if not v]
    nw = len(q.get("warnings") or [])
    if not bad and not nw:
        return ""
    parts = (([f"{len(bad)} gate{'s' if len(bad) > 1 else ''} failed ({', '.join(bad)})"] if bad else [])
             + ([f"{nw} warning{'s' if nw > 1 else ''}"] if nw else []))
    return f" - qa: {', '.join(parts)} -> {p.qa_json}"


def cmd_run(a) -> int:
    p = Project(a.folder)
    _check_run_args(p, a)
    for w in p.warnings():
        print("warning:", w)
    if not confirm_trust(p, a):
        print(f"not run: this project's program paths are not confirmed on this PC. Check them above, then "
              f"`indoorgs run {shell_path(a.folder)} --trust` (or run it from a terminal to answer y/N)", file=sys.stderr)
        return 2
    bad_plan = p.plan_problem()       # e.g. a plan.json 0.2.0 accepted: say so once instead of failing at prior
    if bad_plan:
        print(f"cannot run: {bad_plan}", file=sys.stderr)
        print(f"  then `indoorgs check {shell_path(a.folder)}`", file=sys.stderr)
        return 2
    todo = _todo(p, a.section, a.until)
    rerun = getattr(a, "rerun", None)
    if rerun:
        # a rerun redoes that stage and everything after it: check their tools before anything is moved aside, and
        # count them for the [k/n] progress (review 12-19: "[1/0 ...]", and results moved aside before a missing
        # COLMAP was noticed)
        names = [st.name for st in all_stages()]
        later = names[names.index(rerun): (names.index(a.until) + 1) if a.until else None]
        todo = [(sec, st) for sec, st, state in status(p) if st in later and state in ("todo", "done")
                and (not a.section or sec == a.section)]
    if a.until:                       # --until a stage that is off: say so instead of silently doing less
        states = [state for sec, st, state in status(p) if st == a.until and (not a.section or sec in (a.section, "*"))]
        if states and all(x == "skip" for x in states):
            print(f"note: {a.until} is off for this project (or not needed for its data); "
                  f"the stages before it run, {a.until} itself does not")
    print(f"stages to run ({len(todo)}): " + (", ".join(f"{s}/{st}" for s, st in todo) or "none"))
    stages = {st for _, st in todo} | ({rerun} if rerun else set())
    miss = missing_tools(p, stages)
    bad_in = missing_inputs(p, todo)
    if not miss:                      # a found trainer of another version (what `check` calls missing options)
        miss = trainer_problems(p, stages)
    if miss or bad_in:
        print("cannot run: " + "; ".join(bad_in + miss))
        if bad_in:
            print("  -> fix the video / photo folder path under sections: in project.yaml")
        if miss:
            print("  -> install it (docs/QUICKSTART.md) and set the path under tools: in project.yaml")
        hint = colmap_free_hint(miss, todo, shell_path(a.folder))
        if hint:
            print("  -> " + hint)
        print(f"  then `indoorgs check {shell_path(a.folder)}`")
        return 2
    if getattr(a, "rerun", None) is None:
        from . import preflight
        est = preflight.estimate(p, todo)
        preflight.report(est, forced=getattr(a, "no_disk_check", False))
        if not est.disk_ok and not getattr(a, "no_disk_check", False):
            return 3
    t_run = time.time()
    ok = run_all(p, only_section=a.section, until=a.until, echo=progress_echo(len(todo)), rerun=getattr(a, "rerun", None))
    print()
    cmd_status(a)
    print("result:", ("ok" if ok else failed_summary(p, since=t_run - 1)) + _qa_note(p, since=t_run))
    final = p.final_ply()        # one section: merged/building.ply (link/joint run only with 2+ sections)
    if final.exists():
        print("final PLY:", final)
    return 0 if ok else 1


def failed_summary(p: Project, since: float) -> str:
    """'FAILED at register (s1); log: <path>' for the stages this run failed ('FAILED (see logs/)' if none found)."""
    from .runlog import failed_stages
    fails = []
    for f in failed_stages(p, [st.name for st in all_stages()]):
        try:
            if f.log.stat().st_mtime >= since:
                fails.append(f)
        except OSError:
            pass
    if not fails:
        return f"FAILED (see {p.logs})"
    fails.reverse()                   # oldest first: the first failure is usually the cause
    where = ", ".join(f"{f.stage} ({'building' if f.section == '*' else f.section})" for f in fails)
    return f"FAILED at {where}; log: {fails[0].log}"


def missing_inputs(p: Project, todo: list[tuple[str, str]]) -> list[str]:
    """Videos / photo folders missing for sections whose extract is about to run (checked before any work starts)."""
    out = []
    secs = {sec.name: sec for sec, _ in p.sections()}
    for name, st in todo:
        sec = secs.get(name)
        if st != "extract" or sec is None or getattr(sec, "import_model", None):
            continue
        if getattr(sec, "images", None):
            if not Path(sec.images).is_dir():
                out.append(f"photo folder of {name} not found ({sec.images})")
        elif not (sec.video and Path(sec.video).is_file()):
            out.append(f"video of {name} not found ({sec.video or 'video: not set'})")
    return out


def trainer_problems(p: Project, stages: set[str]) -> list[str]:
    """The trainer is there but would refuse to train (other version: options missing from --help; unknown preset).
    Same test as `check` and the train stage; asks the program only when train / finetune is about to run."""
    if not stages & {"train", "finetune"}:
        return []
    tr = p.cfg.train.trainer
    exe = getattr(p.cfg.tools, tr, None)
    if not (exe and Path(exe).exists()):
        return []                      # reported by missing_tools
    info = REGISTRY[tr].detect(exe)
    if not info.found:
        return [info.message]
    if info.missing_options:
        return [f"{tr} at {exe} lacks options {', '.join(info.missing_options)} (another version? `check` shows it)"]
    if p.cfg.train.preset not in REGISTRY[tr].presets():
        return [f"unknown train.preset {p.cfg.train.preset} (available: {', '.join(REGISTRY[tr].presets())})"]
    return []


COLMAP_STAGES = {"register", "link"}
TRAIN_STAGES = {"train", "finetune", "joint"}
NO_COLMAP_STAGES = ("extract", "prior", "poses")     # the stages before register (all_stages order)


def colmap_free_hint(miss: list[str], todo: list[tuple[str, str]], folder: str) -> str:
    """When COLMAP is what is missing and frame extraction is still to do: say that it can run without COLMAP."""
    if not any(m.startswith("COLMAP not found") for m in miss) or not any(st == "extract" for _, st in todo):
        return ""
    return (f"the stages before register ({', '.join(NO_COLMAP_STAGES)}) do not need COLMAP: "
            f"`indoorgs run {folder} --until extract` extracts the frames now")


def missing_tools(p: Project, stages: set[str]) -> list[str]:
    """Tools the stages about to run need but project.yaml does not point to (checked before any work starts)."""
    t, out = p.cfg.tools, []
    if stages & COLMAP_STAGES and not (t.colmap and Path(t.colmap).exists()):
        out.append(f"COLMAP not found ({t.colmap or 'tools.colmap not set'})")
    tr = p.cfg.train.trainer
    if stages & TRAIN_STAGES and not (getattr(t, tr, None) and Path(getattr(t, tr)).exists()):
        out.append(f"{tr} not found ({getattr(t, tr, None) or f'tools.{tr} not set'})")
    jc = p.cfg.joint
    if "joint" in stages and jc.enabled and len(p.cfg.sections) > 1 and tr != "brush" \
            and not (t.brush and Path(t.brush).exists()):
        out.append(f"Brush not found ({t.brush or 'tools.brush not set'}); joint training (2+ sections) always "
                   f"uses Brush. Set tools.brush, or joint: {{enabled: false}}")
    return out


def cmd_get_tools(a) -> int:
    from .get_tools import GetToolsError, get_tools
    try:
        got = get_tools(Path(a.dest) if a.dest else None, only=a.only)
    except GetToolsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped (nothing half-done is left; run get-tools again)", file=sys.stderr)
        return 130
    for t, exe in got.items():
        print(f"{t:9}: {exe}")
    if a.dest:
        print(f"next: indoorgs init <project> --search {shell_path(a.dest)} (init finds tools in the default folder "
              f"by itself; you used --dest, so add --search with that folder)")
    else:
        print("next: indoorgs init <project> (init finds tools in the default folder by itself)")
    return 0


def cmd_gui(a) -> int:
    try:
        from .gui.server import serve      # fastapi is an optional gui install ([gui])
    except ImportError as e:
        print(f"error: the GUI needs extra packages ({e.name}): pip install \"indoorgs[gui]\"", file=sys.stderr)
        return 2
    return serve(a.folder, port=a.port, open_browser=a.open) or 0


def port_number(text: str) -> int:
    """argparse type for --port: 1-65535 (review: 99999 ended in an OverflowError)."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 1 <= n <= 65535:
        raise argparse.ArgumentTypeError(f"{n} is out of range (1-65535)")
    return n


def project_folder(folder: str) -> str:
    """The project folder for a command: a path to project.yaml itself means its folder. Raises ValueError for
    another file."""
    f = Path(folder)
    if f.is_file():
        if f.name.lower() == "project.yaml":
            return str(f.parent)
        raise ValueError(f"{folder} is a file; give the project folder (the one that holds project.yaml)")
    return folder


def setup_streams(streams=None) -> None:
    """`indoorgs run ... > run.log`: write lines as they come. Redirected under a non-UTF-8 locale (Windows cp949/
    cp1252), characters the encoding lacks are written as \\uXXXX instead of raising UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr) if streams is None else streams:
        kw: dict = {"line_buffering": True}
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if enc not in ("utf8", "utf8sig"):
            kw["errors"] = "backslashreplace"
        try:
            stream.reconfigure(**kw)
        except (AttributeError, ValueError):
            pass


def quiet_broken_pipe() -> int:
    """`indoorgs check <p> | head`: the reader closed the pipe. Point stdout at devnull so the final flush at exit
    cannot raise again (Python docs, "Note on SIGPIPE"), and exit 1 without a traceback or "unexpected error"."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):
        pass
    return 1


def stdout_closed(e: BaseException) -> bool:
    """A write to a pipe whose reader is gone: BrokenPipeError on POSIX; on Windows it is often
    OSError(EINVAL) instead. Only counted when stdout itself can no longer be flushed."""
    if isinstance(e, BrokenPipeError):
        return True
    if not isinstance(e, OSError) or e.errno not in (errno.EPIPE, errno.EINVAL):
        return False
    try:
        sys.stdout.flush()
    except (OSError, ValueError):
        return True
    return False


def main(argv=None) -> int:
    try:
        return _main(argv)
    except OSError as e:
        if stdout_closed(e):
            return quiet_broken_pipe()
        raise


def _main(argv=None) -> int:
    setup_streams()
    from .videoprobe import quiet_opencv
    quiet_opencv()                                 # no FFmpeg "moov atom not found" lines from probing a bad video
    stage_list = "\n".join(f"  {st.name:9} {STAGE_HELP.get(st.name, '')}" for st in all_stages())
    raw = argparse.RawDescriptionHelpFormatter
    ap = argparse.ArgumentParser(prog="indoorgs", description="One-click 3DGS for indoor spaces", epilog=EXIT_CODES,
                                 formatter_class=raw)
    ap.add_argument("--debug", action="store_true", help="also print the full Python traceback on errors")
    ap.add_argument("--version", action="version", version=f"indoorgs {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pf = "project folder (holds project.yaml)"
    s = sub.add_parser("init", help="create a project folder and project.yaml", epilog=EXIT_CODES, formatter_class=raw)
    s.add_argument("folder", help="project folder to create (or an existing project: fills empty tool paths)")
    s.set_defaults(f=cmd_init)
    s.add_argument("--search", action="extend", nargs="+", default=[], help="folders to search for tools (e.g. D:/tools), depth 4")
    s.add_argument("--images", action="append", metavar="FOLDER", help="photo folder = one section (repeatable)")
    s.add_argument("--video", action="append", metavar="FILE", help="video file = one section (repeatable)")
    s = sub.add_parser("check", help="check tools, videos and settings", epilog=EXIT_CODES, formatter_class=raw)
    s.add_argument("folder", help=pf)
    s.add_argument("--verify", action="store_true", help="also compare COLMAP / Brush SHA256 with docs/TOOLS_PIN.md")
    s.add_argument("--trust", action="store_true", help="confirm the program paths project.yaml names (listed first) "
                   "for this folder on this PC, then check their versions; without it a project not made here is "
                   "checked by files only")
    s.set_defaults(f=cmd_check)
    s.add_argument("--search", action="extend", nargs="+", default=[], help="folders to search for other candidates")
    s = sub.add_parser("status", help="section x stage progress (and failed stages with their log)")
    s.add_argument("folder", help=pf)
    s.set_defaults(f=cmd_status)
    s = sub.add_parser("run", help="run unfinished stages in order", epilog="stages, in run order:\n" + stage_list
                       + "\n\n" + EXIT_CODES, formatter_class=raw)
    s.add_argument("folder", help=pf); s.add_argument("--section", help="only this section (name in project.yaml)")
    s.add_argument("--until", metavar="STAGE", help="stop after this stage (list below)")
    s.add_argument("--rerun", metavar="STAGE", help="rerun from this stage, including finished ones "
                   "(previous results kept: train -> new _2 folder, others -> _prev_<time>)")
    s.add_argument("--no-disk-check", action="store_true", help="run even if free disk looks too small")
    s.add_argument("--trust", action="store_true", help="confirm the program paths project.yaml names (listed first) "
                   "without asking; needed to run a project not made on this PC when there is no terminal to ask")
    s.set_defaults(f=cmd_run)
    s = sub.add_parser("get-tools", help="download the pinned COLMAP / Brush builds (SHA256 checked) into a tools folder")
    s.add_argument("--dest", help="folder to unpack into (default: C:/tools on Windows, ~/tools on Linux; both are "
                   "searched by init)")
    s.add_argument("--only", choices=["colmap", "brush"], help="just this tool")
    s.set_defaults(f=cmd_get_tools)
    s = sub.add_parser("gui", help="local web UI (127.0.0.1)")
    s.add_argument("folder", help=pf)
    s.add_argument("--port", type=port_number, default=8765, help="port, 1-65535 (default 8765)")
    s.add_argument("--open", action="store_true", help="open browser")
    s.set_defaults(f=cmd_gui)
    a = ap.parse_args(argv)
    try:
        if getattr(a, "folder", None):
            a.folder = project_folder(a.folder)
        return a.f(a)
    except (config_mod.ConfigError, FileNotFoundError, KeyError, ValueError) as e:
        if a.debug:
            traceback.print_exc()
        folder = getattr(a, "folder", None) or "<folder>"
        fn = str(getattr(e, "filename", "") or "")
        if isinstance(e, FileNotFoundError) and fn.endswith("project.yaml"):
            print(f"error: no project.yaml in {Path(fn).parent}", file=sys.stderr)
            print(f"  -> no project here yet: `indoorgs init {shell_path(folder)} --images <photo folder>` "
                  "(or --video <file>) creates one", file=sys.stderr)
            return 2
        msg = str(e)
        if isinstance(e, config_mod.ConfigError) and getattr(a, "folder", None):
            yml = Path(folder) / "project.yaml"
            if "project.yaml" not in msg:
                msg = f"{yml}: {msg}"
        print("error:", msg, file=sys.stderr)
        return 2
    except BrokenPipeError:
        return quiet_broken_pipe()
    except KeyboardInterrupt:
        print("stopped (Ctrl+C). Finished stages are kept; run the same command again to continue.", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001  (unexpected: short message, details with --debug)
        if stdout_closed(e):
            return quiet_broken_pipe()
        if a.debug:
            traceback.print_exc()
        print(f"unexpected error: {type(e).__name__}: {e}", file=sys.stderr)
        if not a.debug:
            print("  stage logs: <project>/logs/. Run again with --debug for the full traceback, and include it when "
                  "reporting an issue.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
