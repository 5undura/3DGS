"""GUI: reading results of post-training stages (walls, snap, cleanup, repair) and saving post-processing settings.

- section_walls(project, name, run): planes.json, walls.json, clean.json, repair.json and the walls/tex list in one go.
  Missing files are None, unreadable files get a reason in errors. NaN/inf become None (so the JSON response does not break).
- texture_file(project, name, file): only PNGs inside walls/tex (name check + reject paths outside the folder).
- post_settings / save_post_settings: only the walls/cleanup items in project.yaml that the GUI edits.
  Saving changes only those item lines, keeping other lines, comments and unknown keys; checked with config.parse, then written atomically.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import yaml

from .. import config as config_mod
from .. import schemas
from .yamlio import locked, write_atomic

# same file names as stages/snap.py (written out here since importing would load all the heavy stage modules)
SNAP_JSON, CLEAN_JSON, REPAIR_JSON = "walls.json", "clean.json", "repair.json"
PLYS = {"splat": "splat.ply", "walls": "splat_walls.ply", "clean": "splat_clean.ply",
        "repaired": "splat_repaired.ply", "removed": "removed_clean.ply"}
TEX_NAME = re.compile(r"^[A-Za-z0-9_\-][A-Za-z0-9_.\-]*\.png$")
RUN_NAME = re.compile(r"^[A-Za-z0-9_\-]+$")

# items edited in the GUI: (key, type, min, max)
WALLS_EDIT = {"enabled": bool, "seed": bool, "snap": bool, "repair": bool, "texture": bool,
              "band": (0.0, 0.5), "color_tol": (0.0, 1.0)}
CLEANUP_EDIT = {"enabled": "auto_bool", "steps": list}     # enabled: "auto" | true | false
# frame extraction (stages/extract.py pick_best). max_frames: 0 = no limit, otherwise 50 or more (checked in config.py)
EXTRACT_EDIT = {"max_frames": ("int", 0, 100000), "min_diff": (0.5, 40.0), "sharp_ratio": (0.1, 1.5)}
# registration mode (fast registration = external: LingBot-Map 2.0, non-commercial). Off = default two_pass
REGISTER_EDIT = {"mode": ("choice", "two_pass", "anchored", "external", "self")}
# program paths (tools:). "" clears the line's value; a path must exist. The server keeps an earlier trust only for
# paths typed in this GUI (newcomer test 12-19: the "not found" message pointed at Settings, which had no fields)
TOOLS_EDIT = {"colmap": "path", "brush": "path", "lichtfeld": "path"}
EDIT = {"walls": WALLS_EDIT, "cleanup": CLEANUP_EDIT, "extract": EXTRACT_EDIT, "register": REGISTER_EDIT,
        "tools": TOOLS_EDIT}


class SettingsError(ValueError):
    pass


def _finite(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_finite(x) for x in v]
    return v


def _read(path: Path, errors: dict, key: str):
    if not path.is_file():
        return None
    try:
        return _finite(schemas.read_json(path))
    except (OSError, ValueError) as e:
        errors[key] = f"failed to read {path.name}: {e}"
        return None


def _run_key(d: Path):
    head, _, tail = d.name.rpartition("_")
    return (head, int(tail)) if head and tail.isdigit() else (d.name, 1)


def train_runs(sp) -> list[Path]:
    if not sp.train.is_dir():
        return []
    return sorted((d for d in sp.train.iterdir()
                   if d.is_dir() and "_failed_" not in d.name and "_prev_" not in d.name and RUN_NAME.match(d.name)),
                  key=_run_key)


def list_textures(sp) -> list[dict]:
    d = sp.textures
    if not d.is_dir():
        return []
    out = []
    for png in sorted(d.glob("*.png")):
        n = png.name
        if n.endswith(".src.png") or n.endswith(".support.png") or not TEX_NAME.match(n):
            continue
        stem = n[:-4]
        meta = {}
        j = d / f"{stem}.json"
        if j.is_file():
            try:
                meta = json.loads(j.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
        src = d / f"{stem}.src.png"
        out.append({"name": n, "src": src.name if src.is_file() and TEX_NAME.match(src.name) else None,
                    "plane_id": meta.get("plane_id", stem), "res": meta.get("res"),
                    "size": meta.get("size"), "shape": meta.get("shape"), "stats": _finite(meta.get("stats"))})
    return out


def section_walls(project, sp, run: str | None = None) -> dict:
    errors: dict[str, str] = {}
    runs = train_runs(sp)
    names = [d.name for d in runs]
    if run:
        if run not in names:
            raise KeyError(f"no training folder: {run} (available: {names})")
        rd = sp.train / run
    elif runs:
        t = project.cfg.train
        latest = sp.latest_train_run(t.trainer, t.preset)
        rd = latest if latest.is_dir() and latest.name in names else runs[-1]
    else:
        rd = None
    out = {"planes": _read(sp.planes_json, errors, "planes"), "runs": names,
           "run": rd.name if rd else None, "snap": None, "clean": None, "repair": None,
           "files": {}, "textures": list_textures(sp)}
    if rd is not None:
        out["snap"] = _read(rd / SNAP_JSON, errors, "snap")
        out["clean"] = _read(rd / CLEAN_JSON, errors, "clean")
        out["repair"] = _read(rd / REPAIR_JSON, errors, "repair")
        out["files"] = {k: (rd / v).is_file() for k, v in PLYS.items()}
        if out["clean"]:
            from ..stages.snap import clean_summary
            try:
                out["clean_summary"] = clean_summary(out["clean"])
            except (TypeError, ValueError, AttributeError) as e:
                errors["clean"] = f"failed to summarize clean.json: {e}"
    out["errors"] = errors
    return out


def texture_file(sp, file: str) -> Path:
    """Path of a PNG inside walls/tex. ValueError if the name is odd or outside the folder, FileNotFoundError if missing."""
    if not TEX_NAME.match(file or "") or ".." in file:
        raise ValueError("invalid texture file name")
    root = sp.textures
    f = root / file
    try:
        f.resolve().relative_to(root.resolve())
    except ValueError:
        raise ValueError("outside the texture folder")
    if not f.is_file():
        raise FileNotFoundError(file)
    return f


# ---------------- settings ----------------
def post_settings(cfg) -> dict:
    w, c = cfg.walls, cfg.cleanup
    return {"walls": {k: getattr(w, k) for k in WALLS_EDIT},
            "cleanup": {"enabled": c.enabled, "steps": list(c.steps), "effective": config_mod.cleanup_on(cfg),
                        "trainer": cfg.train.trainer, "auto_trainers": list(config_mod.CLEANUP_AUTO_TRAINERS)},
            "cleanup_steps": list(config_mod.CLEANUP_STEPS),
            "extract": {k: getattr(cfg.extract, k) for k in EXTRACT_EDIT},
            "register": {k: getattr(cfg.register, k) for k in REGISTER_EDIT},
            "tools": {k: getattr(cfg.tools, k, None) for k in TOOLS_EDIT}}


def lingbot_settings(cfg, chk: dict | None) -> dict:
    """GUI 'Fast registration (LingBot)': on = register.mode external. chk = lingbot.check result (unknown if absent).
    license / version: of the LingBot the poses stage would run (2.0 non-commercial, 1.0 Apache-2.0)."""
    from .. import lingbot as lb
    lic = (chk or {}).get("license") or lb.LICENSE
    return {"enabled": cfg.register.mode == "external", "mode": cfg.register.mode, "license": lic,
            "version": None if chk is None else chk.get("version"),
            "fallback": None if chk is None else chk.get("fallback"),
            "user_poses": cfg.register.external_poses,
            "available": None if chk is None else bool(chk["ok"]),
            "configured": None if chk is None else bool(chk["configured"]),
            "summary": None if chk is None else chk["summary"],
            "warnings": [] if chk is None else list(chk["warnings"])}


def save_lingbot(path: Path, enabled: bool) -> dict:
    """Fast registration on/off -> project.yaml register.mode (external / two_pass). Other lines untouched."""
    if not isinstance(enabled, bool):
        raise SettingsError("enabled: must be on/off (true/false)")
    return save_post_settings(path, {"register": {"mode": "external" if enabled else "two_pass"}})


def _check(body: dict) -> dict:
    """{walls: {...}, cleanup: {...}} sent by the GUI -> only the values to change (type and range checked)."""
    if not isinstance(body, dict):
        raise SettingsError("must be a JSON object")
    extra = set(body) - set(EDIT)
    if extra:
        raise SettingsError(f"unknown items {sorted(extra)} (only {', '.join(EDIT)})")
    out = {}
    for sec, spec in EDIT.items():
        vals = body.get(sec)
        if vals is None:
            continue
        if not isinstance(vals, dict):
            raise SettingsError(f"{sec}: must be an object")
        bad = set(vals) - set(spec)
        if bad:
            raise SettingsError(f"{sec}: items the GUI cannot edit {sorted(bad)}")
        got = {}
        for k, v in vals.items():
            t = spec[k]
            if t == "path":
                if v is not None and not isinstance(v, str):
                    raise SettingsError(f"{sec}.{k}: must be a file path")
                v = (v or "").strip().strip('"').strip() or None
                if v is not None and not (Path(v).is_absolute() and Path(v).is_file()):
                    raise SettingsError(f"{sec}.{k}: no program file at {v} (give the full path to the file)")
            elif t == "auto_bool":
                if not (isinstance(v, bool) or v == "auto"):
                    raise SettingsError(f"{sec}.{k}: must be auto or on/off (true/false)")
            elif t is bool:
                if not isinstance(v, bool):
                    raise SettingsError(f"{sec}.{k}: must be on/off (true/false)")
            elif isinstance(t, tuple) and t[0] == "choice":
                if v not in t[1:]:
                    raise SettingsError(f"{sec}.{k} = {v!r}: must be one of {', '.join(t[1:])}")
            elif isinstance(t, tuple) and t[0] == "int":
                _, lo, hi = t
                if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not lo <= v <= hi:
                    raise SettingsError(f"{sec}.{k} = {v!r}: integer between {lo}..{hi}")
                v = int(v)
            elif t is list:
                if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                    raise SettingsError(f"{sec}.{k}: must be a list of strings")
            else:
                lo, hi = t
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
                    raise SettingsError(f"{sec}.{k} = {v!r}: number between {lo}..{hi}")
                v = float(v)
            got[k] = v
        out[sec] = got
    return out


def _dump_flow(v) -> str:
    out = yaml.safe_dump(v, default_flow_style=True, allow_unicode=True, width=10 ** 6, sort_keys=False).strip()
    if out.endswith("\n..."):                  # a scalar gets a document-end marker
        out = out[:-4].strip()
    return out


def _split_comment(line: str) -> tuple[str, str]:
    """'key: value   # note' -> ('key: value', '   # note'). Treated as a comment only if the part before '#' parses as YAML."""
    for m in re.finditer(r"\s+#", line):
        head = line[:m.start()]
        try:
            yaml.safe_load(head)
        except yaml.YAMLError:
            continue
        return head, line[m.start():]
    return line, ""


def _edit_text(text: str, key: str, updates: dict, merged: dict) -> str:
    """text with only the updates items changed in the top-level key block. If there is no block, merged is appended at the end in flow style."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if re.match(rf"^{re.escape(key)}\s*:", ln)), None)
    if start is None:
        sep = "" if not text or text.endswith("\n") else "\n"
        return f"{text}{sep}{key}: {_dump_flow(merged)}\n"
    end = start + 1
    while end < len(lines) and (lines[end].strip() == "" or lines[end][:1] in (" ", "\t")):
        end += 1
    while end > start + 1 and lines[end - 1].strip() == "":
        end -= 1
    head, comment = _split_comment(lines[start])
    value = head.split(":", 1)[1].strip()
    if value:                                  # flow style (one or more lines) -> rewritten as one line
        if end > start + 1:
            comment = ""                       # with multi-line flow style the end-of-line comment position is unclear
        new_block = [f"{key}: {_dump_flow(merged)}{comment}"]
    else:                                      # block style: only changed key lines
        body = lines[start + 1:end]
        indent = next((re.match(r"^(\s+)", ln).group(1) for ln in body if ln.strip() and not ln.strip().startswith("#")), "  ")
        for k, v in updates.items():
            idx = next((i for i, ln in enumerate(body) if re.match(rf"^\s+{re.escape(k)}\s*:", ln)), None)
            if idx is None:
                last = max((i for i, ln in enumerate(body) if ln.strip()), default=-1)
                body.insert(last + 1, f"{indent}{k}: {_dump_flow(v)}")
                continue
            ind = re.match(r"^(\s*)", body[idx]).group(1)
            h, c = _split_comment(body[idx])
            j = idx + 1                        # the '- item' lines below (block list) are removed while converting to a flow list
            while j < len(body) and body[j].strip() and len(re.match(r"^(\s*)", body[j]).group(1)) >= len(ind) \
                    and body[j].strip().startswith("-") and not re.match(r"^\s+\w+\s*:", body[j]):
                j += 1
            body[idx:j] = [f"{ind}{k}: {_dump_flow(v)}{c}"]
        new_block = [lines[start]] + body
    out = lines[:start] + new_block + lines[end:]
    return "\n".join(out) + ("\n" if text.endswith("\n") or not text else "")


@locked
def save_post_settings(path: Path, body: dict) -> dict:
    """Save walls/cleanup/extract/register.mode items in project.yaml. SettingsError if checks fail (file unchanged). Returns post_settings."""
    updates = _check(body)
    text = path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text) or {}
    if not isinstance(raw, dict):
        raise SettingsError("project.yaml top level is not a mapping")
    want = dict(raw)
    for sec, vals in updates.items():
        cur = want.get(sec) or {}
        if not isinstance(cur, dict):
            raise SettingsError(f"project.yaml {sec} is not a mapping")
        want[sec] = {**cur, **vals}
    try:
        cfg = config_mod.parse(want)
    except config_mod.ConfigError as e:
        raise SettingsError(str(e))
    new = text
    for sec, vals in updates.items():
        new = _edit_text(new, sec, vals, want[sec])
    try:
        ok = yaml.safe_load(new) == want
    except yaml.YAMLError:
        ok = False
    if not ok:                                 # if line edits do not go as expected, rewrite the whole block in flow style
        new = text
        for sec in updates:
            lines = new.splitlines()
            s = next((i for i, ln in enumerate(lines) if re.match(rf"^{sec}\s*:", ln)), None)
            if s is not None:
                e = s + 1
                while e < len(lines) and (lines[e].strip() == "" or lines[e][:1] in (" ", "\t")):
                    e += 1
                lines[s:e] = [f"{sec}: {_dump_flow(want[sec])}"]
                new = "\n".join(lines) + "\n"
            else:
                new = _edit_text(new, sec, {}, want[sec])
        if yaml.safe_load(new) != want:
            raise SettingsError("could not safely edit project.yaml (please edit it by hand)")
    config_mod.parse(yaml.safe_load(new))
    write_atomic(path, new)
    return post_settings(cfg)
