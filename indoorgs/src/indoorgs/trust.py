"""Trust marker for projects (P18-2): project.yaml names programs IndoorGS runs (tools.colmap, brush, lingbot_python,
the LingBot repo whose code is imported, its weights file that torch unpickles). A folder someone else handed you can
point those at anything, so the GUI asks once before it runs a project whose program paths it has not seen.

The marker lives outside the project, in ~/.indoorgs/trusted.json (INDOORGS_HOME overrides the folder), keyed by the
project folder and holding a hash of the program paths: change a path and the GUI asks again. Projects made by
`indoorgs init` or the GUI's New Project on this PC are marked when they are made. The CLI uses the same marker:
`indoorgs check` runs none of the project's programs until it is trusted (`check --trust` marks it after listing the
paths), `indoorgs run` asks y/N on a terminal and refuses (exit 2) without one unless `--trust` is given.
Programs inside the project folder (or on a network share) came with the folder: both ask a second, separate
confirmation for them (shipped_programs)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

# fields of config.Tools that name something IndoorGS executes or loads as code
TOOL_FIELDS = ("colmap", "brush", "lichtfeld", "python", "lingbot_python", "lingbot_repo", "lingbot_checkpoint",
               "lingbot_config", "lingbot1_python", "lingbot1_repo", "lingbot1_checkpoint")
# argument lists passed to those programs: they can swap what is loaded (lingbot_args "--checkpoint other.pt" comes
# after IndoorGS's own, and argparse keeps the last one), so they are part of what the user confirms (review)
ARG_FIELDS = (("register", "extract_args"), ("register", "match_args"), ("register", "mapper_args"),
              ("register", "lingbot_args"), ("train", "extra_args"), ("train", "lichtfeld_template"),
              ("joint", "extra_args"), ("train", "lichtfeld_overrides"), ("register", "vocab_tree"))
# (lichtfeld_overrides goes into LichtFeld's training config, vocab_tree can be a URL COLMAP downloads: 12-17 review)


def store_path() -> Path:
    from . import legacy
    return legacy.home_dir() / "trusted.json"


def _where(v: str) -> str:
    """What a tool entry runs from here: a bare name is looked up on PATH, a relative path from the current folder
    (the same text runs another program elsewhere, so the resolved target is part of what the user confirms)."""
    if Path(v).is_absolute():
        return v
    if not any(sep in v for sep in ("/", "\\")):
        return f"{v} (= {shutil.which(v) or 'not found on PATH'})"
    return f"{v} (= {os.path.abspath(v)})"


def _sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _template_line(cfg, root: Path | None, content_only: bool = False) -> str | None:
    """The training_config.json train.lichtfeld_overrides would build on when train.lichtfeld_template is not set:
    stages/train.py adopts the newest one under sections/*/train/lichtfeld_*, which a received project can ship. Its
    path and sha256 are shown to the user (only when overrides are set and the trainer is LichtFeld). content_only
    (the trust fingerprint): the sha256 values alone, so a later training that writes an identical template into a
    newer lichtfeld_* folder does not make the project ask again (upgrade review 12-20)."""
    t = getattr(cfg, "train", None)
    if root is None or t is None or getattr(t, "trainer", None) != "lichtfeld" or not getattr(t, "lichtfeld_overrides", None) \
            or getattr(t, "lichtfeld_template", None):
        return None
    from .trainers.lichtfeld import find_template
    files = []
    for s in getattr(cfg, "sections", []) or []:
        f = find_template([Path(root) / "sections" / s.name / "train"])
        if f is not None and f not in files:
            files.append(f)
    if not files:
        return None
    try:
        if content_only:
            return "; ".join(sorted({f"sha256 {_sha256(f)}" for f in files}))
        return "; ".join(f"{f} (sha256 {_sha256(f)[:16]})" for f in files)
    except OSError:
        return "; ".join(map(str, files))


def is_network(v: str) -> bool:
    """\\\\host\\share or //host/share (a local long path \\\\?\\C:\\ is not)."""
    import re
    from pathlib import PureWindowsPath
    s = str(v)
    if re.match(r"^[\\/]{2}[?.][\\/][A-Za-z]:", s):
        return False
    return s[:2] in ("\\\\", "//", "\\/", "/\\") or PureWindowsPath(s).drive[:2] in ("\\\\", "//")


def _inside(p: Path, root: Path) -> bool:
    try:
        Path(p).resolve().relative_to(Path(root).resolve())
        return True
    except (ValueError, OSError):
        return False


def shipped_programs(cfg, root: Path) -> dict[str, str]:
    """Tool entries that point inside the project folder or at a network path: they came with the folder, so whoever
    made it chose what runs. {field: why}. A relative entry counts if it lands in the project from either the current
    folder or the project folder."""
    out = {}
    for k in TOOL_FIELDS:
        v = getattr(cfg.tools, k, None)
        if not v or (k == "python" and str(v).strip() == "python"):
            continue
        v = str(v)
        if is_network(v):
            out[k] = f"tools.{k} is a network path ({v})"
            continue
        if Path(v).is_absolute():
            cands = [Path(v)]
        elif not any(sep in v for sep in ("/", "\\")):
            w = shutil.which(v)
            cands = [Path(w)] if w else []
        else:
            cands = [Path(os.path.abspath(v)), Path(root) / v]
        if any(_inside(c, root) for c in cands):
            out[k] = f"tools.{k} is inside the project folder you received ({v})"
    return out


def program_paths(cfg, root: Path | None = None, content_only: bool = False) -> dict[str, str]:
    """Program paths and argument lists this project sets (the plain default `python` is not a path and is left out).
    root: project folder, for project-relative entries (train.lichtfeld_template). content_only: the automatic
    LichtFeld template by its content hash alone (fingerprint)."""
    t = cfg.tools
    out = {}
    for k in TOOL_FIELDS:
        v = getattr(t, k, None)
        if v and not (k == "python" and str(v).strip() == "python"):
            out[k] = _where(str(v))
    for sec, k in ARG_FIELDS:
        v = getattr(getattr(cfg, sec, None), k, None)
        if v:
            v = (" ".join(map(str, v)) if isinstance(v, list)
                 else json.dumps(v, sort_keys=True, ensure_ascii=False) if isinstance(v, dict) else str(v))
            if k == "lichtfeld_template" and root is not None and not Path(v).is_absolute():
                v = f"{v} (= {Path(root) / v})"
            out[f"{sec}.{k}"] = v
    auto = _template_line(cfg, root, content_only)
    if auto:
        out["train.lichtfeld_template (auto)"] = auto
    return out


def fingerprint(root: Path, cfg) -> str:
    data = json.dumps(program_paths(cfg, root, content_only=True), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _key(root: Path) -> str:
    return str(Path(root).resolve())


def _load(store: Path) -> dict:
    try:
        d = json.loads(store.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def is_trusted(root: Path, cfg, store: Path | None = None) -> bool:
    """True if the project sets no program paths, or this user confirmed exactly these paths for this folder."""
    if not program_paths(cfg, root):
        return True
    return _load(store or store_path()).get(_key(root)) == fingerprint(root, cfg)


def mark(root: Path, cfg, store: Path | None = None) -> None:
    store = store or store_path()
    d = _load(store)
    d[_key(root)] = fingerprint(root, cfg)
    store.parent.mkdir(parents=True, exist_ok=True)
    tmp = store.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, store)


def mark_quiet(root: Path, store: Path | None = None) -> None:
    """Mark a project this user just made (init / New Project). Never fails the caller."""
    try:
        from .project import Project
        mark(root, Project(root).cfg, store)
    except Exception:  # noqa: BLE001
        pass
