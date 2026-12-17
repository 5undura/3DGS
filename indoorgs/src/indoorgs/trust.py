"""Trust marker for projects (P18-2): project.yaml names programs IndoorGS runs (tools.colmap, brush, lingbot_python,
the LingBot repo whose code is imported, its weights file that torch unpickles). A folder someone else handed you can
point those at anything, so the GUI asks once before it runs a project whose program paths it has not seen.

The marker lives outside the project, in ~/.indoorgs/trusted.json (INDOORGS_HOME overrides the folder), keyed by the
project folder and holding a hash of the program paths: change a path and the GUI asks again. Projects made by
`indoorgs init` or the GUI's New Project on this PC are marked when they are made. The CLI never asks: typing
`indoorgs run` is the user's own decision."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

# fields of config.Tools that name something IndoorGS executes or loads as code
TOOL_FIELDS = ("colmap", "brush", "lichtfeld", "python", "lingbot_python", "lingbot_repo", "lingbot_checkpoint",
               "lingbot_config")
# argument lists passed to those programs: they can swap what is loaded (lingbot_args "--checkpoint other.pt" comes
# after IndoorGS's own, and argparse keeps the last one), so they are part of what the user confirms (review)
ARG_FIELDS = (("register", "extract_args"), ("register", "match_args"), ("register", "mapper_args"),
              ("register", "lingbot_args"), ("train", "extra_args"), ("train", "lichtfeld_template"),
              ("joint", "extra_args"), ("train", "lichtfeld_overrides"), ("register", "vocab_tree"))
# (lichtfeld_overrides goes into LichtFeld's training config, vocab_tree can be a URL COLMAP downloads: 12-17 review)


def store_path() -> Path:
    base = os.environ.get("INDOORGS_HOME")
    return (Path(base) if base else Path.home() / ".indoorgs") / "trusted.json"


def _where(v: str) -> str:
    """What a tool entry runs from here: a bare name is looked up on PATH, a relative path from the current folder
    (the same text runs another program elsewhere, so the resolved target is part of what the user confirms)."""
    if Path(v).is_absolute():
        return v
    if not any(sep in v for sep in ("/", "\\")):
        return f"{v} (= {shutil.which(v) or 'not found on PATH'})"
    return f"{v} (= {os.path.abspath(v)})"


def program_paths(cfg, root: Path | None = None) -> dict[str, str]:
    """Program paths and argument lists this project sets (the plain default `python` is not a path and is left out).
    root: project folder, for project-relative entries (train.lichtfeld_template)."""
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
    return out


def fingerprint(root: Path, cfg) -> str:
    data = json.dumps(program_paths(cfg, root), sort_keys=True, ensure_ascii=False)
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
