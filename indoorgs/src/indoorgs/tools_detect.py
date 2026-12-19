"""Auto-detection of external tools (COLMAP, Brush, LichtFeld).

Search locations (collected in this order, then sorted by newest modification time):
  1. PATH
  2. Common locations: C:/tools (everything within the depth limit), %LOCALAPPDATA%, %ProgramFiles%, %ProgramFiles(x86)%
     (these three are large: only direct subfolders whose name contains colmap/brush/lichtfeld);
     Linux/macOS: ~/tools (everything), /opt (keyword folders) and ~/.local/bin
  3. Folders under given roots (e.g. D:/tools) up to depth 4

`indoorgs init --search <folder>` fills project.yaml with the top candidate;
`indoorgs check` lists candidates other than the configured path.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# tool -> executable names (case-insensitive). Windows names first, then Linux/macOS names
TOOL_FILES: dict[str, tuple[str, ...]] = {
    "colmap": ("COLMAP.bat", "colmap.exe", "colmap"),
    "brush": ("brush_app.exe", "brush_app", "brush-app"),
    "lichtfeld": ("LichtFeld-Studio.exe", "LichtFeld-Studio"),
}
KEYWORDS = {"colmap": "colmap", "brush": "brush", "lichtfeld": "lichtfeld"}
MAX_DEPTH = 4
# Folders not scanned (large, no executables: vcpkg build cache etc.)
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", "vcpkg", "vcpkg_installed",
             "vcpkg_cache", "cmakefiles", "_deps", "_downloads", "$recycle.bin", "system volume information"}


@dataclass(frozen=True)
class Candidate:
    tool: str
    path: str
    mtime: float
    source: str        # path | common | search


def _match(name: str) -> str | None:
    low = name.lower()
    for tool, files in TOOL_FILES.items():
        if low in (f.lower() for f in files):
            return tool
    return None


def _walk(root: Path, max_depth: int):
    """Files under root up to folder depth max_depth (root = 0). Permission errors and link loops are skipped."""
    stack = [(root, 0)]
    seen: set[str] = set()
    while stack:
        d, depth = stack.pop()
        try:
            key = os.path.realpath(d)
            if key in seen:
                continue
            seen.add(key)
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            try:
                if e.is_dir():
                    if depth < max_depth and e.name.lower() not in SKIP_DIRS and not e.name.endswith("_skip"):
                        stack.append((Path(e.path), depth + 1))
                elif e.is_file():
                    yield Path(e.path)
            except OSError:
                continue


def _cand(tool: str, p: Path, source: str) -> Candidate | None:
    try:
        return Candidate(tool, str(p), p.stat().st_mtime, source)
    except OSError:
        return None


def common_roots(env: dict | None = None) -> list[tuple[Path, bool]]:
    """List of (folder, keyword filter). Keyword filter = only direct subfolders containing a tool name are entered."""
    explicit = env is not None   # a given env is used as is (tests pass {"PATH": ""}: no real C:/tools)
    env = os.environ if env is None else env
    out: list[tuple[Path, bool]] = []
    if env.get("SystemDrive") or (os.name == "nt" and not explicit):
        out.append((Path(env.get("SystemDrive", "C:") + "/tools"), False))
    for k in ("LOCALAPPDATA", "ProgramFiles", "ProgramFiles(x86)"):
        if env.get(k):
            out.append((Path(env[k]), True))
    if os.name != "nt" and env.get("HOME"):
        home = Path(env["HOME"])
        out += [(home / "tools", False), (Path("/opt"), True), (home / ".local" / "bin", False)]
    return out


def find_tools(search_roots=(), env: dict | None = None, use_path: bool = True,
               use_common: bool = True, max_depth: int = MAX_DEPTH) -> dict[str, list[Candidate]]:
    """Candidates per tool (newest modification first, each file once)."""
    env = os.environ if env is None else env
    found: dict[str, list[Candidate]] = {t: [] for t in TOOL_FILES}

    def add(c: Candidate | None):
        if c and all(os.path.normcase(os.path.realpath(x.path)) != os.path.normcase(os.path.realpath(c.path))
                     for x in found[c.tool]):
            found[c.tool].append(c)

    if use_path:
        # PATH entries only, checked by hand: Windows which() looks in the current folder first (an unpacked dataset
        # with its own colmap.exe / COLMAP.bat must not become the tool, 12-17 security review), and once it has hit
        # the current-folder copy it never reports the real PATH one. Relative entries and the current folder skipped
        cwd = os.path.normcase(os.path.realpath(os.getcwd()))
        dirs = []
        for d in env.get("PATH", "").split(os.pathsep):
            d = d.strip().strip('"')
            if d and Path(d).is_absolute() and os.path.normcase(os.path.realpath(d)) != cwd:
                dirs.append(Path(d))
        for tool, files in TOOL_FILES.items():
            for f in files:
                for d in dirs:
                    q = d / f
                    if q.is_file() and (os.name == "nt" or os.access(q, os.X_OK)):
                        add(_cand(tool, q.resolve(), "path"))
                        break                           # first PATH entry wins, like which()
    roots: list[tuple[Path, bool, str]] = []
    if use_common:
        roots += [(r, kw, "common") for r, kw in common_roots(env)]
    from . import legacy                     # <PREFIX>_TOOLS: extra search folders (os.pathsep separated), any OS
    extra = next((env[n] for n in (legacy.ENV_PREFIX + "TOOLS", legacy.OLD_ENV_PREFIX + "TOOLS")
                  if str(env.get(n, "")).strip()), "")
    search_roots = [*search_roots, *(d.strip().strip('"') for d in extra.split(os.pathsep) if d.strip())]
    roots += [(Path(r).resolve(), False, "search") for r in search_roots if r]   # absolute (written to project.yaml)
    for root, keyword_only, source in roots:
        if not root.is_dir():
            continue
        if keyword_only:
            try:
                subs = [Path(e.path) for e in os.scandir(root) if e.is_dir()
                        and any(k in e.name.lower() for k in KEYWORDS.values())]
            except OSError:
                continue
            walks = [(s, max_depth - 1) for s in subs]
        else:
            walks = [(root, max_depth)]
        for start, depth in walks:
            for f in _walk(start, depth):
                tool = _match(f.name)
                if tool:
                    add(_cand(tool, f, source))
    rank = {"search": 0, "path": 1, "common": 2}       # where it came from first, newest within a source
    for t in found:                                    # (newest-first alone let a planted file win, 12-17 review)
        names = [n.lower() for n in TOOL_FILES[t]]
        # one install = one folder (bin/ counts as its parent): newest install first, then TOOL_FILES order inside
        # it, so COLMAP.bat wins over its own bin/colmap.exe whatever times the unpacker gave them
        root = {c.path: _install_root(Path(c.path)) for c in found[t]}
        newest: dict[str, float] = {}
        for c in found[t]:
            newest[root[c.path]] = max(newest.get(root[c.path], c.mtime), c.mtime)
        found[t].sort(key=lambda c: (rank.get(c.source, 3), -newest[root[c.path]], root[c.path],
                                     names.index(Path(c.path).name.lower())))
    return found


def _install_root(p: Path) -> str:
    d = p.parent
    return os.path.normcase(str(d.parent if d.name.lower() == "bin" else d))


def best(found: dict[str, list[Candidate]]) -> dict[str, str | None]:
    return {t: (c[0].path if c else None) for t, c in found.items()}


def yaml_path(p: str) -> str:
    """Path for project.yaml: forward slashes, single-quoted (safe with spaces and #)."""
    s = p.replace("\\", "/")
    return "'" + s.replace("'", "''") + "'"


def set_tool_line(text: str, name: str, path: str) -> str:
    """Replace the `  <name>: ...` line under tools: in a project.yaml template with the found path."""
    import re
    return re.sub(rf"(?m)^  {name}: [^\n#]*?(\s*#.*)?$", lambda m: f"  {name}: {yaml_path(path)}", text, count=1)


def roots_from_config(paths) -> list[str]:
    """Folder two levels above the configured tool path (D:/tools/colmap/COLMAP.bat -> D:/tools).
    LichtFeld sits deeper under build, so pass a parent like 'tools' with --search to be exact."""
    out: list[str] = []
    for p in paths:
        if not p or not Path(p).is_absolute():       # relative: would scan the current folder (review 12-17)
            continue
        r = str(Path(p).parent.parent)
        if r not in out and Path(r).is_dir():
            out.append(r)
    return out


def other_candidates(found: dict[str, list[Candidate]], configured: dict[str, str | None]) -> dict[str, list[str]]:
    """Candidate paths other than the configured one."""
    def same(a: str, b: str | None) -> bool:
        return bool(b) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))
    return {t: [c.path for c in cs if not same(c.path, configured.get(t))] for t, cs in found.items()}
