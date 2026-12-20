"""Write docs/SETTINGS.md: every project.yaml key with its default and the comment written next to it in config.py.

The reference is generated from the code, so it cannot drift from it: tests/test_settings_reference.py fails when
docs/SETTINGS.md is out of date. Usage: python scripts/settings_reference.py [--check]
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "src" / "indoorgs" / "config.py"
OUT = ROOT / "docs" / "SETTINGS.md"

# project.yaml key -> dataclass, in the order a run uses them
BLOCKS = [("sections[]", "Section"), ("tools", "Tools"), ("gpu_profile", None), ("extract", "ExtractCfg"),
          ("register", "RegisterCfg"), ("diagnose", "DiagnoseCfg"), ("walls", "WallsCfg"), ("train", "TrainCfg"),
          ("cleanup", "CleanupCfg"), ("fill", "FillCfg"), ("finetune", "FinetuneCfg"), ("merge", "MergeCfg"),
          ("scale", "ScaleCfg"), ("link", "LinkCfg"), ("joint", "JointCfg"), ("qa", "QaCfg")]

INTRO = """# project.yaml settings

Generated from `src/indoorgs/config.py` by `scripts/settings_reference.py`; do not edit by hand. Every key is
optional except `sections`: leave a key out to get the default. Start with [QUICKSTART.md](QUICKSTART.md); most
projects only list their sections and tool paths. Changing a setting of a finished stage: the run warns, and
`indoorgs run <project> --rerun <stage>` applies it (earlier results are moved aside, never deleted).

Example:
```yaml
sections:
  - {name: corridor, video: D:/capture/corridor.mp4}
  - {name: lobby, images: D:/capture/lobby_photos}
train: {trainer: brush, preset: default}
walls: {detect: auto}
```

The notes below are the developers' comments from the code. Dates (12-05) and names (corridor 1, 4th scan) refer to
the test building the defaults were measured on. Paths they cite under `experiments/`, `docs/RESULT_*.md` and similar
are the development repository's measurement notes; they are not in the public repo.
"""


def _enums() -> dict[tuple, str]:
    sys.path.insert(0, str(ROOT / "src"))
    from indoorgs.config import _ENUMS
    return {k: " / ".join(sorted("null" if x is None else str(x) for x in v)) for k, v in _ENUMS.items()}


def _default(node) -> str:
    if node is None:
        return "required"
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "field":
        for kw in node.keywords:
            if kw.arg == "default_factory":
                if isinstance(kw.value, ast.Lambda):      # lambda: [...] -> its value (unparse differs by version)
                    return _default(kw.value.body)
                f = ast.unparse(kw.value)
                return {"list": "[]", "dict": "{}"}.get(f, f"({f})")
            if kw.arg == "default":
                return _default(kw.value)
    try:
        v = ast.literal_eval(node)
    except ValueError:
        return ast.unparse(node)
    if v is None or isinstance(v, bool):
        return {None: "null", True: "true", False: "false"}[v]
    if isinstance(v, str):
        return v if v else "''"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_default(ast.Constant(x)) for x in v) + "]"
    return repr(v)


def _comment(lines: list[str], node) -> str:
    """Comment block right above the field plus the comment at the end of its line(s)."""
    above = []
    i = node.lineno - 2
    while i >= 0 and lines[i].strip().startswith("#"):
        above.insert(0, lines[i].strip().lstrip("#").strip())
        i -= 1
    tail = ""
    last = lines[node.end_lineno - 1]
    if "#" in last:
        code, _, c = last.partition("  #")
        tail = c.strip() if c else ""
    return " ".join(x for x in above + [tail] if x)


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def build() -> str:
    src = CONFIG.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src)
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    enums = _enums()
    out = [INTRO]
    for key, cname in BLOCKS:
        if cname is None:                                 # top-level scalar (ProjectConfig field)
            node = next(f for f in classes["ProjectConfig"].body if isinstance(f, ast.AnnAssign)
                        and f.target.id == key)
            out.append(f"## `{key}`\n\nDefault `{_default(node.value)}`. Values: {enums.get((key,), '')}. "
                       f"{_cell(_comment(lines, node))}\n")
            continue
        c = classes[cname]
        out.append(f"## `{key}`\n")
        doc = ast.get_docstring(c)
        if doc:
            out.append(" ".join(doc.split()) + "\n")
        out.append("| key | default | values | notes |\n|---|---|---|---|")
        group, prev_end = None, -1
        for f in c.body:
            if not isinstance(f, ast.AnnAssign) or not isinstance(f.target, ast.Name):
                continue
            name = f.target.id
            ek = (key, name) if not key.endswith("[]") else ("sections", name)
            note = _comment(lines, f)
            if f.lineno != prev_end + 1:         # a blank line or comment block starts a new group
                group = None
            if note:                             # only a comment block above a field speaks for the fields below it
                group = name if lines[f.lineno - 2].strip().startswith("#") else None
            elif group:                          # e.g. strata_band_m under the comment written above strata_near_m
                note = f"see `{group}`"
            prev_end = f.end_lineno
            out.append(f"| `{name}` | `{_cell(_default(f.value))}` | {_cell(enums.get(ek, ''))} | {_cell(note)} |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if docs/SETTINGS.md is out of date")
    a = ap.parse_args(argv)
    text = build()
    if a.check:
        old = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        ok = old == text
        print("docs/SETTINGS.md is up to date" if ok else "docs/SETTINGS.md is out of date: "
              "python scripts/settings_reference.py")
        if not ok:
            import difflib
            print("".join(list(difflib.unified_diff(old.splitlines(True), text.splitlines(True), "SETTINGS.md",
                                                    "generated"))[:40]))
        return 0 if ok else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
