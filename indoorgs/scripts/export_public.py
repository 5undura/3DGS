"""Copy IndoorGS into a clean folder for a public repository: code, tests, user docs, examples, Windows scripts and
licenses. Experiment logs and internal notes are left out; the few experiment scripts the tests load are copied
(experiments/<dir>/*.py only, no data or logs). Personal strings
(local paths, names) are listed, not changed: decide what to keep before pushing.

    python scripts/export_public.py <empty target folder> [--with-history-docs]

Then, in the target folder: git init, run the tests (PYTHONPATH=src python -m pytest -q), review the listed hits,
commit and push to the new repository.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]

INCLUDE = ["src", "tests", "examples", "windows", "licenses", "scripts", "LICENSE", "NOTICE", "README.md",
           "CONTRACT.md", "CHANGELOG.md", "CONTRIBUTING.md", "pyproject.toml", ".gitignore", ".github"]
DOCS = ["QUICKSTART.md", "CAPTURE.md", "TROUBLESHOOTING.md", "TOOLS_PIN.md", "USAGE.md", "TECH_REPORT.md", "img"]
HISTORY_DOCS = ["RND_HISTORY.md"]           # development history: names the validation building
# never published (12-17 Fable): this script lists the private patterns below. docs/img/gui_2_plan_route.png was the
# real building's evacuation plan until 12-18; it is now re-captured on a synthetic plan (ROADMAP R7).
EXCLUDE = {"scripts/export_public.py", "tests/test_export_public.py"}   # gui_2_plan_route.png is now a synthetic plan (plan_synth "hall")
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".venv", "venv"}
SKIP_SUFFIX = {".pyc", ".pyo"}
# strings worth a look before publishing (local paths, people, the validation site)
# (C:/3DGS/lingbot is LingBot's default search folder in lingbot.py, not a personal path; "지운" alone is also a verb)
PERSONAL = [r"[A-Z]:\\\\?Sample", r"[A-Z]:[\\/]3DGS(?![\\/]lingbot)", r"[A-Z]:[\\/]Sample", r"hall_c12",
            r"지운 (PC|승인)|\(지운:|지운:", r"팀원",
            r"중앙대", r"학생회관", r"@naver\.com", r"@gmail\.com", r"[45]차", r"33B1[0-9]{2}",
            r"teammate", r"lab (RTX 5090 )?PC", r"실습실", r"커밋 작성자", r"\bb117\b|room_b117"]


REF = re.compile(r'"experiments"((?:\s*/\s*"[^"]+")+)|"experiments/([^"]+)"')


def experiment_refs(test: Path) -> set[Path]:
    """Experiment files or folders a test loads in code (comments that merely mention experiments/ do not count)."""
    out: set[Path] = set()
    try:
        text = test.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return out
    for m in REF.finditer(text):
        parts = re.findall(r'"([^"]+)"', m.group(1)) if m.group(1) else m.group(2).split("/")
        out.add(Path("experiments", *parts))
    return out


def copy_experiment_scripts(refs: set[Path], dst: Path) -> list[str]:
    """Referenced .py files, or every .py directly in a referenced folder."""
    done = []
    for r in sorted(refs):
        src = PKG / r
        files = [src] if src.is_file() else sorted(src.glob("*.py")) if src.is_dir() else []
        for f in files:
            out = dst / f.relative_to(PKG)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out)
            done.append(str(f.relative_to(PKG)))
    return done


def copy_tree(src: Path, dst: Path, refs: set[Path]) -> None:
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(PKG)
        if rel.as_posix() in EXCLUDE:
            continue
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts) or p.suffix in SKIP_SUFFIX:
            continue
        if p.is_file() and rel.parts[0] == "tests" and p.suffix == ".py":
            refs |= experiment_refs(p)
        out = dst / rel
        if p.is_dir():
            out.mkdir(parents=True, exist_ok=True)
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)


def scan(dst: Path) -> list[tuple[str, int, str]]:
    pat = re.compile("|".join(PERSONAL))
    hits = []
    for f in sorted(dst.rglob("*")):
        if not f.is_file() or f.suffix in (".png", ".jpg", ".txt") and f.parent.name == "licenses":
            continue
        try:
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if pat.search(line):
                    hits.append((str(f.relative_to(dst)), i, line.strip()[:120]))
        except (UnicodeDecodeError, OSError):
            continue
    return hits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("target")
    ap.add_argument("--with-history-docs", action="store_true", help="also copy docs/RND_HISTORY.md")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):     # Korean Windows console (cp949) cannot print every hit line
        sys.stdout.reconfigure(errors="replace")
    dst = Path(a.target).resolve()
    if dst.exists() and any(dst.iterdir()):
        print(f"target is not empty: {dst}", file=sys.stderr)
        return 1
    if dst == PKG or PKG in dst.parents:
        print("target must be outside the indoorgs folder", file=sys.stderr)
        return 1
    dst.mkdir(parents=True, exist_ok=True)
    refs: set[Path] = set()
    for name in INCLUDE:
        p = PKG / name
        if p.is_dir():
            copy_tree(p, dst, refs)
        elif p.is_file():
            shutil.copy2(p, dst / name)
    (dst / "docs").mkdir(exist_ok=True)
    for name in DOCS + (HISTORY_DOCS if a.with_history_docs else []):
        p = PKG / "docs" / name
        if p.is_dir():
            shutil.copytree(p, dst / "docs" / name, dirs_exist_ok=True)
        elif p.is_file():
            shutil.copy2(p, dst / "docs" / name)
    for name in EXCLUDE:
        (dst / name).unlink(missing_ok=True)
    c = dst / "CONTRACT.md"
    if c.exists():                        # working rules of this repository's two sessions (commit author etc.)
        c.write_text("".join(ln for ln in c.read_text(encoding="utf-8").splitlines(True) if "커밋 작성자" not in ln),
                     encoding="utf-8")
    if not a.with_history_docs:          # README links it; point the link at the technical report instead
        r = dst / "README.md"
        r.write_text(r.read_text(encoding="utf-8").replace(
            " ·\n개발 과정 [docs/RND_HISTORY.md](docs/RND_HISTORY.md)", ""), encoding="utf-8")
    scripts = copy_experiment_scripts(refs, dst)
    n = sum(1 for f in dst.rglob("*") if f.is_file())
    print(f"copied {n} files to {dst} (incl. {len(scripts)} experiment scripts the tests load)")
    hits = scan(dst)
    print(f"{len(hits)} lines with personal or site-specific strings (review before pushing):")
    for f, i, line in hits:
        print(f"  {f}:{i}: {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
