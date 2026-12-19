"""Copy IndoorGS into a clean folder for a public repository: code, tests, user docs, examples, Windows scripts and
licenses. Experiment logs and internal notes are left out; the few experiment scripts the tests load are copied
(experiments/<dir>/*.py only, no data or logs). Personal strings
(local paths, names) are listed, not changed: decide what to keep before pushing.

    python scripts/export_public.py <empty target folder> [--with-history-docs] [--repo-url URL]

Then, in the target folder: git init, run the tests (python -m pytest -q), review the listed hits,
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
           "CONTRACT.md", "CONTRACT_EN.md", "CHANGELOG.md", "CONTRIBUTING.md", "pyproject.toml", ".gitignore", ".gitattributes", ".github"]
DOCS = ["QUICKSTART.md", "SETTINGS.md", "CAPTURE.md", "TROUBLESHOOTING.md", "TOOLS_PIN.md", "USAGE.md", "USAGE_EN.md", "TECH_REPORT.md", "TECH_REPORT_EN.md", "img"]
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
            r"teammate", r"lab (RTX 5090 )?PC", r"실습실", r"커밋 작성자", r"\bb117\b|room_b117",
            r"\bAVT\b", r"student[-_ ](union|hall)", r"5undura/3DGS", r"cd 3DGS/indoorgs"]
# research-repo install lines -> the public repository (review 12-17: the export still sent users to this repo, and
# `cd 3DGS/indoorgs` does not exist there; the package is at the root)
CLONE = [("git clone -b indoorgs https://github.com/5undura/3DGS.git && cd 3DGS/indoorgs   "
          "# the package lives on the indoorgs branch", "git clone {url} && cd {name}"),
         ("Get the code first (the package is on the `indoorgs` branch, in the `indoorgs/` folder):",
          "Get the code first:"),
         ("git clone -b indoorgs https://github.com/5undura/3DGS.git", "git clone {url}"),
         ("cd 3DGS/indoorgs", "cd {name}"),
         ("Get the code (the package is on the `indoorgs` branch, in the\n`indoorgs/` folder):", "Get the code:"),
         ("- Code covered: `indoorgs` branch (after 06e417b)", "- Code covered: release 0.1.0"),
         ("- 대상 코드: `indoorgs` 브랜치 (06e417b 이후)", "- 대상 코드: 0.1.0")]
PUBLIC_URL = "https://github.com/5undura/FloorSplat.git"
# pyproject [project.urls] point at the research repo; in the copy they point at the public one (package at the root)
URLS = [("https://github.com/5undura/3DGS/blob/indoorgs/indoorgs/", "{base}/blob/HEAD/"),
        ("https://github.com/5undura/3DGS", "{base}")]
LINK = re.compile(r"\]\((?!https?:|mailto:|#)([^)\s]+?)(?:#[^)]*)?\)")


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


EXPERIMENTS_README = """# experiments/ (research scripts, not supported)

These scripts are copied only because tests in `tests/` load them (synthetic data generators and helpers).
They are research tools from IndoorGS development, not part of the program: no stable options, no support.

- Many have Korean docstrings and `--help` text.
- Some need data or helper folders that are not in this repository (for example `seethrough/run.py` needs the
  `wall_ab` and `mini3dgs` research folders) and stop with an import or file error.
- `room_place/learned_reloc.py` needs RoMa (`romatch`, MIT) installed separately.

Use `indoorgs` (see README.md and QUICKSTART.md) for real work.
"""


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


def grep(dst: Path, s: str) -> list[tuple[str, int, str]]:
    out = []
    for f in sorted(dst.rglob("*")):
        if f.is_file() and b"\0" not in f.read_bytes()[:8192]:
            for i, line in enumerate(f.read_bytes().decode("utf-8", "replace").splitlines(), 1):
                if s in line:
                    out.append((str(f.relative_to(dst)), i, line.strip()[:120]))
    return out


def rewrite_clone(dst: Path, url: str) -> None:
    name = url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    base = url.rstrip("/").removesuffix(".git")
    for f in [dst / "README.md", dst / "pyproject.toml", *sorted((dst / "docs").glob("*.md"))]:
        if not f.is_file():
            continue
        t = f.read_text(encoding="utf-8")
        new = t
        for old, rep in CLONE:
            new = new.replace(old, rep.format(url=url, name=name))
        for old, rep in URLS:
            new = new.replace(old, rep.format(base=base))
        if new != t:
            f.write_text(new, encoding="utf-8")


# public name (ROADMAP R1, FABLE_QUEUE P39): the research repo keeps `indoorgs`; the copy is renamed here, byte for byte
# (keeps the CRLF of the .bat files). The other "IndoorGS" (CVPR 2025 paper) is cited, not renamed. legacy.py spells
# the old names split ("indoor" + "gs") so this pass leaves them and old projects stay readable.
CITED = rb"IndoorGS(?=,? \(?CVPR)"
RENAME = [(rb"\b([Aa])n IndoorGS(?!,? \(?CVPR)", rb"\1 {Title}"),        # "an IndoorGS" -> "a FloorSplat"
          (rb"IndoorGS(?!,? \(?CVPR)", rb"{Title}"), (rb"INDOORGS", rb"{UPPER}"), (rb"indoorgs", rb"{lower}")]
# Korean particles after a name ending in a consonant (FloorSplat): 는->은, 가->이, 를->을, 와->과, 로->으로
PARTICLES = {"는": "은", "가": "이", "를": "을", "와": "과", "로": "으로"}
NAME_RX = re.compile(r"[a-z][a-z0-9_]*")
TITLES = {"floorsplat": "FloorSplat"}


def rename_product(dst: Path, new: str) -> tuple[int, list[str]]:
    """indoorgs/IndoorGS/INDOORGS -> new in every file's text and in file and folder names. Returns (files changed,
    lines that still name the old product other than the cited paper)."""
    title = TITLES.get(new, new[:1].upper() + new[1:])
    if not NAME_RX.fullmatch(new):
        raise ValueError(f"--name must be a Python package name (lower case, digits, _): {new!r}")
    fill = {b"{Title}": title.encode(), b"{UPPER}": new.upper().encode(), b"{lower}": new.encode()}
    subs = []
    for pat, rep in RENAME:
        for k, v in fill.items():
            rep = rep.replace(k, v)
        subs.append((re.compile(pat), rep))
    if title[-1:].lower() not in "aeiouy":       # Korean particle right after the new name; not when a syllable follows
        for a, b in PARTICLES.items():
            subs.append((re.compile(re.escape(title.encode()) + rb"( ?)" + a.encode() + rb"(?![\xea-\xed])"),
                         title.encode() + rb"\1" + b.encode()))
    changed = 0
    for f in sorted(dst.rglob("*")):
        if not f.is_file() or f.is_symlink():
            continue
        b = f.read_bytes()
        if b"\0" in b[:8192]:                    # binary (images, npz)
            continue
        nb = b
        for rx, rep in subs:
            nb = rx.sub(rep, nb)
        if nb != b:
            f.write_bytes(nb)
            changed += 1
    for p in sorted(dst.rglob("*"), key=lambda q: len(q.parts), reverse=True):   # deepest first
        name = p.name
        for old, rep in (("IndoorGS", title), ("INDOORGS", new.upper()), ("indoorgs", new)):
            name = name.replace(old, rep)
        if name != p.name:
            if p.with_name(name).exists():
                raise FileExistsError(f"rename would overwrite {p.with_name(name)}")
            p.rename(p.with_name(name))
    left = []
    for f in sorted(dst.rglob("*")):
        if f.is_file() and b"\0" not in f.read_bytes()[:8192]:
            for i, line in enumerate(f.read_bytes().decode("utf-8", "replace").splitlines(), 1):
                if re.search(r"indoorgs", re.sub(CITED.decode(), "", line), re.I):
                    left.append(f"{f.relative_to(dst)}:{i}: {line.strip()[:120]}")
    return changed, left


def dead_links(dst: Path) -> list[tuple[str, str]]:
    """Relative markdown links whose target was not exported."""
    out = []
    for f in sorted(dst.rglob("*.md")):
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for m in LINK.finditer(text):
            target = (f.parent / m.group(1)).resolve()
            if dst.resolve() not in target.parents and target != dst.resolve() or not target.exists():
                out.append((str(f.relative_to(dst)), m.group(1)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("target")
    ap.add_argument("--with-history-docs", action="store_true", help="also copy docs/RND_HISTORY.md")
    ap.add_argument("--name", default="floorsplat",
                    help="public package / command name (indoorgs -> this; 'indoorgs' keeps the research name)")
    ap.add_argument("--repo-url", default=PUBLIC_URL,
                    help=f"public repository URL written into the install lines of README and docs (default {PUBLIC_URL}); "
                         "the clone folder (`cd`) is its last part, case kept")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):     # Korean Windows console (cp949) cannot print every hit line
        sys.stdout.reconfigure(errors="replace")
    if not NAME_RX.fullmatch(a.name):
        print(f"--name must be a Python package name (lower case, digits, _): {a.name}", file=sys.stderr)
        return 1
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
    if "<" in a.repo_url or ">" in a.repo_url:
        print(f"--repo-url still has a placeholder: {a.repo_url}", file=sys.stderr)
        return 1
    rewrite_clone(dst, a.repo_url)
    scripts = copy_experiment_scripts(refs, dst)
    if scripts:
        (dst / "experiments" / "README.md").write_text(EXPERIMENTS_README, encoding="utf-8")
    if a.name != "indoorgs":
        changed, left = rename_product(dst, a.name)
        print(f"renamed indoorgs -> {a.name} in {changed} files; {len(left)} lines still name it (should be 0):")
        for line in left:
            print("  " + line)
    n = sum(1 for f in dst.rglob("*") if f.is_file())
    print(f"copied {n} files to {dst} (incl. {len(scripts)} experiment scripts the tests load)")
    hits = scan(dst)
    print(f"{len(hits)} lines with personal or site-specific strings (review before pushing):")
    for f, i, line in hits:
        print(f"  {f}:{i}: {line}")
    owner = [(f, i, line) for f, i, line in grep(dst, "<owner>")]
    if owner:                             # a placeholder clone URL would reach users (review 12-19)
        print(f"{len(owner)} lines still have a <owner> placeholder (fix before pushing):", file=sys.stderr)
        for f, i, line in owner:
            print(f"  {f}:{i}: {line}", file=sys.stderr)
        return 1
    dead = dead_links(dst)
    print(f"{len(dead)} relative links to files that were not exported:")
    for f, target in dead:
        print(f"  {f}: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
