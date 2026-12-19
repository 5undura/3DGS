"""G: windows/*.bat checks (cannot run on Linux, so format and paths only).
- ASCII only: with Korean text cmd misreads it as CP949 and lines don't run (3_train/PROGRESS.md lessons)
- CRLF line endings: with LF only, cmd may misread goto labels and long lines
- Referenced paths match the repo layout
"""
import re
from pathlib import Path

import pytest

from indoorgs import cli

WIN = Path(__file__).resolve().parents[1] / "windows"
BATS = ["install.bat", "IndoorGS.bat", "new_project.bat", "get_tools.bat"]


@pytest.mark.parametrize("name", BATS)
def test_ascii_crlf(name):
    raw = (WIN / name).read_bytes()
    raw.decode("ascii")
    assert raw.count(b"\n") == raw.count(b"\r\n") > 5
    assert raw.endswith(b"\r\n")
    assert raw.lstrip().lower().startswith(b"@echo off")


@pytest.mark.parametrize("name", BATS)
def test_labels_exist(name):
    text = (WIN / name).read_text(encoding="ascii")
    labels = {m.lower() for m in re.findall(r"^:(\w+)", text, re.M)}
    for target in re.findall(r"goto :?(\w+)", text, re.I):
        assert target.lower() == "eof" or target.lower() in labels, f"{name}: goto {target}: label not found"


def _resolve(expr: str) -> Path:
    """Resolve expressions like '%~dp0..\\..' to real paths relative to the windows folder."""
    rest = expr.replace("%~dp0", "").replace("\\", "/").strip("/")
    return (WIN / rest).resolve() if rest else WIN


def test_paths_match_repo():
    pkg = WIN.parent
    repo = pkg.parent
    inst = (WIN / "install.bat").read_text(encoding="ascii")
    assert '("%~dp0..")' in inst and '("%PKG%\\..")' in inst
    assert _resolve("%~dp0..") == pkg and (pkg / "pyproject.toml").exists()
    assert '"%PKG%[all]"' in inst and 'VENV=%PKG%\\.venv' in inst     # new installs: indoorgs\.venv
    assert 'VENV=%REPO%\\.venv' in inst                                  # an older <parent>\.venv is reused
    for n in ("IndoorGS.bat", "new_project.bat", "get_tools.bat"):
        t = (WIN / n).read_text(encoding="ascii")
        m = re.search(r'for %%I in \("(%~dp0[^"]*)"\) do set "REPO=', t)
        assert m and _resolve(m.group(1)) == repo, n
        assert '"IG=%PKG%\\.venv\\Scripts\\indoorgs.exe"' in t and '"IG=%REPO%\\.venv\\Scripts\\indoorgs.exe"' in t
    assert '"%~dp0IndoorGS.bat"' in (WIN / "new_project.bat").read_text(encoding="ascii")


def test_all_extra_has_gui_space_fill():
    tomllib = pytest.importorskip("tomllib")   # 3.11+
    data = tomllib.loads((WIN.parent / "pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    assert extras["all"] == ["indoorgs[gui,space,fill]"]
    assert data["project"]["scripts"]["indoorgs"] == "indoorgs.cli:main"


def test_bat_commands_exist_in_cli(monkeypatch):
    """Commands and options called by the bat files exist in the cli."""
    import argparse
    calls = []
    orig = argparse.ArgumentParser.parse_args

    def spy(self, args=None, ns=None):
        a = orig(self, args, ns)
        calls.append(a)
        raise SystemExit(0)
    with monkeypatch.context() as mp:                    # restored even if the test fails
        mp.setattr(argparse.ArgumentParser, "parse_args", spy)
        for argv in (["gui", "X", "--open"], ["init", "X", "--search", "F:/a", "D:/b"], ["check", "X", "--search", "F:/a"]):
            with pytest.raises(SystemExit):
                cli.main(argv)
    assert calls[0].open is True and calls[1].search == ["F:/a", "D:/b"] and calls[2].search == ["F:/a"]
    text = (WIN / "new_project.bat").read_text(encoding="ascii")
    assert re.search(r'init "%TARGET%" %SEARCHARG%', text) and "set SEARCHARG=--search %SEARCH%" in text
    assert "F:" + "\\Sample" not in text                                    # no personal folder in the shipped script
    assert re.search(r'gui "%PROJ%" --open', (WIN / "IndoorGS.bat").read_text(encoding="ascii"))
    assert re.search(r'^"%IG%" get-tools\r?$', (WIN / "get_tools.bat").read_text(encoding="ascii"), re.M)


def test_version_single_value():
    """pyproject version and indoorgs.__version__ agree (12-17 Fable packaging review)."""
    import re
    from pathlib import Path

    import indoorgs
    py = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "([^"]+)"', py, re.M).group(1) == indoorgs.__version__
