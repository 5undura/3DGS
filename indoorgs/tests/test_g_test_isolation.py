"""tests/conftest.py: tests never see this PC's tools or per-user folder."""
import os

import pytest

from indoorgs import legacy, lingbot
from indoorgs import tools_detect as td


def test_home_is_a_temp_folder(tmp_path_factory):
    home = legacy.home_dir()
    assert os.environ["INDOORGS_HOME"] == str(home)
    assert tmp_path_factory.getbasetemp() in home.parents      # this run's temp folder, whatever the PC had set


def test_machine_path_and_home_hidden(tmp_path, monkeypatch):
    from conftest import _MACHINE_PATH, _norm, _test_env
    env = _test_env()
    # PATH as it was when the run started (a library may append to os.environ["PATH"] later, e.g. a DLL folder)
    assert _MACHINE_PATH and not any(_norm(d) in _MACHINE_PATH for d in env["PATH"].split(os.pathsep) if d)
    assert "HOME" not in env or env["HOME"] != os.environ.get("HOME")
    mine = tmp_path / "bin"
    monkeypatch.setenv("PATH", str(mine) + os.pathsep + os.environ["PATH"])
    # a test's own entries stay (on Windows, importing cv2 appends its DLL folder to PATH: allowed)
    assert _test_env()["PATH"].split(os.pathsep)[0] == str(mine)


@pytest.mark.skipif(os.name == "nt", reason="~/tools is searched on Linux/macOS only")
def test_tests_own_home_tools_are_found(tmp_path, monkeypatch):
    exe = tmp_path / "tools" / "brush" / "brush_app.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("x")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert [c.path for c in td.find_tools([])["brush"]] == [str(exe)]
    assert lingbot.default_roots()[0] == tmp_path / "lingbot"


@pytest.mark.machine_tools
def test_marker_opts_out():
    assert td.find_tools.__module__ == "indoorgs.tools_detect"
    assert lingbot.default_roots.__module__ == "indoorgs.lingbot"
