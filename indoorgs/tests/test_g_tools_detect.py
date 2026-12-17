"""G: tool auto-detection (fake folder tree, runs on Linux too)."""
import os
from pathlib import Path

import yaml

from indoorgs import cli, tools_detect as td


def touch(p: Path, mtime: float | None = None) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x")
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


def fake_tools(root: Path) -> dict[str, Path]:
    """Layout similar to D:/tools."""
    return {
        "colmap": touch(root / "colmap" / "COLMAP.bat", 2000),
        "colmap_old": touch(root / "colmap_old" / "colmap-x64" / "bin" / "colmap.exe", 1000),
        "brush": touch(root / "brush" / "brush_app.exe", 1500),
        # LichtFeld: subfolder under build (depth 4)
        "lfs": touch(root / "lfs" / "LichtFeld-Studio" / "build" / "Release" / "LichtFeld-Studio.exe", 3000),
        "lfs_shallow": touch(root / "lfs" / "LichtFeld-Studio" / "build" / "LichtFeld-Studio.exe", 2500),
    }


NO_ENV = {"PATH": ""}


def no_machine_tools(monkeypatch):
    """CLI tests read os.environ: hide this machine's real tools (C:/tools, C:/3DGS/lingbot) so tests pass where tools are installed."""
    from indoorgs import lingbot
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(td, "common_roots", lambda env=None: [])
    monkeypatch.setattr(lingbot, "default_roots", lambda env=None: [])


def test_find_in_search_root_newest_first(tmp_path):
    t = fake_tools(tmp_path / "tools")
    found = td.find_tools([tmp_path / "tools"], env=NO_ENV)
    assert [c.path for c in found["colmap"]] == [str(t["colmap"]), str(t["colmap_old"])]
    assert td.best(found) == {"colmap": str(t["colmap"]), "brush": str(t["brush"]), "lichtfeld": str(t["lfs"])}
    assert len(found["lichtfeld"]) == 2 and all(c.source == "search" for c in found["lichtfeld"])


def test_depth_limit_and_skip_dirs(tmp_path):
    root = tmp_path / "tools"
    touch(root / "a" / "b" / "c" / "d" / "e" / "brush_app.exe")          # folder depth 5: not found
    touch(root / "lfs" / "vcpkg" / "x" / "LichtFeld-Studio.exe")          # vcpkg: not scanned
    touch(root / "colmap_skip" / "COLMAP.bat")                            # *_skip: excluded
    found = td.find_tools([root], env=NO_ENV)
    assert found == {"colmap": [], "brush": [], "lichtfeld": []}
    touch(root / "a" / "b" / "c" / "d" / "brush_app.exe")                # depth 4: found
    assert len(td.find_tools([root], env=NO_ENV)["brush"]) == 1


def test_case_insensitive_and_path(tmp_path):
    touch(tmp_path / "x" / "colmap.EXE")
    assert len(td.find_tools([tmp_path / "x"], env=NO_ENV)["colmap"]) == 1
    exe = touch(tmp_path / "bin" / "brush_app.exe")
    exe.chmod(0o755)
    found = td.find_tools([], env={"PATH": str(tmp_path / "bin")}, use_common=False)
    assert found["brush"][0].source == "path"


def test_common_roots_keyword_filter(tmp_path):
    local = tmp_path / "local"
    touch(local / "Programs" / "COLMAP" / "COLMAP.bat")                    # parent without 'colmap' in its name: not entered
    keep = touch(local / "colmap-4.2.1" / "COLMAP.bat")
    found = td.find_tools([], env={"PATH": "", "LOCALAPPDATA": str(local)})
    assert [c.path for c in found["colmap"]] == [str(keep)]
    assert found["colmap"][0].source == "common"


def test_no_duplicates_when_roots_overlap(tmp_path):
    fake_tools(tmp_path / "tools")
    found = td.find_tools([tmp_path / "tools", tmp_path / "tools" / "colmap"], env=NO_ENV)
    assert len(found["colmap"]) == 2


def test_yaml_path_roundtrip():
    for p in [r"D:\my tools\colmap\COLMAP.bat", "C:/Program Files/it's #1/brush_app.exe"]:
        assert yaml.safe_load("a: " + td.yaml_path(p))["a"] == p.replace("\\", "/")


def test_init_fills_found_tools(tmp_path, monkeypatch, capsys):
    no_machine_tools(monkeypatch)
    t = fake_tools(tmp_path / "tools")
    assert cli.main(["init", str(tmp_path / "proj"), "--search", str(tmp_path / "tools")]) == 0
    data = yaml.safe_load((tmp_path / "proj" / "project.yaml").read_text(encoding="utf-8"))
    assert data["tools"]["colmap"] == str(t["colmap"]).replace("\\", "/")
    assert data["tools"]["brush"] == str(t["brush"]).replace("\\", "/")
    assert data["tools"]["lichtfeld"] == str(t["lfs"]).replace("\\", "/")
    assert "found" in capsys.readouterr().out


def test_init_without_tools_leaves_paths_empty(tmp_path, monkeypatch):
    no_machine_tools(monkeypatch)
    assert cli.main(["init", str(tmp_path / "proj"), "--search", str(tmp_path / "empty")]) == 0
    data = yaml.safe_load((tmp_path / "proj" / "project.yaml").read_text(encoding="utf-8"))
    assert data["tools"]["lichtfeld"] is None and data["tools"]["colmap"] is None and data["tools"]["brush"] is None


def test_check_lists_other_candidates(tmp_path, monkeypatch, capsys):
    from indoorgs.colmap import runner
    from indoorgs.colmap.runner import ToolResult
    no_machine_tools(monkeypatch)
    monkeypatch.setattr(runner, "run", lambda cmd, **k: ToolResult(0, ["COLMAP 4.2.1", "pose_prior_mapper"]))
    t = fake_tools(tmp_path / "tools")
    proj = tmp_path / "proj"
    cli.main(["init", str(proj), "--search", str(tmp_path / "tools")])
    capsys.readouterr()
    cli.main(["check", str(proj)])     # even without --search, scans two levels above the configured path (tools)
    out = capsys.readouterr().out
    assert f"other detected candidate colmap   : {t['colmap_old']}" in out
    assert str(t["lfs_shallow"]) in out
    assert f"candidate colmap   : {t['colmap']}" not in out       # configured one is not shown


def test_current_folder_exe_is_not_a_tool(tmp_path, monkeypatch):
    """12-17 security review: Windows which() looks in the current folder first, so an unpacked dataset's own
    colmap.exe would have been picked. Only PATH entries; search roots rank before PATH, PATH before common."""
    touch(tmp_path / "ds" / "colmap.exe").chmod(0o755)
    monkeypatch.chdir(tmp_path / "ds")
    found = td.find_tools([], env={"PATH": str(tmp_path / "ds")}, use_common=False)
    assert found["colmap"] == []                       # even listed on PATH, the cwd copy is skipped
    touch(tmp_path / "bin" / "colmap.exe").chmod(0o755)
    old = touch(tmp_path / "mine" / "colmap.exe")
    os.utime(old, (1, 1))                              # oldest file, but from --search: still first
    found = td.find_tools([tmp_path / "mine"], env={"PATH": str(tmp_path / "bin")}, use_common=False)
    assert [c.source for c in found["colmap"]] == ["search", "path"]
