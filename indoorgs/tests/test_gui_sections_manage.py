"""GUI row menu: remove / rename a section, folder picker (GUI review 2026-12-19). Nothing is deleted."""
from pathlib import Path

import yaml

from indoorgs.gui import workspace

YAML = """# my notes stay
tools: {colmap: null}
sections:
  - name: hall
    video: "videos/hall.mp4"
  - name: lobby
    video: "videos/lobby.mp4"
train: {trainer: brush}
"""


def _proj(tmp_path: Path) -> Path:
    (tmp_path / "project.yaml").write_text(YAML, encoding="utf-8")
    (tmp_path / "sections" / "hall" / "frames").mkdir(parents=True)
    (tmp_path / "sections" / "hall" / "path.json").write_text("{}", encoding="utf-8")
    return tmp_path


def _names(root: Path) -> list[str]:
    return [s["name"] for s in yaml.safe_load((root / "project.yaml").read_text(encoding="utf-8"))["sections"]]


def test_remove_moves_folder_to_skip(tmp_path):
    root = _proj(tmp_path)
    out = workspace.remove_section(root / "project.yaml", root, "hall")
    assert _names(root) == ["lobby"] and out["moved_to"] == "sections/hall_skip"
    assert (root / "sections" / "hall_skip" / "path.json").is_file() and not (root / "sections" / "hall").exists()
    assert (root / "project.yaml").read_text(encoding="utf-8").startswith("# my notes stay")


def test_remove_last_leaves_placeholder(tmp_path):
    root = _proj(tmp_path)
    workspace.remove_section(root / "project.yaml", root, "hall")
    workspace.remove_section(root / "project.yaml", root, "lobby")
    secs = yaml.safe_load((root / "project.yaml").read_text(encoding="utf-8"))["sections"]
    assert secs == [{"name": workspace.PLACEHOLDER, "video": ""}]


def test_rename_moves_folder(tmp_path):
    root = _proj(tmp_path)
    workspace.rename_section(root / "project.yaml", root, "hall", "hall_east")
    assert _names(root) == ["hall_east", "lobby"]
    assert (root / "sections" / "hall_east" / "path.json").is_file()


def test_rename_refuses_bad_or_taken(tmp_path):
    import pytest
    root = _proj(tmp_path)
    for bad in ("", "복도", "a b", "lobby"):
        with pytest.raises(workspace.WorkspaceError):
            workspace.rename_section(root / "project.yaml", root, "hall", bad)
    assert _names(root) == ["hall", "lobby"] and (root / "sections" / "hall").is_dir()


def test_name_used_elsewhere_is_refused(tmp_path):
    import pytest
    root = _proj(tmp_path)
    y = root / "project.yaml"
    y.write_text(YAML + "merge: {split_bias: {hall: 0.5}}\n", encoding="utf-8")
    with pytest.raises(workspace.WorkspaceError, match="elsewhere"):
        workspace.remove_section(y, root, "hall")
    assert (root / "sections" / "hall").is_dir()


def test_list_folders(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "project.yaml").write_text("x", encoding="utf-8")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "file.txt").write_text("x", encoding="utf-8")
    out = workspace.list_folders(str(tmp_path))
    assert [d["name"] for d in out["dirs"]] == ["a", "b"] and out["dirs"][1]["project"]
    assert out["parent"] == str(tmp_path.parent)


def test_remove_moves_logs_and_rename_renames_them(tmp_path):
    """A removed section's failed log does not stay as a notice; a renamed section keeps its logs (review 12-19)."""
    from indoorgs.gui import workspace as ws
    cfg = tmp_path / "project.yaml"
    cfg.write_text("sections:\n  - name: a\n    video: a.mp4\n  - name: ab\n    video: b.mp4\n", encoding="utf-8")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "a_register.log").write_text("register: failed boom\n", encoding="utf-8")
    (logs / "ab_register.log").write_text("ok\n", encoding="utf-8")
    ws.rename_section(cfg, tmp_path, "a", "c")
    assert (logs / "c_register.log").exists() and (logs / "ab_register.log").exists()
    ws.remove_section(cfg, tmp_path, "c")
    assert not (logs / "c_register.log").exists() and (logs / "c_skip" / "c_register.log").exists()
    assert (logs / "ab_register.log").exists()


def test_rename_refuses_case_only_clash(tmp_path):
    from indoorgs.gui import workspace as ws
    import pytest
    cfg = tmp_path / "project.yaml"
    cfg.write_text("sections:\n  - name: hall\n    video: a.mp4\n  - name: room\n    video: b.mp4\n", encoding="utf-8")
    with pytest.raises(ws.WorkspaceError):
        ws.rename_section(cfg, tmp_path, "room", "Hall")
