"""Pre-rename spellings are still read after the public rename (legacy.py). Simulated by setting the current
spelling to a different name, as the mechanical export rename will."""
from __future__ import annotations

from pathlib import Path

from indoorgs import legacy

OLD = legacy.OLD_NAME
OLD_ENV = legacy.OLD_ENV_PREFIX


def renamed(monkeypatch):
    monkeypatch.setattr(legacy, "NAME", "newname")
    monkeypatch.setattr(legacy, "ENV_PREFIX", "NEWNAME_")


def test_old_spellings_are_split_so_the_rename_pass_misses_them():
    src = Path(legacy.__file__).read_text(encoding="utf-8")
    assert 'OLD_NAME = "indoor" + "gs"' in src and 'OLD_ENV_PREFIX = "INDOOR" + "GS_"' in src
    assert legacy.OLD_NAME == "indoor" + "gs" and legacy.OLD_ENV_PREFIX == "INDOOR" + "GS_"


def test_existing_falls_back_to_old_file_name(monkeypatch, tmp_path):
    renamed(monkeypatch)
    assert legacy.existing(tmp_path, "newname_poses.json") == tmp_path / "newname_poses.json"
    (tmp_path / f"{OLD}_poses.json").write_text("{}")
    assert legacy.existing(tmp_path, "newname_poses.json") == tmp_path / f"{OLD}_poses.json"
    (tmp_path / "newname_poses.json").write_text("{}")
    assert legacy.existing(tmp_path, "newname_poses.json") == tmp_path / "newname_poses.json"
    assert legacy.existing(tmp_path, "other.json") == tmp_path / "other.json"


def test_env_and_home_fallback(monkeypatch, tmp_path):
    renamed(monkeypatch)
    for k in ("NEWNAME_VRAM_GB", OLD_ENV + "VRAM_GB", "NEWNAME_HOME", OLD_ENV + "HOME"):
        monkeypatch.delenv(k, raising=False)
    assert legacy.env("VRAM_GB") == "" and legacy.env_var("VRAM_GB") is None
    monkeypatch.setenv(OLD_ENV + "VRAM_GB", " 8 ")
    assert legacy.env("VRAM_GB") == "8" and legacy.env_var("VRAM_GB") == OLD_ENV + "VRAM_GB"
    monkeypatch.setenv("NEWNAME_VRAM_GB", "12")
    assert legacy.env("VRAM_GB") == "12"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert legacy.home_dir() == tmp_path / ".newname"
    (tmp_path / f".{OLD}").mkdir()
    assert legacy.home_dir() == tmp_path / f".{OLD}"
    (tmp_path / ".newname").mkdir()
    assert legacy.home_dir() == tmp_path / ".newname"
    monkeypatch.setenv(OLD_ENV + "HOME", str(tmp_path / "custom"))
    assert legacy.home_dir() == tmp_path / "custom"


def test_trust_store_uses_home_dir(monkeypatch, tmp_path):
    from indoorgs import trust
    monkeypatch.setenv("INDOORGS_HOME", str(tmp_path))
    assert trust.store_path() == tmp_path / "trusted.json"


def test_lingbot_depth_store_old_name_is_read(monkeypatch, tmp_path):
    import numpy as np
    from indoorgs.colmap import external_poses as xp
    ds = xp.DepthSet(["a.jpg"], np.ones((1, 4, 4), np.float16), np.ones((1, 4, 4), np.float16), (4, 4), (8, 8),
                     {"stride": 1, "order": ["a.jpg"]})
    xp.write_depth_store(ds, tmp_path / f"{OLD}_depth.npz")
    renamed(monkeypatch)
    monkeypatch.setattr(xp, "DEPTH_STORE", "newname_depth.npz")
    got = xp.read_lingbot_depth(tmp_path)
    assert got.names == ["a.jpg"]


def test_tools_env_adds_search_folders(tmp_path):
    from indoorgs import legacy, tools_detect as td
    d = tmp_path / "t" / "brush"
    d.mkdir(parents=True)
    exe = d / ("brush_app.exe" if td.os.name == "nt" else "brush_app")
    exe.write_text("")
    exe.chmod(0o755)
    found = td.find_tools(env={legacy.ENV_PREFIX + "TOOLS": str(tmp_path / "t"), "PATH": ""}, use_common=False)
    assert any(c.path == str(exe.resolve()) for c in found["brush"])
