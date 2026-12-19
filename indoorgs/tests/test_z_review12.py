"""Review 12 (12-17): the first-time-user path (init, check, GUI, export)."""
from pathlib import Path

from indoorgs import cli
from indoorgs.project import Project


def test_init_quotes_paths_and_names_non_ascii_sections(tmp_path, capsys, monkeypatch):
    """1, 15: '#' or ': ' in a folder name broke project.yaml; Korean folder names became 'section', '1'."""
    from test_g_tools_detect import no_machine_tools
    no_machine_tools(monkeypatch)
    import os
    colon = os.name != "nt"                                   # ':' is not allowed in Windows folder names
    dirs = [tmp_path / "trip #2"] + ([tmp_path / "a: b"] if colon else []) + [tmp_path / "거실", tmp_path / "방 1"]
    for d in dirs:
        d.mkdir()
        (d / "IMG_1.jpg").write_bytes(b"x")
    args = ["init", str(tmp_path / "p")]
    for d in dirs:
        args += ["--images", str(d)]
    assert cli.main(args) == 0
    p = Project(tmp_path / "p")
    assert [Path(s.images) for s in p.cfg.sections] == dirs
    k = 3 if colon else 2
    assert [s.name for s in p.cfg.sections] == ["trip_2"] + (["a_b"] if colon else []) + [f"photos{k}", f"photos{k + 1}"]
    out = capsys.readouterr().out
    assert f"section photos{k}: " + str(dirs[k - 1]) in out


def test_init_warns_about_unusable_inputs(tmp_path, capsys, monkeypatch):
    """12: a missing path or a folder of .HEIC photos was accepted silently."""
    from test_g_tools_detect import no_machine_tools
    no_machine_tools(monkeypatch)
    heic = tmp_path / "iphone"
    heic.mkdir()
    (heic / "IMG_1.HEIC").write_bytes(b"x")
    assert cli.main(["init", str(tmp_path / "p"), "--images", str(heic),
                     "--video", str(tmp_path / "none.mp4")]) == 2       # stops: nothing is created (12-19)
    err = capsys.readouterr().err
    assert "1 .heic photos and no JPG/PNG" in err and "none.mp4 does not exist" in err
    assert not (tmp_path / "p").exists()


def test_check_rejects_empty_or_folder_video(tmp_path, capsys, monkeypatch):
    """8: `video: ""` and a photo folder under video: passed check."""
    from test_g_tools_detect import no_machine_tools
    no_machine_tools(monkeypatch)
    ph = tmp_path / "ph"
    ph.mkdir()
    assert cli.main(["init", str(tmp_path / "p"), "--video", str(ph)]) == 2      # init refuses it now (12-19)
    assert "is a folder: use --images" in capsys.readouterr().err
    assert cli.main(["init", str(tmp_path / "p")]) == 0                          # the same mistake made in project.yaml
    y = tmp_path / "p" / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("name: section1", "name: ph").replace(
        "video: videos/1.mp4", f"video: '{ph.as_posix()}'"), encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["check", str(tmp_path / "p")]) == 1
    out = capsys.readouterr().out
    assert "a folder (photo folders go under images:)" in out and "video of ph" in out


def test_bad_yaml_is_a_config_error(tmp_path, capsys):
    """13: a backslash path in double quotes was reported as an unexpected error."""
    assert cli.main(["init", str(tmp_path / "p")]) == 0
    y = tmp_path / "p" / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("video: videos/1.mp4", 'video: "D:\\capture\\1.mp4"'), encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["status", str(tmp_path / "p")]) == 2
    err = capsys.readouterr().err
    assert "not valid YAML" in err and "single quotes" in err and "unexpected" not in err


def test_preflight_counts_all_photos(tmp_path):
    """11: a 3,000-photo folder was counted as extract.max_frames (1,100), so the disk check passed too easily."""
    from indoorgs import preflight
    from types import SimpleNamespace
    d = tmp_path / "big"
    d.mkdir()
    for i in range(1500):
        (d / f"IMG_{i}.jpg").write_bytes(b"x")
    sec = SimpleNamespace(name="a", images=str(d), import_model=None, video="")
    paths = SimpleNamespace(frames=tmp_path / "none")
    assert preflight.section_images(sec, paths, 1100, tmp_path) == 1500
    assert preflight.section_images(sec, paths, 1100, tmp_path, max_photos=200) == 200


def test_min_diff_note_suggests_a_lower_value():
    from types import SimpleNamespace
    from indoorgs.stages.extract import min_diff_note
    assert "now 8, e.g. 4" in min_diff_note(SimpleNamespace(min_diff=8))
    assert "now 4, e.g. 2" in min_diff_note(SimpleNamespace(min_diff=4))
    assert min_diff_note(SimpleNamespace(min_diff=1)) == "note: under 800 frames"


def test_gui_on_a_busy_port_does_not_open_a_browser(tmp_path, monkeypatch, capsys):
    """3: the bind failed but the browser still opened that port (another project's GUI)."""
    import pytest
    pytest.importorskip("fastapi")
    import webbrowser
    from indoorgs.gui import server
    assert cli.main(["init", str(tmp_path / "p")]) == 0
    taken = server.bind_port(0)
    taken.listen()
    port = taken.getsockname()[1]
    opened = []
    monkeypatch.setattr(webbrowser, "open", opened.append)
    monkeypatch.setenv("INDOORGS_HOME", str(tmp_path / "home"))
    try:
        assert cli.main(["gui", str(tmp_path / "p"), "--port", str(port), "--open"]) == 3
    finally:
        taken.close()
    assert not opened and f"port {port} is in use" in capsys.readouterr().err


def test_gui_build_checks_tools_first(tmp_path):
    """2: Build ran extract for minutes before failing on a missing COLMAP (the CLI checks first)."""
    import pytest
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    import re
    import shutil
    root = tmp_path / "demo"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples" / "demo", root)   # (was: import test_d_gui)
    y = root / "project.yaml"
    y.write_text(re.sub(r"(?m)^(\s*colmap:).*$", r"\1 " + (tmp_path / "no_colmap.exe").as_posix(), y.read_text(encoding="utf-8")),
                 encoding="utf-8")
    c = TestClient(create_app(root))
    r = c.post("/api/run", json={"section": "corridor1", "until": "register"})
    assert r.status_code == 400 and "COLMAP not found" in r.json()["detail"]
    assert not c.get("/api/run/state").json().get("running")


def test_gui_plan_labels_every_stage_and_scales_registration(tmp_path):
    """7: link, joint and qa had no GUI label (their failures were not listed); a 6-photo folder was quoted 2 h~7 h."""
    from indoorgs.gui import workspace as ws
    from indoorgs.stages.base import all_stages
    assert not [s.name for s in all_stages() if s.name not in ws.STAGE_KO or s.name not in ws.STAGE_MINUTES]
    d = tmp_path / "ph"
    d.mkdir()
    for i in range(6):
        (d / f"IMG_{i}.jpg").write_bytes(b"x")
    assert cli.main(["init", str(tmp_path / "p"), "--images", str(d)]) == 0
    plan = ws.run_plan(Project(tmp_path / "p"))
    reg = {r["stage"]: r for r in plan["sections"][0]["stages"]}["register"]
    assert reg["minutes"][1] < 10


def test_gui_photo_folder_on_a_new_project_matches_exhaustive(tmp_path):
    """9: `init --images` switched to exhaustive for small photo folders; the GUI kept sequential."""
    import pytest
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from indoorgs.gui import workspace as ws
    from indoorgs.gui.server import create_app
    root = tmp_path / "p"
    ws.new_project(root)
    d = tmp_path / "room"
    d.mkdir()
    for i in range(6):
        (d / f"IMG_{i}.jpg").write_bytes(b"x")
    r = TestClient(create_app(root)).post("/api/sections/add", json={"video": str(d)})
    assert r.status_code == 200 and "exhaustive" in r.json()["note"]
    assert Project(root).cfg.register.matcher == "exhaustive"


def test_bare_tool_name_on_path_is_found(tmp_path, monkeypatch):
    """10: `tools: {colmap: colmap}` with colmap on PATH was reported missing."""
    import os
    from indoorgs import config
    b = tmp_path / "bin"
    b.mkdir()
    exe = b / ("colmap.exe" if os.name == "nt" else "colmap")
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(b))
    cfg = config.parse({"tools": {"colmap": "colmap", "brush": "nope_not_here"},
                        "sections": [{"name": "a", "video": "a.mp4"}]})
    assert Path(cfg.tools.colmap) == exe and cfg.tools.brush == "nope_not_here"


def test_relative_search_roots_are_made_absolute(tmp_path, monkeypatch):
    from indoorgs import tools_detect as td
    assert td.roots_from_config(["tools dir/colmap", None]) == []
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tools dir" / "colmap").mkdir(parents=True)
    exe = tmp_path / "tools dir" / "colmap" / "COLMAP.bat"
    exe.write_text("x")
    exe.chmod(0o755)
    got = td.find_tools(["tools dir"], use_path=False, use_common=False)
    assert got["colmap"] and all(Path(c.path).is_absolute() for cs in got.values() for c in cs)


def test_second_run_of_the_same_project_is_refused(tmp_path):
    """4: two processes could run the same project into the same folders."""
    import json
    import subprocess
    import sys
    import pytest
    from indoorgs.stages import base
    assert cli.main(["init", str(tmp_path / "p")]) == 0
    p = Project(tmp_path / "p")
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        p.logs.mkdir(parents=True, exist_ok=True)
        (p.logs / "run.lock").write_text(json.dumps({"pid": other.pid, "started": "x"}), encoding="utf-8")
        assert base.lock_holder(p).startswith(f"pid {other.pid}")
        with pytest.raises(base.AlreadyRunning):
            base.run_all(p, until="extract", echo=None)
    finally:
        other.kill()
        other.wait()
    assert base.lock_holder(p) == ""                        # its process is gone: taken over
    base.run_all(p, until="extract", echo=None)
    assert not (p.logs / "run.lock").exists()


def test_cancel_stops_extract_inside_the_frame_loop(tmp_path):
    """5: Cancel was only checked between stages, so extract ran to the end."""
    import threading
    import numpy as np
    import pytest
    cv2 = pytest.importorskip("cv2")
    from indoorgs.colmap import runner
    from indoorgs.stages import extract
    v = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 120))
    rng = np.random.default_rng(0)
    for _ in range(200):
        w.write(rng.integers(0, 255, (120, 160, 3), np.uint8))
    w.release()
    ev = threading.Event()
    ev.set()
    seen = []
    with runner.cancel_scope(ev), pytest.raises(runner.Cancelled):
        extract._scan(str(v), extract.PickArgs(), lambda m: None, lambda *a: seen.append(a[1]))
    assert len(seen) <= 1


def test_gui_names_a_korean_photo_folder_photos(tmp_path):
    from indoorgs.gui import workspace as ws
    root = tmp_path / "p"
    ws.new_project(root)
    d = tmp_path / "거실"
    d.mkdir()
    (d / "a.jpg").write_bytes(b"x")
    assert ws.add_section(root / "project.yaml", d.as_posix(), None, root, images=True)["name"] == "photos"

