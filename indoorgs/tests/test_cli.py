import json
import shutil
from pathlib import Path

from indoorgs import cli, schemas
from indoorgs.project import Project
from indoorgs.stages.base import run_all, status

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo"


def test_init_and_status(tmp_path, capsys):
    assert cli.main(["init", str(tmp_path / "p")]) == 0
    assert cli.main(["status", str(tmp_path / "p")]) == 0
    assert "section1" in capsys.readouterr().out


def test_init_marks_trusted(tmp_path, monkeypatch):
    """P18-2: tool paths `indoorgs init` found on this PC are trusted for the GUI; a copied yaml with other paths is not."""
    from indoorgs import tools_detect as td
    from indoorgs import trust
    monkeypatch.setenv("INDOORGS_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(td, "find_tools", lambda search: {})
    monkeypatch.setattr(td, "best", lambda found: {"colmap": str(tmp_path / "colmap"), "brush": None, "lichtfeld": None})
    root = tmp_path / "p"
    assert cli.main(["init", str(root)]) == 0
    p = Project(root)
    paths = trust.program_paths(p.cfg)                       # + lingbot_* where C:/3DGS/lingbot exists (init finds it)
    assert Path(paths["colmap"]) == tmp_path / "colmap" and "brush" not in paths   # init writes / on Windows
    assert trust.is_trusted(root, p.cfg)
    other = tmp_path / "q"
    shutil.copytree(root, other)                             # same yaml in a folder this PC did not make
    assert not trust.is_trusted(other, Project(other).cfg)


def test_init_again_fills_only_empty_tool_paths(tmp_path, capsys, monkeypatch):
    """init on an existing project (after get-tools): only null tool lines change; set paths and other lines stay."""
    from indoorgs import tools_detect as td
    monkeypatch.setenv("INDOORGS_HOME", str(tmp_path / "home"))
    root = tmp_path / "p"
    root.mkdir()
    old = ("# mine\r\ntools:\r\n  colmap: null               # path to COLMAP\r\n  brush: D:/my/brush_app.exe\r\n"
           "  lichtfeld: null\r\nsections:\r\n  - name: a\r\n    video: a.mp4\r\nnote: {colmap: null}\r\n")
    (root / "project.yaml").write_bytes(old.encode())
    monkeypatch.setattr(td, "find_tools", lambda search: {})
    monkeypatch.setattr(td, "best", lambda found: {"colmap": "C:/tools/colmap/COLMAP.bat",
                                                   "brush": "C:/tools/brush/brush_app.exe", "lichtfeld": None})
    assert cli.main(["init", str(root)]) == 0
    new = (root / "project.yaml").read_bytes().decode()
    assert new == old.replace("colmap: null               #", "colmap: 'C:/tools/colmap/COLMAP.bat'  #", 1)
    assert cli.main(["init", str(root)]) == 1                # nothing empty left that was found
    assert "nothing changed" in capsys.readouterr().out


def test_init_with_inputs_and_run_needs_tools(tmp_path, capsys, monkeypatch):
    from test_g_tools_detect import no_machine_tools
    no_machine_tools(monkeypatch)                            # a PC with COLMAP/Brush installed would find them
    (tmp_path / "lobby photos").mkdir()
    (tmp_path / "lobby photos" / "IMG_1.jpg").write_bytes(b"x")    # an empty photo folder stops init (12-19)
    (tmp_path / "hall.MP4").write_bytes(b"")
    root = tmp_path / "p"
    assert cli.main(["init", str(root), "--images", str(tmp_path / "lobby photos"),
                     "--video", str(tmp_path / "hall.MP4")]) == 0
    p = Project(root)
    assert [s.name for s in p.cfg.sections] == ["lobby_photos", "hall"]
    assert Path(p.cfg.sections[0].images) == tmp_path / "lobby photos"
    capsys.readouterr()
    assert cli.main(["run", str(root)]) == 2                 # stops before extract: COLMAP / Brush not set
    out = capsys.readouterr().out
    assert "cannot run" in out and "COLMAP not found" in out
    assert not (root / "sections" / "hall" / "frames").exists()
    assert cli.main(["check", str(root)]) == 1
    out = capsys.readouterr().out
    assert "lichtfeld: optional, not set" in out and "problem(s): COLMAP missing" in out

    assert p.cfg.register.matcher == "sequential"             # a video is in order


def test_init_photo_folder_picks_matcher(tmp_path, capsys, monkeypatch):
    """P19: a photo folder alone (no walking order) -> exhaustive up to 300 photos; above, sequential + how to switch."""
    from test_g_tools_detect import no_machine_tools
    no_machine_tools(monkeypatch)
    small, big = tmp_path / "small", tmp_path / "big"
    small.mkdir(), big.mkdir()
    for i in range(40):
        (small / f"IMG_{i}.jpg").write_bytes(b"x")
    for i in range(cli.EXHAUSTIVE_MAX + 1):
        (big / f"IMG_{i}.jpg").write_bytes(b"x")
    assert cli.main(["init", str(tmp_path / "a"), "--images", str(small)]) == 0
    assert Project(tmp_path / "a").cfg.register.matcher == "exhaustive"
    assert "exhaustive (photo folder, 40 photos" in capsys.readouterr().out
    assert cli.main(["init", str(tmp_path / "b"), "--images", str(big)]) == 0
    assert Project(tmp_path / "b").cfg.register.matcher == "sequential"
    assert "not named in walking order" in capsys.readouterr().out


def test_prior_stage_runs_on_demo(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(DEMO, root)
    frames = root / "sections" / "room_r101" / "frames"
    frames.mkdir(parents=True)
    for i in range(10):
        (frames / f"f_{i + 1:05d}_{i * 240:06d}.jpg").write_bytes(b"")
    schemas.write_json(frames / "done.json", {"version": 1, "fps": 24.0, "count": 10})
    p = Project(root)
    st = {(s, n): v for s, n, v in status(p)}
    assert st[("room_r101", "extract")] == "done"
    assert st[("room_r101", "prior")] == "todo"
    assert st[("corridor1", "prior")] == "skip"          # no path
    ok = run_all(p, only_section="room_r101", echo=None)
    assert not ok                                          # register fails: no COLMAP path
    pri = json.loads((root / "sections" / "room_r101" / "colmap" / "priors.json").read_text(encoding="utf-8"))
    assert len(pri["frames"]) == 10
    log = (root / "logs" / "room_r101_register.log").read_text(encoding="utf-8")
    assert "COLMAP not found" in log


def test_pins_verify(tmp_path, monkeypatch):
    """P18-7: check --verify hashes the tools against docs/TOOLS_PIN.md (COLMAP.bat -> bin/colmap.exe)."""
    from indoorgs import pins
    doc = (Path(__file__).resolve().parents[1] / "docs" / "TOOLS_PIN.md").read_text(encoding="utf-8")
    assert all(h in doc for h in pins.PINS)                       # code and doc agree
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "colmap.exe").write_bytes(b"fake colmap")
    (tmp_path / "COLMAP.bat").write_text("x")
    assert pins.program_file("colmap", tmp_path / "COLMAP.bat") == tmp_path / "bin" / "colmap.exe"
    state, line = pins.verify("colmap", tmp_path / "COLMAP.bat")
    assert state == "different" and "not a pinned build" in line
    monkeypatch.setitem(pins.PINS, pins.sha256(tmp_path / "bin" / "colmap.exe"), ("colmap", "test build"))
    assert pins.verify("colmap", tmp_path / "COLMAP.bat")[0] == "pinned"
    assert pins.verify("brush", tmp_path / "bin" / "colmap.exe")[0] == "different"   # right hash, wrong tool
    assert pins.verify("brush", None)[0] == "missing"


def test_check_verify_flag(tmp_path, capsys):
    assert cli.main(["init", str(tmp_path / "p")]) == 0
    capsys.readouterr()
    cli.main(["check", str(tmp_path / "p"), "--verify"])
    out = capsys.readouterr().out
    assert "colmap:" in out and "brush:" in out


def test_trust_shows_what_a_tool_entry_runs(tmp_path, monkeypatch):
    """review 12-18: a bare name runs from PATH, a project-relative template sits under the project, so the trust bar
    shows those targets (not the GUI's current folder)."""
    from types import SimpleNamespace
    from indoorgs import trust
    monkeypatch.setattr(trust.shutil, "which", lambda v: f"/usr/bin/{v}" if v == "colmap" else None)
    cfg = SimpleNamespace(tools=SimpleNamespace(colmap="colmap", brush="nobrush", python="python"),
                          train=SimpleNamespace(lichtfeld_template="tpl/training_config.json"))
    out = trust.program_paths(cfg, tmp_path)
    assert out["colmap"] == "colmap (= /usr/bin/colmap)" and "not found on PATH" in out["brush"]
    assert str(tmp_path / "tpl/training_config.json") in out["train.lichtfeld_template"]
    assert "python" not in out


def test_rerun_checks_later_tools_first(tmp_path, capsys, monkeypatch):
    """--rerun extract also redoes registration: a missing COLMAP stops it before frames/ is moved aside
    (review 12-19)."""
    from test_g_tools_detect import no_machine_tools
    no_machine_tools(monkeypatch)
    (tmp_path / "hall.MP4").write_bytes(b"")
    root = tmp_path / "p"
    assert cli.main(["init", str(root), "--video", str(tmp_path / "hall.MP4")]) == 0
    frames = root / "sections" / "hall" / "frames"
    frames.mkdir(parents=True)
    (frames / "f_000001.jpg").write_bytes(b"x")
    capsys.readouterr()
    assert cli.main(["run", str(root), "--rerun", "extract"]) == 2
    assert "COLMAP not found" in capsys.readouterr().out
    assert (frames / "f_000001.jpg").exists()


def test_init_names_differ_beyond_case(tmp_path, monkeypatch):
    from test_g_tools_detect import no_machine_tools
    no_machine_tools(monkeypatch)
    for n in ("Hall.mp4", "hall.MP4"):
        (tmp_path / n.split(".")[0]).mkdir(exist_ok=True)
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    (tmp_path / "a" / "Hall.mp4").write_bytes(b""); (tmp_path / "b" / "hall.mp4").write_bytes(b"")
    root = tmp_path / "p"
    assert cli.main(["init", str(root), "--video", str(tmp_path / "a" / "Hall.mp4"),
                     "--video", str(tmp_path / "b" / "hall.mp4")]) == 0
    names = [s.name for s in Project(root).cfg.sections]
    assert len({n.casefold() for n in names}) == 2
