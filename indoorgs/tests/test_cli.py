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


def test_init_with_inputs_and_run_needs_tools(tmp_path, capsys, monkeypatch):
    from test_g_tools_detect import no_machine_tools
    no_machine_tools(monkeypatch)                            # a PC with COLMAP/Brush installed would find them
    (tmp_path / "lobby photos").mkdir()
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


def test_prior_stage_runs_on_demo(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(DEMO, root)
    frames = root / "sections" / "room_b117" / "frames"
    frames.mkdir(parents=True)
    for i in range(10):
        (frames / f"f_{i + 1:05d}_{i * 240:06d}.jpg").write_bytes(b"")
    schemas.write_json(frames / "done.json", {"version": 1, "fps": 24.0, "count": 10})
    p = Project(root)
    st = {(s, n): v for s, n, v in status(p)}
    assert st[("room_b117", "extract")] == "done"
    assert st[("room_b117", "prior")] == "todo"
    assert st[("corridor1", "prior")] == "skip"          # no path
    ok = run_all(p, only_section="room_b117", echo=None)
    assert not ok                                          # register fails: no COLMAP path
    pri = json.loads((root / "sections" / "room_b117" / "colmap" / "priors.json").read_text(encoding="utf-8"))
    assert len(pri["frames"]) == 10
    log = (root / "logs" / "room_b117_register.log").read_text(encoding="utf-8")
    assert "COLMAP not found" in log
