"""`indoorgs status` marks finished stages whose settings changed since (done*) and says how to redo them."""
from indoorgs import cli
from indoorgs.stages import base
from indoorgs.stages.train import Train


def _project(tmp_path):
    v = tmp_path / "a.mp4"
    v.write_bytes(b"x")
    assert cli.main(["init", str(tmp_path / "p"), "--video", str(v)]) == 0
    return tmp_path / "p"


def test_status_marks_changed_settings(tmp_path, monkeypatch, capsys):
    root = _project(tmp_path)
    capsys.readouterr()
    real = base.status

    def fake_status(p):
        return [(a, b, "done" if b in ("extract", "register", "train") and a != "*" else c)
                for a, b, c in real(p)]
    monkeypatch.setattr(cli, "status", fake_status)
    monkeypatch.setattr(Train, "stale_settings", lambda self, ctx: "train.preset fast -> default")
    assert cli.main(["status", str(root)]) == 0
    out = capsys.readouterr().out
    assert "done*" in out and "train.preset fast -> default" in out and "--rerun train" in out
    from indoorgs.project import Project
    st = base.stale_results(Project(root), fake_status(Project(root)))
    assert list(st.values()) == ["train.preset fast -> default"]


def test_status_without_changes_has_no_star(tmp_path, capsys):
    root = _project(tmp_path)
    capsys.readouterr()
    assert cli.main(["status", str(root)]) == 0
    assert "done*" not in capsys.readouterr().out


def test_a_failing_check_does_not_break_status(tmp_path, monkeypatch):
    root = _project(tmp_path)
    from indoorgs.project import Project

    def boom(self, ctx):
        raise RuntimeError("odd record")
    monkeypatch.setattr(Train, "stale_settings", boom)
    rows = [(s, n, "done") for s, n, _ in base.status(Project(root))]
    assert base.stale_results(Project(root), rows) == {}
