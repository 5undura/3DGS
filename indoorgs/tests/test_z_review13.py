"""Review 13 (stages after registration) regression tests."""
from __future__ import annotations

import json

import numpy as np
import pytest

from a_fixtures import done_until_train as _done_until_train, fake_brush as _fake_brush, make_model, \
    train_setup as setup
from indoorgs import schemas
from indoorgs.colmap import model as cm
from indoorgs.stages import register
from indoorgs.stages.base import Cancelled, StageResult, run_all
from indoorgs.stages.walls import model_identity


@pytest.mark.parametrize("real_diagnose", [False, True])
def test_cut_off_register_rerun_does_not_keep_old_training(tmp_path, monkeypatch, real_diagnose):
    """1 [high]: --rerun register cancelled, then a plain run -> diagnose and train ran on the old registration.
    Register.run is replaced (cancel, then a new model written as COLMAP would). Diagnose.run is replaced by a stand-in
    that only copies data -> data_clean (real_diagnose False) or is the real stage (True)."""
    p, ctx, _ = setup(tmp_path)
    _done_until_train(ctx)
    d = schemas.read_json(ctx.paths.diagnose)
    schemas.write_json(ctx.paths.diagnose, {**d, "input_model": model_identity(ctx.paths.data_model)})
    steps = []
    _fake_brush(monkeypatch, steps)
    assert run_all(p, until="train", echo=None)
    first = schemas.read_json(ctx.paths.latest_train_run("brush", "fast") / "stats.json")["input_model"]
    assert first == model_identity(ctx.paths.data_clean / "sparse" / "0")
    mode = {"v": "cancel"}

    def fake_register(self, c):
        if mode["v"] == "cancel":
            raise Cancelled
        cm.write_model(make_model(10, start=(100.0, 50.0, 1.4)), c.paths.data / "sparse" / "0")
        if real_diagnose and not (c.paths.data / "images").is_dir():     # undistorted images, as image_undistorter
            import shutil
            shutil.copytree(c.paths.data_clean / "images", c.paths.data / "images")
        return StageResult(True, "new registration")
    monkeypatch.setattr(register.Register, "run", fake_register)
    from indoorgs.stages import diagnose

    def fake_diagnose(self, c):          # data_clean = data (the image-folder link is tested elsewhere)
        from indoorgs.colmap.runner import move_aside
        move_aside(c.paths.data_clean)
        cm.write_model(cm.read_model(c.paths.data_model), c.paths.data_clean / "sparse" / "0")
        if (c.paths.data / "images").is_dir():    # the real diagnose always links data_clean/images
            diagnose.link_images(c.paths.data / "images", c.paths.data_clean / "images")
        else:
            (c.paths.data_clean / "images").mkdir(parents=True)
        schemas.write_json(c.paths.diagnose, {"version": 1, "excluded": [],
                                              "input_model": model_identity(c.paths.data_model)})
        return StageResult(True, "diagnosed")
    if not real_diagnose:
        monkeypatch.setattr(diagnose.Diagnose, "run", fake_diagnose)
    assert not run_all(p, until="train", echo=None, rerun="register")
    mode["v"] = "ok"
    lines = []
    assert run_all(p, until="train", echo=lines.append), "\n".join(lines)
    log = "\n".join(lines)
    assert "diagnose: already done" not in log and "train: already done" not in log
    assert "older registration" in log
    new = cm.read_model(ctx.paths.data_model)
    clean = cm.read_model(ctx.paths.data_clean / "sparse" / "0")
    assert pytest.approx(clean.images[1].t) == new.images[1].t
    runs = sorted(ctx.paths.train.glob("brush_fast*"))
    assert len(runs) == 2 and (runs[0] / "splat.ply").exists()           # old run kept, new one beside it
    assert len(steps) == 2


def test_fill_ceiling_follows_tall_rooms_but_not_floaters():
    """2 [high]: an 8 m hall with the camera at 1.4 m got its ceiling clipped to 5.6 m -> opaque slab in mid-air."""
    import numpy as np
    from indoorgs.fillcore.backdrop import ceiling_height
    rng = np.random.default_rng(0)
    hall = np.concatenate([rng.uniform(1.4, 8.0, 3000), np.full(3000, 8.0)])
    assert ceiling_height(hall, 1.4) == pytest.approx(8.0, abs=0.05)
    room = np.concatenate([rng.uniform(1.4, 2.6, 3000), np.full(3000, 2.6), rng.uniform(6, 20, 30)])  # 0.5% floaters
    assert ceiling_height(room, 1.4) == pytest.approx(2.6, abs=0.05)
    assert ceiling_height(np.full(50, 9.0), 1.4) == pytest.approx(2.4 * 1.4)      # too few points: default


def test_fill_adds_no_mid_air_slab_in_a_tall_hall(tmp_path):
    import numpy as np
    from indoorgs import plyio
    from indoorgs.fillcore import colmap_io
    from indoorgs.stages.fill import make_fill
    rng = np.random.default_rng(0)
    H, W = 8.0, 10.0

    def surf(n):
        fl = np.c_[rng.uniform(0, W, (n, 2)), np.zeros(n)]
        ce = np.c_[rng.uniform(0, W, (n, 2)), np.full(n, H)]
        ws = []
        for ax, v in ((0, 0), (0, W), (1, 0), (1, W)):
            q = np.c_[rng.uniform(0, W, n), rng.uniform(0, W, n), rng.uniform(0, H, n)]
            q[:, ax] = v
            ws.append(q)
        return np.concatenate([fl, ce] + ws)
    t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    C = np.c_[5 + 3 * np.cos(t), 5 + 3 * np.sin(t), np.full(80, 1.4)]
    R = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
    q = plyio.mat_to_quat(R)
    ims = [dict(q=q, t=-R @ c, cam=1, name=f"f_{i:05d}.jpg") for i, c in enumerate(C)]
    colmap_io.write_model(tmp_path / "sparse" / "0", {1: dict(model=1, w=1920, h=1080,
                                                                params=[1000, 1000, 960, 540])}, ims, surf(4000))
    S = surf(200_000)
    tr = plyio.make(len(S), plyio.brush_names(2))
    for i, k in enumerate("xyz"):
        tr.data[k] = S[:, i]
    tr.data["opacity"] = 5.0
    tr.data["rot_0"] = 1.0
    for k in ("scale_0", "scale_1", "scale_2"):
        tr.data[k] = np.log(0.07)
    out, info = make_fill(tr, tmp_path / "sparse" / "0", tmp_path / "images", None, holes_only=True, log=lambda m: None)
    z = out.data[tr.n:]["z"]
    assert info["ceiling"] == pytest.approx(H, abs=0.2)
    assert not np.any((z > 0.5) & (z < H - 0.5))


def _two_sections(tmp_path, joint):
    from indoorgs.project import Project
    root = tmp_path / "p"
    root.mkdir(parents=True)
    (root / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\n  - {name: b, video: b.mp4}\n"
                                       f"joint: {{enabled: {joint}}}\n", encoding="utf-8")
    return Project(root)


def test_old_joint_result_is_not_the_final_ply(tmp_path):
    """3 [medium]: joint/building.ply stayed the final PLY after joint was turned off or merge was rebuilt."""
    import os
    import time
    from a_fixtures import write_brush_ply
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.qa import Qa
    p = _two_sections(tmp_path, "false")
    write_brush_ply(p.joint_ply, 5)
    p.qa_json.write_text('{"ok": true}')
    old = time.time() - 3600
    os.utime(p.joint_ply, (old, old))
    os.utime(p.qa_json, (old + 60, old + 60))
    write_brush_ply(p.building_ply, 50)
    assert p.final_ply() == p.building_ply
    assert not Qa().is_done(StageContext(p, None, None, print))
    p = _two_sections(tmp_path / "on", "true")
    write_brush_ply(p.building_ply, 50)
    write_brush_ply(p.joint_ply, 5)
    os.utime(p.building_ply, (old, old))
    assert p.final_ply() == p.joint_ply                       # joint on and newer: final
    os.utime(p.joint_ply, (old - 60, old - 60))
    assert p.final_ply() == p.building_ply                    # merge rebuilt after joint (run --until merge)


@pytest.mark.parametrize("record", ["relative", "absolute"])
def test_moving_a_finished_project_keeps_merge_done(tmp_path, record):
    """4 [medium]: layout.json source_ply was absolute -> after a move merge, link and joint all ran again."""
    import json
    import os
    import shutil
    import time
    from a_fixtures import write_brush_ply
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.merge import Merge, _rel_to, section_ply
    root = tmp_path / "house"
    root.mkdir()
    (root / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\n  - {name: b, video: b.mp4}\n"
                                       "fill: {enabled: false}\nfinetune: {enabled: false}\n", encoding="utf-8")
    p = Project(root)
    old = time.time() - 7200
    lay = {"version": 1, "sections": {}}
    for s, sp in p.sections():
        f = sp.train / "brush_default" / "splat.ply"
        write_brush_ply(f, 5)
        os.utime(f, (old, old))
        src = section_ply(p, s, sp)
        lay["sections"][s.name] = {"matrix_4x4": np.eye(4).tolist(), "source": "manual", "ply": str(src),
                                   "source_ply": _rel_to(src, root) if record == "relative" else str(src)}
    write_brush_ply(p.building_ply, 10)
    p.layout_json.write_text(json.dumps(lay))
    shutil.move(str(root), str(tmp_path / "house_final"))
    q = Project(tmp_path / "house_final")
    ctx = StageContext(q, None, None, lambda m: None)
    assert Merge._inputs_changed(ctx, q.building_ply.stat().st_mtime) is None
    assert Merge().is_done(ctx)
    f = q.root / "sections" / "b" / "train" / "brush_default" / "splat.ply"   # a real change still counts
    os.utime(f, (time.time() + 60, time.time() + 60))
    assert "newer" in Merge._inputs_changed(ctx, q.building_ply.stat().st_mtime)


def test_extra_args_replace_brush_defaults_in_both_forms():
    """6 [medium]: extra_args `--max-splats=500000` left Brush's default `--max-splats 1000000` on the command."""
    from indoorgs.stages.train import override_args
    cmd = ["brush", "data", "--max-splats", "1000000", "--sh-degree", "2", "--bg-mode=modulation", "--with-viewer",
           "--export-path", "run"]
    out = override_args(cmd, ["--max-splats=500000", "--sh-degree", "3", "--bg-mode=random", "--with-viewer"])
    assert out == ["brush", "data", "--export-path", "run",
                   "--max-splats=500000", "--sh-degree", "3", "--bg-mode=random", "--with-viewer"]
    assert override_args(cmd, []) == cmd
    # a bare flag in extra does not swallow the token after the same flag in cmd
    assert override_args(["b", "--flag", "pos"], ["--flag"]) == ["b", "pos", "--flag"]


def test_double_underscore_section_names(tmp_path):
    """7 [medium]: 'hall__1' (init from 'hall_ 1.mp4') crashed link/joint, which split names at the first '__'."""
    from indoorgs import config
    two = "sections:\n  - {name: %s, video: a.mp4}\n  - {name: b, video: b.mp4}\n"
    f = tmp_path / "project.yaml"
    for bad in ("hall__1", "hall_"):
        f.write_text(two % bad, encoding="utf-8")
        with pytest.raises(config.ConfigError, match="no '__'"):
            config.load(f)
    f.write_text("sections:\n  - {name: hall__1, video: a.mp4}\n", encoding="utf-8")
    assert config.load(f).sections[0].name == "hall__1"          # one section: no link/joint, still fine
    from indoorgs import cli
    v = tmp_path / "hall_ 1.mp4"
    v.write_bytes(b"x")
    w = tmp_path / "b.mp4"
    w.write_bytes(b"x")
    assert cli.main(["init", str(tmp_path / "proj"), "--video", str(v), "--video", str(w)]) == 0
    assert config.load(tmp_path / "proj" / "project.yaml").sections[0].name == "hall_1"


def test_joint_needs_brush_up_front_and_waits_for_link(tmp_path, monkeypatch):
    """8 [medium]: lichtfeld users without tools.brush failed at joint after hours of training; joint also trained
    on merge's placement after link had failed."""
    from indoorgs import cli
    from indoorgs.project import Project
    from indoorgs.stages import base
    root = tmp_path / "p"
    root.mkdir()
    (root / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\n  - {name: b, video: b.mp4}\n"
                                       "train: {trainer: lichtfeld}\n", encoding="utf-8")
    p = Project(root)
    assert any("joint training" in m for m in cli.missing_tools(p, {"joint"}))
    assert not any("joint training" in m for m in cli.missing_tools(p, {"merge"}))
    ran = []

    class Fake(base.Stage):
        scope = "project"

        def is_done(self, ctx):
            return False

        def run(self, ctx):
            ran.append(self.name)
            return base.StageResult(self.name != "link", self.name)
    stages = [type(n, (Fake,), {"name": n})() for n in ("merge", "link", "joint", "qa")]
    monkeypatch.setattr(base, "all_stages", lambda: stages)
    lines = []
    assert not base.run_all(p, echo=lines.append)
    assert ran == ["merge", "link", "qa"]
    assert any("skipped because link failed" in m for m in lines)


def test_plyio_reads_in_place_and_survives_non_ascii_comments(tmp_path):
    """11 [low]: read peaked at ~3x the file; a non-ASCII header comment crashed write and left *.ply.tmp."""
    import tracemalloc
    from indoorgs import plyio
    ply = plyio.make(200_000, plyio.brush_names(2))
    ply.data["x"] = np.arange(ply.n)
    ply.comments.append("made by 학습기")
    f = plyio.write(tmp_path / "a.ply", ply)
    assert not list(tmp_path.glob("*.tmp"))
    tracemalloc.start()
    back = plyio.read(f)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1.3 * f.stat().st_size
    assert np.array_equal(back.data["x"], ply.data["x"]) and back.n == ply.n
    out = plyio.merge_files(tmp_path / "m.ply", [(f, None), (f, np.eye(4))])
    assert out["count"] == 2 * ply.n and plyio.read(tmp_path / "m.ply").n == 2 * ply.n
    with pytest.raises(Exception):
        plyio.write(tmp_path / "bad.ply", plyio.GaussianPly(np.zeros(3, [("x", "<c16")]), []))
    assert not list(tmp_path.glob("*.tmp"))


def test_check_warns_on_small_gpus(tmp_path, monkeypatch, capsys):
    """10 [low]: 4-6 GB GPUs silently got the 8 GB budget."""
    from a_fixtures import make_project
    from indoorgs import cli
    from indoorgs.colmap import runner
    from indoorgs.colmap.runner import ToolResult
    root = make_project(tmp_path / "p")
    monkeypatch.setattr(runner, "run", lambda cmd, **k: ToolResult(0, ["COLMAP 4.2.1"]))
    monkeypatch.setenv("INDOORGS_VRAM_GB", "6")
    cli.main(["check", str(root)])
    assert "6 GB GPU" in capsys.readouterr().out
    monkeypatch.setenv("INDOORGS_VRAM_GB", "8")
    cli.main(["check", str(root)])
    assert "GB GPU: the smallest profile" not in capsys.readouterr().out


def test_changed_settings_are_noticed(tmp_path, monkeypatch):
    """5 [medium]: changed train/fill/link/joint settings were silently ignored by finished stages."""
    import os
    from a_fixtures import write_brush_ply
    from indoorgs import plyio
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.fill import fill_settings, fill_valid
    from indoorgs.stages.joint import Joint, joint_settings
    from indoorgs.stages.link import Link
    # train: run, change extra_args, run again -> warning (old result kept: training is hours)
    p, ctx, _ = setup(tmp_path)
    _done_until_train(ctx)
    steps = []
    _fake_brush(monkeypatch, steps)
    assert run_all(p, until="train", echo=None)
    y = p.config_path.read_text(encoding="utf-8").replace("train: {", "train: {extra_args: ['--max-splats=5'], ")
    p.config_path.write_text(y, encoding="utf-8")
    lines = []
    from indoorgs.project import Project as P
    assert run_all(P(p.root), until="train", echo=lines.append)
    assert any("train settings changed" in m and "train.extra_args" in m for m in lines) and len(steps) == 1
    # fill: cheap -> a fill.* change makes the old fill stale
    root = tmp_path / "f"
    root.mkdir()
    (root / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\ntrain: {trainer: lichtfeld}\n",
                                       encoding="utf-8")
    pr = Project(root)
    sp = pr.section("a")
    run = sp.train_run("lichtfeld", "default")
    write_brush_ply(run / "splat.ply", 3)
    write_brush_ply(sp.fill_ply, 4)
    os.utime(sp.fill_ply, (run.stat().st_mtime + 10,) * 2)
    schemas.write_json(sp.fill / "fill.json", {"version": 1, "source": str(run / "splat.ply"),
                                               "settings": fill_settings(pr)})
    assert fill_valid(pr, sp)
    (root / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\ntrain: {trainer: lichtfeld}\n"
                                       "fill: {holes_only: false}\n", encoding="utf-8")
    assert not fill_valid(Project(root), sp)
    # joint / link: warn
    j = _two_sections(tmp_path / "j", "true")
    j.joint.mkdir(parents=True)
    (j.joint / "joint.json").write_text(json.dumps({"settings": joint_settings(j)}), encoding="utf-8")
    jctx = StageContext(j, None, None, lambda m: None)
    assert Joint().stale_settings(jctx) is None
    j.cfg.joint.iters = 5
    assert Joint().stale_settings(jctx) == "joint.iters"
    assert Link().stale_settings(jctx) is None                       # no link.json: unknown


def test_report_shows_final_qa_link_and_is_rebuilt_after_a_failure(tmp_path, monkeypatch):
    """9 [medium-low]: report.html never showed qa/link results and kept the last good build after a failure."""
    from indoorgs.stages import base
    from indoorgs.stages.report import Report, build_html
    p = _two_sections(tmp_path, "true")
    schemas.write_json(p.qa_json, {"ok": False, "ply": str(p.building_ply), "gates": {"health": True, "placement": False},
                                   "warnings": ["b: only put <beside> the others"]})
    p.link_json.parent.mkdir(parents=True)
    p.link_json.write_text(json.dumps({"warnings": ["a moved 2 m"]}), encoding="utf-8")
    html = build_html(p)
    assert "Final result and QA" in html and "failed gates: placement" in html
    assert "only put &lt;beside&gt; the others" in html and "Link: 1 warning" in html

    class Bad(base.Stage):
        name = "train"

        def is_done(self, ctx):
            return False

        def run(self, ctx):
            return base.StageResult(False, "boom")
    monkeypatch.setattr(base, "all_stages", lambda: [Bad(), Report()])
    assert not base.run_all(p, echo=None)
    assert p.report.exists() and "Final result and QA" in p.report.read_text(encoding="utf-8")


@pytest.mark.parametrize("folder", ["scan #2", "100%25 done", "복도 1"])
def test_read_only_db_uri_survives_odd_folder_names(tmp_path, folder):
    """review 14 #6: a '#' in the path cut the URI (empty DB opened beside the folder); '%25' failed to open."""
    import sqlite3
    from contextlib import closing
    from indoorgs.colmap.revisit import ro_uri
    d = tmp_path / folder
    d.mkdir()
    with closing(sqlite3.connect(d / "db.db")) as c:
        c.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
        c.execute("INSERT INTO images VALUES (1, 'a.jpg')")
        c.commit()
    with closing(sqlite3.connect(ro_uri(d / "db.db"), uri=True)) as c:
        assert c.execute("SELECT name FROM images").fetchall() == [("a.jpg",)]
    assert sorted(p.name for p in tmp_path.iterdir()) == [folder]
