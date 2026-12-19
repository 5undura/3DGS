"""Robustness fixes (review 12-19): partial import, moved-project image links, --rerun restore, section names,
extract staleness / truncated video, own-pid run.lock, interrupted train rerun, python -m, JSON replace retry."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from indoorgs import config, schemas
from indoorgs.colmap import import_model as im, model as cm, runner
from indoorgs.colmap.runner import ToolResult
from indoorgs.project import Project
from indoorgs.stages import base, diagnose, extract, finetune as F
from indoorgs.stages.base import StageContext, run_all
from indoorgs.stages.merge import Merge
from indoorgs.stages.train import Train
from a_fixtures import make_model, make_project, write_brush_ply

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="symlink test")


def _ctx(root):
    p = Project(root)
    sec, paths = p.sections()[0]
    return p, StageContext(p, sec, paths, lambda m: None)


# 1 ---------------- import: images first, sparse/0 last, partial data moved aside
def _old_registration(tmp_path, n=8):
    src = tmp_path / "old" / "data"
    m = make_model(n)
    cm.write_model(m, src / "sparse" / "0")
    (src / "images").mkdir()
    for i in m.images.values():
        (src / "images" / i.name).write_bytes(b"jpg")
    return src


def test_import_failed_copy_leaves_no_done_data(tmp_path, monkeypatch):
    src = _old_registration(tmp_path)
    real, calls = im._link, []

    def flaky(a, b, hardlink=False):
        calls.append(a)
        if len(calls) == 3:
            raise OSError("disk full")
        return real(a, b, hardlink)
    monkeypatch.setattr(im, "_link", flaky)
    data = tmp_path / "data"
    with pytest.raises(OSError):
        im.import_model(str(src), tmp_path, "s1", data)
    assert not data.exists()                                       # register would see sparse/0 = done
    aside = [d for d in tmp_path.iterdir() if d.name.startswith("data_failed_")]
    assert len(aside) == 1 and not (aside[0] / "sparse" / "0").exists()
    assert len(list((src / "images").iterdir())) == 8              # source untouched
    monkeypatch.setattr(im, "_link", real)
    rec = im.import_model(str(src), tmp_path, "s1", data)
    assert rec["registered"] == 8 and (data / "sparse" / "0" / "images.bin").is_file()
    assert len(list((data / "images").iterdir())) == 8 and not (data / "sparse_0_tmp").exists()


def test_import_interrupt_moves_partial_aside(tmp_path, monkeypatch):
    src = _old_registration(tmp_path)
    monkeypatch.setattr(im, "_link", lambda a, b, hardlink=False: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        im.import_model(str(src), tmp_path, "s1", tmp_path / "data")
    assert not (tmp_path / "data").exists()


# 2 ---------------- image links survive a moved / copied project
@posix_only
def test_link_images_is_relative_and_survives_move(tmp_path):
    a = tmp_path / "a" / "sections" / "s1"
    (a / "data" / "images").mkdir(parents=True)
    (a / "data" / "images" / "x.jpg").write_bytes(b"1")
    assert diagnose.link_images(a / "data" / "images", a / "data_clean" / "images") == "symlink"
    assert not os.path.isabs(os.readlink(a / "data_clean" / "images"))
    shutil.move(str(tmp_path / "a"), str(tmp_path / "b"))
    b = tmp_path / "b" / "sections" / "s1"
    assert (b / "data_clean" / "images" / "x.jpg").read_bytes() == b"1"
    assert diagnose.check_image_link(b / "data_clean" / "images", b / "data" / "images")


@posix_only
def test_old_absolute_link_in_copied_project_is_relinked(tmp_path):
    root = make_project(tmp_path / "p")
    p, ctx = _ctx(root)
    ps = ctx.paths
    cm.write_model(make_model(5), ps.data / "sparse" / "0")
    cm.write_model(make_model(5), ps.data_clean / "sparse" / "0")
    (ps.data / "images").mkdir()
    (ps.data / "images" / "x.jpg").write_bytes(b"old")
    os.symlink((ps.data / "images").resolve(), ps.data_clean / "images")      # older versions: absolute link
    ps.diagnose.write_text(json.dumps({"version": 1, "excluded": []}))
    shutil.copytree(root, tmp_path / "q", symlinks=True)
    p2, ctx2 = _ctx(tmp_path / "q")
    (ctx2.paths.data / "images" / "x.jpg").write_bytes(b"new")
    link = ctx2.paths.data_clean / "images"
    assert link.resolve() == (ps.data / "images").resolve()                    # still the old copy
    assert diagnose.Diagnose().is_done(ctx2)
    assert link.resolve() == (ctx2.paths.data / "images").resolve()
    assert (link / "x.jpg").read_bytes() == b"new"
    assert (ps.data / "images" / "x.jpg").read_bytes() == b"old"               # old project untouched
    # link to a folder that is gone and no images here -> not done (cannot fix)
    shutil.move(str(ctx2.paths.data / "images"), str(ctx2.paths.data / "images_skip"))
    assert not diagnose.check_image_link(link, ctx2.paths.data / "images")


# 3 ---------------- --rerun that cannot run keeps the previous result
def test_rerun_extract_without_video_keeps_frames(tmp_path):
    root = make_project(tmp_path / "p")                     # v.mp4 does not exist
    p, ctx = _ctx(root)
    before = sorted(f.name for f in ctx.paths.frames.iterdir())
    assert not run_all(p, until="extract", echo=None, rerun="extract")
    assert sorted(f.name for f in ctx.paths.frames.iterdir()) == before
    assert not [d for d in ctx.paths.root.iterdir() if d.name.startswith("frames_prev_")]
    assert base.status(p)[0][2] == "done"


def test_rerun_restores_nothing_once_the_stage_wrote_output(tmp_path):
    class St(base.Stage):
        name = "x"

        def outputs(self, ctx):
            return [ctx.paths.root / "a", ctx.paths.root / "b"]

        def run(self, ctx):
            (ctx.paths.root / "a").write_text("new")
            return base.StageResult(False, "failed after writing a")
    root = make_project(tmp_path / "p")
    p, ctx = _ctx(root)
    for n in "ab":
        (ctx.paths.root / n).write_text("old")
    st = St()
    moved = base.move_prev(st, ctx)
    st.run(ctx)
    base.restore_prev(st, ctx, moved)
    assert (ctx.paths.root / "a").read_text() == "new" and not (ctx.paths.root / "b").exists()


def test_merge_missing_section_ply_keeps_building(tmp_path):
    root = make_project(tmp_path / "p")
    p, _ = _ctx(root)
    p.building_ply.parent.mkdir(parents=True, exist_ok=True)
    p.building_ply.write_bytes(b"old building")
    res = Merge().run(StageContext(p, None, None, lambda m: None))
    assert not res.ok and "missing section PLY" in res.message
    assert p.building_ply.read_bytes() == b"old building"
    assert not [f for f in p.building_ply.parent.iterdir() if "_prev_" in f.name]


# 4 ---------------- section names
@pytest.mark.parametrize("names", [["A", "a"], ["Hall", "hall"]])
def test_section_names_differing_in_case_rejected(names):
    with pytest.raises(config.ConfigError, match="duplicate section name"):
        config.parse({"sections": [{"name": n, "video": f"{n}1.mp4"} for n in names]})


@pytest.mark.parametrize("name", ["CON", "nul", "Aux", "prn", "COM1", "com9", "LPT1", "lpt9"])
def test_windows_reserved_section_names_rejected(name):
    with pytest.raises(config.ConfigError, match="reserved"):
        config.parse({"sections": [{"name": name, "video": "a.mp4"}]})


@pytest.mark.parametrize("name", ["COM10", "CONSOLE", "con1", "LPT0", "nulls"])
def test_names_like_reserved_ones_allowed(name):
    assert config.parse({"sections": [{"name": name, "video": "a.mp4"}]}).sections[0].name == name


# 5 ---------------- extract: changed min_diff / sharp_ratio reported stale
def test_extract_stale_on_pick_settings(tmp_path):
    root = make_project(tmp_path / "p")
    p, ctx = _ctx(root)
    e = p.cfg.extract
    rec = {"version": 1, "video": ctx.section.video, "count": 30,
           "args": {"min_diff": e.min_diff, "sharp_ratio": e.sharp_ratio, "max_frames": e.max_frames}}
    ctx.paths.frames_done.write_text(json.dumps(rec))
    assert extract.Extract().stale_settings(ctx) is None
    rec["args"]["min_diff"] = e.min_diff + 2
    ctx.paths.frames_done.write_text(json.dumps(rec))
    assert extract.Extract().stale_settings(ctx) == "extract.min_diff"
    rec["args"]["sharp_ratio"] = 0.5
    ctx.paths.frames_done.write_text(json.dumps(rec))
    assert extract.Extract().stale_settings(ctx) == "extract.min_diff, extract.sharp_ratio"
    assert "extract.min_diff" in base.stale_results(p)[("s1", "extract")]


# 6 ---------------- truncated video warned
def test_truncated_note():
    assert extract.truncated_note(100, 100) is None and extract.truncated_note(96, 100) is None
    assert extract.truncated_note(100, 0) is None                   # header unknown
    assert "truncated" in extract.truncated_note(40, 100)


def test_extract_reports_truncated_video(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    (root / "v.mp4").write_bytes(b"video")
    shutil.rmtree(root / "sections" / "s1" / "frames")
    p, ctx = _ctx(root)

    def pick(video, out, a, log):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "f_00001_000000.jpg").write_bytes(b"j")
        return {"version": 1, "video": video, "fps": 30.0, "total_frames": 500, "header_frames": 1000, "count": 1,
                "forced": 0, "args": {}}
    monkeypatch.setattr(extract, "pick_frames", pick)
    res = extract.Extract().run(ctx)
    assert res.ok and "truncated" in res.message
    assert "truncated" in json.loads(ctx.paths.frames_done.read_text())["truncated"]


# 7 ---------------- run.lock with this process's pid but not held here = stale
def test_own_pid_lock_file_is_stale(tmp_path):
    root = make_project(tmp_path / "p")
    p = Project(root)
    p.logs.mkdir(parents=True, exist_ok=True)
    (p.logs / "run.lock").write_text(json.dumps({"pid": os.getpid(), "started": "2026-01-01T00:00:00"}))
    with base.run_lock(p):
        with pytest.raises(base.AlreadyRunning, match="in this program"):
            with base.run_lock(p):
                pass
        assert (p.logs / "run.lock").exists()
    assert not (p.logs / "run.lock").exists()
    with base.run_lock(p):                                   # released: can be taken again
        pass


# 8 ---------------- interrupted --rerun train reuses its number
def test_interrupted_train_rerun_reuses_folder(tmp_path):
    root = make_project(tmp_path / "p", extra_yaml="train: {trainer: brush, preset: fast}\n")
    p, ctx = _ctx(root)
    first = ctx.paths.train_run("brush", "fast")
    write_brush_ply(first / "splat.ply", 5)
    (first / "eval.json").write_text("{}")
    (first / "stats.json").write_text("{}")
    ctx.rerun = True
    assert Train()._target(ctx).name == "brush_fast_2"
    (ctx.paths.train / "brush_fast_2").mkdir()                       # cut off: no splat.ply
    (ctx.paths.train / "brush_fast_2" / "train_log.txt").write_text("x")
    assert ctx.paths.latest_train_run("brush", "fast") == first
    assert Train()._target(ctx).name == "brush_fast_2"               # not _3


# 9 ---------------- python -m indoorgs
def test_python_m_indoorgs():
    r = subprocess.run([sys.executable, "-m", "indoorgs", "--version"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "indoorgs" in r.stdout


# 10 ---------------- JSON replace retry; finetune view removed on cancel
def test_write_json_retries_permission_error(tmp_path, monkeypatch):
    monkeypatch.setattr(schemas, "REPLACE_WAIT_S", 0.0)
    real, fails = Path.replace, [2]

    def flaky(self, target):
        if fails[0]:
            fails[0] -= 1
            raise PermissionError("in use")
        return real(self, target)
    monkeypatch.setattr(Path, "replace", flaky)
    schemas.write_json(tmp_path / "a.json", {"x": 1})
    assert json.loads((tmp_path / "a.json").read_text()) == {"x": 1}
    fails[0] = 99
    with pytest.raises(PermissionError):
        schemas.write_json(tmp_path / "a.json", {"x": 2})
    assert json.loads((tmp_path / "a.json").read_text()) == {"x": 1}


def test_finetune_view_removed_on_cancel(tmp_path, monkeypatch):
    from test_i_finetune import HELP_FULL, setup
    p, ctx, run = setup(tmp_path)

    def fake(cmd, *a, **k):
        if "--help" in cmd:
            return ToolResult(0, [HELP_FULL])
        raise runner.Cancelled
    monkeypatch.setattr(runner, "run", fake)
    with pytest.raises(runner.Cancelled):
        F.Finetune().run(ctx)
    view = run / F.FT_DIR / F.DATA_VIEW
    assert not (view / "images").is_symlink()
    assert len(list((ctx.paths.data_clean / "images").iterdir())) == 10
