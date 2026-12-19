"""Windows-specific defects (CI on windows-latest, Python 3.10-3.13): image links whose source is gone, junctions on
3.10/3.11, PermissionError on rename/replace, non-UTF-8 consoles, case-only renames, read-only trees, .bat quoting.
Every test runs on both Linux and Windows (platform differences are monkeypatched)."""
import io
import os
import stat
import sys
import types
from pathlib import Path

import pytest

from indoorgs import cli, fsutil
from indoorgs.colmap import model as cm, runner
from indoorgs.project import Project
from indoorgs.stages import base, diagnose
from indoorgs.stages.base import StageContext
from a_fixtures import make_model, make_project

PKG = Path(__file__).resolve().parents[1]


@pytest.fixture
def no_wait(monkeypatch):
    monkeypatch.setattr(fsutil, "REPLACE_WAIT_S", 0.0)


def _flaky(monkeypatch, name, fails):
    """Path.<name> raises PermissionError the first `fails` times."""
    real, left = getattr(Path, name), [fails]

    def f(self, target):
        if left[0]:
            left[0] -= 1
            raise PermissionError("in use")
        return real(self, target)
    monkeypatch.setattr(Path, name, f)
    return left


def _ctx(root):
    p = Project(root)
    sec, paths = p.sections()[0]
    logs = []
    return p, StageContext(p, sec, paths, logs.append), logs


# 1 / 12 ---------------- link_images
def test_link_images_missing_source_raises_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="image folder"):
        diagnose.link_images(tmp_path / "gone" / "images", tmp_path / "data_seed" / "images")
    assert not os.path.lexists(tmp_path / "data_seed" / "images")       # no dangling link left (Linux symlink)


def test_link_images_copy_fallback_into_existing_folder(tmp_path, monkeypatch):
    """Windows path: no junction, hard links fail half way, the cleanup leaves files -> copytree must still work."""
    src = tmp_path / "data" / "images"
    src.mkdir(parents=True)
    for n in ("a.jpg", "b.jpg"):
        (src / n).write_bytes(n.encode())
    dst = tmp_path / "data_clean" / "images"
    fake = types.ModuleType("_winapi")

    def no_junction(*a):
        raise OSError("no junction")
    fake.CreateJunction = no_junction
    monkeypatch.setitem(sys.modules, "_winapi", fake)
    monkeypatch.setattr(diagnose.sys, "platform", "win32")
    real_link, n = os.link, [0]

    def link(a, b, *k, **kw):
        n[0] += 1
        if n[0] > 1:
            raise OSError("cross-device")
        return real_link(a, b, *k, **kw)
    monkeypatch.setattr(diagnose.os, "link", link)
    monkeypatch.setattr(diagnose.shutil, "rmtree", lambda *a, **k: None)     # e.g. a file held open stays
    assert diagnose.link_images(src, dst) == "copy"
    assert sorted(f.name for f in dst.iterdir()) == ["a.jpg", "b.jpg"]
    assert (dst / "b.jpg").read_bytes() == b"b.jpg"


# 2 ---------------- junctions on Python 3.10/3.11 (no os.path.isjunction)
def test_junction_seen_without_isjunction(tmp_path, monkeypatch):
    d = tmp_path / "j"
    d.mkdir()
    monkeypatch.delattr(os.path, "isjunction", raising=False)
    real = os.lstat

    class St:
        def __init__(self, s, attrs):
            self._s, self.st_file_attributes = s, attrs

        def __getattr__(self, k):
            return getattr(self._s, k)
    monkeypatch.setattr(os, "lstat", lambda p, *a, **k: St(real(p, *a, **k), stat.FILE_ATTRIBUTE_REPARSE_POINT)
                        if Path(p) == d else real(p, *a, **k))
    assert fsutil.is_dir_link(d) and diagnose._is_link(d)
    assert not fsutil.is_dir_link(tmp_path)
    from indoorgs.stages import finetune
    assert finetune._is_dir_link is fsutil.is_dir_link                    # one shared helper


# 3 ---------------- check_image_link with the source gone: noted, stage decides
def test_check_image_link_missing_source_logs(tmp_path, monkeypatch):
    dst = tmp_path / "data_seed" / "images"
    dst.parent.mkdir()
    monkeypatch.setattr(diagnose, "_is_link", lambda p: True)
    logs = []
    assert not diagnose.check_image_link(dst, tmp_path / "data_clean" / "images", logs.append)
    assert any("missing" in m and "cannot relink" in m for m in logs)


# 1 / 13 ---------------- walls: reruns when data_clean's model changed; clear failure when images are gone
def test_walls_rerun_when_model_changed_and_clear_error_without_images(tmp_path):
    from test_z_review11 import no_floor_project
    from indoorgs.stages import walls as ws
    pr, sp, _ = no_floor_project(tmp_path)
    ctx = StageContext(pr, pr.cfg.sections[0], sp, lambda m: None)
    assert ws.Walls().run(ctx).ok and ws.Walls().is_done(ctx)
    m = cm.read_model(sp.data_clean / "sparse" / "0")
    drop = sorted(m.images)[-1]
    cm.write_model(cm.remove_images(m, {m.images[drop].name})[0], sp.data_clean / "sparse" / "0")
    assert not ws.Walls().is_done(ctx)                                     # planes.json from the old model
    y = pr.root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("seed: false", "seed: true"), encoding="utf-8")
    pr2 = Project(pr.root)
    ctx2 = StageContext(pr2, pr2.cfg.sections[0], pr2.section("a"), lambda m: None)
    (sp.data_clean / "images").rmdir()
    r = ws.Walls().run(ctx2)
    assert not r.ok and "images" in r.message and "missing" in r.message


# 4 ---------------- move_aside retries; move_prev rolls back and fails the stage instead of aborting run_all
def test_move_aside_retries_permission_error(tmp_path, monkeypatch, no_wait):
    d = tmp_path / "data_clean"
    d.mkdir()
    _flaky(monkeypatch, "rename", 2)
    new = runner.move_aside(d, "prev")
    assert new is not None and new.is_dir() and not d.exists()


def test_move_prev_rolls_back_and_run_all_reports_failure(tmp_path, monkeypatch, no_wait):
    class St(base.Stage):
        name = "x"

        def outputs(self, ctx):
            return [ctx.paths.root / "a", ctx.paths.root / "b"]

        def run(self, ctx):
            return base.StageResult(True, "ran")
    root = make_project(tmp_path / "p")
    p, ctx, logs = _ctx(root)
    for n in "ab":
        (ctx.paths.root / n).write_text("old")
    real = runner.move_aside

    def held(path, tag="failed"):
        if Path(path).name == "b":
            raise PermissionError("b is open in a viewer")
        return real(path, tag)
    monkeypatch.setattr(runner, "move_aside", held)
    with pytest.raises(base.PrevMoveError, match="could not move"):
        base.move_prev(St(), ctx)
    assert (ctx.paths.root / "a").read_text() == "old"                      # put back
    assert not [f for f in ctx.paths.root.iterdir() if f.name.startswith("a_prev")]
    monkeypatch.setattr(base, "all_stages", lambda: [St()])
    lines = []
    assert base.run_all(p, echo=lines.append, rerun="x") is False          # failed result, no exception
    assert any("could not move" in m for m in lines)
    assert (ctx.paths.root / "a").read_text() == "old"


# 11 ---------------- stale lock that cannot be removed
def test_stale_lock_unremovable_is_already_running(tmp_path, monkeypatch):
    lock = tmp_path / "run.lock"
    lock.write_text('{"pid": 0}', encoding="utf-8")
    real = Path.unlink

    def unlink(self, *a, **k):
        if self == lock:
            raise PermissionError("held open")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(base.AlreadyRunning, match="could not remove"):
        base._take_lock(lock)


# 5 ---------------- non-UTF-8 console / redirected output; tool output in the locale code page
def test_redirected_stdout_in_cp1252_never_raises():
    buf = io.BytesIO()
    s = io.TextIOWrapper(buf, encoding="cp1252")
    cli.setup_streams([s])
    print("복도 → done", file=s)
    s.flush()
    assert b"\\ubcf5" in buf.getvalue() and b"done" in buf.getvalue()
    u = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    cli.setup_streams([u])
    assert u.errors == "strict"                                             # UTF-8 streams unchanged


def test_tool_output_falls_back_to_locale(monkeypatch):
    import locale
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "cp949")
    assert runner.decode_line("오류: 파일 없음\r\n".encode("cp949")) == "오류: 파일 없음\r\n"
    assert runner.decode_line("ok ✓".encode("utf-8")) == "ok ✓"
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "no-such-codec")
    assert runner.decode_line(b"\xff ok").endswith(" ok")


# 6 ---------------- one replace-with-retry for every atomic write
def test_atomic_writers_retry_permission_error(tmp_path, monkeypatch, no_wait):
    import numpy as np
    from indoorgs import plyio
    from indoorgs.gui import yamlio
    _flaky(monkeypatch, "replace", 2)
    yamlio.write_atomic(tmp_path / "project.yaml", "a: 1\n")
    assert (tmp_path / "project.yaml").read_text(encoding="utf-8") == "a: 1\n"
    _flaky(monkeypatch, "replace", 2)
    data = np.zeros(3, [("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    plyio.write(tmp_path / "a.ply", plyio.GaussianPly(data, []))
    assert plyio.read_header(tmp_path / "a.ply").count == 3
    left = _flaky(monkeypatch, "replace", 99)
    with pytest.raises(PermissionError):
        fsutil.replace_retry(tmp_path / "a.ply", tmp_path / "b.ply")
    assert left[0] == 99 - fsutil.REPLACE_TRIES


# 7 ---------------- upload: .part that cannot be removed after the hard link is not a 409
def test_upload_part_unlink_failure_is_not_conflict(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import shutil
    from fastapi.testclient import TestClient
    from indoorgs.gui.server import create_app
    root = tmp_path / "demo"
    shutil.copytree(PKG / "examples" / "demo", root)
    real = Path.unlink

    def unlink(self, *a, **k):
        if self.name.endswith(".part") and self.exists() and self.stat().st_nlink > 1:
            raise PermissionError("scanner holds it")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", unlink)
    r = TestClient(create_app(root)).post("/api/videos/upload?filename=hall.mp4", content=b"123")
    assert r.status_code == 200, r.text
    assert (root / "videos" / "hall.mp4").read_bytes() == b"123"


# 9 ---------------- case-only rename
def test_rename_section_case_only(tmp_path, monkeypatch):
    from indoorgs.gui import workspace
    (tmp_path / "project.yaml").write_text("tools: {colmap: null}\nsections:\n  - name: room1\n    video: v.mp4\n",
                                           encoding="utf-8")
    (tmp_path / "sections" / "room1").mkdir(parents=True)
    (tmp_path / "sections" / "room1" / "path.json").write_text("{}", encoding="utf-8")
    real_exists, real_same = Path.exists, workspace._same_entry
    # model a case-insensitive disk on Linux: sections/Room1 "exists" and is the same folder as sections/room1
    if sys.platform not in ("win32", "darwin"):           # case-sensitive here: simulate
        def exists(self, *a, **k):
            if self.name == "Room1" and self.parent.name == "sections":
                return real_exists(self.with_name("room1")) or real_exists(self)
            return real_exists(self, *a, **k)
        monkeypatch.setattr(Path, "exists", exists)
        monkeypatch.setattr(workspace, "_same_entry",
                            lambda a, b: a.name.casefold() == b.name.casefold() or real_same(a, b))
    out = workspace.rename_section(tmp_path / "project.yaml", tmp_path, "room1", "Room1")
    assert out == {"name": "Room1", "old": "room1"}
    names = [p.name for p in (tmp_path / "sections").iterdir()]
    assert names == ["Room1"]
    assert (tmp_path / "sections" / "Room1" / "path.json").is_file()


# 10 ---------------- read-only trees
def test_rmtree_force_removes_read_only(tmp_path):
    d = tmp_path / "t"
    (d / "sub").mkdir(parents=True)
    f = d / "sub" / "ro.jpg"
    f.write_bytes(b"x")
    os.chmod(f, stat.S_IREAD)
    fsutil.rmtree_force(d)
    assert not d.exists()


def test_rmtree_force_chmods_only_read_only_permission_errors(tmp_path, monkeypatch):
    d = tmp_path / "t"
    d.mkdir()
    (d / "ro").write_bytes(b"x")
    (d / "rw").write_bytes(b"x")
    os.chmod(d / "ro", stat.S_IREAD)
    real, chmods = os.unlink, []

    def unlink(p, *a, **k):
        name = os.path.basename(os.fsdecode(p))
        full = d / name
        if name == "ro" and not os.stat(full).st_mode & stat.S_IWRITE:
            raise PermissionError("read-only")
        if name == "rw":
            raise PermissionError("in use")                          # writable: not a read-only problem
        return real(p, *a, **k)
    real_chmod = os.chmod
    monkeypatch.setattr(os, "unlink", unlink)
    monkeypatch.setattr(os, "chmod", lambda p, m, *a, **k: (chmods.append(Path(p).name), real_chmod(p, m, *a, **k)))
    with pytest.raises(PermissionError):                            # 3.13 re-tags it with the folder path
        fsutil.rmtree_force(d)
    assert "rw" not in chmods


def test_evalsplit_rebuild_uses_read_only_tolerant_removal(tmp_path, monkeypatch):
    from test_x_evalsplit import data_dir, EVERY
    from indoorgs.trainers import evalsplit
    d = data_dir(tmp_path, make_model(20))
    out = tmp_path / "data_eval"
    evalsplit.build(d, out, "auto", EVERY)
    for f in (out / "images").iterdir():
        os.chmod(f, stat.S_IREAD)
    calls = []
    monkeypatch.setattr(evalsplit, "rmtree_force", lambda p: (calls.append(p), fsutil.rmtree_force(p)))
    evalsplit.build(d, out, "auto", EVERY)
    assert calls == [out] and (out / "sparse" / "0").is_dir()
    for f in (d / "images").iterdir():                                      # restore for tmp cleanup
        os.chmod(f, stat.S_IREAD | stat.S_IWRITE)


# 8 ---------------- .bat: ASCII, CRLF, trailing backslash dropped before quoting
def test_bat_files_ascii_crlf_and_strip_trailing_backslash():
    for f in (PKG / "windows").glob("*.bat"):
        b = f.read_bytes()
        assert b.isascii(), f.name
        assert b.count(b"\n") == b.count(b"\r\n"), f.name
    gui = (PKG / "windows" / "IndoorGS.bat").read_text()
    assert 'if "%PROJ:~-1%"=="\\" if not "%PROJ:~-2,1%"==":" set "PROJ=%PROJ:~0,-1%"' in gui
    assert gui.index("PROJ:~0,-1") < gui.index('gui "%PROJ%"')
    new = (PKG / "windows" / "new_project.bat").read_text()
    assert 'set "NAME=%NAME:~0,-1%"' in new and new.index("NAME:~0,-1") < new.index('set "TARGET=')
    assert 'set "INDOORGS_TOOLS=%INDOORGS_TOOLS:~0,-1%"' in new
    assert new.index("INDOORGS_TOOLS:~0,-1") < new.index('set SEARCH="%INDOORGS_TOOLS%"')
    attrs = (PKG / ".gitattributes").read_text()
    assert "*.bat text eol=crlf" in attrs
