"""Front-of-pipeline fixes (extract · prior · poses · register): synthetic, fast."""
import json
import shutil
import sqlite3
import struct
import subprocess
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from indoorgs.colmap import database, external_poses as xp, model as cm, pair_verify, runner
from indoorgs.pathing import done_times, frame_time
from indoorgs.project import Project
from indoorgs.stages import extract as ex
from indoorgs.stages.base import StageContext
from indoorgs.stages.register import Register, best_model
from a_fixtures import FakeRunner, arg, colmap_handlers, make_model, make_project

FFMPEG = shutil.which("ffmpeg")


def ctx_of(root):
    p = Project(root)
    sec, paths = p.sections()[0]
    logs = []
    return StageContext(p, sec, paths, logs.append), logs


# ---------------------------------------------------------------- 2) variable frame rate
def test_frame_time_uses_recorded_times_else_old_formula():
    times = {"f_00002_000030.jpg": 1.0}
    assert frame_time("f_00002_000030.jpg", 7.2, times) == 1.0
    assert frame_time("f_00003_000036.jpg", 7.2, times) == pytest.approx(5.0)      # not recorded: index / fps
    assert frame_time("f_00002_000030.jpg", 10.0) == 3.0                           # old done.json: unchanged
    assert done_times({"fps": 10}) is None and done_times({"times_s": {"a": "x"}}) is None
    assert done_times({"times_s": {"a": 1}}) == {"a": 1.0}


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf"), 5000, None])
def test_check_fps_refuses_absurd(fps):
    with pytest.raises(ValueError, match="frame rate"):
        ex.check_fps(fps, "v.mp4")


def test_check_fps_ok():
    assert ex.check_fps(29.97) == 29.97


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
def test_vfr_video_records_timestamps(tmp_path):
    v = tmp_path / "vfr.mp4"
    # 30 frames at 30 fps (0..1 s), then 60 frames 0.2 s apart: OpenCV reports the average 7.2 fps
    r = subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=30:duration=3",
                        "-vf", "setpts='if(lt(N,30),N/30,1+(N-30)/5)/TB'", "-fps_mode", "vfr", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(v)], capture_output=True)
    if r.returncode or not v.is_file():
        pytest.skip(f"ffmpeg could not write the test video: {r.stderr[-200:]!r}")
    logs = []
    d = ex.pick_frames(str(v), tmp_path / "fr", ex.PickArgs(min_diff=0.5), logs.append)
    ts = d["times_s"]
    assert d["vfr"] is True and len(ts) == d["count"]
    name = next(n for n in ts if n.endswith("_000045.jpg") or n.endswith("_000060.jpg"))
    i = int(name.split("_")[2].split(".")[0])
    assert ts[name] == pytest.approx(1 + (i - 30) / 5, abs=0.01)                 # not i / 7.2
    assert d["duration_s"] == pytest.approx(13.0, abs=0.05)
    assert any("variable frame rate" in m for m in logs)


def test_prior_duration_prefers_duration_s(tmp_path):
    from indoorgs.stages.prior import video_duration
    root = make_project(tmp_path / "p")
    ctx, _ = ctx_of(root)
    ctx.paths.frames_done.write_text(json.dumps({"fps": 10.0, "total_frames": 100}), encoding="utf-8")
    assert video_duration(ctx.paths) == 10.0
    ctx.paths.frames_done.write_text(json.dumps({"fps": 10.0, "total_frames": 100, "duration_s": 13.0}),
                                     encoding="utf-8")
    assert video_duration(ctx.paths) == 13.0


# ---------------------------------------------------------------- 13) HDR
@pytest.mark.skipif(not (FFMPEG and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed")
def test_hdr_note(tmp_path):
    from indoorgs.videoprobe import hdr_note
    v = tmp_path / "hlg.mp4"
    r = subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=1",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-color_trc", "arib-std-b67", str(v)],
                       capture_output=True)
    if r.returncode:
        pytest.skip("ffmpeg could not write the test video")
    from indoorgs.videoprobe import color_transfer
    if color_transfer(v, shutil.which("ffprobe")) != "arib-std-b67":
        pytest.skip("this ffmpeg build did not tag the transfer function")  # parser covered by the fake-ffprobe test
    assert "HDR video (HLG)" in hdr_note(v, shutil.which("ffprobe"))


def test_hdr_note_from_ffprobe_output(tmp_path, monkeypatch):
    """Parser and warning without depending on how an ffmpeg build tags test videos."""
    import subprocess as sp
    from indoorgs import videoprobe

    def fake_run(cmd, **k):
        return sp.CompletedProcess(cmd, 0, stdout="smpte2084\n", stderr="")
    monkeypatch.setattr(sp, "run", fake_run)
    note = videoprobe.hdr_note(tmp_path / "v.mp4", ffprobe="ffprobe")
    assert note and "PQ" in note


def test_hdr_note_without_ffprobe(tmp_path):
    from indoorgs.videoprobe import hdr_note
    assert hdr_note(tmp_path / "x.mp4", ffprobe=str(tmp_path / "no_ffprobe")) is None


# ---------------------------------------------------------------- 3) natural photo order, 12) warning prefix
def test_list_photos_natural_order(tmp_path):
    for n in ("IMG_10.jpg", "img_2.JPG", "IMG_1.jpg", "IMG_100.png", "a.txt"):
        (tmp_path / n).write_bytes(b"x")
    assert [f.name for f in ex.list_photos(tmp_path)] == ["IMG_1.jpg", "img_2.JPG", "IMG_10.jpg", "IMG_100.png"]


def test_photo_other_size_logs_warning(tmp_path):
    import cv2
    src = tmp_path / "ph"
    src.mkdir()
    for k, (w, h) in enumerate([(64, 48), (64, 48), (64, 48), (50, 50)]):
        cv2.imwrite(str(src / f"p{k}.png"), np.full((h, w, 3), 40 * k, np.uint8))
    logs = []
    d = ex.pick_photos(src, tmp_path / "fr", 0, logs.append)
    assert d["count"] == 3 and d["order"] == "natural"
    assert any(m.startswith("warning: photos with another size") for m in logs)


# ---------------------------------------------------------------- 10) disk full
def test_disk_full_deletes_partial_frames(tmp_path, monkeypatch):
    import errno
    root = make_project(tmp_path / "p")
    (root / "v.mp4").write_bytes(b"x")
    ctx, _ = ctx_of(root)
    shutil.rmtree(ctx.paths.frames)

    def full(video, out, a, log):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "f_00001_000000.jpg").write_bytes(b"x")
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(ex, "pick_frames", full)
    res = ex.Extract().run(ctx)
    assert not res.ok and "drive is full" in res.message
    assert not ctx.paths.frames.exists()
    assert not any("failed" in q.name for q in ctx.paths.frames.parent.iterdir())


def test_done_json_write_failure_is_clean(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    (root / "v.mp4").write_bytes(b"x")
    ctx, _ = ctx_of(root)
    shutil.rmtree(ctx.paths.frames)
    monkeypatch.setattr(ex, "pick_frames", lambda v, o, a, log: (Path(o).mkdir(parents=True), {
        "count": 1, "total_frames": 1, "fps": 10.0})[1])
    monkeypatch.setattr(ex.schemas, "write_json", lambda p, d: (_ for _ in ()).throw(PermissionError("locked")))
    res = ex.Extract().run(ctx)
    assert not res.ok and "could not write" in res.message


# ---------------------------------------------------------------- 11) preflight
def test_preflight_no_cap_for_big_photos():
    from indoorgs import preflight
    assert preflight.PIX_MAX >= 48 / preflight.REF_MP


# ---------------------------------------------------------------- 5) truncated images.bin
def test_best_model_skips_truncated_models(tmp_path):
    sp = tmp_path / "sparse"
    cm.write_model(make_model(30), sp / "0")
    cm.write_model(make_model(10), sp / "1")
    cm.write_model(make_model(5), sp / "2")
    (sp / "3").mkdir()
    (sp / "3" / "images.bin").write_bytes(b"")                    # 0 bytes
    for f in ("cameras.bin", "points3D.bin"):
        shutil.copy(sp / "0" / f, sp / "3" / f)
    data = (sp / "0" / "images.bin").read_bytes()
    (sp / "0" / "images.bin").write_bytes(data[: len(data) // 2])  # header says 30, half the records
    with pytest.raises(ValueError):
        cm.check_images(sp / "0")
    with pytest.raises(ValueError):
        cm.count_images(sp / "3")
    assert cm.check_images(sp / "1") == 10
    d, n = best_model(sp)
    assert d.name == "1" and n == 10


def test_best_model_none_when_all_broken(tmp_path):
    sp = tmp_path / "sparse"
    (sp / "0").mkdir(parents=True)
    (sp / "0" / "images.bin").write_bytes(struct.pack("<Q", 4))
    assert best_model(sp) == (None, 0)


# ---------------------------------------------------------------- 4) registered fraction floor
def test_register_fails_below_min_registered(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, _ = ctx_of(root)
    h = colmap_handlers(n_images=6)                     # 6/30 = 20%
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    res = Register().run(ctx)
    assert not res.ok and "min_registered" in res.message and "exhaustive" in res.message
    assert not (ctx.paths.colmap / "mapper.done").exists() and not ctx.paths.data_model.exists()
    # turned off: the partial model is kept, with a warning in the result
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8") + "register: {min_registered: 0}\n", encoding="utf-8")
    ctx2, _ = ctx_of(root)
    res = Register().run(ctx2)
    assert res.ok and "warning: only 6/30" in res.message


def test_register_partial_warns_in_result(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, _ = ctx_of(root)
    monkeypatch.setattr(runner, "run", FakeRunner(colmap_handlers(n_images=15)))      # 50%
    res = Register().run(ctx)
    assert res.ok and "warning: only 15/30" in res.message


def test_finished_low_registration_not_rejudged(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {min_registered: 0}\n")
    ctx, _ = ctx_of(root)
    monkeypatch.setattr(runner, "run", FakeRunner(colmap_handlers(n_images=6)))
    assert Register().run(ctx).ok
    y = root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("min_registered: 0", "min_registered: 0.3"), encoding="utf-8")
    ctx2, _ = ctx_of(root)
    shutil.rmtree(ctx2.paths.data)                       # e.g. undistort redone: mapping is kept and not re-judged
    fake = FakeRunner(colmap_handlers(n_images=6))
    monkeypatch.setattr(runner, "run", fake)
    assert Register().run(ctx2).ok and "mapper" not in fake.names()


def test_config_min_registered_checked(tmp_path):
    from indoorgs.config import ConfigError, parse
    base = {"sections": [{"name": "s", "video": "v.mp4"}]}
    assert parse(base).register.min_registered == 0.3
    for bad in (-0.1, 1.5, True, "x"):
        with pytest.raises(ConfigError):
            parse({**base, "register": {"min_registered": bad}})


# ---------------------------------------------------------------- 1) two_pass fallback after a strided pass 1
def _priors(ctx):
    names = sorted(f.name for f in ctx.paths.frames.glob("*.jpg"))
    ctx.paths.colmap.mkdir(parents=True, exist_ok=True)
    ctx.paths.priors.write_text(json.dumps({"version": 1, "coordinate_system": "CARTESIAN", "frames": [
        {"image": nm, "xyz": [0.1 * i, 0, 1.4], "sigma": [0.5, 0.5, 0.3]} for i, nm in enumerate(names)]}))
    return names


def _align_ok(monkeypatch):
    monkeypatch.setattr(pair_verify, "align_model_to_priors", lambda m, pr, level=True: (m, {
        "scale": 1.0, "yaw_deg": 0.0, "resid_median_m": 0.1, "n_priors": 30, "leveled_deg": 0.0, "level": level,
        "far_1m": 0, "transform": {}}))


def test_reference_failure_maps_all_images_not_pass1(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")                  # pass1_stride default 3
    ctx, logs = ctx_of(root)
    _priors(ctx)
    _align_ok(monkeypatch)
    monkeypatch.setattr(pair_verify, "load_reference", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    h = colmap_handlers()
    ok = h["pose_prior_mapper"]
    calls = []

    def ppm(cmd):
        calls.append(cmd)
        if len(calls) == 2:
            return 1                                     # the full prior mapper fails too -> plain mapper
        return ok(cmd)
    h["pose_prior_mapper"] = ppm
    fake = FakeRunner(h)
    monkeypatch.setattr(runner, "run", fake)
    res = Register().run(ctx)
    assert res.ok, res.message
    assert fake.names()[2:] == ["pose_prior_mapper", "spatial_matcher", "pose_prior_mapper", "mapper",
                                "image_undistorter"]
    assert "--Mapper.image_list_path" in fake.calls[2] and "--Mapper.image_list_path" not in fake.calls[5]
    info = json.loads((ctx.paths.colmap / "register.json").read_text(encoding="utf-8"))
    assert info["mapper"] == "mapper" and "sparse_pass1" not in info.get("model", "")
    assert "30/30" in res.message


def test_stride1_skip_still_uses_pass1(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p", extra_yaml="register: {pass1_stride: 1}\n")
    ctx, _ = ctx_of(root)
    _priors(ctx)
    _align_ok(monkeypatch)
    monkeypatch.setattr(pair_verify, "load_reference", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    fake = FakeRunner(colmap_handlers())
    monkeypatch.setattr(runner, "run", fake)
    assert Register().run(ctx).ok
    assert fake.names().count("pose_prior_mapper") == 1


def test_unreadable_verify_done_is_redone(tmp_path, monkeypatch):
    root = make_project(tmp_path / "p")
    ctx, logs = ctx_of(root)
    names = _priors(ctx)
    _align_ok(monkeypatch)
    col = ctx.paths.colmap
    h = colmap_handlers()
    h["pose_prior_mapper"] = lambda cmd: 1 if arg(cmd, "--database_path").endswith("db_verified.db") else \
        colmap_handlers()["pose_prior_mapper"](cmd)
    h["mapper"] = lambda cmd: 1                         # stop after verification (pass 2 fails)
    monkeypatch.setattr(runner, "run", FakeRunner(h))
    n = {"verify": 0}

    def load_ref(*a, **k):
        return pair_verify.Reference({nm: (np.eye(3), np.zeros(3)) for nm in names}, np.eye(3), np.zeros(4),
                                     {"models": [30], "poses": 30})

    def verify(db, ref, **kw):
        n["verify"] += 1
        return {"pairs": 1, "dropped": 0, "drop_rot": 0, "drop_dir": 0, "drop_unknown": 0, "drop_no_pose": 0}
    monkeypatch.setattr(pair_verify, "load_reference", load_ref)
    monkeypatch.setattr(pair_verify, "verify_pairs", verify)
    Register().run(ctx)
    assert n["verify"] == 1 and json.loads((col / "verify.done").read_text(encoding="utf-8"))["pairs"] == 1
    assert not (col / "verify.done.tmp").exists()
    (col / "verify.done").write_text('{"pairs": 1, "sett', encoding="utf-8")      # half written (old versions)
    ctx2, logs2 = ctx_of(root)
    Register().run(ctx2)
    assert n["verify"] == 2 and any("unreadable" in m for m in logs2)


# ---------------------------------------------------------------- 8) EXIF focal for one camera
def test_set_prior_focal_only_where_colmap_guessed(tmp_path):
    db = tmp_path / "db.db"
    with closing(sqlite3.connect(str(db))) as c, c:
        c.execute("CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER,"
                  " params BLOB, prior_focal_length INTEGER)")
        c.execute("INSERT INTO cameras VALUES (1, 4, 4000, 3000, ?, 0)", (np.array([4800.0, 4800, 2000, 1500, 0, 0, 0,
                                                                                    0]).tobytes(),))
        c.execute("INSERT INTO cameras VALUES (2, 4, 4000, 3000, ?, 1)", (np.array([3000.0, 3000, 2000, 1500, 0, 0, 0,
                                                                                    0]).tobytes(),))
    assert database.set_prior_focal(db, 26.0) == 1
    with closing(sqlite3.connect(str(db))) as c:
        rows = {cid: (np.frombuffer(p, np.float64)[0], pr) for cid, p, pr in
                c.execute("SELECT camera_id, params, prior_focal_length FROM cameras")}
    assert rows[1][1] == 1 and rows[1][0] == pytest.approx(26 / 43.27 * 5000)
    assert rows[2] == (3000.0, 1)


def test_split_photo_cameras_single_group_sets_focal(tmp_path, monkeypatch):
    from indoorgs.stages import register as rg
    seen = {}
    monkeypatch.setattr(database, "set_prior_focal", lambda db, f: seen.setdefault("f", f) and 1)

    class P:
        frames_done = tmp_path / "done.json"
    P.frames_done.write_text(json.dumps({"source": "images", "camera_focal35": [26.0]}), encoding="utf-8")
    logs = []
    assert rg.split_photo_cameras(P, tmp_path / "db.db", logs.append) is None
    assert seen["f"] == 26.0 and any("EXIF" in m for m in logs)
    seen.clear()
    P.frames_done.write_text(json.dumps({"fps": 30.0}), encoding="utf-8")             # video: untouched
    rg.split_photo_cameras(P, tmp_path / "db.db", logs.append)
    assert "f" not in seen


# ---------------------------------------------------------------- 6) / 9) LingBot output
def _lingbot(d: Path, P: np.ndarray, wh=(512, 288)):
    d.mkdir(parents=True)
    names = [f"f_{i + 1:05d}_{i:06d}.jpg" for i in range(len(P))]
    (d / "manifest.json").write_text(json.dumps({"status": "complete", "image_paths": names, "input_wh": list(wh),
                                                 "pose_convention": "C2W"}), encoding="utf-8")
    np.savez(d / f"000000_{len(P):06d}.npz", poses_c2w=P, raw_indices=np.arange(len(P)))
    return names


def test_lingbot_truncated_npz_is_external_pose_error(tmp_path):
    d = tmp_path / "lb"
    _lingbot(d, np.tile(np.eye(4), (4, 1, 1)))
    f = next(d.glob("*.npz"))
    f.write_bytes(f.read_bytes()[:40])
    with pytest.raises(xp.ExternalPoseError, match="truncated or damaged"):
        xp.read_lingbot(d, image_wh=(3840, 2160))


def test_lingbot_nan_pose_drops_frame_only(tmp_path):
    d = tmp_path / "lb"
    P = np.tile(np.eye(4), (5, 1, 1))
    P[2, 0, 3] = np.nan
    names = _lingbot(d, P)
    ep = xp.read_lingbot(d, image_wh=(3840, 2160))
    assert len(ep.c2w) == 4 and names[2] not in ep.c2w
    assert any("nan/inf" in m for m in xp.pose_notes(ep))


def test_portrait_crop_warns(tmp_path):
    d = tmp_path / "lb"
    _lingbot(d, np.tile(np.eye(4), (3, 1, 1)))
    ep = xp.read_lingbot(d, image_wh=(2160, 3840))
    notes = xp.pose_notes(ep)
    assert ep.info["crop_kept"][1] < 0.4 and any("two_pass or self" in m for m in notes)
    land = xp.read_lingbot(d, image_wh=(3840, 2160))
    assert xp.pose_notes(land) == []


# ---------------------------------------------------------------- 7) poses refuses multi-camera photo folders early
def test_poses_refuses_multi_camera_before_lingbot(tmp_path, monkeypatch):
    from indoorgs.stages import poses
    root = make_project(tmp_path / "p", extra_yaml="register: {mode: external}\n")
    ctx, _ = ctx_of(root)
    names = sorted(f.name for f in ctx.paths.frames.glob("f_*.jpg"))
    ctx.paths.frames_done.write_text(json.dumps({"source": "images", "fps": 1.0, "count": len(names),
                                                 "camera_of": {n: i % 2 for i, n in enumerate(names)}}),
                                     encoding="utf-8")
    monkeypatch.setattr(poses.lb, "resolve", lambda tools: pytest.fail("LingBot looked up"))
    res = poses.Poses().run(ctx)
    assert not res.ok and "2 cameras/lenses" in res.message and "two_pass" in res.message


def test_gui_frame_time_uses_recorded_timestamps(tmp_path):
    """GUI fix bar times (checkpoint at a frame) follow done.json times_s like the pipeline, for VFR video."""
    from types import SimpleNamespace
    from indoorgs import schemas as _s
    from indoorgs.gui.workspace import frame_time
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "f_00002_000060.jpg").write_bytes(b"")
    sp = SimpleNamespace(frames=frames, frames_done=frames / "done.json")
    _s.write_json(sp.frames_done, {"fps": 21.05, "times_s": {"f_00002_000060.jpg": 2.0}})
    assert frame_time(sp, seq=2) == 2.0
    _s.write_json(sp.frames_done, {"fps": 30.0})
    assert frame_time(sp, name="f_00002_000060.jpg") == 2.0
    _s.write_json(sp.frames_done, {})
    assert frame_time(sp, name="f_00002_000060.jpg") is None
