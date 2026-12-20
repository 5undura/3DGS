"""Other people's data (12-15): no floor plan, several videos, scenes where the backdrop cannot be estimated.

- colmap/auto_place.section_frame: level + camera-height scale + floor at z = 0 from the section model alone
- seam_register.align_pair "ends" mode: no start placement, images from both video ends, every A x B pair
- merge without plan.json places sections from images (auto_frame / auto_images) or beside the others with a warning
- fill passes the trained splats through when the backdrop cannot be estimated
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from indoorgs import plyio, schemas
from indoorgs.colmap import auto_place, model as cm, runner, seam_register as sr
from indoorgs.project import Project

import test_v_seam_image as tv


def _model(M, n=40, floor=True, seed=0, step=0.1, height=lambda k: 1.4):
    """Cameras 1.4 m above a floor, walking along x (step m per frame) and turning (several headings), then moved by
    M."""
    rng = np.random.default_rng(seed)
    images = {}
    for k in range(n):
        Rw = tv.look(0.6 * math.sin(0.3 * k))
        C = np.array([step * k, 3 * step * math.sin(0.2 * k), height(k)])
        Rm, Cm = tv.apply_pose(M, Rw, C)
        images[k + 1] = cm.Image(k + 1, plyio.mat_to_quat(Rm.T[None])[0], -Rm.T @ Cm, 1, f"f_{k:05d}.jpg")
    pts = {}
    if floor:
        X = np.c_[rng.uniform(-1, 5, 3000), rng.uniform(-2, 2, 3000), rng.normal(0, 0.005, 3000)]
        W = np.c_[rng.uniform(-1, 5, 1500), np.full(1500, 2.0), rng.uniform(0, 2.6, 1500)]
        for i, x in enumerate(np.r_[X, W], 1):
            xm = M[:3, :3] @ x + M[:3, 3]
            pts[i] = cm.Point3D(i, xm, np.zeros(3, np.uint8), 0.5, np.array([[1, 0], [2, 0], [3, 0]], np.uint32))
    return cm.Model({1: cm.Camera(1, 1, 64, 48, np.array([50.0, 50, 32, 24]))}, images, pts)


def test_section_frame_levels_and_scales_from_camera_height():
    E = tv.sim3(0.37, 63.0, 25.0, (3.0, -2.0, 5.0))              # arbitrary SfM frame: scale, yaw, tilt, shift
    M, rec = auto_place.section_frame(_model(E), 1.4)
    assert rec["scale_from"] == "camera height"
    T = M @ E                                                    # truth -> placed: level, metric, floor at z = 0
    assert abs(np.cbrt(np.linalg.det(T[:3, :3])) - 1) < 0.02
    up = T[:3, :3] @ np.array([0, 0, 1.0])
    assert math.degrees(math.acos(up[2] / np.linalg.norm(up))) < 1.0
    assert abs((T @ [0, 0, 0, 1])[2]) < 0.03                     # floor point at z = 0


def test_section_frame_puts_median_camera_at_assumed_height():
    """P19: cameras at 1.25 m then 1.55 m (median 1.4): the floor-peak height (1.55, lowest peak) scaled the frame so the
    cameras sat at ~1.26 m; now the median camera is at the assumed 1.4 m with the floor at z = 0."""
    E = tv.sim3(0.4, 30.0, 4.0, (2.0, 1.0, -1.0))
    m = _model(E, height=lambda k: 1.25 if k < 20 else 1.55)
    M, rec = auto_place.section_frame(m, 1.4)
    assert rec["scale_from"] == "camera height"
    _, _, C, _ = sr.cam_table(m)
    z = C @ M[:3, :3].T + M[:3, 3]
    assert abs(np.median(z[:, 2]) - 1.4) < 0.01, rec
    T = M @ E
    assert abs((T @ [0, 0, 0, 1])[2]) < 0.03 and abs(np.cbrt(np.linalg.det(T[:3, :3])) - 1) < 0.02


def test_section_frame_any_model_unit():
    for scale in (0.05, 30.0):                                   # COLMAP units far from metres
        E = tv.sim3(scale, 20.0, 5.0, (1.0, 2.0, -3.0))
        M, rec = auto_place.section_frame(_model(E), 1.4)
        assert rec["scale_from"] == "camera height", (scale, rec)
        T = M @ E
        assert abs(np.cbrt(np.linalg.det(T[:3, :3])) - 1) < 0.02, scale
        assert abs((T @ [0, 0, 0, 1])[2]) < 0.03


def test_section_frame_unit_when_camera_step_misleads():
    # frames 1 cm apart (turning on the spot) or 30 cm apart (sparse photos): the step guess puts the floor outside
    # the search window; the other unit guesses find it
    for step in (0.01, 0.3):
        E = tv.sim3(0.2, 40.0, 3.0, (1.0, 0.0, 2.0))
        M, rec = auto_place.section_frame(_model(E, step=step), 1.4)
        assert rec["scale_from"] == "camera height", (step, rec)
        assert abs(np.cbrt(np.linalg.det((M @ E)[:3, :3])) - 1) < 0.02, step


def test_section_frame_without_floor_uses_camera_step():
    E = tv.sim3(2.5, 10.0, 0.0, (0, 0, 0))
    M, rec = auto_place.section_frame(_model(E, floor=False), 1.4)
    assert rec["scale_from"].startswith("camera step")
    s = np.cbrt(np.linalg.det((M @ E)[:3, :3]))
    assert 0.3 < s < 3.0                                         # rough: step assumed FALLBACK_STEP m


def test_sample_ends_and_all_pairs():
    idx = sr.sample_ends(1000, 60)
    assert len(idx) <= 60 and idx[0] == 0 and idx[-1] == 999
    assert (idx < 150).sum() >= 20 and (idx >= 850).sum() >= 20
    assert list(sr.sample_ends(10, 60)) == list(range(10))
    p = sr.all_pairs(3, 4, k_seq=2)
    assert sum(1 for x in p if x[2] == "ab") == 12 and (0, 2, "aa") in p and (0, 3, "bb") not in p


def test_align_pair_ends_mode_needs_no_start_placement(tmp_path, monkeypatch):
    a, b, B, _ = tv.pair_setup(tmp_path)
    fake = tv.FakeColmap(B, noise=0.004)
    monkeypatch.setattr(runner, "run", fake)
    junk = tv.sim3(1.0, 120.0, 0.0, (50.0, -40.0, 0))            # start placement far off: ignored in "ends"
    opts = sr.Opts(select="ends", max_images=30, min_spread=0.25)
    S, rec = sr.align_pair("colmap", a, b, np.eye(4), junk, tmp_path / "w", opts)
    assert S is not None and rec["applied"] and rec["how"] == "ends" and "vs_start" not in rec, rec
    G = np.c_[np.full(50, 21.0), np.linspace(0, 4, 50), np.full(50, 1.2)]
    err = np.linalg.norm((G @ tv.E_B[:3, :3].T + tv.E_B[:3, 3]) @ S[:3, :3].T + S[:3, 3] - G, axis=1)
    assert err.max() < 0.02
    assert rec["pairs"]["ab"] == rec["images_a"] * rec["images_b"]


def _no_plan_project(tmp_path):
    import test_p_merge_seams as tp
    root = tmp_path / "p"
    root.mkdir(parents=True)
    (root / "project.yaml").write_text("tools: {colmap: colmap}\nsections:\n  - {name: a, video: a.mp4}\n"
                                       "  - {name: b, video: b.mp4}\n", encoding="utf-8")
    pr = Project(root)
    rng = np.random.default_rng(5)
    for n, kw in (("a", dict(ymax=6)), ("b", dict(xmin=14))):
        sp = pr.section(n)
        schemas.write_json(sp.colmap / "register.json", {"version": 1, "mapper": "mapper"})
        C, F = tp.track(n.upper())
        tp.write_cams(sp.data_clean / "sparse" / "0", C, F)
        plyio.write(sp.train_run("brush", "default") / "splat.ply", tp.splats(tp.scene(rng, **kw)))
    return Project(root)


def test_merge_without_plan_places_sections_from_images(tmp_path, monkeypatch):
    from indoorgs.stages import merge as mg
    from indoorgs.stages.base import StageContext
    pr = _no_plan_project(tmp_path)
    S_true = tv.sim3(1.0, 30.0, 0.0, (2.0, 1.0, 0.0))
    calls = []

    def fake(exe, a, b, MA, MB, work, opts, log, ea=(), ma=(), doors=None, b_scale_guess=False):
        calls.append((a.name, b.name, work, opts.select))
        if opts.select != "ends":
            return None, {"ref": a.name, "applied": False, "reason": "not called for auto placed"}
        return S_true, {"ref": a.name, "applied": True, "registered_b": 20, "inliers": 18, "resid_cm": {"rms": 1.0}}
    monkeypatch.setattr(sr, "align_pair", fake)
    logs = []
    res = mg.Merge().run(StageContext(pr, None, None, logs.append))
    assert res.ok, res.message
    assert calls == [("a", "b", pr.merged / auto_place.WORK / "b__a", "ends")]
    lay = schemas.read_json(pr.layout_json)["sections"]
    assert lay["a"]["source"].startswith("auto_frame") and lay["b"]["source"].startswith("auto_images")
    Ma, Mb = np.array(lay["a"]["matrix_4x4"]), np.array(lay["b"]["matrix_4x4"])
    assert np.allclose(Mb, Ma @ S_true, atol=1e-6)
    assert lay["b"]["seam_image_align"]["reason"].startswith("already placed")


def test_merge_without_plan_puts_unmatched_section_beside(tmp_path, monkeypatch):
    from indoorgs.stages import merge as mg
    from indoorgs.stages.base import StageContext
    pr = _no_plan_project(tmp_path)
    monkeypatch.setattr(sr, "align_pair", lambda *a, **k: (None, {"applied": False, "reason": "no overlap"}))
    res = mg.Merge().run(StageContext(pr, None, None, lambda m: None))
    assert res.ok, res.message
    lay = schemas.read_json(pr.layout_json)
    assert lay["sections"]["b"]["source"].startswith("auto_beside")
    assert any("put beside the others" in n for n in lay["notes"])


def test_merge_without_plan_auto_place_off_still_explains(tmp_path):
    from indoorgs.stages import merge as mg
    from indoorgs.stages.base import StageContext
    pr = _no_plan_project(tmp_path)
    y = pr.root / "project.yaml"
    y.write_text(y.read_text(encoding="utf-8") + "merge: {auto_place: false}\n", encoding="utf-8")
    res = mg.Merge().run(StageContext(Project(pr.root), None, None, lambda m: None))
    assert not res.ok and "merge.auto_place" in res.message


def test_fill_passes_splats_through_when_backdrop_fails(tmp_path, monkeypatch):
    from indoorgs.stages import fill as fs
    from indoorgs.stages.base import StageContext

    def boom(*a, **k):
        raise ValueError("too few points near cameras (3)")
    monkeypatch.setattr(fs, "make_fill", boom)
    pr = _no_plan_project(tmp_path)
    sec, p = pr.sections()[0]
    logs = []
    res = fs.Fill().run(StageContext(pr, sec, p, logs.append))
    assert res.ok and "no backdrop added" in res.message
    src = plyio.read(p.train_run("brush", "default") / "splat.ply")
    assert plyio.read(p.fill_ply).n == src.n
    assert schemas.read_json(p.fill / "fill.json")["skipped"].startswith("too few points")


# ---------------------------------------------------------------- photo folder input
def _photos(folder, n=6, portrait=1):
    import cv2
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for k in range(n):
        im = (rng.random((48, 64, 3)) * 255).astype(np.uint8)
        cv2.imwrite(str(folder / f"IMG_{k:04d}.{'png' if k == 2 else 'jpg'}"), im)
    for k in range(portrait):
        cv2.imwrite(str(folder / f"IMG_9{k:03d}.jpg"), np.zeros((64, 48, 3), np.uint8))
    (folder / "notes.txt").write_text("x")
    (folder / "broken.jpg").write_bytes(b"not a jpeg")


def test_photo_section_extract(tmp_path):
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.extract import Extract
    root = tmp_path / "p"
    root.mkdir()
    _photos(root / "photos")
    (root / "project.yaml").write_text("sections:\n  - {name: room, images: photos}\n", encoding="utf-8")
    pr = Project(root)
    sec, p = pr.sections()[0]
    assert sec.images == str(root / "photos")                     # relative to the project folder
    logs = []
    res = Extract().run(StageContext(pr, sec, p, logs.append))
    assert res.ok, res.message
    d = schemas.read_json(p.frames_done)
    # the 48x64 photo is the same camera held the other way: kept with its own COLMAP camera (review 12-17)
    assert d["source"] == "images" and d["total_frames"] == 7 and d["count"] == 7 and d["turned"] == 1
    assert d["left_out"] == {"unreadable": 1, "other_size": 0, "other_camera": 0} and d["size"] == [64, 48]
    assert sorted(d["camera_of"].values()) == [0] * 6 + [1] and d["cameras"][1][3] == "turned"
    assert any("held the other way" in m for m in logs) and any("not readable" in m for m in logs)
    # upright JPEGs are copied byte for byte (EXIF focal length kept); the PNG is re-saved as JPEG
    assert (p.frames / "f_00001_000000.jpg").read_bytes() == (root / "photos" / "IMG_0000.jpg").read_bytes()
    assert any("6 JPEGs copied" in m for m in logs)
    from indoorgs.stages.extract import pick_photos
    d = pick_photos(root / "photos", tmp_path / "thin", 4, lambda m: None)    # thinned evenly by name order
    files = sorted(f.name for f in (tmp_path / "thin").glob("*.jpg"))
    assert d["count"] == 4 and files[0] == "f_00001_000000.jpg" and files[-1] == "f_00004_000006.jpg"


def test_photo_and_video_config_rules(tmp_path):
    import pytest
    from indoorgs import config
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a", "video": "a.mp4", "images": "p"}]})
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a", "images": 3}]})
    from indoorgs.gui.workspace import is_placeholder
    assert not is_placeholder(config.parse({"sections": [{"name": "a", "images": "p"}]}).sections[0])
    root = tmp_path / "p"
    (root / "videos").mkdir(parents=True)
    (root / "videos" / "1.mp4").write_bytes(b"")
    (root / "project.yaml").write_text("sections:\n  - {name: a, video: videos/1.mp4}\n", encoding="utf-8")
    assert Project(root).cfg.sections[0].video == str(root / "videos" / "1.mp4")


def test_check_lists_photo_sections(tmp_path, capsys):
    from indoorgs import cli
    root = tmp_path / "p"
    root.mkdir()
    _photos(root / "photos")
    (root / "project.yaml").write_text("sections:\n  - {name: room, images: photos}\n", encoding="utf-8")
    cli.main(["check", str(root)])
    out = capsys.readouterr().out
    assert "photos room" in out and "only 8 photos" in out              # P17-7: few photos warned


# ---------------------------------------------------------------- whole run: a stranger's project
def _stranger_run(tmp_path, monkeypatch, photos: bool):
    """indoorgs init template, no floor plan, one capture -> every stage with fake COLMAP / Brush -> building.ply."""
    from pathlib import Path

    from a_fixtures import FakeRunner, arg, colmap_handlers, make_model, write_brush_ply
    from indoorgs import cli
    from indoorgs.colmap.runner import ToolResult
    from indoorgs.trainers import REGISTRY
    root = tmp_path / "p"
    assert cli.main(["init", str(root)]) == 0
    (tmp_path / "colmap").write_text("")
    (tmp_path / "brush_app").write_text("")
    if photos:
        _photos(root / "photos", n=25, portrait=0)
        sec = "  - name: room\n    images: photos\n"
    else:
        from a_fixtures import make_video
        make_video(root / "walk.mp4")
        sec = "  - name: room\n    video: walk.mp4\n"
    y = (root / "project.yaml").read_text(encoding="utf-8")
    y = y.replace("colmap: null", f"colmap: {tmp_path / 'colmap'}").replace("brush: null", f"brush: {tmp_path / 'brush_app'}")
    y = y.replace("  - name: section1           # letters, digits, _ and - (folder name)\n    video: videos/1.mp4      # replace: a video, or `images: <photo folder>` instead (docs/QUICKSTART.md)\n", sec)
    (root / "project.yaml").write_text(y, encoding="utf-8")
    h = colmap_handlers()

    def mapper(cmd):
        names = sorted(f.name for f in Path(arg(cmd, "--image_path")).glob("*.jpg"))
        m = make_model(len(names))
        for im, nm in zip(m.images.values(), names):
            im.name = nm
        cm.write_model(m, Path(arg(cmd, "--output_path")) / "0")
    h["mapper"] = h["pose_prior_mapper"] = mapper

    def brush(cmd):
        if "--help" in cmd:
            b = REGISTRY["brush"]
            return ToolResult(0, [" ".join(b.required_options + b.finetune_options)])
        ep = Path(arg(cmd, "--export-path"))
        ep.mkdir(parents=True, exist_ok=True)
        write_brush_ply(ep / f"export_{arg(cmd, '--total-steps')}.ply", 200)   # the requested iteration count
        return 0
    fake = FakeRunner(h)
    fake.key = lambda cmd: "brush" if "brush" in str(cmd[0]) else (cmd[1] if len(cmd) > 1 else cmd[0])
    fake.handlers["brush"] = brush
    monkeypatch.setattr(runner, "run", fake)
    monkeypatch.chdir(tmp_path)                       # relative capture paths must not depend on the current folder
    assert cli.main(["run", str(root), "--no-disk-check"]) == 0
    pr = Project(root)
    assert plyio.read(pr.final_ply()).n == 200 and pr.report.exists()
    return pr


def test_stranger_video_project_runs_to_the_end(tmp_path, monkeypatch):
    pr = _stranger_run(tmp_path, monkeypatch, photos=False)
    lay = schemas.read_json(pr.layout_json)["sections"]["room"]
    assert lay["source"].startswith("auto_frame")                 # levelled even with one section and no plan


def test_stranger_photo_project_runs_to_the_end(tmp_path, monkeypatch):
    pr = _stranger_run(tmp_path, monkeypatch, photos=True)
    assert schemas.read_json(pr.section("room").frames_done)["count"] == 25


def test_photo_folder_containing_the_project_is_allowed(tmp_path):
    """Photos in a folder and the project inside it (P11-4): allowed. Photos inside the frames folder: refused."""
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.extract import Extract
    _photos(tmp_path / "shoot")
    root = tmp_path / "shoot" / "proj"
    root.mkdir()
    (root / "project.yaml").write_text(f"sections:\n  - {{name: room, images: '{(tmp_path / 'shoot').as_posix()}'}}\n",
                                       encoding="utf-8")
    pr = Project(root)
    sec, p = pr.sections()[0]
    res = Extract().run(StageContext(pr, sec, p, lambda s: None))
    assert res.ok, res.message
    inside = p.frames / "raw"
    _photos(inside)
    sec.images = str(inside)
    res = Extract().run(StageContext(pr, sec, p, lambda s: None))
    assert not res.ok and "inside" in res.message


def test_merge_uses_walls_detect_frame_for_the_same_model(tmp_path, monkeypatch):
    """12-17: merge re-measured the floor and came out 14-17% smaller than walls.detect on every plan-free section.
    With a planes.json "frame" built from the same model, auto placement uses it (cameras recentred in x, y)."""
    from indoorgs.stages import merge as mg
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.walls import model_identity
    pr = _no_plan_project(tmp_path)
    monkeypatch.setattr(sr, "align_pair", lambda *a, **k: (None, {"applied": False, "reason": "test"}))
    sp = pr.section("a")
    F = np.diag([0.5, 0.5, 0.5, 1.0])
    F[:3, 3] = [0.0, 0.0, 0.7]
    rec = {"version": 1, "planes_source": "detected", "planes": [], "frame": {"matrix_4x4": F.tolist(), "m_per_unit": 0.5},
           "source_identity": model_identity(sp.data_clean / "sparse" / "0")}
    schemas.write_json(sp.planes_json, rec)
    logs = []
    assert mg.Merge().run(StageContext(pr, None, None, logs.append)).ok
    a = schemas.read_json(pr.layout_json)["sections"]["a"]
    M = np.array(a["matrix_4x4"])
    assert np.allclose(M[:3, :3], F[:3, :3]) and M[2, 3] == pytest.approx(0.7)
    assert any("walls floor plane" in s for s in logs)
    logs = []                                                                    # rerun: auto placement recomputed,
    assert mg.Merge().run(StageContext(pr, None, None, logs.append)).ok          # not read back from layout.json
    assert any("walls floor plane" in s for s in logs)
    assert schemas.read_json(pr.layout_json)["sections"]["a"]["source"] == "auto_frame"
    rec["source_identity"] = {"n_images": 1, "sha1": "other"}                     # model changed since walls
    schemas.write_json(sp.planes_json, rec)
    logs = []
    assert mg.Merge().run(StageContext(pr, None, None, logs.append)).ok
    assert not any("walls floor plane" in s for s in logs)


def test_hand_placed_section_keeps_the_auto_ones(tmp_path, monkeypatch):
    """Review 12-17 on 3147a4b: auto_* entries are recomputed, but auto_place only runs with no hand placement; one
    section set to "manual" must not leave the other (auto) section without a placement."""
    from indoorgs.stages import merge as mg
    from indoorgs.stages.base import StageContext
    pr = _no_plan_project(tmp_path)
    monkeypatch.setattr(sr, "align_pair", lambda *a, **k: (None, {"applied": False, "reason": "test"}))
    assert mg.Merge().run(StageContext(pr, None, None, lambda m: None)).ok
    d = schemas.read_json(pr.layout_json)
    assert {d["sections"][n]["source"] for n in "ab"} == {"auto_frame", "auto_beside"}
    d["sections"]["b"]["source"] = "manual"
    schemas.write_json(pr.layout_json, d)
    res = mg.Merge().run(StageContext(pr, None, None, lambda m: None))
    assert res.ok, res.message
    lay = schemas.read_json(pr.layout_json)["sections"]
    # review 12-20: the auto one is recomputed (same frame), the hand one keeps its own source
    assert lay["a"]["source"] == "auto_frame" and lay["b"]["source"] == "manual"
    assert np.allclose(lay["a"]["matrix_4x4"], d["sections"]["a"]["matrix_4x4"])


def test_walls_frame_recentres_cameras_with_yaw():
    """P20-8: a planes.json frame with yaw, scale and shift -> cameras' median x, y at 0, z and scale kept."""
    m = _model(np.eye(4))
    yaw = math.radians(37.0)
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    F = np.eye(4)
    F[:3, :3] = 2.0 * R
    F[:3, 3] = [5.0, -3.0, 0.4]
    M, rec = auto_place.walls_frame(m, F, 0.5)
    _, _, C, _ = sr.cam_table(m)
    P = C @ M[:3, :3].T + M[:3, 3]
    assert np.allclose(np.median(P[:, :2], 0), 0, atol=1e-9)
    assert np.allclose(P[:, 2], (C @ F[:3, :3].T + F[:3, 3])[:, 2])
    assert rec["scale"] == pytest.approx(2.0) and rec["m_per_unit"] == 0.5
