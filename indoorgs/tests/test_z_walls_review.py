"""Regression tests for the 12-19 walls/cleanup review (synthetic data only)."""
import json
import os
import time

import numpy as np
import pytest

from indoorgs import plyio, schemas
from indoorgs.colmap import model as cm
from indoorgs.schemas import parse_plan
from indoorgs.walls import cleanup
from indoorgs.walls.planes import Plane, planes_from_plan

PLAN = {"version": 1, "units": "m", "rooms": [
    {"id": "A", "floor": [[0, 0], [6, 0], [6, 3], [0, 3]], "floor_z": 0.0, "ceiling_z": 2.6}], "doors": []}


def _ply(P, scale=0.02, opacity=3.0):
    P = np.asarray(P, float).reshape(-1, 3)
    ply = plyio.make(len(P), plyio.brush_names(0))
    for k, c in enumerate("xyz"):
        ply.data[c] = P[:, k]
    ply.data["rot_0"] = 1.0
    sc = np.broadcast_to(np.asarray(scale, float), (len(P),))
    for k in range(3):
        ply.data[f"scale_{k}"] = np.log(sc)
    ply.data["opacity"] = opacity
    return ply


def _cat(*plys):
    return plyio.GaussianPly(np.concatenate([p.data for p in plys]), [])


def _block(x0, y0, z0, nx, ny, nz, step=0.05):
    g = np.mgrid[0:nx, 0:ny, 0:nz].reshape(3, -1).T * step
    return g + [x0, y0, z0]


# ---------------- 1) floaters safeguards ----------------
def test_detached_keeps_large_sparse_splats():
    dense = _block(1, 1, 0.5, 15, 15, 10)                       # one big component
    line = np.column_stack([np.arange(8) * 0.5 + 1, np.full(8, 2.5), np.full(8, 1.5)])
    small = _cat(_ply(dense), _ply(line, scale=0.01))
    _, info = cleanup.remove_floaters(small)
    assert info["removed_by"]["detached"] == 8                  # tiny isolated splats: floaters
    big = _cat(_ply(dense), _ply(line, scale=0.3))              # textureless wall: large, sparse, opaque
    out, info = cleanup.remove_floaters(big)
    assert info["removed_by"]["detached"] == 0 and out.n == big.n


def test_rule_over_cap_is_not_applied():
    P = _block(0.9, 0.9, 1.3, 5, 5, 5, step=0.04)               # everything within 0.2 m of the camera
    ply = _ply(P)
    out, info = cleanup.remove_floaters(ply, cameras=np.array([[1.0, 1.0, 1.4]]))
    assert out.n == ply.n
    assert info["skipped_rules"]["camera"] == ply.n and info["removed_by"]["camera"] == 0
    assert any("camera" in w and "not applied" in w for w in info["warnings"])
    out, info = cleanup.remove_floaters(ply, cameras=np.array([[1.0, 1.0, 1.4]]), max_rule_frac=None)
    assert out.n < ply.n                                        # cap off: old behaviour


def test_protect_planes_keep_detached_splats():
    wall = [q for q in planes_from_plan(parse_plan(PLAN)) if q.kind == "wall" and abs(q.n[1] - 1) < 1e-6][0]
    dense = _block(2, 1, 0.5, 15, 15, 10)
    stray = np.column_stack([[0.6, 4.4], [0.02, 0.02], [1.0, 1.2]])   # on the y=0 wall, isolated
    ply = _cat(_ply(dense), _ply(stray, scale=0.01))
    assert cleanup.remove_floaters(ply)[1]["removed_by"]["detached"] == 2
    out, info = cleanup.remove_floaters(ply, protect=[wall])
    assert out.n == ply.n and info["protected_face"] == 2
    assert info["removed_by"]["camera"] == 0 and "air" in info["removed_by"]    # protect does not enable air


# ---------------- 2) air band for plan-only planes ----------------
def _air_case():
    rng = np.random.default_rng(1)
    floor = np.column_stack([rng.uniform(0.5, 5.5, 5000), rng.uniform(0.3, 2.0, 5000), rng.uniform(0, 0.05, 5000)])
    wall = _block(1, 2.4, 0.6, 40, 1, 20)                        # real north wall 0.6 m inside the plan wall (y=3)
    ply = _cat(_ply(floor), _ply(wall))
    pts = {i: cm.Point3D(i, x, np.array([9, 9, 9], np.uint8), 0.5, np.zeros((0, 2), np.uint32))
           for i, x in enumerate(floor[::5], start=1)}
    model = cm.Model({}, {}, pts, [], b"")
    return ply, model, len(wall)


def test_air_protects_plan_only_planes_within_search_distance():
    ply, model, n_wall = _air_case()
    plan = parse_plan(PLAN)
    out, info = cleanup.remove_floaters(ply, plan=plan, model=model)           # planes_from_plan: all weak
    assert info["removed_by"]["air"] == 0
    planes = planes_from_plan(plan)
    _, info = cleanup.remove_floaters(ply, planes=planes, plan=plan, model=model)   # fitted planes: tight band
    assert info["removed_by"]["air"] == n_wall
    north = [q.id for q in planes if q.kind == "wall" and abs(q.n[1] + 1) < 1e-6]
    _, info = cleanup.remove_floaters(ply, planes=planes, plan=plan, model=model, weak_planes=north)
    assert info["removed_by"]["air"] == 0


# ---------------- 9) huge splat piece caps ----------------
def test_fix_huge_caps_pieces_per_splat_and_growth():
    one = _ply([[0, 0, 1]], scale=5.0)
    rest = _ply(_block(1, 1, 1, 10, 10, 10))
    out, info = cleanup.fix_huge(_cat(one, rest))
    assert 1 < info["n_pieces"] <= 64 and out.n == rest.n + info["n_pieces"]
    assert not info["growth_capped"]
    many = _ply(_block(0, 0, 0, 5, 5, 4, step=3.0), scale=2.0)
    out, info = cleanup.fix_huge(many)
    assert info["growth_capped"] and info["params"]["max_total_pieces"] < 64
    assert info["n_pieces"] <= 64 * many.n


def test_split_layout_accepts_per_row_cap():
    k, _ = cleanup.split_layout(np.array([10.0, 10.0]), np.array([0.5, 0.5]), np.array([3, 8]))
    assert k.tolist() == [3, 8]


# ---------------- 5, 6) detect ----------------
def test_footprint_keeps_camera_cells_behind_a_wall():
    from indoorgs.walls import detect
    g = np.mgrid[0:4:0.1, 0:4:0.1].reshape(2, -1).T
    X = np.column_stack([g, np.zeros(len(g))])
    C = np.column_stack([np.full(5, 1.0), np.linspace(1, 3, 5), np.full(5, 1.4)])
    wall = Plane("w", "wall", "R", np.array([1.0, 0, 0]), 2.0, np.array([2.0, 0, 0]), np.array([0, 1.0, 0]),
                 np.array([0, 0, 1.0]), (4.0, 2.6))       # cameras are 1 m behind it (bad wall / thin partition)
    res = detect.footprint(X, C, 0.0, None, [wall], 0.05)
    assert res is not None
    occ, x0, y0 = res
    ij = np.floor((C[:, :2] - [x0, y0]) / detect.GRID).astype(int)
    assert occ[ij[:, 0], ij[:, 1]].all()


def test_ceiling_follows_camera_height_rescale(monkeypatch):
    from a_fixtures import make_model
    from indoorgs.colmap import scale_cue
    from indoorgs.walls import detect
    m = make_model(30, start=(0.0, 0.0, 1.0))
    rng = np.random.default_rng(0)
    pts = {i: cm.Point3D(i, rng.uniform(0, 3, 3), np.array([9, 9, 9], np.uint8), 0.5,
                         np.array([[1, 0], [2, 0], [3, 0]], np.uint32)) for i in range(1, 80)}
    m = cm.Model(m.cameras, m.images, pts, m.frames, m.rigs_bytes)
    monkeypatch.setattr(detect, "frame_matrix", lambda m, h, o: (np.eye(4), {"scale_from": "camera height"}))
    monkeypatch.setattr(detect, "_floor_tilt", lambda *a, **k: (None, 0.0))
    monkeypatch.setattr(scale_cue, "measure_floor",
                        lambda *a, **k: {"ok": True, "floor_z": 0.0, "ceiling_z": 2.0, "cam_height": 1.0})
    seen = {}

    class Stop(Exception):
        pass

    def fake_ceiling(X, C, tl, floor_z, meas, cam_h, o):
        seen.update(meas=meas, floor_z=floor_z)
        raise Stop
    monkeypatch.setattr(detect, "_ceiling", fake_ceiling)
    with pytest.raises(Stop):
        detect.detect_planes(m, 1.4)
    assert seen["meas"]["ceiling_z"] == pytest.approx(2.8)       # cameras at 1.0 -> x1.4
    assert seen["floor_z"] == pytest.approx(0.0)


# ---------------- 3, 4, 7) stages ----------------
def _stage_setup(tmp_path, extra="walls: {seed: false}\n", k=None):
    from test_h_walls_stages import setup
    p, ctx, logs = setup(tmp_path, extra=extra)
    if k:
        (ctx.paths.colmap / "register.json").write_text(json.dumps(
            {"version": 1, "mapper": "pose_prior_mapper", "scale_cue": {"applied": True, "cue": {"k": k}}}))
    return p, ctx, logs


def _change_model(ctx):
    import shutil
    m = cm.read_model(ctx.paths.data_clean / "sparse" / "0")
    new, _ = cm.remove_images(m, {next(iter(m.images.values())).name})
    shutil.rmtree(ctx.paths.data_clean / "sparse" / "0")
    cm.write_model(new, ctx.paths.data_clean / "sparse" / "0")


def test_snap_repair_cleanup_refuse_stale_planes(tmp_path):
    from test_h_walls_stages import _wall_ply
    from indoorgs.stages import snap as snap_stage, walls as walls_stage
    p, ctx, _ = _stage_setup(tmp_path)
    assert walls_stage.Walls().run(ctx).ok
    run = ctx.paths.train_run("brush", "default")
    plyio.write(run / "splat.ply", _wall_ply())
    _change_model(ctx)
    assert not walls_stage.Walls().is_done(ctx)
    for st in (snap_stage.Snap(), snap_stage.Cleanup()):
        res = st.run(ctx)
        assert not res.ok and "walls is out of date" in res.message, (st.name, res.message)
    plyio.write(run / snap_stage.SNAP_PLY, _wall_ply())
    res = snap_stage.Repair().run(ctx)
    assert not res.ok and "walls is out of date" in res.message


def test_model_unit_ignores_stale_detect_frame(tmp_path):
    from indoorgs.stages import snap as snap_stage, walls as walls_stage
    p, ctx, logs = _stage_setup(tmp_path)
    ident = walls_stage.model_identity(walls_stage.source_dir(ctx) / "sparse" / "0")
    ctx.paths.walls.mkdir(parents=True, exist_ok=True)
    rec = {"version": 1, "planes_source": "detected", "planes": [], "fit": [], "source_identity": ident,
           "frame": {"m_per_unit": 0.5, "unit_known": True}}
    schemas.write_json(ctx.paths.planes_json, rec)
    assert snap_stage.model_unit(ctx, None) == (2.0, "walls.detect frame")
    schemas.write_json(ctx.paths.planes_json, {**rec, "source_identity": {"n_images": 1, "images_bin_sha1": "x"}})
    unit, how = snap_stage.model_unit(ctx, None)
    assert unit is None and any("walls out of date" in m for m in logs)


def test_plan_scale_k_scales_metre_thresholds(tmp_path, monkeypatch):
    from test_h_walls_stages import _wall_ply
    from indoorgs.stages import snap as snap_stage, walls as walls_stage
    from indoorgs.walls import snap as wsnap
    p, ctx, logs = _stage_setup(tmp_path, k=2.0)
    assert walls_stage.Walls().run(ctx).ok
    d = schemas.read_json(ctx.paths.planes_json)
    assert d["plan_units_per_m"] == 2.0 and any("plan units" in m for m in logs)
    run = ctx.paths.train_run("brush", "default")
    plyio.write(run / "splat.ply", _wall_ply())
    seen = {}

    def fake_snap_file(src, out, planes, plan, **kw):
        seen.update(kw)
        return {"skipped": "test", "warnings": []}
    monkeypatch.setattr(wsnap, "snap_file", fake_snap_file)
    assert snap_stage.Snap().run(ctx).ok
    assert seen["band"] == pytest.approx(2.0 * p.cfg.walls.band) and seen["margin"] == pytest.approx(0.3)
    (run / snap_stage.SNAP_JSON).unlink()
    res = snap_stage.Cleanup().run(ctx)
    assert res.ok, res.message
    js = schemas.read_json(run / snap_stage.CLEAN_JSON)
    assert js["floaters"]["params"]["unit"] == 2.0


def test_seed_images_missing_warn_or_fail(tmp_path, monkeypatch):
    from indoorgs.stages import walls as walls_stage
    from indoorgs.walls import seed as seed_mod
    logs = []

    class Ctx:
        log = staticmethod(logs.append)
    walls_stage._check_seed_images(Ctx, {"n_cameras": 5, "n_cameras_used": 3, "missing_images": ["a", "b"]}, "imgs")
    assert any("2 photos missing" in m for m in logs)
    with pytest.raises(RuntimeError, match="could be read"):
        walls_stage._check_seed_images(Ctx, {"n_cameras": 2, "n_cameras_used": 0, "missing_images": ["a", "b"]}, "i")
    # end to end: no photo at all -> walls fails instead of seeding 0 points silently
    p, ctx, _ = _stage_setup(tmp_path, extra="")
    res = walls_stage.Walls().run(ctx)
    assert not res.ok and "could be read" in res.message
    # plan mode: 0 seed points recorded -> data_seed not used (as in detect mode)
    p, ctx, _ = _stage_setup(tmp_path / "b", extra="")
    monkeypatch.setattr(seed_mod, "seed_points", lambda planes, model, image_dir, **kw: (
        np.zeros((0, 3)), np.zeros((0, 3), np.uint8), {"n_added": 0, "n_cameras": 3, "n_cameras_used": 3}))
    assert walls_stage.Walls().run(ctx).ok
    ok, why = walls_stage.seed_usable(ctx)
    assert not ok and "no wall seed points" in why


# ---------------- 8, 10) qa ----------------
def _qa_project(tmp_path):
    from indoorgs.project import Project
    root = tmp_path / "p"
    root.mkdir(parents=True)
    (root / "project.yaml").write_text("sections:\n  - {name: a, video: a.mp4}\n  - {name: b, video: b.mp4}\n"
                                       "joint: {enabled: false}\n", encoding="utf-8")
    return Project(root)


def test_qa_is_done_tracks_inputs_and_settings(tmp_path):
    from a_fixtures import write_brush_ply
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.qa import Qa
    p = _qa_project(tmp_path)
    write_brush_ply(p.building_ply, 20)
    old = time.time() - 3600
    os.utime(p.building_ply, (old, old))
    ctx = StageContext(p, None, None, lambda m: None)
    assert Qa().run(ctx).ok and Qa().is_done(ctx)
    assert schemas.read_json(p.qa_json)["settings"]["max_splats"] == p.cfg.qa.max_splats
    p.link_json.parent.mkdir(parents=True, exist_ok=True)
    p.link_json.write_text(json.dumps({"warnings": ["weak tie"]}))
    os.utime(p.qa_json, (old + 60, old + 60))
    assert not Qa().is_done(ctx)                                  # link.json newer than qa.json
    assert Qa().run(ctx).ok and Qa().is_done(ctx)
    p2 = Project(p.root)
    p2.cfg.qa.max_translucent = 0.5
    assert not Qa().is_done(StageContext(p2, None, None, lambda m: None))
    p.qa_json.write_text(json.dumps({"ok": True}))                # qa.json without settings (older version)
    assert not Qa().is_done(ctx)


def test_qa_reports_ply_without_opacity(tmp_path):
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.qa import Qa, ply_health
    p = _qa_project(tmp_path)
    p.building_ply.parent.mkdir(parents=True, exist_ok=True)
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
            "property float z\nend_header\n").encode("ascii")
    p.building_ply.write_bytes(head + np.zeros(9, "<f4").tobytes())
    with pytest.raises(plyio.PlyError, match="opacity"):
        ply_health(p.building_ply)
    res = Qa().run(StageContext(p, None, None, lambda m: None))
    assert not res.ok and "opacity" in res.message
