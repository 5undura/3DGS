"""LingBot depth (12-05): reading and pixel mapping (N2), floor/ceiling planes (N2), coverage map (N3),
depth seed points (N4), poses/register/walls wiring.
Synthetic = depth rendering from experiments/lingbot/depth_synth.py (box room, real LingBot npz format)."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from a_fixtures import make_project
from indoorgs import config, coverage as cv, depth_cues as dc, lingbot as lb, schemas
from indoorgs.colmap import external_poses as xp
from indoorgs.colmap import model as cm
from indoorgs.walls.planes import WALL, Plane

ROOT = Path(__file__).resolve().parents[1]
L, W, H = 6.0, 4.0, 2.6


def _synth():
    spec = importlib.util.spec_from_file_location("depth_synth", ROOT / "experiments" / "lingbot" / "depth_synth.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


DS = _synth()


def _rot(yaw, pitch):
    f = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, -u, f], 1)


def room_traj(n=48, z=1.5):
    t = np.linspace(0, 1, n)
    C = np.stack([1.0 + 4.0 * t, 0.3 * np.sin(6 * t), np.full(n, z)], 1)
    R = np.array([_rot(0.6 * math.sin(9 * k / n), 0.45 * math.sin(7 * k / n)) for k in range(n)])
    names = [f"f_{k + 1:05d}_{k * 10:06d}.jpg" for k in range(n)]
    return names, R, C


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    """Box room + fake LingBot (scale drift 6%) + registered model. Built once."""
    tmp = tmp_path_factory.mktemp("room")
    rng = np.random.default_rng(1)
    names, R, C = room_traj()
    T, D, Cf, s, Dtrue = DS.make_lingbot(names, R, C, L, W, H, [], rng, drift=0.06, mirror=False)
    lbdir = DS.write_lingbot(tmp / "lb", names, T, D, Cf)
    X = DS.sample_surface_points(L, W, H, [], rng)
    model = DS.build_model(names, R, C, X, Dtrue, rng)
    return SimpleNamespace(tmp=tmp, names=names, R=R, C=C, T=T, D=D, Cf=Cf, s=s, lb=lbdir, model=model)


# ---------------------------------------------------------------- reading
def test_read_depth_stride_store_and_dtype(room, tmp_path):
    ds = xp.read_lingbot_depth(room.lb, stride=4, image_wh=DS.IMG_WH)
    n = len(room.names)
    assert ds.names == [room.names[i] for i in xp.depth_order_pick(n, 4)] and ds.names[-1] == room.names[-1]
    assert ds.depth.dtype == np.float16 and ds.depth.shape[1:] == (288, 512) and ds.depth_wh == (512, 288)
    k = room.names.index(ds.names[1])
    np.testing.assert_allclose(ds.depth[1].astype(float), room.D[k], rtol=2e-3, atol=1e-3)
    # save decimated store -> reading the same folder uses it; stride 8 is picked within it
    import shutil
    d2 = tmp_path / "lb"
    shutil.copytree(room.lb, d2)
    xp.write_depth_store(ds, d2 / xp.DEPTH_STORE)
    for f in d2.glob("0*.npz"):
        f.unlink()                                       # reads without the original npz = uses the decimated store
    d4 = xp.read_lingbot_depth(d2, stride=4)
    assert d4.names == ds.names and d4.image_wh == DS.IMG_WH
    d8 = xp.read_lingbot_depth(d2, stride=8)
    assert d8.names == [n_ for n_ in ds.names if room.names.index(n_) % 8 == 0]


def test_read_depth_errors_without_depth(tmp_path):
    from test_r_external import loop_traj, names_for, to_lingbot_frame, write_lingbot
    R, C = loop_traj(10, laps=1)
    RL, CL, _ = to_lingbot_frame(R, C)
    d = write_lingbot(tmp_path / "lb", names_for(10), RL, CL)
    for f in d.glob("*.npz"):                            # mimic --no-depth output: no depth
        z = dict(np.load(f))
        z.pop("depth")
        np.savez(f, **z)
    with pytest.raises(xp.ExternalPoseError, match="no-depth"):
        xp.read_lingbot_depth(d)


def test_depth_pixel_mapping_cover_crop_roundtrip():
    # 4:3 image -> 512x288 (top/bottom cropped)
    raw, inw = (1440, 1080), (512, 288)
    sx, sy, left, top = xp.cover_crop(raw, inw)
    assert left == 0 and top > 0
    u = np.array([0.0, 255.5, 511.0])
    v = np.array([0.0, 143.5, 287.0])
    x, y = xp.depth_to_image_px(u, v, raw, inw)
    np.testing.assert_allclose(x[1], 720.0, atol=0.01)           # center -> center
    np.testing.assert_allclose(y[1], 540.0, atol=0.01)
    u2, v2 = xp.image_to_depth_px(x, y, raw, inw)
    np.testing.assert_allclose(u2, u, atol=1e-9)
    np.testing.assert_allclose(v2, v, atol=1e-9)
    # depth size differs from input_wh -> by ratio
    x3, y3 = xp.depth_to_image_px(np.array([127.5]), np.array([71.5]), raw, inw, depth_wh=(256, 144))
    np.testing.assert_allclose([x3[0], y3[0]], [720.0, 540.0], atol=0.01)


def test_cam_normalized_undistorts():
    cam = cm.Camera(1, 2, 1000, 800, np.array([800.0, 500, 400, -0.1]))     # SIMPLE_RADIAL
    xn = np.array([0.3, -0.2])
    yn = np.array([0.1, 0.25])
    r2 = xn ** 2 + yn ** 2
    xd, yd = xn * (1 - 0.1 * r2), yn * (1 - 0.1 * r2)
    x, y = 800 * xd + 500, 800 * yd + 400
    a, b = dc.cam_normalized(cam, x, y)
    np.testing.assert_allclose(a, xn, atol=1e-6)
    np.testing.assert_allclose(b, yn, atol=1e-6)


# ---------------------------------------------------------------- N2
def test_depth_planes_recover_floor_ceiling_and_rooms(room):
    ds = xp.read_lingbot_depth(room.lb, stride=2, image_wh=DS.IMG_WH)
    ep = xp.read_lingbot(room.lb, image_wh=DS.IMG_WH)
    plan = SimpleNamespace(rooms=[SimpleNamespace(id="west", floor=[[0, -2], [3, -2], [3, 2], [0, 2]]),
                                  SimpleNamespace(id="east", floor=[[3, -2], [6, -2], [6, 2], [3, 2]]),
                                  SimpleNamespace(id="far", floor=[[20, 0], [21, 0], [21, 1], [20, 1]])])
    rec, dp = dc.section_depth_cues(room.model, ds, ep=ep, plan=plan, log=lambda *_: None)
    assert rec["ok"]
    assert abs(rec["floor_z_model"]) < 0.02 and abs(rec["ceiling_z_model"] - H) < 0.02
    assert abs(rec["ceiling_height_model"] - H) < 0.02 and abs(rec["camera_height_model"] - 1.5) < 0.02
    assert set(rec["rooms"]) == {"west", "east"}                        # far has no cameras
    hs = [g["ceiling_height"] for g in rec["rooms"].values() if "ceiling_height" in g]
    assert hs and all(abs(h - H) < 0.03 for h in hs)
    sr = rec["scale"]
    assert abs(sr["depth_pose_ratio"] - 1) < 0.05 and sr["frames_with_scale"] >= 8
    assert sr["drift_rel"] > 0.03                                        # sees the 6% drift
    # points lie on the planes in model coords
    P = dp["xyz"].astype(float)
    d = np.stack([np.abs(P[:, 2]), np.abs(P[:, 2] - H), np.abs(np.abs(P[:, 1]) - W / 2), np.abs(P[:, 0]),
                  np.abs(P[:, 0] - L)], 1).min(1)
    assert np.median(d) < 0.03
    json.dumps(rec)                                                      # JSON serializable


def test_frame_scale_better_than_global_under_drift(room):
    ds = xp.read_lingbot_depth(room.lb, stride=2, image_wh=DS.IMG_WH)
    out = {}
    for mode in ("frame", "global"):
        rec, dp = dc.section_depth_cues(room.model, ds, cfg=dc.DepthCfg(scale_mode=mode), log=lambda *_: None)
        si = {n: room.s[i] for i, n in enumerate(room.names)}
        out[mode] = float(np.median(np.abs(dp["scale"] * np.array([si[n] for n in dp["names"]]) - 1)))
    assert out["frame"] < 0.02 and out["frame"] < 0.5 * out["global"]


def test_ransac_prefers_largest_plane_over_mirror():
    rng = np.random.default_rng(0)
    floor = np.column_stack([rng.uniform(0, 10, 6000), rng.uniform(0, 3, 6000), rng.normal(0, 0.005, 6000)])
    mirror = np.column_stack([rng.uniform(4, 6, 2000), rng.uniform(0, 3, 2000), rng.normal(-2.7, 0.005, 2000)])
    X = np.vstack([floor, mirror])
    N = np.tile([0, 0, 1.0], (len(X), 1))
    r = dc.fit_horizontal(X, N, np.array([[5.0, 1.5]]), dc.DepthCfg(), "floor", rng)
    assert r["ok"] and abs(r["z"]) < 0.01 and any(abs(c["z"] + 2.7) < 0.02 for c in r["candidates"])


# ---------------------------------------------------------------- N4
def _box_planes():
    return DS.corridor_planes(L, W, H)


def test_seed_from_depth_only_sparse_cells_capped(room):
    ds = xp.read_lingbot_depth(room.lb, stride=2, image_wh=DS.IMG_WH)
    rec, dp = dc.section_depth_cues(room.model, ds, log=lambda *_: None)
    sfm = np.array([p.xyz for p in room.model.points.values()])
    xyz, rgb, info = dc.seed_from_depth(dp, _box_planes(), sfm, max_frac=0.2)
    assert 0 < len(xyz) <= int(0.2 * len(sfm)) and len(rgb) == len(xyz) and rgb.dtype == np.uint8
    from collections import Counter
    cnt = Counter(map(tuple, np.floor(sfm / 0.1).astype(int)))
    occ = [cnt.get(tuple(k), 0) for k in np.floor(xyz / 0.1).astype(int)]
    assert max(occ) < 2                                               # only cells with fewer than 2 SfM points
    d = np.stack([np.abs(xyz[:, 2]), np.abs(xyz[:, 2] - H), np.abs(np.abs(xyz[:, 1]) - W / 2), np.abs(xyz[:, 0]),
                  np.abs(xyz[:, 0] - L)], 1).min(1)
    assert d.max() <= 0.04 + 1e-6
    # cells that already have plane seeds are skipped: blocking all depth cells gives 0
    _, _, info2 = dc.seed_from_depth(dp, _box_planes(), sfm, extra_xyz=dp["xyz"], min_sfm=1, max_frac=0.2)
    assert info2["n_added"] == 0
    # filter by frame name (depth of images dropped from data_clean is not used)
    _, _, info3 = dc.seed_from_depth(dp, _box_planes(), sfm, names=set(), max_frac=0.2)
    assert info3["n_added"] == 0


def test_seed_rejects_depth_off_planes(room):
    ds = xp.read_lingbot_depth(room.lb, stride=2, image_wh=DS.IMG_WH)
    rec, dp = dc.section_depth_cues(room.model, ds, log=lambda *_: None)
    sfm = np.array([p.xyz for p in room.model.points.values()])
    moved = [p.shifted(0.15) for p in _box_planes()]                   # plane 15 cm off -> doesn't match depth
    xyz, _, info = dc.seed_from_depth(dp, moved, sfm, max_frac=1.0)
    assert len(xyz) == 0 and info["cells_off_plane"] > 0
    # depth floor/ceiling (horizontal) alone also works
    xyz2, _, _ = dc.seed_from_depth(dp, [], sfm, horizontal=[{"kind": "floor", "z": 0.0}, {"kind": "ceiling", "z": H}],
                                    max_frac=1.0)
    assert len(xyz2) > 0 and np.all((np.abs(xyz2[:, 2]) < 0.05) | (np.abs(xyz2[:, 2] - H) < 0.05))


# ---------------------------------------------------------------- N3
def test_coverage_fewer_frames_less_coverage_and_gain(room):
    planes = _box_planes()
    allc = cv.cameras_from_model(room.model)
    cfg = cv.CovCfg(cell=0.3, k_holes=3)
    X, face, uv = cv.plane_cells(planes, cfg.cell)
    full = cv.coverage(planes, X, face, allc, cfg)
    few = cv.coverage(planes, X, face, allc.subset(range(0, len(allc), 6)), cfg)
    assert (few["n_views"] <= full["n_views"]).all() and few["n_views"].sum() < full["n_views"].sum()
    sf = cv.summarize(planes, face, full, cfg, cfg.cell ** 2)
    sw = cv.summarize(planes, face, few, cfg, cfg.cell ** 2)
    assert sw["holes"] > sf["holes"] and sw["seen"] <= sf["seen"]
    g = cv.gain(planes, face, few, full, cfg, cfg.cell ** 2)
    assert g["holes_fixed"] > 0 and g["new_angle"] > 0 and 0 <= g["new_seen"] <= 1
    # extra from external poses (LingBot): close to model cameras after the similarity transform
    ep = xp.read_lingbot(room.lb, image_wh=DS.IMG_WH)
    ext, st = cv.cameras_from_external(ep, room.model)
    assert st["common"] == len(room.names) and np.median(np.linalg.norm(ext.C - allc.C, axis=1)) < 0.3


def test_coverage_occlusion_and_run_outputs(tmp_path):
    z, x, y = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    # partition at x=2 in front of the camera (front and back faces), wall behind at x=4.
    # Center of the wall behind the partition is hidden
    planes = [Plane("p:front", WALL, "p", -x, -2.0, np.array([2.0, -1, 0]), y, z, (2.0, 2.5)),
              Plane("p:back", WALL, "p", x.copy(), 2.0, np.array([2.0, 1, 0]), -y, z, (2.0, 2.5)),
              Plane("w:far", WALL, "w", -x, -4.0, np.array([4.0, -3, 0]), y, z, (6.0, 2.5))]
    K = np.array([[300.0, 0, 320], [0, 300.0, 240], [0, 0, 1]])
    R = _rot(0.0, 0.0).T[None]
    cams = cv.Cameras(R, np.array([[0.0, 0.0, 1.25]]), K, (640, 480), ["a"])
    cfg = cv.CovCfg(cell=0.2)
    X, face, uv = cv.plane_cells(planes, cfg.cell)
    c = cv.coverage(planes, X, face, cams, cfg)
    far = face == 2
    behind = far & (np.abs(X[:, 1]) < 0.8) & (np.abs(X[:, 2] - 1.25) < 0.8)
    side = far & (np.abs(X[:, 1]) > 2.2) & (np.abs(X[:, 1]) < 2.8) & (np.abs(X[:, 2] - 1.25) < 0.5)
    assert behind.any() and (c["n_views"][behind] == 0).all() and (c["n_views"][side] == 1).all()
    assert (c["n_views"][face == 0] == 1).all() or c["n_views"][face == 0].mean() > 0.9
    assert (c["n_views"][face == 1] == 0).all()                          # back-facing side
    res = cv.run(planes, cams, cams, cfg, tmp_path / "cov", "t")
    for f in ("coverage.json", "topdown.png", "elevation.png", "holes_walls.png"):
        assert (tmp_path / "cov" / f).is_file()
    assert res["gain"]["new_seen"] == 0 and res["gain"]["new_bin"] == 0     # adding the same cameras gives no new coverage


def test_coverage_per_camera_intrinsics():
    """Cameras from two lenses: each keeps its own K (a wide lens sees more cells than a tele one at the same pose);
    subset/join keep them."""
    x, y, z = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    planes = [Plane("w:far", WALL, "w", -x, -4.0, np.array([4.0, -3, 0]), y, z, (6.0, 2.5))]
    Kw = np.array([[300.0, 0, 320], [0, 300.0, 240], [0, 0, 1]])
    Kt = np.array([[1200.0, 0, 320], [0, 1200.0, 240], [0, 0, 1]])
    R = np.repeat(_rot(0.0, 0.0).T[None], 2, 0)
    C = np.array([[0.0, 0.0, 1.25], [0.0, 0.0, 1.25]])
    cfg = cv.CovCfg(cell=0.2)
    X, face, uv = cv.plane_cells(planes, cfg.cell)
    two = cv.Cameras(R, C, Kw, (640, 480), ["w", "t"], np.array([Kw, Kt]), np.array([[640, 480], [640, 480]], float))
    nw = (cv.coverage(planes, X, face, two.subset([0]), cfg)["n_views"] > 0).sum()
    nt = (cv.coverage(planes, X, face, two.subset([1]), cfg)["n_views"] > 0).sum()
    assert nt < nw / 4
    j = two.subset([1]).join(cv.Cameras(R[:1], C[:1], Kw, (640, 480), ["w2"]))
    assert j.Ks is not None and j.k_of(0)[0][0, 0] == 1200.0 and j.k_of(1)[0][0, 0] == 300.0


def test_new_views_script(room, tmp_path):
    spec = importlib.util.spec_from_file_location("nv", ROOT / "experiments" / "coverage" / "new_views.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    mdir = tmp_path / "model"
    sub = cm.Model(room.model.cameras, {k: v for k, v in room.model.images.items() if k % 3 == 1}, {})
    cm.write_model(sub, mdir)
    sec = tmp_path / "proj" / "sections" / "s1" / "colmap"
    sec.mkdir(parents=True)
    rec = {"section": {"floor_z": 0.0, "ceiling_z": H}}
    (sec / "depth_planes.json").write_text(json.dumps(rec))
    out = tmp_path / "out"
    assert m.main(["--project", str(tmp_path / "proj"), "--section", "s1", "--model", str(mdir), "--planes", "depth",
                   "--extra-lingbot", str(room.lb), "--out", str(out), "--cell", "0.3"]) == 0
    r = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
    assert r["extra_cameras"] == len(room.names) - len(sub.images) and r["gain"]["holes_fixed"] >= 0
    assert r["union"]["holes"] <= r["base"]["holes"]


# ---------------------------------------------------------------- wiring: lingbot command, poses, register, walls, settings
def test_command_depth_flag():
    r = {"python": "py", "infer": "infer.py", "weights": "w.pt", "config": "c.json"}
    assert "--no-depth" in lb.command(r, Path("f"), Path("o"), True)
    c = lb.command(r, Path("f"), Path("o"), False, ["--keyframe-interval", 2], depth=True)
    assert "--no-depth" not in c and c[-3:] == ["--no-compile", "--keyframe-interval", "2"]


FAKE_DEPTH_INFER = r'''
import argparse, json, re, sys
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser()
for k in ("--checkpoint", "--config", "--images", "--output"):
    ap.add_argument(k, required=True)
ap.add_argument("--depth", action=argparse.BooleanOptionalAction, default=True)
ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
a = ap.parse_args()
out = Path(a.output); out.mkdir(parents=True)
imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix == ".jpg")
man = {"status": "running", "image_paths": [str(p) for p in imgs], "input_wh": [64, 36], "pose_convention": "C2W",
       "scene_scale": "arbitrary", "completed_outputs": []}
K = np.array([[50.0, 0, 32], [0, 50.0, 18], [0, 0, 1]])
start = 0
n = len(imgs)
for g in [min(8, n)] + [1] * max(0, n - 8):
    T = np.tile(np.eye(4), (g, 1, 1)); T[:, 0, 3] = 0.1 * np.arange(start, start + g)
    z = dict(poses_c2w=T, intrinsics=np.tile(K, (g, 1, 1)), raw_indices=np.arange(start, start + g))
    if a.depth:
        z["depth"] = np.full((g, 36, 64, 1), 2.0, np.float32); z["depth_conf"] = np.full((g, 36, 64), 3.0, np.float32)
    fn = "%06d_%06d.npz" % (start, start + g); np.savez(out / fn, **z); man["completed_outputs"].append(fn); start += g
man["status"] = "complete"
(out / "manifest.json").write_text(json.dumps(man))
'''


def test_poses_stage_depth_store(tmp_path, monkeypatch):
    from test_v_lingbot import setup as lb_setup
    from indoorgs.stages.poses import DONE, Poses, out_dir
    root, ctx, logs, log, fk = lb_setup(tmp_path, monkeypatch, extra_reg=", lingbot_depth: true, lingbot_depth_stride: 3")
    (fk["repo"] / "infer.py").write_text(FAKE_DEPTH_INFER, encoding="utf-8")
    r = Poses().run(ctx)
    assert r.ok, (r.message, logs)
    out = out_dir(ctx.paths)
    st = out / xp.DEPTH_STORE
    assert st.is_file() and "depth" in r.message
    ds = xp.read_depth_store(st)
    assert len(ds) == len(xp.depth_order_pick(12, 3)) and ds.depth.dtype == np.float16
    d = json.loads((out / DONE).read_text(encoding="utf-8"))
    assert d["settings"]["no_depth"] is False
    # original npz untouched (with depth)
    assert "depth" in np.load(next(out.glob("000000_*.npz"))).files
    # read_lingbot does not treat the decimated store as a pose npz
    assert len(xp.read_lingbot(out)) == 12


def test_register_depth_step_writes_depth_planes(room, tmp_path):
    from indoorgs.project import Project
    from indoorgs.stages.base import StageContext
    from indoorgs.stages.register import Register
    root = make_project(tmp_path / "p", n_frames=len(room.names),
                        extra_yaml="register: {mode: external, lingbot_depth: true, lingbot_depth_stride: 2}\n")
    pj = Project(root)
    sec, paths = pj.sections()[0]
    import shutil
    shutil.copytree(room.lb, paths.root / "external" / "lingbot")
    best = paths.colmap / "sparse" / "0"
    cm.write_model(room.model, best)
    logs = []
    ctx = StageContext(pj, sec, paths, logs.append)
    ep = xp.read_lingbot(paths.root / "external" / "lingbot", image_wh=DS.IMG_WH)
    info = Register()._depth_step(ctx, {"model": "sparse/0"}, best, ep)
    dp = info["depth_planes"]
    assert dp["ok"] and abs(dp["ceiling_height_model"] - H) < 0.03, logs
    reg = schemas.read_json(paths.colmap / "register.json")
    assert reg["depth_planes"]["ceiling_height_model"] == dp["ceiling_height_model"]
    assert (paths.colmap / dc.DEPTH_POINTS).is_file() and (paths.colmap / dc.DEPTH_PLANES).is_file()
    assert any("depth floor" in m for m in logs)
    # disabled -> does nothing
    pj2 = Project(make_project(tmp_path / "q", n_frames=3))
    s2, p2 = pj2.sections()[0]
    assert Register()._depth_step(StageContext(pj2, s2, p2, logs.append), {"a": 1}, best, ep) == {"a": 1}


def test_walls_stage_depth_seed(tmp_path, monkeypatch):
    from test_h_walls_stages import setup as walls_setup
    from indoorgs.stages import walls as walls_stage
    p, ctx, logs = walls_setup(tmp_path, extra="walls: {seed: false, depth_seed: true}\n")
    col = ctx.paths.colmap
    # depth points on the ceiling (z 2.6, no SfM points): from two frames, down-facing normals,
    # mixed with wrong depth 20 cm below
    rng = np.random.default_rng(0)
    n = 4000
    good = np.column_stack([rng.uniform(0.5, 5.5, n), rng.uniform(0.5, 2.5, n), rng.normal(2.6, 0.005, n)])
    bad = good[:500] - np.array([0, 0, 0.2])
    xyz = np.vstack([good, bad]).astype(np.float32)
    names = sorted(im.name for im in cm.read_model(ctx.paths.data_clean / "sparse" / "0").images.values())
    dp = {"xyz": xyz, "nrm": np.tile([0, 0, -1.0], (len(xyz), 1)).astype(np.float16),
          "conf": np.ones(len(xyz), np.float16), "frame": (np.arange(len(xyz)) % 2).astype(np.int32),
          "rgb": np.full((len(xyz), 3), 200, np.uint8), "names": names[:2], "cam_C": np.zeros((2, 3)),
          "scale": np.ones(2)}
    dc.save_points(col / dc.DEPTH_POINTS, dp)
    schemas.write_json(col / dc.DEPTH_PLANES, {"section": {"floor_z": 0.0, "ceiling_z": 2.6}, "rooms": {}})
    st = walls_stage.Walls()
    assert ctx.paths.data_seed / "sparse" / "0" in st.outputs(ctx)
    res = st.run(ctx)
    assert res.ok, (res.message, logs)
    d = schemas.read_json(ctx.paths.planes_json)
    ds_ = d["depth_seed"]
    orig = cm.read_model(ctx.paths.data_clean / "sparse" / "0")
    seeded = cm.read_model(ctx.paths.data_seed / "sparse" / "0")
    added = len(seeded.points) - len(orig.points)
    assert added == ds_["n_added"] > 0 and added <= int(0.2 * len(orig.points))
    new = np.array([q.xyz for pid, q in seeded.points.items() if pid not in orig.points])
    assert np.all(np.abs(new[:, 2] - 2.6) < 0.04)                       # wrong depth (20 cm below) not added
    ok, why = walls_stage.seed_usable(ctx)
    assert ok, why
    assert any("depth seed points" in m for m in logs)


def test_walls_depth_seed_without_points_is_harmless(tmp_path):
    from test_h_walls_stages import setup as walls_setup
    from indoorgs.stages import walls as walls_stage
    p, ctx, logs = walls_setup(tmp_path, extra="walls: {seed: false, depth_seed: true}\n")
    res = walls_stage.Walls().run(ctx)
    assert res.ok
    assert schemas.read_json(ctx.paths.planes_json)["depth_seed"]["n_added"] == 0
    assert any("depth_points.npz missing" in m for m in logs)


def test_config_depth_fields():
    base = {"sections": [{"name": "a", "video": "v.mp4"}]}
    c = config.parse(base)
    assert c.register.lingbot_depth is False and c.walls.depth_seed is False and c.register.lingbot_depth_stride == 4
    c = config.parse({**base, "register": {"lingbot_depth": True, "lingbot_depth_stride": 2},
                      "walls": {"depth_seed": True, "depth_seed_cell": 0.05}})
    assert c.register.lingbot_depth and c.walls.depth_seed_cell == 0.05
    for bad in ({"register": {"lingbot_depth_stride": 0}}, {"register": {"depth_conf_q": 1.0}},
                {"register": {"lingbot_depth": "yes"}}, {"walls": {"depth_seed_max_frac": 0}},
                {"walls": {"depth_seed_min_frames": 0}}):
        with pytest.raises(config.ConfigError):
            config.parse({**base, **bad})
