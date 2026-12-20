"""Plan-free wall/floor/ceiling detection (walls/detect.py, walls.detect: auto).

Synthetic rooms (box room with furniture, L-shaped corridor with a door opening) in metres, moved into an arbitrary
COLMAP frame (scale 0.05 / 1 / 30, yaw, tilt, shift). Detected planes are mapped back with the inverse transform and
compared with the truth in metres and degrees."""
from __future__ import annotations

import math

import numpy as np
import pytest

from indoorgs import plyio, schemas
from indoorgs.colmap import model as cm
from indoorgs.project import Project
from indoorgs.stages import walls as walls_stage
from indoorgs.stages.base import StageContext
from indoorgs.walls import detect, seed as seed_mod
from indoorgs.walls.plan_align import apply_to_plane

import test_v_seam_image as tv
from a_fixtures import make_project

H = 2.7          # ceiling height (m)


def _rect_pts(rng, o, U, V, su, sv, dens, skip=None):
    n = max(1, int(su * sv * dens))
    u, v = rng.uniform(0, su, n), rng.uniform(0, sv, n)
    if skip is not None:
        keep = ~skip(u, v)
        u, v = u[keep], v[keep]
    return np.asarray(o, float) + u[:, None] * np.asarray(U, float) + v[:, None] * np.asarray(V, float)


def _wall(rng, a, b, nrm, dens=45, skip=None):
    """Wall from plan point a to b (z 0..H), points with their facing normal."""
    a, b = np.array([*a, 0.0]), np.array([*b, 0.0])
    L = float(np.linalg.norm(b - a))
    P = _rect_pts(rng, a, (b - a) / L, (0, 0, 1), L, H, dens, skip)
    return P, np.tile(np.array([*nrm, 0.0]), (len(P), 1))


def _horiz(rng, x0, x1, y0, y1, z, up, dens):
    P = _rect_pts(rng, (x0, y0, z), (1, 0, 0), (0, 1, 0), x1 - x0, y1 - y0, dens)
    return P, np.tile([0, 0, 1.0 if up else -1.0], (len(P), 1))


def _box(rng, x0, x1, y0, y1, z1, dens=150):
    """Furniture box: top + 4 sides (textured, dense)."""
    parts = [_horiz(rng, x0, x1, y0, y1, z1, True, dens)]
    for (a, b, n) in (((x0, y0), (x1, y0), (0, -1)), ((x1, y1), (x0, y1), (0, 1)),
                      ((x0, y1), (x0, y0), (-1, 0)), ((x1, y0), (x1, y1), (1, 0))):
        A, B = np.array([*a, 0.0]), np.array([*b, 0.0])
        L = float(np.linalg.norm(B - A))
        P = _rect_pts(rng, A, (B - A) / L, (0, 0, 1), L, z1, dens)
        parts.append((P, np.tile([*n, 0.0], (len(P), 1))))
    return parts


def _cams_along(path, step=0.12):
    out = []
    for (a, b) in zip(path[:-1], path[1:]):
        a, b = np.array(a, float), np.array(b, float)
        L = float(np.linalg.norm(b - a))
        k = max(1, int(L / step))
        for t in np.arange(k) / k:
            out.append(a + t * (b - a))
    out.append(np.array(path[-1], float))
    return np.array(out)


def _make(parts, path, E, rng, noise=0.01, junk=0.03, cam_tilt=0.0):
    """Truth parts [(P, normal)] + camera path (plan xy) -> COLMAP model moved by E. Track = 3 nearest cameras on the
    visible side."""
    P = np.vstack([p for p, _ in parts])
    N = np.vstack([n for _, n in parts])
    P = P + rng.normal(0, noise, P.shape)
    lo, hi = P.min(0), P.max(0)
    nj = int(junk * len(P))
    J = rng.uniform(lo, hi, (nj, 3))
    xy = _cams_along(path)
    C = np.c_[xy, np.full(len(xy), 1.4)]
    d = np.diff(np.r_[xy, xy[-1:] + (xy[-1] - xy[-2])], axis=0)
    yaws = np.arctan2(d[:, 1], d[:, 0]) + 1.2 * np.sin(np.arange(len(C)) * 0.7)
    images = {}
    Rt = tv.sim3(1.0, 0, cam_tilt)[:3, :3]               # gimbal not quite level: camera 'up' off by cam_tilt
    for k, (c, yw) in enumerate(zip(C, yaws)):
        Rm, Cm = tv.apply_pose(E, Rt @ tv.look(float(yw), -0.1), c)
        images[k + 1] = cm.Image(k + 1, plyio.mat_to_quat(Rm.T[None])[0], -Rm.T @ Cm, 1, f"f_{k:05d}.jpg")
    pts = {}
    from scipy.spatial import cKDTree
    tree = cKDTree(C)
    allP = np.r_[P, J]
    allN = np.r_[N, np.zeros((nj, 3))]
    _, nb = tree.query(allP, 12)
    pid = 1
    for i in range(len(allP)):
        cand = nb[i]
        if allN[i].any():
            cand = cand[(C[cand] - allP[i]) @ allN[i] > 0.05]
        if len(cand) < 3:
            continue
        xm = E[:3, :3] @ allP[i] + E[:3, 3]
        tr = np.array([[c + 1, 0] for c in cand[:3]], np.uint32)
        pts[pid] = cm.Point3D(pid, xm, np.array([200, 200, 200], np.uint8), 0.5, tr)
        pid += 1
    return cm.Model({1: cm.Camera(1, 1, 64, 48, np.array([50.0, 50, 32, 24]))}, images, pts)


def box_room(rng, clutter=True, H=H):
    """6 x 4 m room, wardrobe (1.6 m wide, 2.3 m tall) in front of the north wall, desk at the south wall."""
    cab = (1.0, 2.6, 3.5, 4.0, 2.3)
    hide = (lambda u, v: (u > 3.4) & (u < 5.0) & (v < 2.3)) if clutter else None   # north wall runs 6 -> 0
    parts = [_wall(rng, (0, 0), (6, 0), (0, 1)), _wall(rng, (6, 0), (6, 4), (-1, 0)),
             _wall(rng, (6, 4), (0, 4), (0, -1), skip=hide), _wall(rng, (0, 4), (0, 0), (1, 0)),
             _horiz(rng, 0, 6, 0, 4, 0.0, True, 150), _horiz(rng, 0, 6, 0, 4, H, False, 25)]
    if clutter:
        parts += _box(rng, *cab)
        parts += _box(rng, 3.5, 5.0, 0.0, 0.7, 0.75)
    truth = {"walls": [((0, 1), 0.0), ((-1, 0), -6.0), ((0, -1), -4.0), ((1, 0), 0.0)], "floor": 0.0, "ceiling": H}
    path = [(1.2, 1.2), (4.8, 1.2), (4.8, 2.8), (1.2, 2.8), (1.2, 1.3)]
    return parts, path, truth


def l_corridor(rng):
    """L corridor 2 m wide: x 0..10 along y 0..2, then x 8..10 up to y 10. Door opening (x 4..5) in the outer wall
    y = 0 with a room behind it."""
    def door(u, v):
        return (u > 4.0) & (u < 5.0) & (v < 2.1)
    parts = [_wall(rng, (0, 0), (10, 0), (0, 1), skip=door), _wall(rng, (10, 0), (10, 10), (-1, 0)),
             _wall(rng, (10, 10), (8, 10), (0, -1)), _wall(rng, (8, 10), (8, 2), (1, 0)),
             _wall(rng, (8, 2), (0, 2), (0, -1)), _wall(rng, (0, 2), (0, 0), (1, 0)),
             _horiz(rng, 0, 10, 0, 2, 0.0, True, 150), _horiz(rng, 8, 10, 2, 10, 0.0, True, 150),
             _horiz(rng, 0, 10, 0, 2, H, False, 25), _horiz(rng, 8, 10, 2, 10, H, False, 25),
             # seen through the door: the room's far wall and floor
             _wall(rng, (5.5, -3), (3.5, -3), (0, 1), dens=80), _horiz(rng, 3.5, 5.5, -3, 0, 0.0, True, 150)]
    truth = {"walls": [((0, 1), 0.0), ((-1, 0), -10.0), ((0, -1), -10.0), ((1, 0), 8.0), ((0, -1), -2.0),
                       ((1, 0), 0.0)], "floor": 0.0, "ceiling": H}
    path = [(0.8, 1.0), (9.0, 1.0), (9.0, 9.2)]
    return parts, path, truth


def u_corridor(rng):
    """U corridor with 1.3 m wide legs around a thin (0.2 m) partition x 2..10, y 1.3..1.5: the partition is a wall
    seen from both sides, and each leg's outer wall lies 'behind' the far face of the partition."""
    parts = [_wall(rng, (0, 0), (10, 0), (0, 1)), _wall(rng, (10, 0), (10, 1.3), (-1, 0)),
             _wall(rng, (10, 1.5), (10, 2.8), (-1, 0)), _wall(rng, (10, 2.8), (0, 2.8), (0, -1)),
             _wall(rng, (0, 2.8), (0, 0), (1, 0)),
             _wall(rng, (2, 1.3), (10, 1.3), (0, -1)), _wall(rng, (10, 1.5), (2, 1.5), (0, 1)),
             _horiz(rng, 0, 10, 0, 1.3, 0.0, True, 150), _horiz(rng, 0, 10, 1.5, 2.8, 0.0, True, 150),
             _horiz(rng, 0, 2, 1.3, 1.5, 0.0, True, 150),
             _horiz(rng, 0, 10, 0, 1.3, H, False, 25), _horiz(rng, 0, 10, 1.5, 2.8, H, False, 25)]
    truth = {"walls": [((0, 1), 0.0), ((-1, 0), -10.0), ((-1, 0), -10.0), ((0, -1), -2.8), ((1, 0), 0.0),
                       ((0, -1), -1.3), ((0, 1), 1.5)], "floor": 0.0, "ceiling": H}
    path = [(9.4, 0.65), (0.8, 0.65), (0.8, 2.15), (9.4, 2.15)]
    return parts, path, truth


TRANSFORMS = [tv.sim3(1.0, 0, 0, (0, 0, 0)), tv.sim3(0.05, 63.0, 25.0, (3.0, -2.0, 5.0)),
              tv.sim3(30.0, -141.0, 160.0, (100.0, 40.0, -7.0))]


def _truth_frame(planes, E):
    return [apply_to_plane(detect.invert(E), q) for q in planes]


def _check(planes, truth, pos_tol=0.03, ang_tol=1.0):
    walls = [q for q in planes if q.kind == "wall"]
    used = set()
    for (n2, d) in truth["walls"]:
        n = np.array([*n2, 0.0])
        best = None
        for k, q in enumerate(walls):
            ang = math.degrees(math.acos(np.clip(q.n @ n, -1, 1)))
            if ang < ang_tol and abs(q.d - d) < pos_tol:
                best = k
        assert best is not None, f"wall n={n2} d={d} not found: {[(q.n.round(3), round(q.d, 3)) for q in walls]}"
        used.add(best)
    extra = [(walls[k].n.round(2), round(walls[k].d, 3), walls[k].size) for k in range(len(walls)) if k not in used]
    assert not extra, f"invented walls: {extra}"
    fl = [q for q in planes if q.kind == "floor"]
    assert len(fl) == 1 and abs(fl[0].d - truth["floor"]) < pos_tol
    assert math.degrees(math.acos(min(1.0, fl[0].n[2]))) < ang_tol
    ce = [q for q in planes if q.kind == "ceiling"]
    assert len(ce) == 1 and abs(-ce[0].d - truth["ceiling"]) < pos_tol


@pytest.mark.parametrize("E", TRANSFORMS, ids=["identity", "s0.05", "s30"])
def test_box_room_any_frame(E):
    rng = np.random.default_rng(0)
    parts, path, truth = box_room(rng)
    m = _make(parts, path, E, rng)
    planes, rep = detect.detect_planes(m, 1.4)
    assert rep["m_per_unit"] * np.cbrt(np.linalg.det(E[:3, :3])) == pytest.approx(1.0, abs=0.02)
    _check(_truth_frame(planes, E), truth)
    # the wardrobe front (y = 3.5) was a candidate and was rejected, not turned into a wall
    assert any("object in front" in r["reason"] for r in rep["rejected"]), rep["rejected"]
    assert all(q.polygon is None for q in planes)


def test_tilted_camera_up_levelled_by_floor():
    rng = np.random.default_rng(4)
    parts, path, truth = box_room(rng)
    E = TRANSFORMS[1]
    m = _make(parts, path, E, rng, cam_tilt=2.0)
    planes, rep = detect.detect_planes(m, 1.4)
    assert 1.0 < rep["floor_tilt_deg"] < 3.0
    _check(_truth_frame(planes, E), truth, ang_tol=0.5)


@pytest.mark.parametrize("E", TRANSFORMS[1:], ids=["s0.05", "s30"])
def test_l_corridor_door_and_floor_extent(E):
    rng = np.random.default_rng(1)
    parts, path, truth = l_corridor(rng)
    m = _make(parts, path, E, rng)
    planes, rep = detect.detect_planes(m, 1.4)
    P = _truth_frame(planes, E)
    _check(P, truth)
    # door opening in the outer wall y = 0 became a hole
    south = [q for q in P if q.kind == "wall" and q.n[1] > 0.99 and abs(q.d) < 0.05][0]
    dp = south.uv(np.array([[4.5, 0.0, 1.0]]))
    assert not south.contains_uv(dp)[0]
    assert south.contains_uv(south.uv(np.array([[2.0, 0.0, 1.0]])))[0]
    # floor covers the L, not its bounding box: the empty corner (x 2..7, y 5..9) is outside
    fl = [q for q in P if q.kind == "floor"][0]
    inside = fl.contains_uv(fl.uv(np.array([[1.0, 1.0, 0.0], [9.0, 8.0, 0.0]])))
    corner = fl.contains_uv(fl.uv(np.array([[4.0, 7.0, 0.0], [6.0, 5.0, 0.0]])))
    assert inside.all() and not corner.any()
    # the room seen through the door is not floor
    assert not fl.contains_uv(fl.uv(np.array([[4.5, -2.0, 0.0]])))[0]


def test_u_corridor_partition_both_sides():
    rng = np.random.default_rng(5)
    parts, path, truth = u_corridor(rng)
    E = TRANSFORMS[2]
    m = _make(parts, path, E, rng)
    planes, rep = detect.detect_planes(m, 1.4)
    _check(_truth_frame(planes, E), truth)


def test_dense_noisy_points():
    """10x denser, 1.5 cm noise: no parallel ghost walls from noise tails, yaw sharp enough for 10 m walls."""
    rng = np.random.default_rng(6)
    parts, path, truth = l_corridor(rng)
    parts = [(np.repeat(p, 10, 0), np.repeat(n, 10, 0)) for p, n in parts]
    E = TRANSFORMS[1]
    m = _make(parts, path, E, rng, noise=0.015)
    planes, _ = detect.detect_planes(m, 1.4)
    _check(_truth_frame(planes, E), truth, pos_tol=0.03, ang_tol=0.3)


def test_no_floor_no_planes():
    rng = np.random.default_rng(2)
    parts, path, _ = box_room(rng, clutter=False)
    parts = [p for p in parts if not (p[1][:, 2] > 0.5).all()]          # drop the floor points
    m = _make(parts, path, TRANSFORMS[1], rng)
    planes, rep = detect.detect_planes(m, 1.4)
    assert planes == [] and "no floor" in rep["reason"]


def test_clutter_only_invents_nothing():
    """Points only on furniture + floor (white walls without points): no wall may come from the furniture."""
    rng = np.random.default_rng(3)
    parts = [_horiz(rng, 0, 6, 0, 4, 0.0, True, 150)] + _box(rng, 1.0, 2.2, 3.4, 4.0, 1.8) \
        + _box(rng, 3.5, 5.0, 0.0, 0.7, 0.75)
    m = _make(parts, [(1.2, 1.2), (4.8, 1.2), (4.8, 2.8), (1.2, 2.8)], TRANSFORMS[1], rng)
    planes, rep = detect.detect_planes(m, 1.4)
    assert not [q for q in planes if q.kind == "wall"], rep["walls"]


# ---------------------------------------------------------------- stage
def _setup(tmp_path, extra="", E=TRANSFORMS[1]):
    root = make_project(tmp_path / "p", extra_yaml=extra)
    p = Project(root)
    sec, paths = p.sections()[0]
    rng = np.random.default_rng(0)
    parts, path, truth = box_room(rng)
    m = _make(parts, path, E, rng)
    cm.write_model(m, paths.data_clean / "sparse" / "0")
    (paths.data_clean / "images").mkdir(parents=True)
    logs = []
    return p, StageContext(p, sec, paths, logs.append), logs


def test_walls_stage_detect_auto_by_default(tmp_path):
    _, ctx, _ = _setup(tmp_path)
    assert ctx.project.cfg.walls.detect == "auto" and ctx.project.cfg.train.flat_seed      # P16 default flip
    assert walls_stage.Walls().applies(ctx) and walls_stage.walls_mode(ctx) == "detect"
    _, ctx, _ = _setup(tmp_path / "off", "walls: {detect: off}\n")
    assert not walls_stage.Walls().applies(ctx)
    assert walls_stage.walls_mode(ctx) is None


def test_walls_stage_detect_auto(tmp_path, monkeypatch):
    E = TRANSFORMS[1]
    _, ctx, logs = _setup(tmp_path, "walls: {detect: auto}\n", E)
    st = walls_stage.Walls()
    assert st.applies(ctx) and walls_stage.walls_mode(ctx) == "detect"
    assert not walls_stage.walls_apply(ctx)            # snap/repair/fill stay plan-only
    seen = {}

    def fake_seed(planes, model, image_dir, spacing=0.08, **kw):
        # called in the metric detection frame: planes and cameras in metres, z up
        seen["spacing"] = spacing
        seen["cam_z"] = float(np.median([im.center[2] for im in model.images.values()]))
        w = [q for q in planes if q.kind == "wall"][0]
        xyz = w.point(np.linspace(0.5, 2.5, 10), np.full(10, 1.0))
        return xyz, np.full((10, 3), 180, np.uint8), {"n_added": 10}
    monkeypatch.setattr(seed_mod, "seed_points", fake_seed)
    res = st.run(ctx)
    assert res.ok, res.message
    assert seen["spacing"] == pytest.approx(0.08) and abs(seen["cam_z"] - 1.4) < 0.05
    d = schemas.read_json(ctx.paths.planes_json)
    assert d["planes_source"] == "detected" and d["source_identity"]
    fit = {f["id"]: f for f in d["fit"]}
    assert sum(f["source"] == "fit" for f in fit.values()) >= 5
    # planes.json planes are in model coords: back in metres they match the truth
    from indoorgs.walls.planes import plane_from_json
    P = _truth_frame([plane_from_json(q) for q in d["planes"]], E)
    _, _, truth = box_room(np.random.default_rng(0))
    _check(P, truth, pos_tol=0.05)
    # seeds were moved back to model coords: on a truth wall in metres
    seeded = cm.read_model(ctx.paths.data_seed / "sparse" / "0")
    orig = cm.read_model(ctx.paths.data_clean / "sparse" / "0")
    assert len(seeded.points) == len(orig.points) + 10
    new = np.array([q.xyz for k, q in seeded.points.items() if k not in orig.points])
    Xt = detect.apply(detect.invert(E), new)
    on_wall = (np.abs(Xt[:, 0]) < 0.05) | (np.abs(Xt[:, 0] - 6) < 0.05) | (np.abs(Xt[:, 1]) < 0.05) \
        | (np.abs(Xt[:, 1] - 4) < 0.05)
    assert on_wall.all()
    ok, why = walls_stage.seed_usable(ctx)
    assert ok, why
    assert st.is_done(ctx)
    assert walls_stage.seed_units(ctx) == pytest.approx(1 / d["frame"]["m_per_unit"])
    # P16 guard: a detect run that found nothing must not hand data_seed to train (flat_seed would rewrite init.ply)
    assert d["seed"]["n_added"] == 10
    d["seed"]["n_added"] = 0
    schemas.write_json(ctx.paths.planes_json, d)
    ok, why = walls_stage.seed_usable(ctx)
    assert not ok and "no wall seed points" in why


def test_detect_seethrough_in_frame(tmp_path, monkeypatch):
    """seethrough_stats works for detected planes (PLY moved into the metric frame)."""
    E = TRANSFORMS[1]
    _, ctx, _ = _setup(tmp_path, "walls: {detect: auto, seed: false, vr_seethrough: false}\n", E)
    assert walls_stage.Walls().run(ctx).ok
    d = schemas.read_json(ctx.paths.planes_json)
    from indoorgs.walls.planes import plane_from_json
    F = np.asarray(d["frame"]["matrix_4x4"])
    wall = [plane_from_json(q) for q in d["planes"] if q["kind"] == "wall"][0]
    wf = apply_to_plane(F, wall)
    # opaque splats covering the first wall (metric frame), moved into model coords
    uu, vv = np.meshgrid(np.arange(0.02, wf.size[0], 0.04), np.arange(0.02, wf.size[1], 0.04))
    Xf = wf.point(uu.ravel(), vv.ravel())
    n = len(Xf)
    ply = plyio.make(n, plyio.brush_names(0))
    for k, c in enumerate("xyz"):
        ply.data[c] = Xf[:, k]
    ply.data["rot_0"] = 1.0
    for k in range(3):
        ply.data[f"scale_{k}"] = np.log(0.03)
    ply.data["opacity"] = 6.0
    ply = plyio.transform(ply, detect.invert(F))
    path = tmp_path / "splat.ply"
    plyio.write(path, ply)
    out = walls_stage.seethrough_stats(ctx, path)
    assert out is not None and out["frame"] == "detected"
    assert out["faces"][wall.id]["pct"] < 5.0


def test_plan_projects_ignore_detect(tmp_path):
    """A plan section in plan coords keeps the plan path even with walls.detect: auto."""
    from test_h_walls_stages import setup
    _, ctx, _ = setup(tmp_path, extra="walls: {detect: auto}\n")
    assert walls_stage.walls_mode(ctx) == "plan"


def test_config_values():
    from indoorgs import config
    base = {"sections": [{"name": "a", "video": "x"}]}
    assert config.parse({**base, "walls": {"detect": "auto"}}).walls.detect == "auto"
    with pytest.raises(config.ConfigError, match="walls.detect"):
        config.parse({**base, "walls": {"detect": "on"}})


def test_flat_seed_thin_option(tmp_path):
    """train passes seed sizes in model units for detected planes (prep 'seed_thin')."""
    from indoorgs.trainers import prep
    m = cm.Model({1: cm.Camera(1, 1, 64, 48, np.array([50.0, 50, 32, 24]))}, {},
                 {i: cm.Point3D(i, np.array([0.0, i * 0.1, (i % 5) * 0.1]), np.zeros(3, np.uint8), 0.0,
                                np.zeros((0, 2), np.uint32)) for i in range(1, 30)})
    rec = prep.flat_seed_ply(m, tmp_path / "init.ply", 0.08 * 20, 0.9, prep.FLAT_THIN * 20)
    ply = plyio.read(tmp_path / "init.ply")
    assert rec["thin"] == pytest.approx(0.1)
    assert np.exp(ply.data["scale_2"]).max() == pytest.approx(0.1, rel=1e-4)


def test_low_ceiling_found_and_walls_kept():
    """2.0 m ceiling (1.43 x camera height): the old fixed 2.1 m floor dropped it (RESULT_DETECT A2: 2.07 m in room5);
    absolute-height peak + area test keeps it, and the walls are judged against it."""
    rng = np.random.default_rng(5)
    parts, path, truth = box_room(rng, clutter=False, H=2.0)
    m = _make(parts, path, TRANSFORMS[1], rng)
    planes, rep = detect.detect_planes(m, 1.4)
    assert rep["ceiling"]["found"] and abs(rep["ceiling"]["height_m"] - 2.0) < 0.03, rep["ceiling"]
    assert rep["height_m"] == pytest.approx(2.0, abs=0.03)
    assert abs(rep["cam_height_frame"]["median"] - 1.4) < 0.02
    assert len([q for q in planes if q.kind == "wall"]) == 4, rep["rejected"]
    assert any("assumed camera height" in w for w in rep.get("warnings", []))     # P10-5: 1.43 x -> scale warning


def test_usual_ceiling_no_scale_warning():
    rng = np.random.default_rng(0)
    parts, path, truth = box_room(rng)
    planes, rep = detect.detect_planes(_make(parts, path, TRANSFORMS[0], rng), 1.4)
    assert rep["ceiling"]["found"] and not rep.get("warnings")


def test_detect_opts_config_and_stage(tmp_path, monkeypatch):
    from indoorgs import config
    base = {"sections": [{"name": "a", "video": "x"}]}
    assert config.parse({**base, "walls": {"detect_opts": {"top_cam": 1.15, "min_points": 40}}}).walls.detect_opts \
        == {"top_cam": 1.15, "min_points": 40}
    for bad, msg in (({"nope": 1}, "unknown"), ({"min_points": 1.5}, "integer"), ({"tol": -1}, ">= 0"),
                     ({"tol": True}, "number")):
        with pytest.raises(config.ConfigError, match=msg):
            config.parse({**base, "walls": {"detect_opts": bad}})
    _, ctx, logs = _setup(tmp_path, "walls: {detect: auto, detect_opts: {min_len: 9.0}}\n")
    seen = {}
    real = detect.detect_planes

    def spy(m, cam_h, opts=None, log=lambda s: None):
        seen["opts"] = opts
        return real(m, cam_h, opts, log)
    monkeypatch.setattr(detect, "detect_planes", spy)
    walls_stage.Walls().run(ctx)
    assert seen["opts"].min_len == 9.0
    assert any("detect thresholds changed" in s for s in logs)


def test_small_high_patch_is_not_the_ceiling():
    """A small dense patch above the ceiling height (skylight, duct seen through a gap): its peak is higher but covers
    a few cells; the ceiling below it is taken (RESULT_DETECT A3, corridor at 1.68: 3.84 m patch over a 2.99 m ceiling)."""
    rng = np.random.default_rng(7)
    parts, path, truth = box_room(rng, clutter=False)
    parts.append(_horiz(rng, 2.5, 3.1, 1.8, 2.2, 3.6, False, 3000))
    m = _make(parts, path, TRANSFORMS[1], rng)
    planes, rep = detect.detect_planes(m, 1.4)
    assert rep["ceiling"]["found"] and abs(rep["ceiling"]["height_m"] - H) < 0.03, rep["ceiling"]


@pytest.mark.parametrize("extra,want", [("", 0.6), ("  flat_seed_opacity: 0.8\n", 0.8), ("  trainer: lichtfeld\n", None)])
def test_flat_seed_opacity_by_path_and_brush_only(tmp_path, monkeypatch, extra, want):
    """train.flat_seed_opacity null: 0.6 on detected planes (0.9 on plan planes); LichtFeld: flat_seed off (P16)."""
    from indoorgs.stages import train as train_stage
    from indoorgs.trainers import prep
    _, ctx, logs = _setup(tmp_path, "walls: {detect: auto, seed: true}\ntrain:\n  flat_seed: true\n" + extra)

    def fake_seed(planes, model, image_dir, spacing=0.08, **kw):   # synthetic room has no images to colour seeds
        w = [q for q in planes if q.kind == "wall"][0]
        return w.point(np.linspace(0.5, 2.5, 10), np.full(10, 1.0)), np.full((10, 3), 180, np.uint8), {"n_added": 10}
    monkeypatch.setattr(seed_mod, "seed_points", fake_seed)
    assert walls_stage.Walls().run(ctx).ok
    seen = {}

    def fake_build(data_dir, out_dir, popts, log=None):
        seen.update(popts)
        raise ValueError("stop here")
    monkeypatch.setattr(prep, "build", fake_build)
    from indoorgs.trainers import REGISTRY
    from indoorgs.trainers.base import TrainerInfo
    for ad in REGISTRY.values():
        monkeypatch.setattr(ad, "detect", lambda exe: TrainerInfo(True))
    res = train_stage.Train().run(ctx)
    if want is None:
        assert not seen.get("flat_seed") and any("does not read init.ply" in s for s in logs), logs[-5:]
    else:
        assert seen.get("flat_seed") and seen["flat_seed_opacity"] == want, (res.message, logs[-5:])


def test_thin_partition_pair_guard():
    """P16: opposite-facing detected walls < 30 cm apart keep seeds only on a face with SfM support and a camera on
    its own side; a face seen from nowhere (e.g. the back of a plate or a mirror image) gets no seeds."""
    from indoorgs.walls.planes import Plane
    U, V = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    a = Plane("auto:w0", "wall", "auto", np.array([0, -1.0, 0]), -2.0, np.array([0, 2.0, 0]), U, V, (4.0, 2.5))
    b = Plane("auto:w1", "wall", "auto", np.array([0, 1.0, 0]), 2.2, np.array([0, 2.2, 0]), U, V, (4.0, 2.5))
    far = Plane("auto:w2", "wall", "auto", np.array([0, 1.0, 0]), 3.0, np.array([0, 3.0, 0]), U, V, (4.0, 2.5))
    rng = np.random.default_rng(0)
    xa = np.c_[rng.uniform(0, 4, 200), np.full(200, 2.0), rng.uniform(0, 2.5, 200)]
    xb = np.c_[rng.uniform(0, 4, 200), np.full(200, 2.2), rng.uniform(0, 2.5, 200)]
    cams_a = np.c_[np.linspace(0.5, 3.5, 5), np.full(5, 0.5), np.full(5, 1.4)]     # in front of a (y < 2) only
    rec = {r["id"]: r for r in walls_stage.thin_pair_drops([a, b, far], np.r_[xa, xb], cams_a, 60)}
    assert set(rec) == {"auto:w0", "auto:w1"}                                      # w2 is 1 m away: no pair
    assert rec["auto:w0"]["gap_m"] == pytest.approx(0.2) and not rec["auto:w0"]["drop"]
    assert rec["auto:w1"]["cameras"] == 0 and rec["auto:w1"]["drop"]
    cams_b = cams_a + [0, 3.0, 0]                                                  # now cameras on both sides
    rec = {r["id"]: r for r in walls_stage.thin_pair_drops([a, b], np.r_[xa, xb], np.r_[cams_a, cams_b], 60)}
    assert not rec["auto:w0"]["drop"] and not rec["auto:w1"]["drop"]
    rec = {r["id"]: r for r in walls_stage.thin_pair_drops([a, b], xa, np.r_[cams_a, cams_b], 60)}
    assert rec["auto:w1"]["support"] == 0 and rec["auto:w1"]["drop"]               # no SfM points on b


@pytest.mark.parametrize("order", [0, 1])
def test_thin_pair_guard_any_order(order):
    """Review 12-17: a 1 m face 20 cm behind a 10 m wall, seen from nowhere, is dropped whichever comes first."""
    from indoorgs.walls.planes import Plane
    U, V = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    long_ = Plane("auto:w0", "wall", "auto", np.array([0, -1.0, 0]), -2.0, np.array([0, 2.0, 0]), U, V, (10.0, 2.5))
    short = Plane("auto:w1", "wall", "auto", np.array([0, 1.0, 0]), 2.2, np.array([0, 2.2, 0]), U, V, (1.0, 2.5))
    rng = np.random.default_rng(1)
    x = np.c_[rng.uniform(0, 10, 400), np.full(400, 2.0), rng.uniform(0, 2.5, 400)]
    cams = np.c_[np.linspace(0.5, 9.5, 9), np.full(9, 0.5), np.full(9, 1.4)]
    planes = [long_, short] if order == 0 else [short, long_]
    rec = {r["id"]: r for r in walls_stage.thin_pair_drops(planes, x, cams, 60)}
    assert rec["auto:w1"]["drop"] and not rec["auto:w0"]["drop"]


@pytest.mark.parametrize("val,want", [(False, "off"), (True, "auto"), ("auto", "auto")])
def test_walls_detect_yaml_bools(val, want):
    """YAML reads bare off/on as booleans: walls.detect accepts them (12-17)."""
    from indoorgs import config
    cfg = config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "walls": {"detect": val}})
    assert cfg.walls.detect == want


def test_new_defaults_reach_brush_with_flat_seed(tmp_path, monkeypatch):
    """Review 12-17 (P20-1): with no settings (detect auto + flat_seed default) detected seeds go through prep for real:
    Brush gets data_prep with init.ply, seeds sized in model units (0.08 m / m_per_unit)."""
    from indoorgs.colmap import runner
    from indoorgs.stages import train as train_stage
    from indoorgs import plyio
    from indoorgs.trainers import REGISTRY
    from indoorgs.trainers.base import TrainerInfo
    _, ctx, logs = _setup(tmp_path)
    assert ctx.project.cfg.walls.detect == "auto" and ctx.project.cfg.train.flat_seed
    for im in cm.read_images(ctx.paths.data_clean / "sparse" / "0").values():     # prep links the image files
        (ctx.paths.data_clean / "images" / im.name).write_bytes(b"x")

    def fake_seed(planes, model, image_dir, spacing=0.08, **kw):
        w = [q for q in planes if q.kind == "wall"][0]
        return w.point(np.linspace(0.5, 2.5, 10), np.full(10, 1.0)), np.full((10, 3), 180, np.uint8), {"n_added": 10}
    monkeypatch.setattr(seed_mod, "seed_points", fake_seed)
    assert walls_stage.Walls().run(ctx).ok
    mpu = schemas.read_json(ctx.paths.planes_json)["frame"]["m_per_unit"]
    for ad in REGISTRY.values():
        monkeypatch.setattr(ad, "detect", lambda exe: TrainerInfo(True))
    seen = {}

    def fake_run(cmd, *a, **k):
        if "brush" in str(cmd[0]).lower() or any("--total-steps" in str(c) for c in cmd):
            seen["cmd"] = [str(c) for c in cmd]
            raise RuntimeError("stop after the trainer command")
        raise AssertionError(f"unexpected tool call {cmd}")
    monkeypatch.setattr(runner, "run", fake_run)
    res = None
    try:
        res = train_stage.Train().run(ctx)
    except RuntimeError:
        pass
    prep_dir = ctx.project.root / "sections" / ctx.section.name / "data_prep"
    assert "cmd" in seen, (res and res.message, logs[-6:])
    assert any(str(prep_dir) in c for c in seen["cmd"]), seen["cmd"][:3]
    init = plyio.read(prep_dir / "init.ply")
    scale = np.exp(np.asarray(init.data["scale_0"]))
    assert np.isclose(scale[-10:], 0.08 / mpu, rtol=1e-3).all()          # the 10 seeds (appended), spacing in model units
    assert any("opacity 0.6" in s for s in logs)


def test_thin_pair_drop_is_wired_into_the_stage(tmp_path, monkeypatch):
    """P20-3: a face the thin-pair guard drops is recorded in planes.json and gets no seeds."""
    _, ctx, logs = _setup(tmp_path)
    got = {}

    def fake_seed(planes, model, image_dir, spacing=0.08, **kw):
        got["ids"] = [q.id for q in planes]
        w = [q for q in planes if q.kind == "wall"][0]
        return w.point(np.linspace(0.5, 2.5, 4), np.full(4, 1.0)), np.full((4, 3), 180, np.uint8), {"n_added": 4}
    monkeypatch.setattr(seed_mod, "seed_points", fake_seed)
    real = walls_stage.thin_pair_drops

    def fake_pairs(planes, xyz, centers, min_points):
        assert real(planes, xyz, centers, min_points) == []            # the box room has no thin pair
        w = [q for q in planes if q.kind == "wall"]
        return [{"id": w[0].id, "pair": w[1].id, "gap_m": 0.2, "support": 0, "cameras": 0, "drop": True},
                {"id": w[1].id, "pair": w[0].id, "gap_m": 0.2, "support": 500, "cameras": 9, "drop": False}]
    monkeypatch.setattr(walls_stage, "thin_pair_drops", fake_pairs)
    assert walls_stage.Walls().run(ctx).ok
    d = schemas.read_json(ctx.paths.planes_json)
    dropped = [r["id"] for r in d["thin_pairs"] if r["drop"]]
    assert len(dropped) == 1 and dropped[0] not in got["ids"] and len(got["ids"]) >= 2
    assert any("no seeds on this face" in s for s in logs)


def test_changed_seed_settings_rebuild_data_seed(tmp_path, monkeypatch):
    """Review 12-17: changing walls.seed_skip_near / seed_spacing must not reuse the old data_seed silently."""
    _, ctx, logs = _setup(tmp_path)

    def fake_seed(planes, model, image_dir, spacing=0.08, **kw):
        w = [q for q in planes if q.kind == "wall"][0]
        return w.point(np.linspace(0.5, 2.5, 4), np.full(4, 1.0)), np.full((4, 3), 180, np.uint8), \
            {"n_added": 4, "spacing": spacing}
    monkeypatch.setattr(seed_mod, "seed_points", fake_seed)
    st = walls_stage.Walls()
    assert st.run(ctx).ok and st.is_done(ctx) and walls_stage.seed_usable(ctx)[0]
    assert schemas.read_json(ctx.paths.planes_json)["seed"]["skip_near"] == 0.0
    ctx.project.cfg.walls.seed_skip_near = 0.04
    assert not st.is_done(ctx)
    ok, why = walls_stage.seed_usable(ctx)
    assert not ok and "seed_skip_near" in why


@pytest.mark.parametrize("val", [-0.1, "0.04", 0.9, True])
def test_seed_skip_near_validated(val):
    from indoorgs import config
    with pytest.raises(config.ConfigError):
        config.parse({"sections": [{"name": "a", "video": "a.mp4"}], "walls": {"seed_skip_near": val}})


def u_corridor_thin(rng, t=0.06):
    """u_corridor with a partition only t thick (P10-7): both faces lie within one +-tol band."""
    y0, y1 = 1.4 - t / 2, 1.4 + t / 2
    parts = [_wall(rng, (0, 0), (10, 0), (0, 1)), _wall(rng, (10, 0), (10, y0), (-1, 0)),
             _wall(rng, (10, y1), (10, 2.8), (-1, 0)), _wall(rng, (10, 2.8), (0, 2.8), (0, -1)),
             _wall(rng, (0, 2.8), (0, 0), (1, 0)),
             _wall(rng, (2, y0), (10, y0), (0, -1)), _wall(rng, (10, y1), (2, y1), (0, 1)),
             _horiz(rng, 0, 10, 0, y0, 0.0, True, 150), _horiz(rng, 0, 10, y1, 2.8, 0.0, True, 150),
             _horiz(rng, 0, 2, y0, y1, 0.0, True, 150),
             _horiz(rng, 0, 10, 0, y0, H, False, 25), _horiz(rng, 0, 10, y1, 2.8, H, False, 25)]
    truth = {"walls": [((0, 1), 0.0), ((-1, 0), -10.0), ((-1, 0), -10.0), ((0, -1), -2.8), ((1, 0), 0.0),
                       ((0, -1), -y0), ((0, 1), y1)], "floor": 0.0, "ceiling": H}
    path = [(9.4, 0.65), (0.8, 0.65), (0.8, 2.15), (9.4, 2.15)]
    return parts, path, truth


@pytest.mark.parametrize("t", [0.06, 0.1])
def test_thin_partition_faces_not_seen_from_behind(t):
    """P10-7 (review worry: a <= 10 cm partition would be rejected on both faces as 'seen from behind'): not so for 6
    and 10 cm, both faces are walls. Kept as a regression test. (2-4 cm boards are lost earlier, at the normals.)"""
    rng = np.random.default_rng(5)
    parts, path, truth = u_corridor_thin(rng, t)
    m = _make(parts, path, TRANSFORMS[0], rng)
    planes, rep = detect.detect_planes(m, 1.4)
    walls = [q for q in planes if q.kind == "wall"]
    ys = sorted(round(float(-q.d * q.n[1]), 2) for q in walls if abs(q.n[1]) > 0.9 and 1.2 < abs(q.d) < 1.6)
    assert len(ys) == 2, ([r.get("reason") for r in rep["rejected"]], ys)


def jog_corridor(rng, jog=0.15):
    """12 m corridor whose south wall steps back by `jog` halfway (pilaster / thicker wall): y = 0 for x 0..6,
    y = -jog for x 6..12 (P10-6)."""
    parts = [_wall(rng, (0, 0), (6, 0), (0, 1)), _wall(rng, (6, -jog), (12, -jog), (0, 1)),
             _wall(rng, (12, -jog), (12, 2.0), (-1, 0)), _wall(rng, (12, 2.0), (0, 2.0), (0, -1)),
             _wall(rng, (0, 2.0), (0, 0), (1, 0)),
             _horiz(rng, 0, 12, -jog, 2.0, 0.0, True, 150), _horiz(rng, 0, 12, -jog, 2.0, H, False, 25)]
    path = [(0.8, 1.0), (11.2, 1.0)]
    return parts, path


@pytest.mark.parametrize("jog", [0.15, 0.3])
def test_wall_jog_both_segments(jog):
    """P10-6: the peak search consumed every point within 0.2 m of a found wall along the whole axis, so the stepped-
    back half of a wall a few cm-dm behind (another stretch of the corridor) was never a candidate."""
    rng = np.random.default_rng(3)
    parts, path = jog_corridor(rng, jog)
    m = _make(parts, path, TRANSFORMS[0], rng)
    planes, rep = detect.detect_planes(m, 1.4)
    south = sorted(round(float(q.d), 2) for q in planes if q.kind == "wall" and q.n[1] > 0.9)
    assert len(south) == 2 and abs(south[0] + jog) < 0.04 and abs(south[1]) < 0.04, (south, rep["rejected"])
