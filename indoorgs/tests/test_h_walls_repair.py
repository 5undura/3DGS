"""walls/repair: filling see-through/empty spots on planes by whole copies of rim splats (synthetic data)."""
import numpy as np
import pytest

from indoorgs import plyio
from indoorgs.schemas import parse_plan
from indoorgs.walls import repair
from indoorgs.walls.planes import planes_from_plan

CELL = 0.05
MIN_COVER = 0.5
HOLE = (3.0, 1.2, 0.25)          # empty circle (u, v, radius)
THIN = (0.5, 2.5, 0.6, 1.2)      # semi-transparent rectangle (u0, u1, v0, v1)


def make_planes():
    plan = parse_plan({"version": 1, "units": "m", "rooms": [
        {"id": "A", "floor": [[0, 0], [4, 0], [4, 3], [0, 3]], "floor_z": 0.0, "ceiling_z": 2.6}],
        "doors": [{"id": "d", "rooms": ["A"], "center": [1.5, 0.0], "width": 1.0, "height": 2.1}]})
    planes = planes_from_plan(plan)
    wall = next(p for p in planes if p.id == "A:w0")     # wall y = 0, n = +y, door hole u 1..2, v 0..2.1
    return planes, wall


def build(names, seed=0, spacing=0.03):
    """Grid of flat Gaussians on A:w0. Door hole and HOLE left empty, THIN nearly transparent."""
    planes, wall = make_planes()
    rng = np.random.default_rng(seed)
    uu, vv = np.meshgrid(np.arange(0.015, wall.size[0], spacing), np.arange(0.015, wall.size[1], spacing))
    U, V = uu.ravel() + rng.normal(0, 0.003, uu.size), vv.ravel() + rng.normal(0, 0.003, uu.size)
    keep = wall.contains_uv(np.stack([U, V], 1)) & ((U - HOLE[0]) ** 2 + (V - HOLE[1]) ** 2 > HOLE[2] ** 2)
    U, V = U[keep], V[keep]
    N = len(U)
    ply = plyio.make(N, names)
    for k in names:
        ply.data[k] = rng.normal(0, 0.3, N)
    P = wall.point(U, V) + wall.n * rng.normal(0, 0.002, N)[:, None]
    for i, c in enumerate("xyz"):
        ply.data[c] = P[:, i]
    # rotation: -90 deg about x so the normal (+y) axis becomes the Gaussian z axis, then random about the normal
    th = rng.uniform(0, np.pi, N)
    qn = np.stack([np.cos(th / 2), np.zeros(N), np.sin(th / 2), np.zeros(N)], 1)     # about the normal (+y)
    q0 = np.array([np.cos(-np.pi / 4), np.sin(-np.pi / 4), 0, 0])                    # z -> +y
    q = plyio.quat_mul(qn, np.broadcast_to(q0, (N, 4)).copy())
    for i in range(4):
        ply.data[f"rot_{i}"] = q[:, i]
    ply.data["scale_0"] = np.log(rng.uniform(0.018, 0.03, N))
    ply.data["scale_1"] = np.log(rng.uniform(0.018, 0.03, N))
    ply.data["scale_2"] = np.log(0.002)
    thin = (U > THIN[0]) & (U < THIN[1]) & (V > THIN[2]) & (V < THIN[3])
    ply.data["opacity"] = np.where(thin, -4.0, rng.uniform(2.0, 4.0, N))
    return ply, planes, wall


LAYOUTS = [plyio.brush_names(2), plyio.lichtfeld_names(2)]


def _rows_key(data, names):
    keys = [k for k in names if k.startswith(("scale_", "rot_", "f_rest_", "opacity"))]
    return [tuple(r) for r in np.stack([data[k] for k in keys], 1).view(np.uint32)]


@pytest.mark.parametrize("names", LAYOUTS, ids=["brush", "lichtfeld"])
def test_repair_wall(names):
    ply, planes, wall = build(names)
    src = ply.data.copy()
    N = len(src)
    cov0, inside = repair.coverage_map(ply, wall, CELL)
    assert (inside & (cov0 < MIN_COVER)).sum() * CELL ** 2 > 0.6     # empty circle + semi-transparent rectangle

    out, info = repair.repair_faces(ply, [wall], cell=CELL, min_cover=MIN_COVER, rng=1)
    np.testing.assert_array_equal(ply.data, src)                      # input unchanged
    assert out.names == names
    np.testing.assert_array_equal(out.data[:N], src)                  # originals bit-identical
    new = out.data[N:]
    assert len(new) == info["n_added"] > 100

    cov1, _ = repair.coverage_map(out, wall, CELL)
    assert not (inside & (cov1 < MIN_COVER)).any()                    # no under-covered cells left in the plane
    fi = info["faces"]["A:w0"]
    assert fi["hole_m2_before"] > 0.6 and fi["hole_m2_after"] == 0 and fi["cover_after"] == 1.0
    assert fi["cover_before"] < 1.0

    P = np.stack([new["x"], new["y"], new["z"]], 1).astype(float)
    assert np.abs(wall.signed_dist(P)).max() < 1e-5                   # on the plane
    uv = wall.uv(P)
    assert wall.contains_uv(uv).all()                                 # nothing in door holes or outside the plane
    door = (uv[:, 0] > 1.0) & (uv[:, 0] < 2.0) & (uv[:, 1] < 2.1)
    assert not door.any()
    # new ones only near the holes
    in_hole = (uv[:, 0] - HOLE[0]) ** 2 + (uv[:, 1] - HOLE[1]) ** 2 < (HOLE[2] + 0.15) ** 2
    in_thin = (uv[:, 0] > THIN[0] - 0.15) & (uv[:, 0] < THIN[1] + 0.15) & (uv[:, 1] > THIN[2] - 0.15) & \
              (uv[:, 1] < THIN[3] + 0.15)
    assert (in_hole | in_thin).mean() > 0.95
    assert in_hole.sum() > 20 and in_thin.sum() > 20

    # whole copy: scale/rot/SH/opacity bit-identical to some original (opaque donors only)
    orig = set(_rows_key(src, names))
    assert all(k in orig for k in _rows_key(new, names))
    assert repair._sigmoid(new["opacity"]).min() >= repair.DONOR_MIN_ALPHA
    if "nx" in names:
        orig_n = {tuple(r) for r in np.stack([src[k] for k in ("nx", "ny", "nz")], 1).view(np.uint32)}
        assert all(tuple(r) in orig_n for r in np.stack([new[k] for k in ("nx", "ny", "nz")], 1).view(np.uint32))
    # DC shifted only by the low-frequency color field (around the original DC range)
    assert np.abs(new["f_dc_0"]).max() < np.abs(src["f_dc_0"]).max() + 0.5


def test_no_tone_shift_keeps_dc():
    ply, planes, wall = build(plyio.brush_names(2), seed=3)
    N = ply.n
    out, info = repair.repair_faces(ply, [wall], color_smooth=0.0, rng=2)
    keys = ["f_dc_0", "f_dc_1", "f_dc_2", "scale_0", "rot_0", "f_rest_0"]
    orig = {tuple(r) for r in np.stack([ply.data[k] for k in keys], 1).view(np.uint32)}
    assert all(tuple(r) in orig for r in np.stack([out.data[k][N:] for k in keys], 1).view(np.uint32))


def test_big_empty_faces_skipped_and_others_untouched():
    """Other planes (3 walls, floor, ceiling) have no splats -> one big hole > max_hole_m2 -> not filled. Donors don't
    cross planes."""
    ply, planes, wall = build(plyio.lichtfeld_names(2), seed=4)
    out, info = repair.repair_faces(ply, planes, rng=0)
    for p in planes:
        fi = info["faces"][p.id]
        if p.id == "A:w0":
            assert fi["n_added"] > 0 and fi["hole_m2_after"] == 0
        else:
            assert fi["n_added"] == 0 and fi["skipped_large_m2"] > 4.0 and fi["hole_m2_after"] > 4.0
    P = out.xyz[ply.n:]
    assert np.abs(wall.signed_dist(P)).max() < 1e-5
    # even without the limit, planes without donors can't be filled
    _, info2 = repair.repair_faces(ply, planes, max_hole_m2=None, rng=0)
    assert info2["faces"]["A:floor"]["n_added"] == 0 and info2["faces"]["A:floor"]["no_donor_m2"] > 4.0


def test_cameras_visibility():
    ply, planes, wall = build(plyio.brush_names(2), seed=5)
    inside_cam = np.array([[2.5, 2.0, 1.4]])          # inside the room, in front of the wall
    behind_cam = np.array([[2.5, -2.0, 1.4]])         # behind the wall
    _, a = repair.repair_faces(ply, planes, cameras=inside_cam, rng=0)
    _, b = repair.repair_faces(ply, [wall], cameras=behind_cam, rng=0)
    assert a["faces"]["A:w0"]["n_added"] > 0 and a["faces"]["A:w0"]["hole_m2_after"] == 0
    assert b["n_added"] == 0 and b["faces"]["A:w0"]["unseen_m2"] == pytest.approx(
        b["faces"]["A:w0"]["hole_m2_before"])
    # camera occluded by another wall (A:w2, x = 4): oblique from outside the room x > 4 -> occluded, can't see
    occl_cam = np.array([[6.0, 1.0, 1.2]])
    _, c = repair.repair_faces(ply, planes, cameras=occl_cam, max_hole_m2=None, rng=0)
    assert c["faces"]["A:w0"]["n_added"] == 0


def test_repair_file(tmp_path):
    ply, planes, wall = build(plyio.brush_names(2), seed=6)
    src = tmp_path / "splat_walls.ply"
    plyio.write(src, ply)
    with pytest.raises(ValueError):
        repair.repair_file(src, src, [wall])
    with pytest.raises(TypeError):
        repair.repair_file(src, tmp_path / "o.ply", [wall], bogus=1)
    info = repair.repair_file(src, tmp_path / "o.ply", [wall], rng=0)
    back = plyio.read(tmp_path / "o.ply")
    assert back.n == ply.n + info["n_added"] and back.names == ply.names
    np.testing.assert_array_equal(plyio.read(src).data, ply.data)
    assert info["stats_after"]["count"] == back.n


def test_no_holes_no_change():
    ply, planes, wall = build(plyio.brush_names(1), seed=7)
    full = ply.data[repair._sigmoid(ply.data["opacity"]) > 0.5]
    ply2 = plyio.GaussianPly(full, ["comment x"])
    cov, inside = repair.coverage_map(ply2, wall)
    # the empty circle remains, so only it gets filled; cells outside the circle must be covered from the start
    out, info = repair.repair_faces(ply2, [wall], rng=0)
    assert out.comments == ["comment x"]
    assert info["faces"]["A:w0"]["hole_m2_after"] == 0


# ---------------- 11-28 review regressions ----------------
def test_tilted_real_wall_is_not_a_hole():
    """A real wall tilted 1.5-2 deg from the plane, out of band (6 cm), is not a hole if covered within ±0.3 m
    (before: a second wall was built a few cm in front of the real wall)."""
    from indoorgs.walls.planes import Plane, WALL
    names = plyio.brush_names(2)
    L, H = 6.0, 2.6
    plan_pl = Plane("A:w0", WALL, "A", np.array([0, 1., 0]), 0.0, np.zeros(3), np.array([1., 0, 0]),
                    np.array([0, 0, 1.]), (L, H))
    t = np.radians(2.0)
    Ut, nt = np.array([np.cos(t), np.sin(t), 0]), np.array([-np.sin(t), np.cos(t), 0])
    true_pl = Plane("t", WALL, "A", nt, 0.0, np.zeros(3), Ut, np.array([0, 0, 1.]), (L, H))
    uu, vv = np.meshgrid(np.arange(0.015, L, 0.03), np.arange(0.015, H, 0.03))
    P = true_pl.point(uu.ravel(), vv.ravel())
    ply = plyio.make(len(P), names)
    for i, c in enumerate("xyz"):
        ply.data[c] = P[:, i]
    q = plyio.mat_to_quat(np.stack([Ut, np.array([0, 0, 1.]), np.cross(Ut, [0, 0, 1.])], 1))
    for i in range(4):
        ply.data[f"rot_{i}"] = q[i]
    ply.data["scale_0"] = ply.data["scale_1"] = np.log(0.025)
    ply.data["scale_2"] = np.log(0.002)
    ply.data["opacity"] = 3.0
    cams = np.array([[x, 1.2, 1.4] for x in np.linspace(0.3, 5.7, 20)])
    out, info = repair.repair_faces(ply, [plan_pl], cameras=cams, max_hole_m2=None)
    fi = info["faces"]["A:w0"]
    assert info["n_added"] == 0 and fi["hole_m2_before"] == 0
    assert fi["covered_off_plane_m2"] > 1.0
    _, old = repair.repair_faces(ply, [plan_pl], cameras=cams, max_hole_m2=None, hole_search=None)
    assert old["n_added"] > 0                                  # old behavior: second wall


def test_ray_coverage_skips_wall_drawn_behind_plane():
    """wall_ab bug 5: if trained 3DGS draws the empty circle (HOLE) with Gaussians 40 cm behind the plane (outside ±30
    cm = missed even by hole_search), it is opaque from training cameras -> not a hole by camera ray coverage. The
    semi-transparent rectangle (THIN) is still filled. With ray_check=False the empty circle is filled as before."""
    names = plyio.brush_names(2)
    ply, planes, wall = build(names, seed=6)
    rng = np.random.default_rng(6)
    uu, vv = np.meshgrid(np.arange(2.6, 3.4, 0.04), np.arange(0.8, 1.6, 0.04))
    M = uu.size
    back = plyio.make(M, names)
    for k in names:
        back.data[k] = 0.0
    P = wall.point(uu.ravel(), vv.ravel()) - 0.40 * wall.n
    for i, c in enumerate("xyz"):
        back.data[c] = P[:, i]
    back.data["rot_0"] = 1.0
    for i in range(3):
        back.data[f"scale_{i}"] = np.log(0.04)
    back.data["opacity"] = 4.0
    both = plyio.GaussianPly(np.concatenate([ply.data, back.data]), [])
    cam = np.array([[2.8, 2.0, 1.3]])
    out, info = repair.repair_faces(both, [wall], cameras=cam, rng=0)
    fi = info["faces"]["A:w0"]
    assert fi["covered_by_rays_m2"] > 0.1
    uv = wall.uv(out.xyz[both.n:])
    in_hole = (uv[:, 0] - HOLE[0]) ** 2 + (uv[:, 1] - HOLE[1]) ** 2 < HOLE[2] ** 2
    in_thin = (uv[:, 0] > THIN[0]) & (uv[:, 0] < THIN[1]) & (uv[:, 1] > THIN[2]) & (uv[:, 1] < THIN[3])
    assert in_hole.sum() <= 2 and in_thin.sum() > 20
    old, oinfo = repair.repair_faces(both, [wall], cameras=cam, rng=0, ray_check=False)
    uv = wall.uv(old.xyz[both.n:])
    assert ((uv[:, 0] - HOLE[0]) ** 2 + (uv[:, 1] - HOLE[1]) ** 2 < HOLE[2] ** 2).sum() > 20


def test_wall_seethrough_measures_holes_not_opacity_count():
    """'Wall see-through %': fraction of HOLE (empty circle 0.196 m²) + THIN (semi-transparent rectangle 1.2 m²) in
    wall A:w0 (visible area). The door hole is outside the plane. Decreases after filling."""
    names = plyio.brush_names(2)
    ply, planes, wall = build(names)
    r = repair.wall_seethrough(ply, [wall], cell=CELL)
    f = r["faces"]["A:w0"]
    # the 1.0 x 0.6 of THIN overlapping the door hole (u 1..2) is outside the plane. Edges are partly covered by
    # spreading rim splats
    expect = np.pi * HOLE[2] ** 2 + (THIN[1] - THIN[0] - 1.0) * (THIN[3] - THIN[2])
    assert f["seethrough_m2"] == pytest.approx(expect, rel=0.3)
    assert f["seen_m2"] == pytest.approx(wall.area(), rel=0.05)
    assert r["walls_pct"] == pytest.approx(100 * f["seethrough_m2"] / f["seen_m2"], abs=0.01)
    out, _ = repair.repair_faces(ply, [wall], cell=CELL, min_cover=MIN_COVER, max_hole_m2=None)
    r2 = repair.wall_seethrough(out, [wall], cell=CELL)
    assert r2["walls_pct"] < 0.3 * r["walls_pct"]


def test_wall_seethrough_with_cameras_only_counts_seen_cells():
    names = plyio.brush_names(2)
    ply, planes, wall = build(names)
    cams = np.array([[3.0, 1.5, 1.2]])          # inside the room, front right of the wall
    r = repair.wall_seethrough(ply, planes, cams, cell=0.1)
    f = r["faces"]["A:w0"]
    assert 0 < f["seen_m2"] <= wall.area() + 1e-6
    assert f["seethrough_m2"] > 0                # HOLE is in front of the camera
    assert r["cameras"] == 1 and r["all_pct"] is not None


# ---------------- novel-view see-through (12-04) ----------------
def louver_wall(names, wall, u_ranges, opaque_u=None, step=0.2, rng=0):
    """Thin slats (blinds) perpendicular to the plane behind the wall (0-25 cm behind), spaced step along u. Obliquely
    the slats overlap and look opaque; head-on you see through between them (mimics overlapping splats opaque only
    from training views). opaque_u range is a normal flat wall."""
    rng = np.random.default_rng(rng)
    P, axes, sc = [], [], []
    U, n = wall.U, wall.n
    V = np.cross(n, U)                                             # right-handed axes (U, V, n) -> quaternion
    for u0, u1 in u_ranges:
        for u in np.arange(u0 + step / 2, u1, step):
            for sd in (-0.04, -0.12, -0.20):
                for v in np.arange(0.04, wall.size[1], 0.08):
                    P.append(wall.point(u, v) + sd * n)
                    axes.append(np.stack([U, V, n], 1))
                    sc.append((0.003, 0.05, 0.05))
    if opaque_u is not None:
        for u in np.arange(opaque_u[0] + 0.015, opaque_u[1], 0.03):
            for v in np.arange(0.015, wall.size[1], 0.03):
                P.append(wall.point(u, v))
                axes.append(np.stack([U, V, n], 1))
                sc.append((0.03, 0.03, 0.002))
    P = np.array(P)
    N = len(P)
    ply = plyio.make(N, names)
    for k in names:
        ply.data[k] = rng.normal(0, 0.1, N)
    for i, c in enumerate("xyz"):
        ply.data[c] = P[:, i]
    q = plyio.mat_to_quat(np.array(axes))
    for i in range(4):
        ply.data[f"rot_{i}"] = q[:, i]
    sc = np.log(np.array(sc))
    for i in range(3):
        ply.data[f"scale_{i}"] = sc[:, i]
    ply.data["opacity"] = 4.0
    return ply


def head_on_views(points, wall, dist=1.5):
    """Views looking head-on at the wall from dist in front of the points (same shape as repair.novel_views)."""
    pos = np.asarray(points, float) + dist * wall.n
    fwd = np.tile(-wall.n, (len(pos), 1))
    up = np.tile(wall.V, (len(pos), 1))
    right = np.cross(fwd, up)
    return {"pos": pos, "fwd": fwd, "right": right, "up": up, "base": np.zeros(len(pos), np.int64)}


def test_novel_seethrough_sees_what_training_rays_miss():
    """Training cameras see the wall only obliquely -> overlapping slats opaque (training-view see-through ~0).
    Head-on novel views see through between slats."""
    names = plyio.brush_names(2)
    planes, wall = make_planes()
    ply = louver_wall(names, wall, [(0.0, 1.0), (2.0, 2.8)], opaque_u=(2.8, 4.0))
    cams = np.array([[3.9, 0.8, 1.3], [3.9, 0.9, 1.0]])           # oblique from the right end
    old = repair.wall_seethrough(ply, [wall], cams, cell=0.1)
    assert old["walls_pct"] < 10
    views = head_on_views([wall.point(0.5, 1.3), wall.point(2.4, 1.3)], wall)
    nv = repair.novel_seethrough(ply, [wall], views, cell=0.1, max_cells=None)
    f = nv["faces"]["A:w0"]
    assert f["pct"] > 50 and nv["walls_pct"] == f["pct"]
    assert f["pct_strict"] >= f["pct"]
    assert nv["floor_pct"] is None and nv["views"] == 2
    # replacing the same slats with a flat opaque wall: no see-through from novel views either
    flat = louver_wall(names, wall, [], opaque_u=(0.0, 4.0))
    nv2 = repair.novel_seethrough(flat, [wall], views, cell=0.1, max_cells=None)
    assert nv2["walls_pct"] < 2
    bad, seen = repair.novel_bad_cells(ply, [wall], 0, views, cell=0.1, min_cover=0.5)
    assert seen.any() and bad[seen].mean() > 0.5
    bad2, _ = repair.novel_bad_cells(flat, [wall], 0, views, cell=0.1, min_cover=0.5)
    assert not bad2.any()


def test_novel_views_stay_in_room_and_respect_offsets():
    planes, wall = make_planes()                                   # room A: x 0..4, y 0..3, height 2.6
    M = 20
    C = np.stack([np.linspace(0.5, 3.5, M), np.full(M, 1.5), np.full(M, 1.4)], 1)
    V = repair.novel_views(C, None, planes, n_base=10, per_cam=4, rng=3)
    K = len(V["pos"])
    assert 30 <= K <= 40
    off = V["pos"] - C[V["base"]]
    assert np.abs(off[:, 2]).max() <= 0.3 + 1e-9                  # up/down ±0.3 (up = floor normal = +z)
    assert np.abs(off[:, 1]).max() <= 0.5 + 1e-9                  # sideways from the path (x) = y
    assert np.abs(off[:, 1]).min() > 0.0
    for p in planes:                                               # all inside the room, more than 0.15 m from planes
        assert (p.signed_dist(V["pos"]) > 0.15 - 1e-9).all()
    for k in ("fwd", "right", "up"):
        np.testing.assert_allclose(np.linalg.norm(V[k], axis=1), 1.0, atol=1e-9)
    pitch = np.degrees(np.arcsin(V["fwd"][:, 2]))
    assert pitch.min() >= -35 - 1e-6 and pitch.max() <= 15 + 1e-6
    yaw = np.degrees(np.arctan2(V["fwd"][:, 1], V["fwd"][:, 0]))   # path direction = +x
    assert np.abs(yaw).max() <= 30 + 1e-6
    # narrow corridor (0.8 m wide): 0.5 m sideways crosses or nears the wall -> shortened or dropped, never crosses
    # the wall
    from indoorgs.schemas import parse_plan
    narrow = planes_from_plan(parse_plan({"version": 1, "units": "m", "rooms": [
        {"id": "N", "floor": [[0, 0], [6, 0], [6, 0.8], [0, 0.8]], "floor_z": 0.0, "ceiling_z": 2.4}]}))
    Cn = np.stack([np.linspace(0.5, 5.5, M), np.full(M, 0.4), np.full(M, 1.4)], 1)
    Vn = repair.novel_views(Cn, None, narrow, n_base=10, per_cam=4, rng=3)
    assert len(Vn["pos"]) > 0
    for p in narrow:
        assert (p.signed_dist(Vn["pos"]) > 0.15 - 1e-9).all()


def test_support_mask_counts_only_cells_with_sfm_points():
    """P13-2: with SfM points only on the opaque part of the wall, the slatted part (no scan support) is not counted,
    and points off the plane or with too few per cell give no support."""
    names = plyio.brush_names(2)
    planes, wall = make_planes()
    ply = louver_wall(names, wall, [(0.0, 1.0), (2.0, 2.8)], opaque_u=(2.8, 4.0))
    views = head_on_views([wall.point(0.5, 1.3), wall.point(2.4, 1.3), wall.point(3.4, 1.3)], wall)
    rng = np.random.default_rng(0)
    u, v = rng.uniform(2.85, 3.95, 4000), rng.uniform(0.05, 2.5, 4000)
    S = wall.point(u, v)
    off = wall.point(rng.uniform(0, 2.8, 4000), rng.uniform(0.05, 2.5, 4000)) + 0.3 * wall.n   # 30 cm in front
    mask = repair.support_masks([wall], np.r_[S, off], 0.1, 0.06, 5)[wall.id]
    assert mask[13, 34] and not mask[13, 5]
    full = repair.novel_seethrough(ply, [wall], views, cell=0.1, max_cells=None)
    sup = repair.novel_seethrough(ply, [wall], views, cell=0.1, max_cells=None, cell_mask={wall.id: mask})
    assert full["walls_pct"] > 30 and sup["walls_pct"] < 2
    assert sup["faces"][wall.id]["seen_m2"] < full["faces"][wall.id]["seen_m2"]
    assert repair.support_masks([wall], S[:3], 0.1)[wall.id].sum() == 0           # fewer than 5 points per cell
