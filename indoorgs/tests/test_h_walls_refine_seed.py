"""Synthetic tests for walls.refine (refit planes from registration points) and walls.seed (seed initial points on
planes)."""
import math

import cv2
import numpy as np
import pytest

from indoorgs import schemas
from indoorgs.colmap import model as cm
from indoorgs.walls import planes as wp
from indoorgs.walls.refine import assign_points, edge_distance, flatness, refine_planes, room_widths
from indoorgs.walls.seed import seed_points, write_seeded_model
from indoorgs.walls.planes import planes_from_plan

H = 2.6


def make_plan(door_ab=True, door_a0=False, room_b=True):
    rooms = [{"id": "A", "floor": [[0, 0], [6, 0], [6, 3], [0, 3]], "floor_z": 0.0, "ceiling_z": H}]
    if room_b:
        rooms.append({"id": "B", "floor": [[6, 0], [9, 0], [9, 3], [6, 3]], "floor_z": 0.0, "ceiling_z": H})
    doors = []
    if door_ab:
        doors.append({"id": "d1", "rooms": ["A", "B"], "center": [6, 1.5], "width": 1.0, "height": 2.1})
    if door_a0:
        doors.append({"id": "d0", "rooms": ["A"], "center": [3, 0], "width": 1.0, "height": 2.1})
    return schemas.parse_plan({"version": schemas.VERSION, "units": "m", "rooms": rooms, "doors": doors})


def by_id(planes):
    return {p.id: p for p in planes}


def rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


# ---------------- refine ----------------
def sample_on(p, rng, n, u_rng=(0, 1), v_rng=(0, 1), sigma=0.01, outlier=0.10, search=0.30):
    u = rng.uniform(*u_rng, n) * p.size[0]
    v = rng.uniform(*v_rng, n) * p.size[1]
    X = p.point(u, v) + rng.normal(0, sigma, n)[:, None] * p.n
    k = int(outlier * n)
    X[:k] += rng.uniform(-search, search, k)[:, None] * p.n + rng.normal(0, 0.05, (k, 3))
    return X


def build_refine_case():
    plan = make_plan(door_ab=False, door_a0=True, room_b=False)
    P = by_id(wp.planes_from_plan(plan))
    rng = np.random.default_rng(3)
    true = {
        "A:w0": P["A:w0"].shifted(0.12),                                   # 12 cm inward of the plan
        "A:w1": P["A:w1"].shifted(0.04, rot_z(1.0) @ P["A:w1"].n),         # 4 cm + tilted 1°
        "A:w2": P["A:w2"].shifted(-0.05),
        "A:w3": P["A:w3"],
        "A:floor": P["A:floor"].shifted(-0.03),
        "A:ceiling": P["A:ceiling"].shifted(0.02),
    }
    pts = [sample_on(true["A:w0"], rng, 1500, (0.0, 0.4)),       # only up to in front of the door (u 2.5-3.5)
           sample_on(true["A:w1"], rng, 1500, (0.1, 0.9)),
           sample_on(true["A:w2"], rng, 1500, (0.3, 0.9)),
           sample_on(true["A:w3"], rng, 800),
           sample_on(true["A:floor"], rng, 2000, (0.1, 0.7), (0.1, 0.9)),
           sample_on(true["A:ceiling"], rng, 15)]                 # too few -> plan
    # points inside the door hole (near the real wall position)
    u = rng.uniform(2.6, 3.4, 200)
    v = rng.uniform(0.5, 2.0, 200)
    hole = P["A:w0"].point(u, v) + 0.12 * P["A:w0"].n
    xyz = np.concatenate(pts + [hole])
    return P, true, xyz, hole


@pytest.fixture(scope="module")
def refine_case():
    return build_refine_case()


def face_center(p):
    return p.point(p.size[0] / 2, p.size[1] / 2)


def test_refine_recovers_shift_and_tilt(refine_case):
    P, true, xyz, _ = refine_case
    planes = list(P.values())
    out, info = refine_planes(planes, xyz)
    R, I = by_id(out), {d["id"]: d for d in info}
    for pid in ("A:w0", "A:w1", "A:w2", "A:w3", "A:floor"):
        assert I[pid]["source"] == "fit", I[pid]
        assert abs(R[pid].signed_dist(face_center(true[pid]))) < 0.015, pid
        assert wp.angle_deg(R[pid].n, true[pid].n) < 0.3, pid
        assert I[pid]["rms_after_m"] < 0.02
    assert abs(I["A:w0"]["shift_m"] - 0.12) < 0.015
    assert abs(I["A:w2"]["shift_m"] + 0.05) < 0.015
    assert abs(I["A:w1"]["tilt_deg"] - 1.0) < 0.3
    assert I["A:w1"]["rms_before_m"] > I["A:w1"]["rms_after_m"]
    assert I["A:ceiling"]["source"] == "plan" and "reason" in I["A:ceiling"]
    assert R["A:ceiling"] is P["A:ceiling"]
    # width: plan 3 m
    W = {(w["a"], w["b"]): w for w in room_widths(planes, out)}
    assert abs(W[("A:w0", "A:w2")]["plan_m"] - 3.0) < 1e-9
    assert abs(W[("A:w0", "A:w2")]["fit_m"] - (3.0 - 0.12 + 0.05)) < 0.02   # w2 5 cm outward
    assert ("A:w1", "A:w3") in W


def test_door_hole_points_not_assigned(refine_case):
    P, _, xyz, hole = refine_case
    assert (assign_points(list(P.values()), hole) == -1).all()


def test_refine_low_coverage_and_bound():
    plan = make_plan(door_ab=False, room_b=False)
    P = by_id(wp.planes_from_plan(plan))
    rng = np.random.default_rng(5)
    # many points but bunched in one small spot -> low coverage
    X1 = sample_on(P["A:w2"], rng, 500, (0.45, 0.5), (0.4, 0.5), outlier=0)
    # near the search limit (0.29 m) -> plan + at_bound
    X2 = sample_on(P["A:w3"].shifted(0.29), rng, 800, outlier=0, sigma=0.003)
    out, info = refine_planes(list(P.values()), np.concatenate([X1, X2]))
    I = {d["id"]: d for d in info}
    assert I["A:w2"]["source"] == "plan" and I["A:w2"]["coverage"] < 0.25
    assert I["A:w3"]["source"] == "plan" and I["A:w3"].get("at_bound")


def test_flatness():
    plan = make_plan(door_ab=False, room_b=False)
    planes = wp.planes_from_plan(plan)
    P = by_id(planes)
    rng = np.random.default_rng(7)
    X = sample_on(P["A:w2"], rng, 1000, sigma=0.01, outlier=0)
    f = flatness(X, planes, band=0.05)
    assert f["planes"]["A:w2"]["n"] > 990
    assert 0.008 < f["planes"]["A:w2"]["rms_m"] < 0.012
    assert f["overall"]["n"] >= f["planes"]["A:w2"]["n"]


# ---------------- seed ----------------
W_IMG, H_IMG = 64, 48
FX = FY = 40.0


def look_rot(d):
    z = np.asarray(d, float); z /= np.linalg.norm(z)
    y = np.array([0, 0, -1.0]); y -= (y @ z) * z; y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z])


def rot2q(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def colors_for(planes):
    rng = np.random.default_rng(11)
    return {p.id: tuple(int(c) for c in rng.integers(30, 230, 3)) for p in planes}


def render(planes, colors, R, C):
    """Ray casting: color of the nearest front face (camera on the inner side). RGB image."""
    j, i = np.meshgrid(np.arange(W_IMG), np.arange(H_IMG))
    d = np.stack([(j + 0.5 - W_IMG / 2) / FX, (i + 0.5 - H_IMG / 2) / FY, np.ones_like(j, float)], -1).reshape(-1, 3)
    d = d @ R           # camera -> world (R^T d)
    best = np.full(len(d), np.inf)
    img = np.zeros((len(d), 3), np.uint8)
    for p in planes:
        den = d @ p.n
        if p.signed_dist(C) <= 0:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (p.d - p.n @ C) / den
        ok = (den < 0) & (t > 1e-6) & (t < best)
        k = np.flatnonzero(ok)
        hit = p.contains_uv(p.uv(C + t[k, None] * d[k]))
        k = k[hit]
        best[k] = t[k]
        img[k] = colors[p.id]
    return img.reshape(H_IMG, W_IMG, 3)


def make_scene(tmp_path, planes, views):
    image_dir = tmp_path / "사진"                 # non-ASCII (Korean) folder name on purpose: tests cv2 path handling
    image_dir.mkdir(exist_ok=True)
    colors = colors_for(planes)
    cams = {1: cm.Camera(1, 1, W_IMG, H_IMG, np.array([FX, FY, W_IMG / 2, H_IMG / 2]))}
    images = {}
    for k, (C, look) in enumerate(views, 1):
        C = np.asarray(C, float)
        R = look_rot(look)
        name = f"f_{k:03d}.png"
        ok, buf = cv2.imencode(".png", render(planes, colors, R, C)[:, :, ::-1])
        buf.tofile(str(image_dir / name))
        images[k] = cm.Image(k, rot2q(R), -R @ C, 1, name)
    pts = {1: cm.Point3D(1, np.array([3.0, 1.5, 1.0]), np.array([1, 2, 3], np.uint8), 0.7,
                         np.array([[1, 0], [2, 0]], np.uint32))}
    return cm.Model(cams, images, pts), image_dir, colors


def views_forward():
    return [((x, 0.6, 1.4), (dx, 1.0, 0.0)) for x in (1.5, 2.5, 3.5, 4.5) for dx in (-0.2, 0.2)]


def check_on_planes_and_colors(planes, xyz, rgb, colors, info):
    P = by_id(planes)
    start = 0
    for pid, c in info["planes"].items():
        n = c["added"]
        if n == 0:
            continue
        # seed returns in plane order
        X, Cc = xyz[start:start + n], rgb[start:start + n].astype(int)
        start += n
        assert np.abs(P[pid].signed_dist(X)).max() < 1e-6, pid
        close = np.abs(Cc - np.array(colors[pid])).max(1) <= 3
        uv = P[pid].uv(X)
        inner = edge_distance(P[pid], uv) > 0.15      # 64x48 photos: colors mix near corners/door frames
        for (u0, u1, v0, v1) in P[pid].holes:
            inner &= ~((uv[:, 0] > u0 - 0.15) & (uv[:, 0] < u1 + 0.15) & (uv[:, 1] < v1 + 0.15))
        # next room seen through the door: mixing near the door frame silhouette too
        need = 0.8 if pid.startswith("B:") else 0.97
        assert close[inner].mean() > need, (pid, close[inner].mean())
    assert start == len(xyz)


def test_seed_occlusion_and_out_of_view(tmp_path):
    planes = wp.planes_from_plan(make_plan(door_ab=False))
    model, image_dir, colors = make_scene(tmp_path, planes, views_forward())
    xyz, rgb, info = seed_points(planes, model, image_dir, spacing=0.15)
    pl = info["planes"]
    assert info["n_added"] == len(xyz) == len(rgb) > 100
    assert pl["A:w2"]["added"] > 0.5 * pl["A:w2"]["sampled"]     # facing wall
    assert pl["A:w0"]["added"] == 0                               # back wall: not visible
    assert all(pl[p.id]["added"] == 0 for p in planes if p.room == "B")   # next room without door: occluded
    assert info["n_rejected_visibility"] == info["n_sampled"] - info["n_added"]
    check_on_planes_and_colors(planes, xyz, rgb, colors, info)


def test_seed_through_door(tmp_path):
    planes = wp.planes_from_plan(make_plan(door_ab=True))
    views = views_forward() + [((x, y, 1.4), (1.0, dy, 0.0)) for x in (2.0, 3.0, 4.0)
                               for y, dy in ((1.3, 0.1), (1.7, -0.1))]
    model, image_dir, colors = make_scene(tmp_path, planes, views)
    xyz, rgb, info = seed_points(planes, model, image_dir, spacing=0.12)
    pl = info["planes"]
    assert pl["B:w3"]["added"] == 0                                # back face of the same wall on the next-room side
    assert 0 < pl["B:w1"]["added"] < pl["B:w1"]["sampled"]         # part of a far wall visible only through the door
    P = by_id(planes)
    a1 = P["A:w1"]
    on_a1 = np.abs(a1.signed_dist(xyz)) < 1e-6
    uv = a1.uv(xyz[on_a1])
    u0, u1, v0, v1 = a1.holes[0]
    assert len(uv) > 0
    assert not ((uv[:, 0] > u0) & (uv[:, 0] < u1) & (uv[:, 1] > v0) & (uv[:, 1] < v1)).any()
    check_on_planes_and_colors(planes, xyz, rgb, colors, info)

    # write the new model + read it back
    out = write_seeded_model(model, xyz, rgb, tmp_path / "seeded" / "sparse" / "0")
    back = cm.read_model(out)
    assert len(back.points) == 1 + len(xyz)
    assert back.points[1].error == pytest.approx(0.7) and len(back.points[1].track) == 2
    ids = sorted(back.points)[1:]
    assert ids[0] == 2
    bx = np.array([back.points[i].xyz for i in ids])
    bc = np.array([back.points[i].rgb for i in ids])
    assert np.allclose(bx, xyz) and (bc == rgb).all()
    assert all(len(back.points[i].track) == 0 and back.points[i].error == 0 for i in ids)
    assert set(back.images) == set(model.images) and back.images[3].name == model.images[3].name
    assert len(model.points) == 1                                  # original model untouched
    with pytest.raises(FileExistsError):
        write_seeded_model(model, xyz, rgb, out)


def test_seed_skip_near_existing(tmp_path):
    planes = wp.planes_from_plan(make_plan(door_ab=False, room_b=False))
    model, image_dir, _ = make_scene(tmp_path, planes, views_forward())
    P = by_id(planes)
    model.points[1].xyz = P["A:w2"].point(3.0, 1.3)
    xyz, _, info = seed_points(planes, model, image_dir, spacing=0.15, skip_near_existing=0.3)
    assert info["n_skipped_near_existing"] > 0
    assert np.linalg.norm(xyz - model.points[1].xyz, axis=1).min() > 0.3


# ---------------- 11-28 review regressions ----------------
def test_door_hole_spans_collinear_segments():
    """A door spanning two edges on one line split at a vertex is cut into both edges, but not into the perpendicular
    wall at the corner."""
    from indoorgs.schemas import Plan, Room, Door
    from indoorgs.walls import seed
    from indoorgs.walls import snap as ws
    r = Room("A", [(0, 0), (2, 0), (5, 0), (5, 3), (0, 3)], 0.0, 2.6)
    plan = Plan([r], [Door("d", ["A"], (1.8, 0.0), 0.9, 2.1)])
    pls = planes_from_plan(plan)
    w0, w1 = pls[0], pls[1]
    assert w0.holes == [pytest.approx((1.35, 2.0, 0.0, 2.1))]
    assert len(w1.holes) == 1 and w1.holes[0][0] == 0.0 and w1.holes[0][1] == pytest.approx(0.25)
    assert not w1.contains_uv(w1.uv(np.array([[2.15, 0, 1.0]])))[0]
    X, _ = seed.sample_faces(pls, 0.05)
    assert not ((X[:, 0] > 1.36) & (X[:, 0] < 2.24) & (np.abs(X[:, 1]) < 1e-6) & (X[:, 2] < 2.09)).any()
    rm, _ = ws.behind_mask(np.array([[2.15, -0.5, 1.0], [1.6, -0.5, 1.0]]), pls, plan)
    assert not rm.any()
    # door next to a corner: no hole in the perpendicular wall (west x=0)
    plan2 = Plan([Room("B", [(0, 0), (4, 0), (4, 3), (0, 3)], 0.0, 2.6)], [Door("c", ["B"], (0.3, 0.0), 0.9, 2.1)])
    p2 = {p.id: p for p in planes_from_plan(plan2)}
    assert len(p2["B:w0"].holes) == 1 and p2["B:w3"].holes == []


def test_door_hole_wall_thickness_drawing():
    """Plan drawn with wall thickness: door center 0.12 m from the wall line (room in rooms) -> hole. Doors without
    rooms only up to 0.15 m."""
    from indoorgs.schemas import Plan, Room, Door
    room = Room("A", [(0, 0), (4, 0), (4, 3), (0, 3)], 0.0, 2.6)
    p = {q.id: q for q in planes_from_plan(Plan([room], [Door("d", ["A", "X"], (2.0, -0.12), 1.0, 2.1)]))}
    assert p["A:w0"].holes == [pytest.approx((1.5, 2.5, 0.0, 2.1))]
    p = {q.id: q for q in planes_from_plan(Plan([room], [Door("d", [], (2.0, -0.25), 1.0, 2.1)]))}
    assert p["A:w0"].holes == []
    p = {q.id: q for q in planes_from_plan(Plan([room], [Door("d", ["A"], (2.0, -0.25), 1.0, 2.1)]))}
    assert len(p["A:w0"].holes) == 1


def test_shared_wall_points_split_by_side():
    """Zero-thickness shared wall (x = 4): points at 3.93 on A's side fit plane A, points at 4.07 on B's side fit
    plane B (before: all to A)."""
    from indoorgs.schemas import Plan, Room
    A = Room("A", [(0, 0), (4, 0), (4, 3), (0, 3)], 0.0, 2.6)
    B = Room("B", [(4, 0), (8, 0), (8, 3), (4, 3)], 0.0, 2.6)
    pl = planes_from_plan(Plan([A, B], []))
    rng = np.random.default_rng(0)

    def sheet(x, n):
        return np.stack([np.full(n, x) + rng.normal(0, 0.004, n), rng.uniform(0, 3, n), rng.uniform(0, 2.6, n)], 1)
    pts = np.concatenate([sheet(3.93, 300), sheet(4.07, 900)])
    owner = assign_points(pl, pts)
    ids = [p.id for p in pl]
    a, b = ids.index("A:w1"), ids.index("B:w3")
    assert not (owner[:300] == b).any() and not (owner[300:] == a).any()      # no points go to the opposite plane
    assert (owner[:300] == a).mean() > 0.8 and (owner[300:] == b).mean() > 0.8
    fit, info = refine_planes(pl, pts)
    F = {p.id: p for p in fit}
    I = {i["id"]: i for i in info}
    assert I["A:w1"]["source"] == "fit" and I["B:w3"]["source"] == "fit"
    assert abs(F["A:w1"].point(1.5, 1.3)[0] - 3.93) < 0.01
    assert abs(F["B:w3"].point(1.5, 1.3)[0] - 4.07) < 0.01
    # opposing walls of the same room (narrow room) still use the nearer one
    C = Room("C", [(0, 0), (0.4, 0), (0.4, 3), (0, 3)], 0.0, 2.6)
    pc = planes_from_plan(Plan([C], []))
    o = assign_points(pc, np.array([[0.05, 1.5, 1.0], [0.35, 1.5, 1.0]]))
    assert [pc[k].id for k in o] == ["C:w3", "C:w1"]


# ---------------- 11-28 wall_ab bugs 2/3: protruding objects, white walls ----------------
def _poster_wall_points(rng, p, n_wall=400, n_poster=450, depth=0.025, sigma=0.005):
    """Wall points only in a few small clusters (switches, signs, door frame lines); poster (u 1.4-2.0, v 1.05-1.85)
    front points dense (53% of all)."""
    k = n_wall // 4
    u = np.concatenate([rng.uniform(0.5, 0.7, k), rng.uniform(4.5, 4.8, k), np.full(k, 3.0) + rng.normal(0, 0.02, k),
                        rng.uniform(5.0, 5.4, n_wall - 3 * k)])
    v = np.concatenate([rng.uniform(1.1, 1.3, k), rng.uniform(1.0, 1.4, k), rng.uniform(0.3, 2.2, k),
                        rng.uniform(1.6, 1.9, n_wall - 3 * k)])
    wall = p.point(u, v) + rng.normal(0, sigma, n_wall)[:, None] * p.n
    up, vp = rng.uniform(1.4, 2.0, n_poster), rng.uniform(1.05, 1.85, n_poster)
    poster = p.point(up, vp) + (depth + rng.normal(0, sigma, n_poster))[:, None] * p.n
    return wall, poster


def test_refine_backmost_ignores_protruding_poster():
    """Poster front points = 53% of wall points (2.5 cm in front): the plane used to tilt toward and move to the
    poster. Now fits the back layer (wall)."""
    plan = make_plan(door_ab=False, room_b=False)
    P = by_id(wp.planes_from_plan(plan))
    p = P["A:w0"]
    rng = np.random.default_rng(7)
    wall, poster = _poster_wall_points(rng, p)
    assert 0.5 < len(poster) / (len(wall) + len(poster)) < 0.56
    xyz = np.vstack([wall, poster])
    out, info = refine_planes([p], xyz)
    assert info[0]["source"] == "fit"
    assert info[0]["tilt_deg"] < 0.1, info[0]
    assert abs(info[0]["shift_m"]) < 0.005, info[0]
    assert info[0]["n_front_excluded"] >= 0.9 * len(poster)
    old, oinfo = refine_planes([p], xyz, backmost=False)                  # old method (bug reproduced)
    assert oinfo[0]["tilt_deg"] > 0.3 or abs(oinfo[0]["shift_m"]) > 0.008


def test_refine_backmost_keeps_wall_over_recessed_door():
    """Points spread widely on the wall and a door (0.9 x 2 m) recessed 3 cm with many points: fit the wide layer
    (wall), not the back one (door)."""
    plan = make_plan(door_ab=False, room_b=False)
    p = by_id(wp.planes_from_plan(plan))["A:w0"]
    rng = np.random.default_rng(8)
    n = 500
    u, v = rng.uniform(0.2, 5.8, n), rng.uniform(0.2, 2.4, n)
    keep = ~((u > 2.0) & (u < 2.9) & (v < 2.0))
    wall = p.point(u[keep], v[keep]) + rng.normal(0, 0.01, keep.sum())[:, None] * p.n
    du, dv = rng.uniform(2.0, 2.9, 600), rng.uniform(0.2, 2.0, 600)
    door = p.point(du, dv) + (-0.03 + rng.normal(0, 0.01, 600))[:, None] * p.n
    out, info = refine_planes([p], np.vstack([wall, door]))
    assert info[0]["source"] == "fit"
    assert abs(info[0]["shift_m"]) < 0.005 and info[0]["tilt_deg"] < 0.15, info[0]


def test_refine_relaxed_baseboard_only_white_wall():
    """White wall: points only along the baseboard top (v 0.10) and a strip near the floor corner (30). Before: kept
    at plan (too few points/edge band). Now the edge band is shrunk (points on the floor are dropped as the fitted
    floor's) and only the shift is fitted with zero tilt."""
    plan = make_plan(door_ab=False, room_b=False)
    P = by_id(wp.planes_from_plan(plan))
    true_w = P["A:w2"].shifted(-0.04)                                      # real wall 4 cm outside the plan
    rng = np.random.default_rng(9)
    u = rng.uniform(0.3, 5.7, 30)
    base = true_w.point(u, np.full(30, 0.10)) + rng.normal(0, 0.006, 30)[:, None] * true_w.n
    fl = P["A:floor"]
    floor_pts = np.column_stack([rng.uniform(0.3, 5.7, 1500), rng.uniform(0.3, 2.7, 1500), rng.normal(0, 0.005, 1500)])
    corner = true_w.point(rng.uniform(0.3, 5.7, 40), np.zeros(40)) + true_w.n * rng.uniform(0.0, 0.08, (40, 1))
    # points on the floor (floor in front of the wall)
    corner[:, 2] = rng.normal(0, 0.004, 40)
    xyz = np.vstack([base, floor_pts, corner])
    out, info = refine_planes([P["A:w2"], fl], xyz)
    I = {d["id"]: d for d in info}
    old, oinfo = refine_planes([P["A:w2"], fl], xyz, relaxed=False)
    assert {d["id"]: d for d in oinfo}["A:w2"]["source"] == "plan"
    assert I["A:w2"]["source"] == "fit", I["A:w2"]
    assert I["A:w2"]["offset_only"] and I["A:w2"]["tilt_deg"] == 0.0
    assert abs(I["A:w2"]["shift_m"] + 0.04) < 0.005


def test_refine_relaxed_rejects_scattered_disagreeing_points():
    """Few, inconsistent points (5 cm noise) are not fitted even by the relaxed criteria -> plan kept."""
    plan = make_plan(door_ab=False, room_b=False)
    p = by_id(wp.planes_from_plan(plan))["A:w2"]
    rng = np.random.default_rng(10)
    X = p.point(rng.uniform(0.3, 5.7, 25), rng.uniform(0.3, 2.3, 25)) + rng.normal(0, 0.05, 25)[:, None] * p.n
    out, info = refine_planes([p], X)
    assert info[0]["source"] == "plan"


def test_refine_infer_from_opposite_wall_only_when_trusted():
    """Point-less white wall (A:w2): with trust_plan_dims, position estimated from the fitted opposing wall (A:w0,
    really 6 cm inward = whole room +y by 6 cm) and plan width (source "infer"). Default (off): plan kept. Not done if
    plane points disagree with the estimate."""
    plan = make_plan(door_ab=False, room_b=False)
    P = by_id(wp.planes_from_plan(plan))
    rng = np.random.default_rng(11)
    t0 = P["A:w0"].shifted(0.06)
    X0 = t0.point(rng.uniform(0.2, 5.8, 600), rng.uniform(0.2, 2.4, 600)) + rng.normal(0, 0.008, 600)[:, None] * t0.n
    planes = [P["A:w0"], P["A:w2"]]
    _, info = refine_planes(planes, X0)
    assert [d["source"] for d in info] == ["fit", "plan"]
    out, info = refine_planes(planes, X0, trust_plan_dims=True)
    assert info[1]["source"] == "infer" and info[1]["inferred_from"] == "A:w0"
    assert abs(info[1]["shift_m"] + 0.06) < 0.005                           # north wall 6 cm outward (-)
    true_w2 = P["A:w2"].shifted(-0.06)
    assert abs(true_w2.signed_dist(out[1].point(3.0, 1.3))) < 0.005
    # north wall has a few points at the plan position (6 cm from the estimate) -> no estimate
    X2 = P["A:w2"].point(rng.uniform(0.2, 5.8, 15), rng.uniform(0.2, 2.4, 15))
    _, info = refine_planes(planes, np.vstack([X0, X2]), trust_plan_dims=True, relaxed=False)
    assert info[1]["source"] == "plan" and "reason_infer" in info[1]
