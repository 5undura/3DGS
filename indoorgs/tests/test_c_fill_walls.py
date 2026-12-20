"""fill.walls = fitted: disc backdrop behind fitted wall planes (fillcore/wall_backdrop.py) — behind the plane,
outside door holes, only uncovered seen cells."""
import json

import numpy as np
import pytest

from indoorgs import config, plyio, schemas
from indoorgs.colmap import model as cm
from indoorgs.fillcore import wall_backdrop as wb
from indoorgs.stages.walls import model_identity
from indoorgs.walls import planes as wp
from test_c_fill import COLOR, HEIGHT, ROOM, make_model, make_project, run_fill, surface_points

DOOR = dict(id="d", rooms=["r"], center=[0.0, ROOM[2]], width=0.9, height=2.0)   # door in the middle of wall y0 (r:w0)


def room_plan(door=True):
    x0, x1, y0, y1 = ROOM
    return schemas.parse_plan({"version": schemas.VERSION, "units": "m",
                               "rooms": [{"id": "r", "floor": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                                          "floor_z": 0.0, "ceiling_z": HEIGHT}],
                               "doors": [DOOR] if door else []})


def splats(P, names=None):
    p = plyio.make(len(P), names or plyio.brush_names(2), ["comment Exported from Brush"])
    for i, k in enumerate("xyz"):
        p.data[k] = P[:, i]
    p.data["opacity"] = 3.0
    p.data["rot_0"] = 1
    for i in range(3):
        p.data[f"scale_{i}"] = np.log(0.02)
    return p


def wall_points_without(patches):
    """Remove patches [(axis, value, (a0, a1), (z0, z1))] from room plane points. Axis 'y' = wall y=value, 'x' = wall
    x=value."""
    P = surface_points(0.03, np.random.default_rng(2))
    keep = np.ones(len(P), bool)
    for ax, val, (a0, a1), (z0, z1) in patches:
        k = 1 if ax == "y" else 0
        o = 0 if ax == "y" else 1
        keep &= ~((np.abs(P[:, k] - val) < 1e-6) & (P[:, o] > a0) & (P[:, o] < a1) & (P[:, 2] > z0) & (P[:, 2] < z1))
    return P[keep]


@pytest.fixture()
def room(tmp_path):
    C = make_model(tmp_path / "sparse" / "0", tmp_path / "images")
    return cm.read_model(tmp_path / "sparse" / "0"), tmp_path / "images", C


def test_backdrop_behind_plane_outside_doors_only_in_holes(room):
    m, img, C = room
    planes = wp.planes_from_plan(room_plan(), ["r"])
    w0 = next(p for p in planes if p.id == "r:w0")
    assert w0.holes                                                       # door cut into r:w0
    # wide area around the door in wall y0 (x -1..1, z < 2.2) has no training splats (nor does the door hole itself)
    train = splats(wall_points_without([("y", ROOM[2], (-1.0, 1.0), (-1, 2.2))]))
    out, info = wb.wall_backdrop(train, planes, [p.id for p in planes], m, img, cameras=C)
    assert out.n > 50 and info["added"] == out.n
    P = out.xyz
    sd = w0.signed_dist(P)
    assert np.allclose(sd, -wb.BEHIND, atol=1e-4)                       # all 1.5 cm behind r:w0 (outside room)
    uv = w0.uv(P)
    u_door = (DOOR["center"][0] - ROOM[0]) + np.array([-0.45, 0.45])
    in_door = (uv[:, 0] > u_door[0]) & (uv[:, 0] < u_door[1]) & (uv[:, 1] < 2.0)
    assert not in_door.any()                                            # none in the door hole
    assert (uv[:, 1] > 2.0).any()                                       # gap above the door is filled
    assert np.all(np.abs(uv[:, 0] - 3.0) < 1.0 + 0.1)                   # only up to the hole rim (grown by 1 cell)
    assert info["faces"]["r:w1"]["samples"] == 0                        # none on covered walls
    # flat discs, normal = plane normal, opaque, color = photo color
    R = plyio.quat_to_mat(np.stack([out.data[f"rot_{i}"] for i in range(4)], 1).astype(float))
    assert np.abs(R[:, :, 2] @ w0.n).min() > 0.999
    assert (out.opacity() > 0.98).all()
    assert np.exp(out.data["scale_2"]).max() < 1e-3
    rgb = 0.5 + plyio.SH_C0 * np.stack([out.data[f"f_dc_{i}"] for i in range(3)], 1)
    np.testing.assert_allclose(np.median(rgb, 0), np.array(COLOR) / 255, atol=0.08)


def test_backdrop_only_seen_cells_and_used_faces(room):
    m, img, C = room
    planes = wp.planes_from_plan(room_plan(door=False), ["r"])
    w1 = next(p for p in planes if p.id == "r:w1")                     # wall x = x1
    w3 = next(p for p in planes if p.id == "r:w3")                     # wall x = x0
    train = splats(wall_points_without([("x", ROOM[1], (-0.5, 0.5), (0.5, 1.5)),
                                        ("x", ROOM[0], (-0.5, 0.5), (0.5, 1.5))]))
    # cameras only near x0, seeing only within 3 m -> nobody sees the x1 wall hole
    near = C[C[:, 0] < -1.0]
    out, info = wb.wall_backdrop(train, planes, [p.id for p in planes], m, img, cameras=near, max_view_dist=3.0)
    assert out.n > 0
    assert np.allclose(w3.signed_dist(out.xyz), -wb.BEHIND, atol=1e-4)  # all behind the x0 wall
    assert info["faces"]["r:w1"]["samples"] == 0 and info["faces"]["r:w1"]["seethrough_m2"] == 0
    # nothing on planes not in use_ids (unfitted planes)
    out2, info2 = wb.wall_backdrop(train, planes, ["r:w1"], m, img, cameras=C)
    assert info2["planes_used"] == ["r:w1"]
    assert np.allclose(w1.signed_dist(out2.xyz), -wb.BEHIND, atol=1e-4)


def test_backdrop_no_holes_adds_nothing(room):
    m, img, C = room
    planes = wp.planes_from_plan(room_plan(door=False), ["r"])
    out, info = wb.wall_backdrop(splats(surface_points(0.03, np.random.default_rng(2))), planes,
                                 [p.id for p in planes], m, img, cameras=C)
    assert out.n == 0 and info["added"] == 0


def test_backdrop_novel_judge_adds_where_only_off_path_views_see_through(room):
    """12-04: training cameras only look obliquely, so overlapping slats (blinds) look opaque -> judge=train lays
    nothing. From head-on novel views it shows through between slats -> judge=novel lays discs behind that wall."""
    from test_h_walls_repair import head_on_views, louver_wall
    m, img, C = room
    planes = wp.planes_from_plan(room_plan(door=False), ["r"])
    w0 = next(p for p in planes if p.id == "r:w0")                     # wall y = y0
    names = plyio.brush_names(2)
    base = splats(wall_points_without([("y", ROOM[2], (-0.8, 0.8), (-1, 3))]), names)
    ua, ub = sorted(w0.uv(np.array([[-0.8, ROOM[2], 0.0], [0.8, ROOM[2], 0.0]]))[:, 0])
    lv = louver_wall(names, w0, [(ua, ub)])
    train = plyio.GaussianPly(np.concatenate([base.data, lv.data]), base.comments)
    cams = np.array([[2.8, -0.6, 1.3], [2.8, -0.7, 1.0]])            # oblique from the right end
    views = head_on_views([w0.point(0.5 * (ua + ub) - 0.4, 1.2), w0.point(0.5 * (ua + ub) + 0.4, 1.2)], w0)
    _, it = wb.wall_backdrop(train, planes, ["r:w0"], m, img, cameras=cams, judge="train")
    assert it["faces"]["r:w0"]["samples"] < 50
    out, inf = wb.wall_backdrop(train, planes, ["r:w0"], m, img, cameras=cams, judge="novel", views=views)
    f = inf["faces"]["r:w0"]
    assert f["samples"] > 500 and f["seethrough_m2"] > f["seethrough_train_m2"] + 1.0
    assert inf["judge"] == "novel" and inf["novel_views"] == 2
    assert np.allclose(w0.signed_dist(out.xyz), -wb.BEHIND, atol=1e-4)
    u = w0.uv(out.xyz)[:, 0]
    assert (u > ua - 0.2).all() and (u < ub + 0.2).all()                 # only where slats are (+ rim)
    with pytest.raises(ValueError):
        wb.wall_backdrop(train, planes, ["r:w0"], m, img, cameras=cams, judge="nope")


def test_backdrop_floor_kind_only_when_asked(room):
    m, img, C = room
    planes = wp.planes_from_plan(room_plan(door=False), ["r"])
    P = surface_points(0.03, np.random.default_rng(2), hole=(1.0, 0.0, 0.5))   # floor hole
    ids = [p.id for p in planes]
    _, i_w = wb.wall_backdrop(splats(P), planes, ids, m, img, cameras=C, judge="train")
    assert "r:floor" not in i_w["planes_used"] and i_w["added"] == 0
    out, i_f = wb.wall_backdrop(splats(P), planes, ids, m, img, cameras=C, judge="train",
                                kinds=("wall", "floor", "ceiling"))
    fl = next(p for p in planes if p.id == "r:floor")
    assert i_f["faces"]["r:floor"]["samples"] > 100 and i_f["faces"]["r:floor"]["kind"] == "floor"
    assert np.allclose(fl.signed_dist(out.xyz), -wb.BEHIND, atol=1e-4)           # 1.5 cm below the floor
    assert (np.hypot(out.xyz[:, 0] - 1.0, out.xyz[:, 1]) < 0.5 + 0.15).all()


# ---------------- stage ----------------
def write_planes(paths, sources: dict, identity=True):
    planes = wp.planes_from_plan(room_plan(door=False), ["r"])
    fit = [{"id": p.id, "source": sources.get(p.id, "fit")} for p in planes]
    ident = model_identity(paths.data_clean / "sparse" / "0") if identity else {"n_images": 1, "images_bin_sha1": "x"}
    schemas.write_json(paths.planes_json, {"version": schemas.VERSION, "rooms": ["r"], "source_identity": ident,
                                           "planes": [wp.plane_to_json(p) for p in planes], "fit": fit})


def project_without_x0_wall(tmp_path):
    pr = make_project(tmp_path / "p", plan=True)
    sec, paths = pr.sections()[0]
    f = paths.train_run("brush", "default") / "splat.ply"
    t = plyio.read(f)
    keep = t.data["x"] > ROOM[0] + 0.05                                  # remove x0 wall (r:w3)
    plyio.write(f, plyio.GaussianPly(t.data[keep], t.comments))
    return pr, paths, int(keep.sum())


@pytest.mark.slow    # 5-10 s (plan photo detection / fill backdrop on a synthetic room); CI runs it on the full entry
def test_fill_stage_fitted_walls(tmp_path):
    pr, paths, n_train = project_without_x0_wall(tmp_path)
    write_planes(paths, {})
    pr.cfg.fill.walls = "fitted"
    res, paths, logs = run_fill(pr)
    assert res.ok, res.message
    info = json.loads((paths.fill / "fill.json").read_text(encoding="utf-8"))
    assert info["walls"] == "fitted" and info["wall_backdrop"]["added"] > 100
    add = plyio.read(paths.fill_ply).data[n_train:]
    wall = add[(add["z"] > 0.3) & (add["z"] < HEIGHT - 0.3)]
    assert len(wall) > 100
    assert np.allclose(wall["x"], ROOM[0] - 0.015, atol=1e-3)           # 1.5 cm behind fitted plane x0
    # old floor/ceiling backdrop unchanged (floor hole)
    assert ((add["z"] < 0.05) & (np.abs(add["x"] - 1.0) < 0.6)).any()


@pytest.mark.slow    # 5-10 s (plan photo detection / fill backdrop on a synthetic room); CI runs it on the full entry
def test_fill_stage_fitted_skips_unfitted_and_stale_planes(tmp_path):
    pr, paths, n_train = project_without_x0_wall(tmp_path)
    write_planes(paths, {"r:w3": "plan"})                                # x0 wall not fitted -> nothing laid
    pr.cfg.fill.walls = "fitted"
    res, paths, logs = run_fill(pr)
    assert res.ok
    info = json.loads((paths.fill / "fill.json").read_text(encoding="utf-8"))
    wbk = info["wall_backdrop"]
    assert "r:w3" not in wbk["planes_used"]
    assert all(f["samples"] == 0 for f in wbk["faces"].values() if f["kind"] == "wall")
    # fill.wall_floor_ceiling: discs in the floor hole (fitted floor)
    assert wbk["faces"]["r:floor"]["samples"] > 0
    pr.cfg.fill.wall_floor_ceiling = False
    res, paths, logs = run_fill(pr)
    info = json.loads((paths.fill / "fill.json").read_text(encoding="utf-8"))
    assert info["wall_backdrop"]["added"] == 0 and "r:floor" not in info["wall_backdrop"]["planes_used"]
    write_planes(paths, {}, identity=False)                              # planes.json from a different model
    res, paths, logs = run_fill(pr)
    assert res.ok and any("model differs" in m for m in logs)
    info = json.loads((paths.fill / "fill.json").read_text(encoding="utf-8"))
    assert info["walls"] == "off" and "wall_backdrop" not in info


def test_fill_walls_config():
    base = {"sections": [{"name": "a", "video": "x.mp4"}]}
    c = config.parse(dict(base))
    assert c.fill.walls is None and config.fill_walls_mode(c.fill) == "fitted"      # default (11-30 wall_backdrop)
    c = config.parse(dict(base, fill={"holes_only": False}))
    assert config.fill_walls_mode(c.fill) == "legacy"
    c = config.parse(dict(base, fill={"walls": False}))                 # YAML off
    assert c.fill.walls == "off"
    c = config.parse(dict(base, fill={"walls": "fitted", "holes_only": False}))
    assert config.fill_walls_mode(c.fill) == "fitted"
    with pytest.raises(config.ConfigError):
        config.parse(dict(base, fill={"walls": "planes"}))


def test_refit_from_splats_moves_unfitted_wall():
    """A plan-position wall (few SfM points) is moved to the training splat peak and added to backdrop targets (12-07
    J2 fill09: only 3 fitted planes)."""
    import numpy as np
    from indoorgs.stages.fill import refit_from_splats
    from indoorgs.walls.planes import Plane
    q = Plane("r:w0", "wall", "r", np.array([1.0, 0, 0]), 0.0, np.array([0.0, 0, 0]), np.array([0.0, 1, 0]),
              np.array([0.0, 0, 1]), (6.0, 2.7))
    other = Plane("r:w1", "wall", "r", np.array([0.0, 1, 0]), 0.0, np.array([0.0, 0, 0]), np.array([1.0, 0, 0]),
                  np.array([0.0, 0, 1]), (4.0, 2.7))
    rng = np.random.default_rng(0)
    n = 20000
    # real wall: 12 cm behind the plan
    surf = np.c_[rng.normal(-0.12, 0.004, n), rng.uniform(0, 6, n), rng.uniform(0, 2.7, n)]
    # backdrop curtain behind
    back = np.c_[rng.uniform(-0.5, -0.15, 3000), rng.uniform(0, 6, 3000), rng.uniform(0, 2.7, 3000)]
    P = np.r_[surf, back]
    op = np.r_[np.full(n, 0.0), np.full(3000, -1.0)]
    ms = np.r_[np.full(n, 0.01), np.full(3000, 0.03)]
    planes, ids, recs = refit_from_splats([q, other], ["r:w1"], P, op, ms)
    assert ids == ["r:w1", "r:w0"]
    r = {x["id"]: x for x in recs}["r:w0"]
    assert r["applied"] and abs(r["offset_m"] + 0.12) < 0.005 and r["cover"] > 0.9
    q2 = planes[0]
    assert abs(q2.signed_dist(np.array([[-0.12, 3.0, 1.0]]))[0]) < 0.005
    assert planes[1] is other
    # scattered splats (no peak) are not moved
    P3 = np.c_[rng.uniform(-0.5, 0.5, n), rng.uniform(0, 6, n), rng.uniform(0, 2.7, n)]
    _, ids3, recs3 = refit_from_splats([q], [], P3, np.zeros(n), np.full(n, 0.01))
    assert ids3 == [] and not recs3[0]["applied"]
