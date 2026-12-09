"""merge.split_bounds (12-09): fixed wall boundaries decided before merging; outside cut, crossing splats squashed."""
import json
import types

import numpy as np

from indoorgs import plyio
from indoorgs.stages import merge


def _ply(path, P, scales, quats):
    ply = plyio.make(len(P), plyio.brush_names(0))
    d = ply.data
    d["x"], d["y"], d["z"] = P.T
    for j in range(3):
        d[f"scale_{j}"] = np.log(scales[:, j])
    for j in range(4):
        d[f"rot_{j}"] = quats[:, j]
    d["opacity"] = 3.0
    plyio.write(path, ply)
    return path


def test_distances_room_and_hub():
    b = {"hub": "cor", "rects": {"room": (4.0, 7.0, 0.0, 2.0)}}
    P = np.array([[5.0, 1.0, 0], [3.0, 1.0, 0], [8.0, 1.0, 0], [5.0, 3.0, 0]])
    dr = merge.bounds_distances(P, "room", b)
    assert np.allclose(dr[0], [1, 2, 1, 1]) and (dr[1] < 0).any()
    dh = merge.bounds_distances(P, "cor", b)
    assert (dh[0] < 0).all()                     # inside the room: not the hub's
    assert np.isclose(dh[1, 1], 1.0) and np.isinf(dh[1, 0])
    assert np.isclose(dh[2, 0], 1.0)
    assert np.isclose(dh[3, 2], 1.0)


def test_split_bounds_cuts_and_squashes(tmp_path):
    bj = tmp_path / "bounds.json"
    bj.write_text(json.dumps({"hub": "cor", "sections": {"room": {"rect": [4.0, 7.0, 0.0, 2.0]}}}))
    q = np.tile([1.0, 0, 0, 0], (4, 1))
    # room: inside small, inside but 0.5 m wide in x near west wall (reaches out), outside, inside wide in y only
    Pr = np.array([[5.5, 1.0, 1.0], [4.2, 1.0, 1.0], [3.0, 1.0, 1.0], [5.5, 1.9, 1.0]])
    Sr = np.array([[0.01] * 3, [0.25, 0.01, 0.01], [0.01] * 3, [0.01, 0.3, 0.01]])
    Pc = np.array([[2.0, 1.0, 1.0], [5.0, 1.0, 1.0], [3.9, 1.0, 1.0], [8.0, 1.0, 1.0]])
    Sc = np.array([[0.01] * 3, [0.01] * 3, [0.3, 0.01, 0.01], [0.01] * 3])
    plys = {"room": _ply(tmp_path / "r.ply", Pr, Sr, q), "cor": _ply(tmp_path / "c.ply", Pc, Sc, q)}
    layout = {"room": {"matrix": np.eye(4)}, "cor": {"matrix": np.eye(4)}}
    masks, notes = {}, []
    mc = types.SimpleNamespace(split_bounds_sigma=2.0)
    merge.split_bounds(["cor", "room"], plys, layout, masks, mc, notes, bounds_path=bj, out_dir=tmp_path / "out")
    assert masks["room"].tolist() == [True, True, False, True]
    assert masks["cor"].tolist() == [True, False, True, True]
    r = plyio.read(plys["room"]).data
    # 2 sigma extent along x now ends at the wall (0.2 m away): sigma_x = 0.1
    Sx = np.exp(np.stack([r["scale_0"][1], r["scale_1"][1], r["scale_2"][1]]))
    assert np.isclose(Sx.max(), 0.1, atol=1e-4)
    Sy = np.exp(np.stack([r["scale_0"][3], r["scale_1"][3], r["scale_2"][3]]))
    assert np.isclose(Sy.max(), 0.05, atol=1e-4)         # 0.1 m to the y1 edge
    c = plyio.read(plys["cor"]).data
    assert np.isclose(np.exp(max(c["scale_0"][2], c["scale_1"][2], c["scale_2"][2])), 0.05, atol=1e-4)
    assert layout["room"]["split"]["squashed"] == 2 and layout["cor"]["split"]["squashed"] == 1


def test_squash_respects_rotation_and_scale(tmp_path):
    bj = tmp_path / "b.json"
    bj.write_text(json.dumps({"hub": "cor", "sections": {"room": {"rect": [0.0, 10.0, 0.0, 10.0]}}}))
    # section rotated 90 deg about z and scaled 2x: local x axis becomes placed y
    M = np.array([[0, -2.0, 0, 5.0], [2.0, 0, 0, 0.0], [0, 0, 2.0, 0], [0, 0, 0, 1]])
    Pl = np.array([[0.2, 0.0, 0.5]])               # placed x = 5 - 0 = 5, y = 0.4
    ply = _ply(tmp_path / "r.ply", Pl, np.array([[0.2, 0.01, 0.01]]), np.array([[1.0, 0, 0, 0]]))
    plys = {"room": ply}
    layout = {"room": {"matrix": M}}
    masks = {}
    merge.split_bounds(["room"], plys, layout, masks, types.SimpleNamespace(split_bounds_sigma=2.0), [],
                       bounds_path=bj, out_dir=tmp_path / "o")
    d = plyio.read(plys["room"]).data
    # placed extent along y was 2 * (2*0.2) = 0.8 > 0.4 to the y0 edge -> local sigma 0.1
    assert np.isclose(np.exp(max(d["scale_0"][0], d["scale_1"][0], d["scale_2"][0])), 0.1, atol=1e-4)


def test_curtain_on_walls_not_doors(tmp_path):
    # room x 4..7; both wall faces near x = 4 (room face 4.05, corridor face 3.95), y 0..4, z 0..2
    y, z = np.meshgrid(np.arange(0.0, 4.0, 0.02), np.arange(0.0, 2.0, 0.02))
    room = np.c_[np.full(y.size, 4.05), y.ravel(), z.ravel()]
    cor = np.c_[np.full(y.size, 3.95), y.ravel(), z.ravel()]
    q = np.tile([1.0, 0, 0, 0], (len(room), 1))
    s = np.full((len(room), 3), 0.01)
    plys = {"room": _ply(tmp_path / "r.ply", room, s, q), "cor": _ply(tmp_path / "c.ply", cor, s, q)}
    layout = {"room": {"matrix": np.eye(4)}, "cor": {"matrix": np.eye(4)}}
    bounds = {"hub": "cor", "rects": {"room": (4.0, 7.0, 0.0, 4.0)}}
    walk = {"room": np.c_[np.linspace(3.0, 5.0, 9), np.full(9, 2.0), np.full(9, 1.2)], "cor": None}
    rec = merge.bounds_curtain(["cor", "room"], plys, layout, {}, bounds, tmp_path / "cur.ply", cams=walk)
    assert rec["count"] > 0
    d = plyio.read(tmp_path / "cur.ply").data
    assert sorted({round(float(v), 3) for v in d["x"]}) == [3.99, 4.01]            # two layers 1 cm either side of x = 4
    assert not ((d["y"] > 1.6) & (d["y"] < 2.4)).any()          # doorway (camera path crossed at y = 2) left open
    assert ((d["y"] > 0.5) & (d["y"] < 1.4)).any() and ((d["y"] > 2.6) & (d["y"] < 3.5)).any()
    assert (1 / (1 + np.exp(-d["opacity"])) > 0.99).all()
    assert rec["sides"][0]["doors_at"] == [2.0]


def test_keep_and_hub_rect_overlap_inside_wall(tmp_path):
    import json
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"hub": "cor", "sections": {"room": {"rect": [4.0, 7.0, 0.0, 4.0],
                 "keep": [3.9, 7.0, 0.0, 4.0], "hub_rect": [4.1, 7.0, 0.0, 4.0]}}}))
    b = merge.read_bounds(p)
    P = np.array([[3.95, 2.0, 1.0], [4.05, 2.0, 1.0], [4.5, 2.0, 1.0], [3.5, 2.0, 1.0]])
    room = (merge.bounds_distances(P, "room", b) > 0).all(1)
    hub = (merge.bounds_distances(P, "cor", b) > 0).all(1)
    assert room.tolist() == [True, True, True, False]        # room keeps up to x = 3.9
    assert hub.tolist() == [True, True, False, True]         # hub keeps up to x = 4.1: both inside the wall


def test_bounds_inset_pushes_room_wall_away_from_hub_but_not_doors(tmp_path):
    import numpy as np
    from indoorgs import plyio
    from indoorgs.stages.merge import bounds_inset
    # room rect x 0..4, y 0..3; hub below y=0. Splats on y0 wall (y=0.02), at a door (x=2) and deep inside (y=1.5)
    xyz = np.array([[1.0, 0.02, 1.0], [2.0, 0.02, 1.0], [3.0, 1.5, 1.0], [0.02, 1.5, 1.0]])
    p = tmp_path / "room.ply"
    plyio.write(p, _ply_xyz(xyz))
    plys = {"room": p}
    layout = {"room": {"matrix": np.eye(4)}}
    bounds = {"hub": "hub", "rects": {"room": (0.0, 4.0, 0.0, 3.0), "other": (-4.0, 0.0, 0.0, 3.0)}}
    doors = [{"room": "room", "side": "y0", "ax": 1, "b": 0.0, "s": 2.0}]
    bounds_inset(["room"], plys, layout, {}, bounds, doors, 0.3, 0.1, tmp_path / "out")
    Q = plyio.read_xyz(plys["room"])
    assert abs(Q[0, 1] - (0.1 + 0.02 * 0.2 / 0.3)) < 1e-4     # wall splat pushed in
    assert abs(Q[1, 1] - 0.02) < 1e-6                          # doorway untouched
    assert abs(Q[2, 1] - 1.5) < 1e-6                           # deep inside untouched
    assert abs(Q[3, 0] - 0.02) < 1e-6                          # x0 side shared with another room: untouched


def _ply_xyz(xyz):
    import numpy as np
    from indoorgs import plyio
    names = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "opacity",
             "f_dc_0", "f_dc_1", "f_dc_2"]
    d = np.zeros(len(xyz), dtype=[(k, "<f4") for k in names])
    d["x"], d["y"], d["z"] = xyz.T
    d["rot_0"] = 1
    return plyio.GaussianPly(d, [])


def test_bounds_flatten_thins_wall_faces_and_splits_long_splats(tmp_path):
    import numpy as np
    from indoorgs import plyio
    from indoorgs.stages.merge import bounds_flatten
    rng = np.random.default_rng(0)
    # room rect x 0..4, y 0..3 (y0 faces the hub below). Room wall face near y=0.08, hub wall face near y=-0.06
    nr = 200
    room = np.c_[rng.uniform(0.5, 3.5, nr), 0.08 + rng.normal(0, 0.02, nr), rng.uniform(0.2, 2, nr)]
    hubp = np.c_[rng.uniform(0.5, 3.5, nr), -0.06 + rng.normal(0, 0.02, nr), rng.uniform(0.2, 2, nr)]

    def mk(xyz, path, long_first=False):
        d = _ply_xyz(xyz).data
        d["scale_0"] = np.log(0.02); d["scale_1"] = np.log(0.01); d["scale_2"] = np.log(0.02)   # thin along y
        d["opacity"] = 3.0
        if long_first:
            d["scale_0"][0] = np.log(0.2)                               # 2 sigma 0.4 m along x
        plyio.write(path, plyio.GaussianPly(d, []))
        return path
    plys = {"room": mk(room, tmp_path / "r.ply", True), "hub": mk(hubp, tmp_path / "h.ply")}
    layout = {"room": {"matrix": np.eye(4)}, "hub": {"matrix": np.eye(4)}}
    bounds = {"hub": "hub", "rects": {"room": (0.0, 4.0, 0.0, 3.0)}}
    rec = bounds_flatten(["room", "hub"], plys, layout, {}, bounds, [], tmp_path / "out")
    R = plyio.read(plys["room"]).data
    H = plyio.read(plys["hub"]).data
    assert len(R) == nr - 1 + 5                                          # 0.4 / 0.08 -> 5 pieces
    yr = R["y"]; yh = H["y"]
    assert np.ptp(yr) <= 0.02 + 1e-6 and np.ptp(yh) <= 0.02 + 1e-6      # clamped to median plane +- 1 cm
    assert np.all(2 * np.exp(R["scale_1"]) <= 0.005 + 1e-6)             # normal 2 sigma <= 5 mm
    assert rec["room"]["_total"]["split"] == 1
