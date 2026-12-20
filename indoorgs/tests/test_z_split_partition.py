"""merge.split_partition (12-09): exclusive owner map; a room video's corridor part and big splats reaching across
a wall must not survive in the other section's space."""
import numpy as np

from indoorgs.stages import merge


def _floor(x0, x1, y0, y1, step=0.02):
    x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]


def _wall(x, y0, y1, step=0.02):
    y, z = np.meshgrid(np.arange(y0, y1, step), np.arange(0.0, 2.0, 0.05))
    return np.c_[np.full(y.size, x), y.ravel(), z.ravel()]


def _scene():
    # corridor: floor x 0..4, its east wall face at 4.0; room: floor 4.2..7, its west wall face at 4.2 (door-less wall)
    cor = np.r_[_floor(0, 4.0, 0, 2), _wall(4.0, 0, 2), _wall(0.0, 0, 2)]
    room = np.r_[_floor(4.2, 7, -0.5, 2.5), _wall(4.2, -0.5, 2.5), _wall(7.0, -0.5, 2.5),
                 _floor(1.0, 3.5, 0.2, 1.8)]          # the room video also saw part of the corridor
    pts = {"corridor": cor, "room": room}
    ops = {k: np.full(len(v), 0.99) for k, v in pts.items()}
    cams = {"corridor": np.c_[np.linspace(0.4, 3.6, 40), np.full(40, 1.0)],
            "room": np.r_[np.c_[np.linspace(4.8, 6.5, 40), np.full(40, 1.0)],
                          np.c_[np.linspace(2.0, 3.0, 6), np.full(6, 1.05)]]}   # walked in through the corridor
    return pts, ops, cams


def test_owner_map_is_exclusive_and_wall_faces_stay():
    pts, ops, cams = _scene()
    owner, lo, rec = merge.partition_owner_map(["corridor", "room"], pts, ops, cams, cell=0.05)
    assert owner is not None
    look = lambda x, y: owner[int((x - lo[0]) / 0.05), int((y - lo[1]) / 0.05)]
    assert look(2.0, 1.0) == 0          # corridor floor, although the room video also has floor there
    assert look(5.5, 1.0) == 1          # room
    assert look(3.97, 1.0) == 0         # corridor wall face stays the corridor's
    assert look(4.23, 1.0) == 1         # room wall face stays the room's
    # room's own copy of the corridor floor is dropped, its own floor and wall kept
    keep = merge.partition_keep(pts["room"], 1, owner, lo, 0.05)
    P = pts["room"]
    assert not keep[(P[:, 0] < 3.9)].any()
    assert keep[(P[:, 0] > 4.3) & (P[:, 0] < 6.9)].mean() > 0.99
    assert keep[np.isclose(P[:, 0], 4.2)].mean() > 0.95


def test_big_splat_reaching_across_wall_is_dropped():
    pts, ops, cams = _scene()
    owner, lo, _ = merge.partition_owner_map(["corridor", "room"], pts, ops, cams, cell=0.05)
    P = np.array([[3.8, 1.0, 1.0], [3.8, 1.0, 1.0], [2.0, 1.0, 1.0]])
    ax = np.array([[0.6, 0.0], [0.0, 0.6], [0.6, 0.0]], np.float32)    # 0.6 m along x reaches into the room
    keep = merge.partition_keep(P, 0, owner, lo, 0.05, ax)
    assert keep.tolist() == [False, True, True]


def test_widest_axis_uses_placed_scale(monkeypatch):
    f = {"scale_0": np.log([0.1, 0.01]), "scale_1": np.log([0.01, 0.2]), "scale_2": np.log([0.01, 0.01]),
         "rot_0": np.ones(2), "rot_1": np.zeros(2), "rot_2": np.zeros(2), "rot_3": np.zeros(2)}
    monkeypatch.setattr(merge.plyio, "read_fields", lambda p, names: f)
    M = np.diag([2.0, 2.0, 2.0, 1.0])
    ax = merge.widest_xy_axis("x.ply", M, 2.0)
    assert np.allclose(np.abs(ax), [[0.4, 0.0], [0.0, 0.8]])


def test_split_partition_wrapper_on_two_plys(tmp_path):
    """merge.split_partition itself (PLY files, layout matrices, masks, notes): the room's copy of the corridor floor
    is dropped, each section keeps its own floor and walls, and an existing mask is ANDed in."""
    from types import SimpleNamespace

    from indoorgs import plyio
    pts, _, cams = _scene()
    names, plys, layout = ["corridor", "room"], {}, {}
    for n in names:
        P = pts[n]
        ply = plyio.make(len(P), plyio.brush_names(0))
        d = ply.data
        d["x"], d["y"], d["z"] = P[:, 0], P[:, 1], P[:, 2]
        d["opacity"] = 5.0                                          # opaque
        for k in ("scale_0", "scale_1", "scale_2"):
            d[k] = np.log(0.005)                                    # tiny splats: no reach across a wall
        d["rot_0"] = 1.0
        plys[n] = plyio.write(tmp_path / f"{n}.ply", ply)
        layout[n] = {"matrix": np.eye(4).tolist()}
    cam_list = [(np.c_[cams[n], np.full(len(cams[n]), 1.4)],) for n in names]
    pre = np.ones(len(pts["corridor"]), bool)
    pre[:10] = False                                                 # an earlier step already dropped 10 rows
    masks, notes, logs = {"corridor": pre}, [], []
    merge.split_partition(names, plys, layout, cam_list, masks, SimpleNamespace(), notes, logs.append)
    room = pts["room"]
    assert not masks["room"][room[:, 0] < 3.9].any()                # its view of the corridor floor is gone
    assert masks["room"][(room[:, 0] > 4.3) & (room[:, 0] < 6.9)].mean() > 0.99
    assert not masks["corridor"][:10].any() and masks["corridor"][10:].mean() > 0.99
    for n in names:
        s = layout[n]["split"]
        assert s["applied"] and s["mode"] == "partition" and s["sigma"] == 2.0
        assert s["kept"] == int(masks[n].sum()) and s["kept"] + s["dropped"] == len(pts[n])
    assert layout["room"]["split"]["dropped"] >= int((room[:, 0] < 3.9).sum())
    assert [m.split(":")[0] for m in notes] == names and all("partition split kept" in m for m in notes)
    assert set(notes) <= set(logs) and any(m.startswith("partition: owner map") for m in logs)
    assert "dropped 10,000" in notes[1]                             # the room's 125 x 80 corridor floor copy
