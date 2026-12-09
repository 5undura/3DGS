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
