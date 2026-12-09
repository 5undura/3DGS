"""merge.split_floor (12-09): a wall shared by two spaces keeps both faces; fog over the other space's floor goes."""
import numpy as np

from indoorgs.stages import merge


def _floor(x0, x1, y0, y1, step=0.05):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]


def test_floor_ownership_keeps_both_wall_faces(tmp_path, monkeypatch):
    # corridor: floor x 0..4, end wall face at x 4.0 ; room: floor x 4.2..7, west wall face at x 4.2
    cor_floor, room_floor = _floor(0, 4.0, 0, 2), _floor(4.2, 7, 0, 2)
    cor_wall = np.c_[np.full(40, 4.0), np.linspace(0, 2, 40), np.full(40, 1.0)]
    room_wall = np.c_[np.full(40, 4.2), np.linspace(0, 2, 40), np.full(40, 1.0)]
    fog = np.c_[np.full(20, 5.5), np.linspace(0.5, 1.5, 20), np.full(20, 1.2)]   # corridor fog inside the room
    P = {"corridor": np.r_[cor_floor, cor_wall, fog], "room": np.r_[room_floor, room_wall]}
    op = {n: np.full(len(p), 5.0) for n, p in P.items()}
    monkeypatch.setattr(merge.plyio, "read_fields", lambda path, names: {"opacity": op[path]})
    cams = [(np.array([[1.0, 1.0, 1.2], [3.8, 1.0, 1.2]]), None), (np.array([[6.0, 1.0, 1.2]]), None)]
    names = ["corridor", "room"]
    # trajectory owners: room wall at 4.2 is closer to the corridor camera (0.4) than the room camera (1.8)
    owners = {"corridor": np.zeros(len(P["corridor"]), np.int32), "room": np.zeros(len(P["room"]), np.int32)}
    forced = merge.floor_ownership(names, P, {"corridor": "corridor", "room": "room"}, cams, owners, 0.1)
    nf = len(cor_floor)
    assert (owners["room"][len(room_floor):] == 1).all()            # room's own wall face kept
    assert (owners["corridor"][nf:nf + 40] == 0).all()               # corridor's wall face kept
    assert (owners["corridor"][nf + 40:] == 1).all() and forced["corridor"][nf + 40:].all()   # fog over room floor
    assert not forced["room"].any()
