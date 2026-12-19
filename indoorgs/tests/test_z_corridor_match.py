import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "experiments" / "room_place"
spec = importlib.util.spec_from_file_location("cmatch", HERE / "corridor_match.py")
cmatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmatch)


def _line(a, b, step=0.02):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = int(np.linalg.norm(b - a) / step) + 1
    return a + (b - a) * np.linspace(0, 1, n)[:, None]


def _corridor():
    rng = np.random.default_rng(0)
    P = np.concatenate([_line((0, 0), (20, 0)), _line((0, 2), (9, 2)), _line((10, 2), (20, 2)),
                        _line((14, 0), (14, -0.6))])     # a pillar stub on the south wall
    return P + rng.normal(0, 0.01, P.shape)


@pytest.mark.slow   # ~10 s (research script)
def test_corridor_match_recovers_known_offset():
    ref = _corridor()
    room_true = np.concatenate([_line((6, 0), (13, 0)), _line((6, 2), (9, 2)), _line((10, 2), (13, 2)),
                                _line((8, 2), (8, 5)), _line((11, 2), (11, 5)), _line((8, 5), (11, 5))])
    cams_true = np.concatenate([_line((7, 1), (9.5, 1), 0.1), _line((9.5, 1), (9.5, 3.5), 0.1)])
    piv = cams_true.mean(0)
    yaw, s, t = 6.0, 1.06, np.array([1.3, -0.4])        # error of the starting placement
    th = math.radians(yaw)
    Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) * s
    room = (room_true - piv) @ Rm.T + piv + t
    cams = (cams_true - piv) @ Rm.T + piv + t
    piv2 = cams.mean(0)
    b, _, _ = cmatch.match(ref, room, piv2, cams, search=3.0, yaw_range=10, scale_range=0.1)
    th2 = math.radians(b["yaw"])
    R2 = np.array([[math.cos(th2), -math.sin(th2)], [math.sin(th2), math.cos(th2)]]) * b["scale"]
    back = (cams - piv2) @ R2.T + piv2 + b["t"]
    err = np.linalg.norm(back - cams_true, axis=1)
    assert err.max() < 0.12, (b, err.max())
    assert abs(b["yaw"] + yaw) < 1.0 and abs(b["scale"] * s - 1) < 0.03
    assert b["cams_in_wall"] <= 0.1 and b["score"] > b["score_start"]


def test_runs_near_start_and_end():
    near = np.zeros(100, bool)
    near[:12] = True
    near[90:] = True
    near[50] = True                                       # an isolated frame in the middle is ignored
    r = dict(cmatch.runs_near(np.zeros((100, 3)), near))
    assert r["start"][[0, -1]].tolist() == [0, 11] and r["end"][[0, -1]].tolist() == [90, 99]


def _write_section(root, name, S, C, ):
    from indoorgs import plyio
    from indoorgs.colmap import model as cm
    imgs = {}
    for i, c in enumerate(C):
        R = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)      # looking along +x, any rotation works here
        imgs[i + 1] = cm.Image(i + 1, plyio.mat_to_quat(R[None])[0], -R @ c, 1, f"{i:04d}.jpg")
    d = root / "sections" / name
    cm.write_model(cm.Model({1: cm.Camera(1, 1, 640, 360, np.array([300.0, 300, 320, 180]))}, imgs, {}),
                   d / "data_clean" / "sparse" / "0")
    g = plyio.make(len(S), plyio.lichtfeld_names(0))
    g.data["x"], g.data["y"], g.data["z"] = S[:, 0], S[:, 1], S[:, 2]
    g.data["opacity"] = 5.0
    (d / "train" / "lichtfeld_default").mkdir(parents=True)
    plyio.write(d / "train" / "lichtfeld_default" / "splat.ply", g)


def _walls(segs, z1=2.5, floor=None):
    pts = []
    for a, b in segs:
        L = _line(a, b, 0.03)
        for z in np.arange(0, z1, 0.06):
            pts.append(np.c_[L, np.full(len(L), z)])
    if floor is not None:
        (x0, x1), (y0, y1) = floor
        X, Y = np.meshgrid(np.arange(x0, x1, 0.06), np.arange(y0, y1, 0.06))
        pts.append(np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)])
    return np.concatenate(pts)


pytest.importorskip("PIL", reason="experiments/room_place/corridor_match.py needs Pillow")


@pytest.mark.slow   # ~6 s each (research script)
@pytest.mark.parametrize("with_seam", [False, True])
def test_corridor_match_end_to_end(tmp_path, with_seam):
    """Two sections on disk (layout identity), the room placed 1.5 m / 5 deg off: the script finds it and writes
    manual_offset.json that puts the room's corridor cameras back."""
    import json
    corr = _walls([((0, 0), (20, 0)), ((0, 2), (9, 2)), ((10, 2), (20, 2)), ((14, 0), (14, -0.6))],
                  floor=((0, 20), (0, 2)))
    cc = np.c_[np.arange(0.5, 19.5, 0.05), np.full(380, 1.0), np.full(380, 1.2)]
    room_w = _walls([((5, 0), (14, 0)), ((5, 2), (9, 2)), ((10, 2), (14, 2)), ((8, 2), (8, 5)), ((11, 2), (11, 5)),
                     ((8, 5), (11, 5))], floor=((5, 14), (0, 2)))
    path = np.concatenate([_line((6.5, 1), (9.5, 1), 0.05), _line((9.5, 1), (9.5, 4), 0.05),
                           _line((9.5, 4), (9.5, 1), 0.05), _line((9.5, 1), (12.5, 1), 0.05)])
    rc = np.c_[path, np.full(len(path), 1.2)]
    th = math.radians(5)
    G = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    off = np.array([1.2, -0.9, 0.05])
    piv = np.array([9.5, 1.0, 0])
    _write_section(tmp_path, "corridor12", corr, cc)
    _write_section(tmp_path, "room3", (room_w - piv) @ G.T + piv + off, (rc - piv) @ G.T + piv + off)
    (tmp_path / "merged").mkdir()
    eye = np.eye(4).tolist()
    room = {"matrix_4x4": eye, "ply": "x", "room_hint": {"cam_height_used": 1.2}}
    if with_seam:                         # COLMAP seam pose (room model -> corridor model), rejected by merge
        T = np.eye(4)
        T[:3, :3] = G
        T[:3, 3] = piv + off - G @ piv
        room["seam_image_align"] = {"ref": "corridor12", "b_to_a_4x4": np.linalg.inv(T).tolist(), "inliers": 5}
    (tmp_path / "merged" / "layout.json").write_text(json.dumps({"sections": {
        "corridor12": {"matrix_4x4": eye, "ply": "x"}, "room3": room}}))
    rc_ = cmatch.main(["--project", str(tmp_path), "--room", "room3", "--out", str(tmp_path / "o" / "room3"),
                       "--search", "3", "--yaw-range", "6", "--max-run", "0.45",
                       "--write-manual"])
    rec = json.loads((tmp_path / "o" / "room3.json").read_text())
    assert rc_ == 0 and rec["ok"], rec
    if with_seam:
        assert rec["how"] == "seam pose agrees", rec["how"]
    mo = json.loads((tmp_path / "sections" / "room3" / "manual_offset.json").read_text())
    from indoorgs import seams
    M = seams.rot_z(mo["yaw_deg"], mo["pivot"])
    M[0, 3] += mo["dx"]
    M[1, 3] += mo["dy"]
    placed = ((rc - piv) @ G.T + piv + off) @ M[:3, :3].T + M[:3, 3]
    err = np.linalg.norm((placed - rc)[:, :2], axis=1)
    assert err.max() < 0.15, err.max()


@pytest.mark.parametrize("box_x, ok", [(9.5, True), (17.5, False)])
def test_corridor_match_scope(tmp_path, box_x, ok):
    """scope.json + plan box: the true place is kept when the box is around it, rejected when the box is elsewhere
    (12-09: look-alike corridor walls moved rooms 2~3 m out of their captured plan room)."""
    import json
    corr = _walls([((0, 0), (20, 0)), ((0, 2), (9, 2)), ((10, 2), (20, 2))], floor=((0, 20), (0, 2)))
    cc = np.c_[np.arange(0.5, 19.5, 0.05), np.full(380, 1.0), np.full(380, 1.2)]
    room_w = _walls([((5, 0), (14, 0)), ((5, 2), (9, 2)), ((10, 2), (14, 2)), ((8, 2), (8, 5)), ((11, 2), (11, 5)),
                     ((8, 5), (11, 5))], floor=((5, 14), (0, 2)))
    path = np.concatenate([_line((6.5, 1), (9.5, 1), 0.05), _line((9.5, 1), (9.5, 4.5), 0.05),
                           _line((9.5, 4.5), (9.5, 1), 0.05), _line((9.5, 1), (12.5, 1), 0.05)])
    rc = np.c_[path, np.full(len(path), 1.2)]
    off = np.array([0.6, 0.0, 0.0])
    _write_section(tmp_path, "corridor12", corr, cc)
    _write_section(tmp_path, "room3", room_w + off, rc + off)
    (tmp_path / "merged").mkdir()
    eye = np.eye(4).tolist()
    (tmp_path / "merged" / "layout.json").write_text(json.dumps({"sections": {
        "corridor12": {"matrix_4x4": eye, "ply": "x"},
        "room3": {"matrix_4x4": eye, "ply": "x", "room_hint": {"cam_height_used": 1.2}}}}))
    (tmp_path / "floorplan").mkdir()
    (tmp_path / "floorplan" / "plan.json").write_text(json.dumps({"rooms": [
        {"id": "r1", "box": {"center": [box_x, 3.5], "size": [3, 3], "yaw_deg": 0}}]}))
    (tmp_path / "sections" / "room3" / "scope.json").write_text(json.dumps({"version": 1, "rooms": ["r1"]}))
    cmatch.main(["--project", str(tmp_path), "--room", "room3", "--out", str(tmp_path / "o" / "room3"),
                 "--search", "3", "--yaw-range", "3", "--max-run", "0.45", "--scope-margin", "0.5"])
    rec = json.loads((tmp_path / "o" / "room3.json").read_text())
    assert rec["scope"]["rooms"] == ["r1"]
    if ok:
        assert rec["ok"], rec
        assert abs(rec["manual_offset"]["dx"] + 0.6) < 0.15 and abs(rec["manual_offset"]["dy"]) < 0.15, rec
    else:
        assert not rec["ok"] and all(r.get("out_of_scope") for r in rec["runs"].values() if "score" in r), rec
