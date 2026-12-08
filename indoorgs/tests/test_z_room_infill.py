import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

from indoorgs import plyio
from indoorgs.colmap import model as cm

HERE = Path(__file__).resolve().parents[1] / "experiments" / "infill"
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("mrim", HERE / "make_room_infill_mesh.py")
mrim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mrim)


def _room(tmp_path, k=0.37, see_through=False):
    """6 x 4 x 2.5 m box room, door gap in the +x wall, 24 cameras at 1.4 m looking around; model scaled by k
    (arbitrary units) and turned 30 deg so nothing relies on metres or axes."""
    rng = np.random.default_rng(0)
    S = []
    for x in np.arange(0, 6, 0.05):
        for z in np.arange(0, 2.5, 0.05):
            S += [[x, 0, z], [x, 4, z]]
    for y in np.arange(0, 4, 0.05):
        for z in np.arange(0, 2.5, 0.05):
            S.append([0, y, z])
            if not (1.5 < y < 2.5 and z < 2.0):          # door
                S.append([6, y, z])
    for x in np.arange(0, 6, 0.05):
        for y in np.arange(0, 4, 0.05):
            S += [[x, y, 0], [x, y, 2.5]]
    S = np.array(S, float) + rng.normal(0, 0.003, (len(S), 3))
    yaw = math.radians(30)
    G = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]) * k
    imgs = {}
    Cs = []
    for i in range(24):
        C = np.array([3 + 1.2 * math.cos(i), 2 + 0.8 * math.sin(i), 1.4])
        th = 2 * math.pi * i / 24
        f = np.array([math.cos(th), math.sin(th), 0])
        right = np.cross(f, [0, 0, 1])
        R = np.stack([right, [0, 0, -1], f])               # cam_from_world, metres frame
        Rm = R @ G.T / k                                    # cam_from_model
        Cm = G @ C
        imgs[i + 1] = cm.Image(i + 1, plyio.mat_to_quat(Rm[None])[0], -Rm @ Cm, 1, f"{i:03d}.jpg")
        Cs.append(Cm)
    fl = S[S[:, 2] < 0.01][::7]
    pts = {j + 1: cm.Point3D(j + 1, G @ p, np.zeros(3, np.uint8), 0.5, np.array([[1, 0], [2, 0], [3, 0]], np.uint32))
           for j, p in enumerate(fl)}
    cm.write_model(cm.Model({1: cm.Camera(1, 1, 640, 360, np.array([300.0, 300, 320, 180]))}, imgs, pts),
                   tmp_path / "sparse" / "0")
    Xm = S @ G.T
    g = plyio.make(len(Xm), plyio.lichtfeld_names(0))
    g.data["x"], g.data["y"], g.data["z"] = Xm[:, 0], Xm[:, 1], Xm[:, 2]
    g.data["opacity"] = 5.0
    if see_through:
        g.data["opacity"][: len(Xm) // 2] = -0.5          # half the surface splats at opacity 0.38
    for c in range(3):
        g.data[f"scale_{c}"] = np.log(0.02 * k)
    plyio.write(tmp_path / "s.ply", g)
    return np.array(Cs), Xm


def test_room_infill_mesh_keeps_room_free_and_noise_behind(tmp_path):
    C, Xm = _room(tmp_path)
    out = tmp_path / "o" / "room.obj"
    rc = mrim.main(["--model", str(tmp_path / "sparse" / "0"), "--ply", str(tmp_path / "s.ply"), "--out", str(out),
                    "--cams", "24"])
    rec = json.loads(out.with_suffix(".json").read_text())
    assert rc == 0, rec
    assert abs(rec["cam_height"] - 1.4 * 0.37) < 0.03
    assert rec["cameras_inside_solid"] == 0 and rec["visible_inside_solid"] / rec["visible_splats"] < 0.01
    est = rec["lichtfeld_estimate"]
    assert est["noise_cells"] > 1000 and est["noise_outside_solid_cells"] == 0
    # mesh is in model coordinates: its vertices surround the room (beyond the walls), not inside it only
    V = np.array([list(map(float, ln.split()[1:])) for ln in out.read_text().splitlines() if ln.startswith("v ")])
    lo, hi = Xm.min(0), Xm.max(0)
    assert (V.min(0) < lo - 0.1).all() and (V.max(0) > hi + 0.1).all()


def test_room_infill_depth_stops_at_see_through_walls(tmp_path):
    _room(tmp_path, see_through=True)
    out = tmp_path / "o" / "room.obj"
    rc = mrim.main(["--model", str(tmp_path / "sparse" / "0"), "--ply", str(tmp_path / "s.ply"), "--out", str(out),
                    "--cams", "24"])
    rec = json.loads(out.with_suffix(".json").read_text())
    assert rc == 0, rec
    assert rec["cameras_inside_solid"] == 0 and rec["lichtfeld_estimate"]["noise_cells"] > 1000


def test_cam_path_free_marks_cameras_and_gaps():
    free = np.zeros((40, 10, 10), bool)
    C = np.array([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5], [3.5, 0.5, 0.5]])   # second gap 2.0 > max_gap
    added = mrim.cam_path_free(free, np.zeros(3), 0.1, C, 0.1, max_gap=1.5)
    assert added > 0
    assert free[10, 5, 5] and free[35, 5, 5]                       # between frames 0-1 and at camera 2
    assert not free[25, 5, 5]                                      # big gap stays as it was
