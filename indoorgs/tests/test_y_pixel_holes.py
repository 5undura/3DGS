"""experiments/seethrough/pixel_holes.py: pixel pink % (PLAN_FIX_ALL C2)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "seethrough"))
import pixel_holes as ph  # noqa: E402
from indoorgs import plyio  # noqa: E402


def _room(floor=True, step=0.12):
    """Opaque flat splats on the faces of a 3 x 3 x 2.5 m box. floor=False: no floor."""
    pts, nrm = [], []
    g = np.arange(-1.5, 1.5 + 1e-9, step)
    h = np.arange(0, 2.5 + 1e-9, step)
    for a in g:
        for b in g:
            if floor:
                pts.append((a, b, 0.0)); nrm.append(2)
            pts.append((a, b, 2.5)); nrm.append(2)
        for z in h:
            pts += [(a, -1.5, z), (a, 1.5, z), (-1.5, a, z), (1.5, a, z)]
            nrm += [1, 1, 0, 0]
    P = np.array(pts)
    dt = [(n, "<f4") for n in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                                "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]]
    d = np.zeros(len(P), dt)
    d["x"], d["y"], d["z"] = P.T
    d["opacity"] = 6.0
    for i in range(3):
        d[f"scale_{i}"] = np.log(0.09)
    d["scale_0"][np.array(nrm) == 0] = np.log(0.005)
    d["scale_1"][np.array(nrm) == 1] = np.log(0.005)
    d["scale_2"][np.array(nrm) == 2] = np.log(0.005)
    d["rot_0"] = 1.0
    return plyio.GaussianPly(d)


def test_floor_hole_shows_as_pink_looking_down():
    eyes = np.array([[0.0, 0.0, 1.4]])
    full = ph.measure(_room(True), eyes, [0, 90, 180, 270], [-60], 64, 1.0, 15.0, log=lambda m: None)
    hole = ph.measure(_room(False), eyes, [0, 90, 180, 270], [-60], 64, 1.0, 15.0, log=lambda m: None)
    assert full["all"]["pink_pct"] < 2.0
    assert hole["all"]["pink_pct"] > 30.0


def test_section_coordinates_match_building():
    """Same values when the PLY is given in section coordinates (inverse of M)."""
    ply = _room(False)
    M = np.eye(4)
    M[:3, :3] = 2.0 * np.eye(3)
    M[:3, 3] = [5, 0, 0]
    # section-coordinate PLY (building = M @ section): positions inverse-transformed, sizes 1/2 too
    d = ply.data.copy()
    d["x"] = d["x"] / 2; d["y"] = d["y"] / 2; d["z"] = d["z"] / 2   # building (x+5) -> section ((x+5)-5)/2
    for i in range(3):
        d[f"scale_{i}"] = d[f"scale_{i}"] - np.log(2.0)
    sec = plyio.GaussianPly(d)
    eyes = np.array([[5.0, 0.0, 1.4]])
    # building-coordinate PLY moved to the same place
    b = ply.data.copy(); b["x"] = b["x"] + 5
    a1 = ph.measure(plyio.GaussianPly(b), eyes, [0, 180], [-60], 48, 1.0, 15.0, log=lambda m: None)
    a2 = ph.measure(sec, eyes, [0, 180], [-60], 48, 1.0, 15.0, M_ply=M, log=lambda m: None)
    assert abs(a1["all"]["pink_pct"] - a2["all"]["pink_pct"]) < 3.0


def test_eye_points_spacing():
    C = np.array([[x, 0, 1.4] for x in np.arange(0, 10, 0.1)])
    E = ph.eye_points(C, 1.5, 100)
    assert 6 <= len(E) <= 8
