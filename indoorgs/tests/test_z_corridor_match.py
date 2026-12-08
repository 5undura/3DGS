import importlib.util
import math
from pathlib import Path

import numpy as np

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
