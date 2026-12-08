import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "mwt", Path(__file__).resolve().parents[1] / "experiments" / "wall_local" / "measure_wall_thickness.py")
mwt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mwt)


def _scene(haze=False, seed=0):
    rng = np.random.default_rng(seed)
    n = 40000
    x = rng.uniform(0, 20, n)
    z = rng.uniform(0.3, 2.2, n)
    y = 3.6 + np.tan(np.radians(0.3)) * x + rng.normal(0, 0.01, n)   # thin wall 60 cm outside, turned 0.3 deg
    X = [np.c_[x, y, z]]
    k = 6000                                                        # pipe in front of the wall
    X.append(np.c_[rng.uniform(0, 20, k), 3.25 + rng.normal(0, 0.02, k), 1.9 + rng.normal(0, 0.02, k)])
    if haze:
        k = 30000
        X.append(np.c_[rng.uniform(0, 20, k), 3.6 + rng.uniform(0.06, 0.9, k), rng.uniform(0.3, 2.2, k)])
    return np.concatenate(X)


def test_thin_wall_off_plan_and_turned_reads_thin():
    walls = [w for w in mwt.walls_of_poly([(0, 0), (20, 0), (20, 3), (0, 3)]) if w[0].endswith("w2")]
    assert np.allclose(walls[0][3], [0, 1])                          # top edge, outward = +y
    r = mwt.measure(_scene(), walls, 0.4, 2.1)["r:w2"]
    m = r["median"]
    assert r["patches"] > 20
    assert 55 < m["offset_cm"] < 72                                 # 60 cm + tilt
    assert m["thick90_cm"] < 5 and m["in5"] > 0.75 and m["behind"] < 0.02


def test_haze_behind_wall_is_reported():
    walls = [w for w in mwt.walls_of_poly([(0, 0), (20, 0), (20, 3), (0, 3)]) if w[0].endswith("w2")]
    # the band reaches 1 m past the plan wall, so most of the haze (up to 1.5 m) is inside it
    m = mwt.measure(_scene(haze=True), walls, 0.4, 2.1, band=1.6)["r:w2"]["median"]
    assert m["behind"] > 0.2 and m["thick90_cm"] < 8                # wall still found as the dense layer
