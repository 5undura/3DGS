"""Numeric edge cases from the 12-19 review: far-from-origin doors, stray far points, degenerate fits, odd PLYs."""
import math
import time

import numpy as np
import pytest


def _door(center, n=600, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(-1, 1, (n, 3)) * [0.6, 0.05, 1.0]
    p[: n // 2, 1] += 0.3                      # two faces so it is not one plane
    return p + center


@pytest.mark.parametrize("center", [(0, 0, 0), (40, 25, 0), (150, 80, 0)])
def test_door_icp_far_from_origin(center):
    from indoorgs.fillcore.align import icp
    dst = _door(np.array(center, float))
    a = math.radians(1.0)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    c = dst.mean(0)
    src = (dst - c) @ R.T + c + [0.02, 0.02, 0]
    T, info = icp(src, dst)
    assert T is not None, info
    assert info["trans"] < 0.1


def test_seam_mask_ignores_far_point():
    from indoorgs.seams import _dilated_mask
    rng = np.random.default_rng(1)
    ref = rng.uniform(0, 10, (3000, 2))
    X = np.vstack([rng.uniform(0, 10, (2000, 2)), [[2e4, 2e4]]])
    t = time.perf_counter()
    m = _dilated_mask(X, ref, reach=1.0)
    # a grid spanning the far point would take minutes and GBs; the real mask takes ms. Generous for slow CI runners
    assert time.perf_counter() - t < 10
    assert m[:-1].all() and not m[-1]


def test_manhattan_angle_ignores_far_point():
    from indoorgs.placement import manhattan_angle
    rng = np.random.default_rng(2)
    xy = np.vstack([np.c_[rng.uniform(0, 10, 2000), rng.choice([0.0, 4.0], 2000)],
                    np.c_[rng.choice([0.0, 10.0], 2000), rng.uniform(0, 4, 2000)]])
    a = math.radians(20)
    xy = xy @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]).T
    xy = np.vstack([xy, [[1e7, 1e7]]])
    t = time.perf_counter()
    got = manhattan_angle(xy)
    assert time.perf_counter() - t < 10
    assert min(abs(got - 20), abs(got - 20 - 90), abs(got - 20 + 90)) < 1.0


def test_fit_to_priors_refuses_one_spot():
    from indoorgs.colmap.pair_verify import fit_to_priors
    C = np.c_[np.linspace(0, 5, 50), np.zeros(50), np.zeros(50)]
    assert fit_to_priors(C, np.tile([3.0, 2.0, 1.4], (50, 1))) is None
    assert fit_to_priors(np.zeros((50, 3)), np.c_[np.linspace(0, 5, 50), np.zeros((50, 2))]) is None


def test_fit_sim3_refuses_cameras_at_one_spot():
    from indoorgs.colmap.sfm_link import fit_sim3
    Rs = np.tile(np.eye(3), (10, 1, 1))
    with pytest.raises(ValueError):
        fit_sim3(Rs, np.zeros((10, 3)) + 1e-9 * np.arange(10)[:, None], Rs, np.c_[np.arange(10.0), np.zeros((10, 2))])


def test_zero_quaternion_is_identity():
    from indoorgs.plyio import quat_to_mat
    M = quat_to_mat(np.array([[0.0, 0, 0, 0], [2.0, 0, 0, 0]]))
    assert np.isfinite(M).all() and np.allclose(M[0], np.eye(3)) and np.allclose(M[1], np.eye(3))


def test_sh4_refused_before_merge():
    from indoorgs.plyio import PlyError, REQUIRED, common_dtype
    names = list(REQUIRED) + [f"f_rest_{i}" for i in range(72)]
    with pytest.raises(PlyError):
        common_dtype([names])


def test_far_plan_warns(tmp_path):
    import json
    from indoorgs.project import Project
    (tmp_path / "project.yaml").write_text("sections:\n  - name: a\n    video: a.mp4\n", encoding="utf-8")
    p = Project(tmp_path)
    p.plan_json.parent.mkdir(parents=True, exist_ok=True)
    room = {"id": "r1", "floor": [[500000, 4100000], [500010, 4100000], [500010, 4100010], [500000, 4100010]]}
    p.plan_json.write_text(json.dumps({"version": 1, "rooms": [room], "doors": []}), encoding="utf-8")
    assert any("32-bit" in w for w in Project(tmp_path).warnings())
