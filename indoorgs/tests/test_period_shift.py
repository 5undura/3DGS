"""period_shift: blocks registered one corridor period away (experiments/period_shift/RESULTS.md)."""
import numpy as np

from indoorgs.colmap import period_shift as ps


def walk(n=400, step=0.05, seed=0):
    """Down a 15 m corridor and back, small noise; rotations face the walking direction."""
    rng = np.random.default_rng(seed)
    s = np.arange(n) * step
    x = np.where(s < 15, s, 30 - s)
    C = np.c_[x, 0.1 * np.sin(s), np.full(n, 1.4)] + rng.normal(0, 0.003, (n, 3))
    yaw = np.pi * np.clip((s - 14.5) / 1.0, 0, 1)            # turns round over 20 images
    R = np.array([[[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]] for a in yaw])
    return C, R


def test_block_shifted_by_one_period_is_moved_back():
    C, R = walk()
    v = np.array([4.5, 0.02, 0.0])
    bad = C.copy()
    bad[120:260] += v
    r = ps.find_shift(bad, R)
    assert r["found"], r["reason"]
    assert np.allclose(r["shift"], v, atol=0.05)
    assert set(r["moved"]) == set(range(120, 260))
    assert np.abs(r["fixed"] - C).max() < 0.05


def test_alternating_images_at_the_edge():
    """Near the block edge images flip between the two positions (base 976-983 on the real corridor)."""
    C, R = walk(seed=1)
    v = np.array([-4.4, 0.0, 0.0])
    bad = C.copy()
    bad[150:300] += v
    bad[[146, 148]] += v                       # two before the edge already sit in the block
    bad[[151, 153]] -= v                       # two inside are back at the true place
    r = ps.find_shift(bad, R)
    assert r["found"], r["reason"]
    assert np.abs(r["fixed"] - C).max() < 0.05


def test_block_at_the_end_majority_is_the_reference():
    C, R = walk(seed=2)
    v = np.array([4.5, 0, 0])
    bad = C.copy()
    bad[300:] += v                              # one jump only: could be a fold or a gap
    assert not ps.find_shift(bad, R)["found"]
    bad[350:] -= v                              # back again: a block 300..349
    r = ps.find_shift(bad, R)
    assert r["found"] and set(r["moved"]) == set(range(300, 350))


def test_turning_jump_or_unrelated_jumps_are_not_fixed():
    C, R = walk(seed=3)
    bad = C.copy()
    bad[100:200] += [4.5, 0, 0]
    R2 = R.copy()
    R2[100:200] = R2[100:200] @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])   # the block also turned 90 deg
    assert not ps.find_shift(bad, R2)["found"]
    other = C.copy()
    other[100:200] += [4.5, 0, 0]
    other[300:] += [0, 3.0, 0]                  # a second, different jump stays
    r = ps.find_shift(other, R)
    assert not r["found"] and r["residual_jumps"] and r["unexplained"]


def test_clean_walk_has_nothing():
    C, R = walk(seed=4)
    r = ps.find_shift(C, R)
    assert not r["found"] and not r["jumps"] and len(r["moved"]) == 0
