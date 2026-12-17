"""diagnose.find_paired_jumps on synthetic walks: blocks registered one corridor period away
(experiments/period_shift/RESULTS.md). The cloud's separate colmap/period_shift (0a09698) failed on the real runs and
was removed; its cases are kept here against the one implementation."""
import numpy as np

from indoorgs.stages.diagnose import find_paired_jumps

NAMES = [f"f_{i + 1:05d}_{i:06d}.jpg" for i in range(400)]


def walk(n=400, step=0.05, seed=0):
    """Down a 15 m corridor and back, small noise."""
    rng = np.random.default_rng(seed)
    s = np.arange(n) * step
    x = np.where(s < 15, s, 30 - s)
    return np.c_[x, 0.1 * np.sin(s), np.full(n, 1.4)] + rng.normal(0, 0.003, (n, 3))


def max_err(r, C):
    cor = r["corrected"]
    return max(np.linalg.norm(cor[n] - C[i]) for i, n in enumerate(NAMES) if n not in r["unsure"])


def test_block_shifted_by_one_period_is_moved_back():
    C = walk()
    bad = C.copy()
    bad[120:260] += [4.5, 0.02, 0.0]
    r = find_paired_jumps(NAMES, bad)
    assert r["reject"] is None and [(b["first"], b["n"]) for b in r["blocks"]] == [(NAMES[120], 140)]
    assert max_err(r, C) < 0.05


def test_alternating_images_at_the_edge():
    C = walk(seed=1)
    v = np.array([-4.4, 0.0, 0.0])
    bad = C.copy()
    bad[150:300] += v
    bad[[146, 148]] += v
    bad[[151, 153]] -= v
    r = find_paired_jumps(NAMES, bad)
    assert r["reject"] is None and max_err(r, C) < 0.1


def test_one_jump_is_not_a_block_but_jump_and_back_is():
    C = walk(seed=2)
    bad = C.copy()
    bad[300:] += [4.5, 0, 0]
    assert find_paired_jumps(NAMES, bad)["reject"] == "no paired jumps"
    bad[350:] -= [4.5, 0, 0]
    r = find_paired_jumps(NAMES, bad)
    assert r["reject"] is None and [b["n"] for b in r["blocks"]] == [50] and max_err(r, C) < 0.05


def test_unrelated_jump_rejects():
    C = walk(seed=3)
    bad = C.copy()
    bad[100:200] += [4.5, 0, 0]
    bad[300:] += [0, 3.0, 0]
    assert "not a multiple" in find_paired_jumps(NAMES, bad)["reject"]


def test_clean_walk_has_nothing():
    r = find_paired_jumps(NAMES, walk(seed=4))
    assert r["reject"] == "no paired jumps" and not r["blocks"]
