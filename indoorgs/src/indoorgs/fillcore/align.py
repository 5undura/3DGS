"""Fine alignment near doors: point-to-point ICP (rigid, small rotation/translation only). Used by merge."""
from __future__ import annotations

import numpy as np


def kabsch(src, dst) -> np.ndarray:
    """dst ~= R src + t (rigid) 4x4."""
    ms, md = src.mean(0), dst.mean(0)
    H = (src - ms).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = md - R @ ms
    return T


def apply(M, P):
    M = np.asarray(M, float)
    return P @ M[:3, :3].T + M[:3, 3]


def rot_deg(M) -> float:
    R = np.asarray(M)[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# Max pair distance. The old 0.3 paired a door wall's corridor face (seen only by the corridor section) with its room
# face (seen only by the room section) 0.2 m apart, moving aligned sections by the wall thickness (121 of 220 synthetic
# runs worse -> 8 at 0.08, experiments/accuracy/merge_eval.py). Must be < half the wall thickness; 0.1 m walls: see
# RESULTS.md
MAX_CORR = 0.08


def icp(src, dst, max_rot_deg: float = 3.0, max_trans: float = 0.3, max_corr: float = MAX_CORR,
        iters: int = 40, min_gain: float = 0.1, min_inlier: float = 0.3) -> tuple[np.ndarray | None, dict]:
    """4x4 that aligns src to dst (dst ~= T src). If not acceptable, (None, reason).
    - pairs: nearest neighbour, only distance < min(max_corr, 3 x median) (non-overlapping parts are dropped)
    - accept: rotation <= max_rot_deg, translation <= max_trans, median pair distance drops by >= min_gain, pair ratio
      >= min_inlier"""
    from scipy.spatial import cKDTree

    src = np.asarray(src, float); dst = np.asarray(dst, float)
    info: dict = {"n_src": int(len(src)), "n_dst": int(len(dst))}
    if len(src) < 30 or len(dst) < 30:
        info["reason"] = "too few points"
        return None, info
    tree = cKDTree(dst)
    d0 = tree.query(src, distance_upper_bound=max_corr)[0]
    fin0 = np.isfinite(d0)
    if fin0.mean() < min_inlier:
        info["reason"] = f"overlapping point ratio {fin0.mean():.2f} < {min_inlier}"
        return None, info
    med0 = float(np.median(d0[fin0]))
    T = np.eye(4)
    for _ in range(iters):
        cur = apply(T, src)
        d, j = tree.query(cur, distance_upper_bound=max_corr)
        fin = np.isfinite(d)
        if fin.sum() < 30:
            break
        m = fin & (d < max(3 * np.median(d[fin]), 1e-9))
        dT = kabsch(cur[m], dst[j[m]])
        T = dT @ T
        if np.abs(dT[:3, 3]).max() < 1e-6 and rot_deg(dT) < 1e-5:
            break
    d1 = tree.query(apply(T, src), distance_upper_bound=max_corr)[0]
    fin1 = np.isfinite(d1)
    med1 = float(np.median(d1[fin1])) if fin1.any() else np.inf
    # how far the points move, measured at their centre: T[:3, 3] alone is the move of the origin, and a 1 deg turn
    # of a door 40 m from the plan origin reads as ~0.7 m there (review 12-19)
    c = src.mean(0)
    moved = float(np.linalg.norm(apply(T, c[None])[0] - c))
    info.update(median_before=round(med0, 4), median_after=round(med1, 4), inlier=round(float(fin1.mean()), 3),
                rot_deg=round(rot_deg(T), 3), trans=round(moved, 4))
    if rot_deg(T) > max_rot_deg:
        info["reason"] = f"rotation {rot_deg(T):.2f} deg > {max_rot_deg}"
    elif moved > max_trans:
        info["reason"] = f"translation {moved:.3f} > {max_trans}"
    elif fin1.mean() < min_inlier:
        info["reason"] = f"overlapping point ratio after alignment {fin1.mean():.2f} < {min_inlier}"
    elif not med1 < (1 - min_gain) * med0:
        info["reason"] = f"no improvement (median pair distance {med0:.4f} -> {med1:.4f})"
    else:
        return T, info
    return None, info
