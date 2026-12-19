"""Merge seams: floor leveling, yaw, seam shift, section split (used by stages/merge.py).

Generalizes, independent of location, the manual corrections a team member made on the 12-01 real-video
corridors 1 and 2 (docs/RESULT_5070_CORRIDOR12.md 3-5, 3-6; experiments/real_corridor12/4_align_corridor1.py,
5_partition_merge.py). What happened then: even after the floor plan wall transform + door ICP, corridor 1 was
rotated 4.9 deg, the seam was off by over 1 m, and the floor tilted 12 cm / 0.4 deg.
Door ICP exceeded its limit (0.3 m) or lacked overlapping points, and with little overlap it skewed height by
12 cm, so it is not trusted. Per-room cropping dropped out-of-room splats that gave the walls their color
(black holes), and two sections owning the same room left blurry overlapping splats.

All coordinates are floor plan (building) coordinates, z up, meters. Points are opaque splat centers (above OPAQUE).

1) Floor leveling level_floor: per 0.5 m cell, the height peak within 'that cell's plan room floor_z ± 0.45 m'
   (>= 40% of the cell's points within ±3 cm) is taken as floor, and a plane is robustly fitted to per-cell
   (height - floor_z) (same as a team member's floor_plane; only cell size and thresholds generalized).
   If the cells form a single line (corridor width < 0.5 m spread), only the lengthwise tilt.
   Corrected only when tilt <= max_tilt and height <= max_dz.
2) Yaw yaw_to_plan: wall-height points (floor + 0.4..1.9 m) are split into 0.5 m cells, 2D PCA per cell ->
   peak of the direction histogram of elongated cells (wall pieces) = the section's dominant wall direction.
   Rotate by the difference to the nearest floor plan room polygon edge direction (length-weighted peaks)
   (<= max_yaw). If two sections both match the floor plan, they match each other. Pivot = center of the
   overlap with already placed sections (seam) (so the seam moves less, same idea as a team member's PIVOT),
   otherwise the section center.
3) Seam shift seam_shift: the horizontal slice of the wall-height points above becomes a 2 cm occupancy image,
   and the parts within max_shift + 0.5 m of already placed sections are 2D cross-correlated (FFT).
   Each dominant wall axis (u, v) is shifted only when its peak is distinct (if only a long corridor overlaps,
   the lengthwise axis is undetermined -> 0). Generalizes a team member's two hand-picked wall lines
   (south wall y, end wall x) to the whole image. Height (z) is set only by 1) (ICP height is not used).
4) Split split_owner: each splat is kept only by 'the section whose camera centers (registered capture positions)
   are horizontally closer' (a team member's method; a team member drew the walked space as boxes by hand -> here
   camera centers). Where the distance difference to the nearest section is within band (seam), the section with
   more viewpoints 'looking at' the spot (within horizontal VIEW_RADIUS, horizontal FOV ±VIEW_HALF_DEG, thinned
   to one per 25 cm x 45 deg cell) takes it (assumption: more views train better; automates a team member giving
   the rectangular seam area to corridor 1, which rendered sharper). On a tie, the closer one.
   bias[section] (m) is added to that section's distance (negative = that section takes more; manual correction).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .fillcore import align

OPAQUE = 0.7             # minimum splat opacity used for fitting (same as a team member's 4_align)
MAX_POINTS = 1_500_000   # max points used for fitting (above this, sampled with a fixed seed)
WALL_Z = (0.4, 1.9)      # wall slice height (above floor, m): excludes floor, ceiling, below furniture
VIEW_RADIUS = 4.0        # split: only cameras within this horizontal distance count as 'viewing cameras' (m)
VIEW_HALF_DEG = 45.0     # split: camera horizontal half-FOV (Osmo Pocket 3 horizontal ~80 deg + margin)
VIEW_K = 48              # split: how many nearest viewpoints to count
VIEW_CELL = 0.25         # split: viewpoint thinning (one per horizontal cell m x 8 headings), less dependent on frame spacing
CHUNK = 1 << 20


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def read_cloud(path, seed: int = 0) -> np.ndarray:
    """Fitting points: opaque (> OPAQUE) splat centers (model coordinates, at most MAX_POINTS)."""
    from . import plyio
    f = plyio.read_fields(path, ["x", "y", "z", "opacity"])
    P = np.stack([f["x"], f["y"], f["z"]], 1)[sigmoid(f["opacity"]) > OPAQUE]
    if len(P) > MAX_POINTS:
        P = P[np.sort(np.random.default_rng(seed).choice(len(P), MAX_POINTS, replace=False))]
    return P


def rot_z(deg: float, pivot) -> np.ndarray:
    th = math.radians(deg)
    M = np.eye(4)
    M[:2, :2] = [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]
    p = np.asarray(pivot, float)[:3] if len(pivot) == 3 else np.r_[np.asarray(pivot, float), 0.0]
    M[:3, 3] = p - M[:3, :3] @ p
    return M


def planar(T: np.ndarray, pivot) -> np.ndarray:
    """Keep only yaw and horizontal translation of rigid T (drop tilt/height). Sends pivot where T sends it horizontally."""
    T = np.asarray(T, float)
    yaw = math.degrees(math.atan2(T[1, 0] - T[0, 1], T[0, 0] + T[1, 1]))
    c = np.asarray(pivot, float)
    M = rot_z(yaw, c)
    M[:2, 3] += (align.apply(T, c[None])[0] - align.apply(M, c[None])[0])[:2]
    return M


# ---------------- 1) floor leveling ----------------
def _room_floor_z(plan, X: np.ndarray) -> np.ndarray:
    """floor_z of the plan room at each horizontal position (nan outside rooms)."""
    from .walls.planes import in_polygon
    z = np.full(len(X), np.nan)
    for r in plan.rooms:
        m = np.isnan(z)
        if not m.any():
            break
        inside = np.zeros(len(X), bool)
        inside[m] = in_polygon(X[m, 0], X[m, 1], r.floor, 0.0)
        z[inside] = r.floor_z
    return z


def floor_cells(P: np.ndarray, plan, cell: float = 0.5, win: float = 0.45, band: float = 0.03,
                min_pts: int = 40, min_frac: float = 0.4) -> np.ndarray:
    """(K, 4) cell center x, y, floor height - room floor_z, that floor_z. Only cells with a distinct floor peak."""
    if not len(P):
        return np.zeros((0, 4))
    key = np.floor(P[:, :2] / cell).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    tz = _room_floor_z(plan, (uk + 0.5) * cell)
    rz = P[:, 2] - tz[inv]
    m = np.isfinite(rz) & (np.abs(rz) < win)
    order = np.argsort(inv[m], kind="stable")
    ids, r = inv[m][order], rz[m][order]
    cuts = np.flatnonzero(np.diff(ids)) + 1
    out = []
    for g, rr in zip(np.split(ids, cuts), np.split(r, cuts)):
        if len(rr) < min_pts:
            continue
        h, e = np.histogram(rr, bins=np.arange(-win, win + 1e-9, 0.01))
        h = np.convolve(h, np.ones(3), "same")
        pk = e[np.argmax(h)] + 0.005
        near = np.abs(rr - pk) < band
        if near.sum() < max(min_pts * 0.5, min_frac * len(rr)):
            continue
        c = (uk[g[0]] + 0.5) * cell
        out.append((c[0], c[1], float(np.median(rr[near])), tz[g[0]]))
    return np.array(out).reshape(-1, 4)


def level_floor(P: np.ndarray, plan, max_tilt: float = 3.0, max_dz: float = 0.3) -> tuple[np.ndarray, dict]:
    """4x4 sending the floor of P (plan coordinates) to the level plane at plan floor_z (identity if untrusted). Record dict."""
    C = floor_cells(P, plan)
    rec = {"cells": int(len(C))}
    if len(C) < 6:
        return np.eye(4), {**rec, "applied": False, "reason": "too few floor cells (< 6)"}
    xy = C[:, :2]
    mu = xy.mean(0)
    U, S, Vt = np.linalg.svd(xy - mu, full_matrices=False)
    sd = S / math.sqrt(len(C))
    if sd[0] < 0.75:
        return np.eye(4), {**rec, "applied": False, "reason": f"floor cells too clustered (spread {sd[0]:.2f} m)"}
    oneline = sd[1] < 0.25
    uv = (xy - mu) @ Vt.T
    A = np.c_[uv[:, :1], np.ones(len(C))] if oneline else np.c_[uv, np.ones(len(C))]
    Z = C[:, 2]
    w = np.ones(len(C), bool)
    for _ in range(8):
        coef = np.linalg.lstsq(A[w], Z[w], rcond=None)[0]
        res = np.abs(A @ coef - Z)
        w2 = res < max(2.5 * float(np.median(res)), 0.015)
        if w2.sum() < 6 or (w2 == w).all():
            break
        w = w2
    g = np.r_[coef[0], 0.0 if oneline else coef[1]]          # (u, v) slope
    a, b = Vt.T @ g                                          # x, y slope
    c0 = float(coef[-1])                                     # height difference at mu
    tilt = math.degrees(math.atan(math.hypot(a, b)))
    rms = float(np.sqrt(np.mean(res[w] ** 2)))
    rec.update(tilt_deg=round(tilt, 3), dz_m=round(-c0, 4), inliers=int(w.sum()), rms_m=round(rms, 4),
               one_line=bool(oneline))
    if tilt > max_tilt or abs(c0) > max_dz:
        return np.eye(4), {**rec, "applied": False, "reason": f"over limit (tilt <= {max_tilt} deg, dz <= {max_dz} m)"}
    if tilt < 0.05 and abs(c0) < 0.005:
        return np.eye(4), {**rec, "applied": False, "reason": "already level (within 0.05 deg / 5 mm)"}
    n = np.array([-a, -b, 1.0])
    n /= np.linalg.norm(n)
    v = np.cross(n, [0.0, 0.0, 1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    RL = np.eye(3) + K + K @ K / (1 + n[2])
    t0 = float(np.median(C[:, 3]))
    p0 = np.array([mu[0], mu[1], t0 + c0])
    L = np.eye(4)
    L[:3, :3] = RL
    L[:3, 3] = np.array([mu[0], mu[1], t0]) - RL @ p0
    return L, {**rec, "applied": True}


def wall_band(P: np.ndarray, plan) -> np.ndarray:
    """Horizontal positions (K, 2) of wall-height points (local floor_z + WALL_Z). Outside rooms floor_z = 0."""
    if not len(P):
        return np.zeros((0, 2))
    fz = _room_floor_z(plan, P[:, :2]) if plan is not None else np.zeros(len(P))
    fz = np.where(np.isfinite(fz), fz, 0.0)
    h = P[:, 2] - fz
    return P[(h > WALL_Z[0]) & (h < WALL_Z[1]), :2]


# ---------------- 2) yaw ----------------
def wall_angle(Q: np.ndarray, cell: float = 0.5, min_pts: int = 40, lin: float = 6.0) -> tuple[float | None, dict]:
    """Dominant wall direction (deg, 0..180) of wall slice points Q (K, 2). None if undetermined."""
    if len(Q) < 200:
        return None, {"reason": "too few wall points"}
    key = np.floor(Q / cell).astype(np.int64)
    uk, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    ok = cnt >= min_pts
    if ok.sum() < 10:
        return None, {"reason": "too few wall cells"}
    n = np.bincount(inv, minlength=len(uk)).astype(float)
    mx = np.bincount(inv, Q[:, 0], len(uk)) / n
    my = np.bincount(inv, Q[:, 1], len(uk)) / n
    dx, dy = Q[:, 0] - mx[inv], Q[:, 1] - my[inv]
    sxx = np.bincount(inv, dx * dx, len(uk)) / n
    syy = np.bincount(inv, dy * dy, len(uk)) / n
    sxy = np.bincount(inv, dx * dy, len(uk)) / n
    tr, det = sxx + syy, sxx * syy - sxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-12)
    good = ok & (l1 / l2 > lin)
    if good.sum() < 10:
        return None, {"reason": "too few elongated wall cells", "linear_cells": int(good.sum())}
    ang = np.degrees(0.5 * np.arctan2(2 * sxy[good], sxx[good] - syy[good])) % 180.0
    wgt = cnt[good].astype(float)
    a = _peak_angle(ang, wgt, 180.0)
    d = (ang - a + 90) % 180 - 90
    share = float(wgt[np.abs(d) < 2].sum() / wgt.sum())
    if share < 0.15:
        return None, {"reason": f"no distinct wall direction (peak share {share:.2f})", "linear_cells": int(good.sum())}
    return a, {"linear_cells": int(good.sum()), "share": round(share, 3)}


def _peak_angle(ang: np.ndarray, w: np.ndarray, period: float, bin_deg: float = 0.1) -> float:
    nb = int(round(period / bin_deg))
    h = np.bincount((np.floor(ang / bin_deg).astype(int)) % nb, w, nb)
    k = np.exp(-0.5 * (np.arange(-15, 16) / 5.0) ** 2)            # sigma 0.5 deg
    hs = np.real(np.fft.ifft(np.fft.fft(h) * np.fft.fft(np.r_[k[15:], np.zeros(nb - 31), k[:15]])))
    pk = (np.argmax(hs) + 0.5) * bin_deg
    d = (ang - pk + period / 2) % period - period / 2
    m = np.abs(d) < 1.0
    return float((pk + np.average(d[m], weights=w[m])) % period) if m.any() else float(pk)


def plan_angles(plan, min_share: float = 0.1) -> list[float]:
    """Peaks of floor plan room polygon edge directions (deg, 0..180) above min_share of total length."""
    A, W = [], []
    for r in plan.rooms:
        P = np.asarray(r.floor, float)
        D = np.roll(P, -1, 0) - P
        L = np.hypot(D[:, 0], D[:, 1])
        A += list(np.degrees(np.arctan2(D[:, 1], D[:, 0])) % 180.0)
        W += list(L)
    A, W = np.asarray(A), np.asarray(W)
    if not len(A) or W.sum() <= 0:
        return []
    out = []
    left = np.ones(len(A), bool)
    while left.any():
        a = _peak_angle(A[left], W[left], 180.0)
        d = np.abs((A - a + 90) % 180 - 90)
        grp = left & (d < 1.0)
        if W[grp].sum() < min_share * W.sum():
            break
        out.append(round(a, 3))
        left &= ~grp
    return out


def yaw_to_plan(Q: np.ndarray, plan, max_yaw: float = 8.0) -> tuple[float, dict]:
    """Yaw (deg, CCW +) aligning wall slice points Q to the floor plan wall directions. 0 if untrusted."""
    a, info = wall_angle(Q)
    if a is None:
        return 0.0, {"applied": False, **info}
    targets = plan_angles(plan)
    if not targets:
        return 0.0, {"applied": False, "reason": "no floor plan wall direction", "wall_deg": round(a, 3)}
    diffs = [((t - a + 90) % 180 - 90) for t in targets]
    yaw = min(diffs, key=abs)
    rec = {"wall_deg": round(a, 3), "plan_deg": targets, "yaw_deg": round(yaw, 3), **info}
    if abs(yaw) > max_yaw:
        return 0.0, {**rec, "applied": False, "reason": f"over limit (<= {max_yaw} deg)"}
    if abs(yaw) < 0.1:
        return 0.0, {**rec, "applied": False, "reason": "within 0.1 deg (unchanged)"}
    return float(yaw), {**rec, "applied": True}


# ---------------- 3) seam shift ----------------
def _dilated_mask(X: np.ndarray, ref: np.ndarray, reach: float, cell: float = 0.5) -> np.ndarray:
    """Points of X within reach of ref point cells (generously, in cell units)."""
    from scipy import ndimage
    if not len(X) or not len(ref):
        return np.zeros(len(X), bool)
    # grid over ref's box only: X points outside it cannot be within reach (review 12-19: one stray splat km away
    # made the grid take minutes and GBs)
    lo = ref.min(0) - reach - cell
    hi = ref.max(0) + reach + cell
    shape = np.ceil((hi - lo) / cell).astype(int) + 1
    g = np.zeros(shape, bool)
    k = np.floor((ref - lo) / cell).astype(int)
    g[k[:, 0], k[:, 1]] = True
    r = int(math.ceil(reach / cell))
    g = ndimage.binary_dilation(g, np.ones((2 * r + 1, 2 * r + 1), bool))
    out = np.zeros(len(X), bool)
    inside = np.all((X >= lo) & (X < hi), axis=1)
    k = np.floor((X[inside] - lo) / cell).astype(int)
    k = np.minimum(k, np.array(shape) - 1)
    out[inside] = g[k[:, 0], k[:, 1]]
    return out


def seam_shift(A: np.ndarray, B: np.ndarray, axis_deg: float, max_shift: float = 2.5, res: float = 0.02,
               min_ratio: float = 1.15, min_pts: int = 500) -> tuple[np.ndarray, dict]:
    """Horizontal shift (2,) aligning wall slice A (section to move) to B (already placed sections).
    Per axis (axis_deg and its normal), only when the correlation peak is distinct
    (peak / max beyond 0.2 m >= min_ratio). Untrusted axes are 0."""
    from scipy import ndimage, signal
    reach = max_shift + 0.5
    Az = A[_dilated_mask(A, B, reach)]
    Bz = B[_dilated_mask(B, A, reach)]
    rec = {"points": [int(len(Az)), int(len(Bz))]}
    if len(Az) < min_pts or len(Bz) < min_pts:
        return np.zeros(2), {**rec, "applied": False, "reason": "too few wall points in the overlap"}
    th = math.radians(axis_deg)
    Rt = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])   # world -> (u, v)
    Au, Bu = Az @ Rt.T, Bz @ Rt.T
    lo = np.minimum(Au.min(0), Bu.min(0)) - 0.1
    hi = np.maximum(Au.max(0), Bu.max(0)) + 0.1
    while np.prod(np.ceil((hi - lo) / res)) > 9e6:            # image too large -> enlarge cells
        res *= 1.5
    shape = np.ceil((hi - lo) / res).astype(int) + 1

    def img(X):
        g = np.zeros(shape)
        k = np.floor((X - lo) / res).astype(int)
        g[k[:, 0], k[:, 1]] = 1.0
        return ndimage.gaussian_filter(g, max(0.03 / res, 1.0))

    IA, IB = img(Au), img(Bu)
    C = signal.fftconvolve(IB, IA[::-1, ::-1], mode="full")    # C[k] = Σ IB(x) IA(x - s), s = k - (shape - 1)
    off = shape - 1
    mu, mv = (min(int(math.ceil(max_shift / res)), int(o)) for o in off)
    sub = C[off[0] - mu: off[0] + mu + 1, off[1] - mv: off[1] + mv + 1]
    Su, Sv = np.arange(-mu, mu + 1) * res, np.arange(-mv, mv + 1) * res
    i, j = np.unravel_index(np.argmax(sub), sub.shape)
    peak, zero = float(sub[i, j]), float(sub[mu, mv])

    def refine(p, k):
        if 0 < k < len(p) - 1:
            a, b, c = p[k - 1], p[k], p[k + 1]
            den = a - 2 * b + c
            return float(0.5 * (a - c) / den) if den < 0 else 0.0
        return 0.0

    def ratio(p, S, k):
        far = np.abs(S - S[k]) >= 0.2
        return float(p[k] / max(p[far].max(), 1e-12)) if far.any() else 1.0

    pu, pv = sub[:, j], sub[i, :]
    su = (Su[i] + refine(pu, i) * res)
    sv = (Sv[j] + refine(pv, j) * res)
    ru, rv = ratio(pu, Su, i), ratio(pv, Sv, j)
    edge_u, edge_v = i in (0, len(Su) - 1) and mu > 0, j in (0, len(Sv) - 1) and mv > 0   # search edge = maybe beyond limit
    ok_u, ok_v = ru >= min_ratio and not edge_u, rv >= min_ratio and not edge_v
    d_uv = np.array([su if ok_u else 0.0, sv if ok_v else 0.0])
    d = Rt.T @ d_uv
    rec.update(axis_deg=round(axis_deg, 3), shift_uv=[round(su, 3), round(sv, 3)], ratio_uv=[round(ru, 3), round(rv, 3)],
               at_limit_uv=[bool(edge_u), bool(edge_v)],
               used_uv=[bool(ok_u), bool(ok_v)], gain=round(peak / max(zero, 1e-12), 3), res_m=round(res, 4))
    if not (ok_u or ok_v):
        return np.zeros(2), {**rec, "applied": False, "reason": "correlation peak not distinct"}
    rec["near_5cm"] = [near_frac(Az, Bz), near_frac(Az + d, Bz)]     # (synthetic: right 0.89, wrong match on one wall 0.75)
    if np.hypot(*d) < 0.02:
        return np.zeros(2), {**rec, "applied": False, "reason": "within 2 cm (unchanged)"}
    # If wall points overlapping within 5 cm do not increase after shifting, the match is wrong
    # (12-03 scan 5 corridor 2: moved 1.98 m, 0.169 -> 0.096)
    if rec["near_5cm"][1] <= rec["near_5cm"][0]:
        return np.zeros(2), {**rec, "applied": False,
                             "reason": f"shift reduces overlap within 5 cm ({rec['near_5cm'][0]} -> {rec['near_5cm'][1]})"}
    return d, {**rec, "applied": True, "shift_m": [round(float(d[0]), 3), round(float(d[1]), 3)]}


def near_frac(A: np.ndarray, B: np.ndarray, tol: float = 0.05, max_n: int = 200_000) -> float:
    """Of the points of A within 0.5 m of B, the fraction with a B point within tol (how well walls coincide)."""
    from scipy.spatial import cKDTree
    if not len(A) or not len(B):
        return 0.0
    rng = np.random.default_rng(0)
    A = A[rng.choice(len(A), max_n, replace=False)] if len(A) > max_n else A
    B = B[rng.choice(len(B), max_n, replace=False)] if len(B) > max_n else B
    d = cKDTree(B).query(A, distance_upper_bound=0.5)[0]
    m = np.isfinite(d)
    return round(float(np.mean(d[m] < tol)), 3) if m.any() else 0.0


# ---------------- 4) split ----------------
def section_cameras(paths) -> tuple[np.ndarray, np.ndarray] | None:
    """(camera centers (N,3), forward directions (N,3)) of the section registration model (data_clean, else data),
    model coordinates. None if no model."""
    from .colmap import model as cmodel
    for src in (paths.data_clean, paths.data):
        try:
            d, ext = cmodel.find_model(src / "sparse" / "0")
        except FileNotFoundError:
            continue
        imgs = cmodel._read_images_bin(d / "images.bin") if ext == "bin" else cmodel.read_model(d).images
        if not imgs:
            return None
        R = np.array([im.R for im in imgs.values()])
        C = np.array([im.center for im in imgs.values()])
        return C, R[:, 2, :]                                    # world dir of camera +z (forward) = 3rd row of R
    return None


def section_half_fov(paths) -> float | None:
    """Horizontal half field of view (degrees, + 5 margin, within 20-85) of the section's cameras, median over the
    cameras of its registration model (data_clean, else data); None if unknown (no model, fisheye model)."""
    from .colmap import model as cmodel
    from .colmap.pair_verify import camera_to_cv
    for src in (getattr(paths, "data_clean", None), getattr(paths, "data", None)):
        if src is None:
            continue
        try:
            d, ext = cmodel.find_model(Path(src) / "sparse" / "0")
        except FileNotFoundError:
            continue
        try:
            cams = cmodel._read_cameras_bin(d / "cameras.bin") if ext == "bin" else cmodel.read_model(d).cameras
            half = [math.degrees(math.atan(c.width / 2 / camera_to_cv(c)[0][0, 0])) for c in cams.values()]
        except (ValueError, OSError, ZeroDivisionError, KeyError):
            return None
        return float(min(85.0, max(20.0, float(np.median(half)) + 5.0))) if half else None
    return None


def place_cameras(cams, M) -> tuple[np.ndarray, np.ndarray]:
    C, F = cams
    M = np.asarray(M, float)
    F2 = F @ M[:3, :3].T
    F2 /= np.maximum(np.linalg.norm(F2, axis=1, keepdims=True), 1e-12)
    return align.apply(M, C), F2


def thin_views(C: np.ndarray, F: np.ndarray, cell: float = VIEW_CELL) -> tuple[np.ndarray, np.ndarray]:
    """Viewpoint thinning: one per horizontal cell x 45 deg heading bin (video frames are a few cm apart,
    so dozens of nearby ones sit in one spot)."""
    h = np.floor((np.degrees(np.arctan2(F[:, 1], F[:, 0])) % 360) / 45).astype(np.int64)
    k = np.c_[np.floor(C[:, :2] / cell).astype(np.int64), h]
    _, first = np.unique(k, axis=0, return_index=True)
    first = np.sort(first)
    return C[first], F[first]


def split_owner(P: np.ndarray, cams: list, band: float = 0.5, bias: list[float] | None = None,
                half_deg: list | None = None) -> tuple[np.ndarray, dict]:
    """Owner section index of each point of P (N, 3). cams[i] = (centers, forward) in plan coordinates, or None
    (that section cannot own). All -1 if no section has cameras. half_deg[i]: that section's horizontal half field of
    view for counting viewing cameras (None = VIEW_HALF_DEG, the Osmo Pocket 3 value).
    Record: number of seam points (2+ candidates within band) decided by viewing camera count."""
    from scipy.spatial import cKDTree
    idx = [i for i, c in enumerate(cams) if c is not None and len(c[0])]
    owner = np.full(len(P), -1, np.int32)
    rec = {"band_m": band, "seam_points": 0, "seam_by_views": 0}
    if not idx or not len(P):
        return owner, rec
    bias = list(bias) if bias is not None else [0.0] * len(cams)
    trees = {i: cKDTree(cams[i][0][:, :2]) for i in idx}
    views = {i: thin_views(*cams[i]) for i in idx}
    vtrees = {i: cKDTree(views[i][0][:, :2]) for i in idx}
    fwd = {}
    for i in idx:
        F = views[i][1][:, :2]
        fwd[i] = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
    hd = list(half_deg) if half_deg is not None else [None] * len(cams)
    cos_lim = {i: math.cos(math.radians(hd[i] if hd[i] else VIEW_HALF_DEG)) for i in idx}
    for s in range(0, len(P), CHUNK):
        X = P[s:s + CHUNK, :2]
        D = np.stack([trees[i].query(X, k=1)[0] + bias[i] for i in idx], 1)
        dmin = D.min(1)
        cand = D <= dmin[:, None] + band
        best = np.argmin(D, 1)
        ties = np.flatnonzero(cand.sum(1) > 1)
        for t0 in range(0, len(ties), 100_000):            # memory: rows x VIEW_K array
            tie = ties[t0:t0 + 100_000]
            V = np.full((len(tie), len(idx)), -1, np.int64)
            for a, i in enumerate(idx):
                rows = tie[cand[tie, a]]
                if not len(rows):
                    continue
                kk = min(VIEW_K, len(views[i][0]))
                dd, nn = vtrees[i].query(X[rows], k=kk, distance_upper_bound=VIEW_RADIUS)
                dd, nn = dd.reshape(len(rows), kk), nn.reshape(len(rows), kk)
                valid = np.isfinite(dd) & (dd > 0.05)
                nn_c = np.where(valid, nn, 0)
                Cc = views[i][0][:, :2][nn_c]                      # (R, k, 2)
                v = X[rows][:, None, :] - Cc
                v /= np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-9)
                see = valid & ((v * fwd[i][nn_c]).sum(2) >= cos_lim[i])
                V[np.searchsorted(tie, rows), a] = see.sum(1)
            # more viewing cameras wins; on a tie, the closer one
            key = V * 1e6 - D[tie]
            key[V < 0] = -np.inf
            win = np.argmax(key, 1)
            rec["seam_by_views"] += int(np.sum(win != best[tie]))
            best[tie] = win
            rec["seam_points"] += len(tie)
        owner[s:s + CHUNK] = np.asarray(idx)[best]
    return owner, rec
