"""Plan-free wall/floor/ceiling detection from a COLMAP model in any unit/orientation (walls.detect: auto).

Without a floor plan there are no plan planes to refit, so this finds Manhattan-ish planes from registered points.

Frame
  frame_matrix(model): model coords -> 'detection frame' F = Rz(-yaw) @ auto_place.section_frame: z up
  (pair_verify.level_rotation from gimbal camera axes), metric from camera height above the floor
  (scale_cue.measure_floor_any_unit, register.route_free_camera_height), floor at z = 0, walls along x / y. This frame
  plays the role of plan coords (metres, z up), so refine/seed/see-through thresholds keep their meaning. No floor
  found = no reliable unit -> nothing is detected (prefer missing to inventing).

Walls (vertical planes)
  1. Wall candidate points: track >= min_track, between floor and ceiling, within MAX_R of a camera. Local PCA normal
     (k neighbours); planar, near-horizontal normals only.
  2. Dominant yaw: histogram of normal yaw mod 90 deg; peak must hold >= axis_min_frac of the normals. None -> no walls.
  3. Per axis and per observer side (sign of camera - point along the axis, from each point's track, so n points
     toward the cameras that saw it): greedy peaks of the point histogram along the axis (bin 2 cm); inliers +-tol.
     Each peak is split along the wall where inliers leave a gap > max_gap; a segment is kept if it has >= min_points,
     length >= min_len, vertical spread >= min_height_frac of the room height and reaches the upper part of the wall
     (furniture rarely does). Rejected: its points observed from behind ("seen from behind"), a farther parallel wall
     on the same side overlapping it within front_max ("object in front of wall"), or a nearer one more than
     front_max in front ("behind wall", rooms seen through doors). Points off the two axes are ignored
     (non-Manhattan walls are skipped).
  4. Door openings: gaps >= hole_min along a kept wall with points seen behind it become full-height holes.
  5. Wall ends snap to a perpendicular kept wall within snap_end.
Floor / ceiling
  Floor z from measure_floor; the frame is then rescaled so the median camera height above it is the assumed one.
  Ceiling: _ceiling (absolute-height peak, >= ceil_min_cam x camera height, covering >= ceil_min_area of the floor). Extent: 0.25 m grid of floor/ceiling inliers + camera
  footprint, closed and hole-filled, cleared behind kept walls, keeping components with cameras. Stored as the bounding
  rectangle plus holes for empty cells (polygon=None: Plane.polygon assumes plan xy, which model coords are not).

Public API
  frame_matrix(model, cam_height)             -> (4x4 model -> frame, record)
  detect_planes(model, cam_height=1.4, opts)  -> (planes in model coords, report). report["frame_4x4"] maps model ->
    frame; report["frame_planes"] are the same planes in the frame (metric).
  transform_model(model, M)                   copy of a cmodel.Model moved by similarity M (cameras + points)
  to_frame(planes, M) / invert(M)
Ids: "auto:w<k>", "auto:floor", "auto:ceiling"; room "auto".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..colmap import model as cmodel
from .planes import CEILING, FLOOR, WALL, Plane

ROOM = "auto"
MAX_R = 8.0          # m, points farther than this from every camera are ignored
GRID = 0.25          # m, floor/ceiling footprint cell and wall occupancy bin
DOOR_SCAN = 1.9      # m, door gaps are looked for below this height


@dataclass
class DetectOpts:
    min_track: int = 3
    bin: float = 0.02               # m, histogram bin along a wall axis
    tol: float = 0.04               # m, inlier band around a peak
    k: int = 12                     # neighbours for local normals
    max_normals: int = 300_000      # subsample above this
    planarity: float = 0.15         # smallest / middle eigenvalue
    horiz_deg: float = 15.0         # normal within this of horizontal = wall point
    axis_tol_deg: float = 12.0      # normal within this of the axis
    axis_min_frac: float = 0.3      # dominant yaw must hold this fraction of wall normals
    min_points: int = 60
    min_len: float = 1.0            # m
    # spread / top use every point in the wall's +-tol band (not only normal-filtered ones); H = floor to found ceiling,
    # else p95 height of the wall-height points (P10, RESULT_DETECT: 0.5 / 0.6 / 1.9 m dropped real white walls)
    min_height_frac: float = 0.3    # vertical spread / H
    top_frac: float = 0.5           # band must reach this fraction of H
    top_cam: float = 1.3            # and this x median camera height, capped at 0.8 H under a found ceiling (1.15 let
                                    # a 1.8 m wardrobe through with no ceiling; PC compares 1.15, queue 10 A3)
    ceil_min_cam: float = 1.4       # ceiling peak at least this x median camera height above the floor
    ceil_min_area: float = 0.3      # and covering this fraction of the floor's 0.25 m cells
    max_gap: float = 1.5            # m, split a wall at longer gaps
    hole_min: float = 0.6           # m, door gap
    hole_behind: float = 0.3        # m behind the wall counts as 'seen through'
    hole_min_pts: int = 5
    front_max: float = 1.5          # m
    snap_end: float = 0.6           # m
    max_behind_obs: float = 0.1     # observations of the wall's points from cameras behind it
    floor_band: float = 0.05        # m


# ---------------------------------------------------------------- frame helpers
CEIL_CAM_RATIO = (1.45, 2.4)    # ceiling height / camera height outside this -> scale warning (P10-5)


def invert(M: np.ndarray) -> np.ndarray:
    A = M[:3, :3]
    s2 = float(np.cbrt(np.linalg.det(A))) ** 2
    Ai = A.T / s2
    out = np.eye(4)
    out[:3, :3] = Ai
    out[:3, 3] = -Ai @ M[:3, 3]
    return out


def apply(M: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.asarray(X, float).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def to_frame(planes: list[Plane], M: np.ndarray) -> list[Plane]:
    from .plan_align import apply_to_plane
    return [apply_to_plane(M, q) for q in planes]


def transform_model(m: cmodel.Model, M: np.ndarray) -> cmodel.Model:
    """Copy of the model moved by similarity M: camera poses and point xyz (tracks, cameras unchanged)."""
    from ..plyio import mat_to_quat
    A = M[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    R = A / s
    images = {}
    for k, im in m.images.items():
        Rn = im.R @ R.T
        Cn = A @ im.center + M[:3, 3]
        q = mat_to_quat(Rn[None])[0]
        images[k] = cmodel.Image(im.id, q, -Rn @ Cn, im.camera_id, im.name, im.xy, im.pid)
    points = {k: cmodel.Point3D(p.id, A @ p.xyz + M[:3, 3], p.rgb, p.error, p.track) for k, p in m.points.items()}
    return cmodel.Model(m.cameras, images, points, None, None)


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def level_frame(m: cmodel.Model, cam_height: float) -> tuple[np.ndarray, dict]:
    from ..colmap.auto_place import section_frame
    return section_frame(m, cam_height)


# ---------------------------------------------------------------- normals / yaw
def _track_pairs(pts: list, row: dict) -> tuple[np.ndarray, np.ndarray]:
    """(point index, camera row) for every track entry of pts whose image is in row."""
    pi, ci = [], []
    for k, p in enumerate(pts):
        for i in p.track[:, 0]:
            r = row.get(int(i))
            if r is not None:
                pi.append(k)
                ci.append(r)
    return np.array(pi, int), np.array(ci, int)


def _view_dirs(X: np.ndarray, pi: np.ndarray, ci: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Mean unit direction from each point to the cameras that saw it (0 if none)."""
    D = C[ci] - X[pi]
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    acc = np.zeros_like(X)
    np.add.at(acc, pi, D)
    return acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)


def _normals(P: np.ndarray, k: int, view: np.ndarray | None = None, voxel: float = 0.05,
             view_w: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Local PCA normals and planarity (smallest / middle eigenvalue) per point. Computed on voxel centroids (voxel m)
    so dense, noisy clusters still see a neighbourhood wider than the noise. With view (directions to observers),
    neighbours are searched in [xyz, view_w * view] so the two faces of a thin partition do not mix."""
    from scipy.spatial import cKDTree
    key = np.floor(P / voxel).astype(np.int64)
    if view is not None:
        key = np.c_[key, np.round(view).astype(np.int64)]
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    feat = P if view is None else np.c_[P, view_w * view]
    Fc = np.zeros((len(cnt), feat.shape[1]))
    np.add.at(Fc, inv, feat)
    Fc /= cnt[:, None]
    k = min(k, len(Fc))
    _, nb = cKDTree(Fc).query(Fc, k)
    Vc = Fc[:, :3]
    Q = Vc[nb] - Vc[nb].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", Q, Q) / k
    w, v = np.linalg.eigh(cov)
    return v[:, :, 0][inv], (w[:, 0] / np.maximum(w[:, 1], 1e-12))[inv]


def dominant_yaw(nrm: np.ndarray, frac_min: float, win_deg: float = 6.0) -> tuple[float | None, dict]:
    """Yaw (rad) of the dominant wall axis pair from horizontal normals, folded mod 90 deg."""
    if len(nrm) < 20:
        return None, {"reason": "too few wall normals", "n": int(len(nrm))}
    th = np.arctan2(nrm[:, 1], nrm[:, 0])
    deg = np.degrees(th) % 90.0
    h, _ = np.histogram(deg, 90, (0, 90))
    hs = np.convolve(np.r_[h[-3:], h, h[:3]], np.ones(7), "valid")       # circular smoothing
    peak = (int(np.argmax(hs)) + 0.5) % 90
    d = (deg - peak + 45) % 90 - 45
    near = np.abs(d) < win_deg
    frac = float(near.mean())
    rec = {"n": int(len(nrm)), "support_frac": round(frac, 3)}
    if frac < frac_min:
        return None, {**rec, "reason": f"no dominant wall direction ({frac:.0%} of normals near the best axis)"}
    z = np.exp(4j * th[near]).mean()                                     # circular mean of 4*theta
    yaw = float(np.angle(z) / 4)
    rec["yaw_deg"] = round(math.degrees(yaw), 3)
    return yaw, rec


# ---------------------------------------------------------------- walls
def _runs(occ: np.ndarray, max_gap_cells: int) -> list[tuple[int, int]]:
    """[start, end) index runs of True, bridging gaps up to max_gap_cells."""
    idx = np.flatnonzero(occ)
    if not len(idx):
        return []
    out, s, e = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - e - 1 > max_gap_cells:
            out.append((s, e + 1))
            s = i
        e = i
    out.append((s, e + 1))
    return out


def _peaks(x: np.ndarray, binw: float, tol: float, min_points: int, nms: float = 0.2,
           along: np.ndarray | None = None, cell: float = 0.25, gap: float = 1.0):
    """Greedy histogram peaks: yields (center, inlier mask) from strongest down. Inlier band = 2.5 x robust spread,
    clipped to [tol, 3 tol] (noisy SfM walls); everything within nms of a peak is then consumed, so the noise tails
    of a dense wall (or a poster/recess a few cm off it) do not become parallel walls. With `along` (the in-wall
    coordinate), only points within `gap` of the peak's own stretch are consumed (P10-6): a wall that steps back
    10-20 cm further along the corridor is still found."""
    alive = np.ones(len(x), bool)
    if not len(x):
        return
    lo, hi = float(x.min()) - binw, float(x.max()) + binw
    edges = np.arange(lo, hi + binw, binw)
    kern = np.array([1, 2, 3, 2, 1], float)
    for _ in range(64):
        h, _ = np.histogram(x[alive], edges)
        hs = np.convolve(h, kern / kern.sum(), "same")
        i = int(np.argmax(hs))
        c0 = (edges[i] + edges[i + 1]) / 2
        m = alive & (np.abs(x - c0) < tol)
        if m.sum() < min_points:
            return
        c = float(np.median(x[m]))
        near = x[alive & (np.abs(x - c) < 3 * tol)]
        sig = 1.4826 * float(np.median(np.abs(near - c)))
        m = alive & (np.abs(x - c) < min(max(2.5 * sig, tol), 3 * tol))
        band = np.abs(x - c) < max(nms, 3 * tol)
        if along is not None and m.any():
            occ = np.unique(np.floor(along[m] / cell).astype(int))
            k = int(math.ceil(gap / cell))
            near_cells = np.unique((occ[:, None] + np.arange(-k, k + 1)[None, :]).ravel())
            band &= np.isin(np.floor(along / cell).astype(int), near_cells)
        alive &= ~(band | m)
        yield c, m


def _observer_side(X: np.ndarray, pi: np.ndarray, ci: np.ndarray, C: np.ndarray, axis: int) -> np.ndarray:
    """Per point: +1 if its observers (track pairs point pi / camera ci) sit at a larger coordinate along axis, -1
    smaller, 0 mixed/unknown."""
    sgn = np.sign(C[ci, axis] - X[pi, axis])
    tot = np.bincount(pi, sgn, len(X))
    cnt = np.maximum(np.bincount(pi, None, len(X)), 1)
    out = tot / cnt
    return np.where(out > 0.3, 1, np.where(out < -0.3, -1, 0))


def _wall_plane(axis: int, side: int, c: float, b0: float, b1: float, z0: float, h: float, pid: str) -> Plane:
    n = np.zeros(3)
    n[axis] = side
    U = np.array([n[1], -n[0], 0.0])               # plan convention: n = left normal of U
    b = 1 - axis
    # start corner: the end where U points from
    o = np.zeros(3)
    o[axis] = c
    o[b] = b0 if U[b] > 0 else b1
    o[2] = z0
    return Plane(pid, WALL, ROOM, n, float(n @ o), o, U, np.array([0, 0, 1.0]), (b1 - b0, h))


def _wall_b_range(p: Plane, axis: int) -> tuple[float, float]:
    b = 1 - axis
    e = p.origin[b] + p.U[b] * p.size[0]
    return min(p.origin[b], e), max(p.origin[b], e)


def detect_walls(X: np.ndarray, nrm: np.ndarray, flat: np.ndarray, pi: np.ndarray, ci: np.ndarray, C: np.ndarray,
                 floor_z: float, height: float, o: DetectOpts, behind_pts: np.ndarray,
                 cam_h: float | None = None, ceiling: bool = False) -> tuple[list[dict], list[dict]]:
    """Candidates in the (yaw-aligned) frame -> (kept, rejected) records with 'plane'. pi/ci: track pairs (point
    index into X, camera index into C)."""
    order = np.argsort(pi, kind="stable")
    pi_s, ci_s = pi[order], ci[order]
    starts = np.searchsorted(pi_s, np.arange(len(X) + 1))
    horiz = np.abs(nrm[:, 2]) < math.sin(math.radians(o.horiz_deg))
    cos_ax = math.cos(math.radians(o.axis_tol_deg))
    cam_h = float(np.median(C[:, 2]) - floor_z) if cam_h is None else cam_h
    # under a found ceiling the band cannot reach it (points stop 0.1 m below), so a low ceiling caps the camera rule
    top_min = max(o.top_frac * height, min(o.top_cam * cam_h, 0.8 * height) if ceiling else o.top_cam * cam_h)
    cands = []
    for axis in (0, 1):
        b = 1 - axis
        aligned = flat & horiz & (np.abs(nrm[:, axis]) > cos_ax)
        side = _observer_side(X, pi, ci, C, axis)
        for s in (1, -1):
            sel = np.flatnonzero(aligned & (side == s))
            if len(sel) < o.min_points:
                continue
            for c, m in _peaks(X[sel, axis], o.bin, o.tol, o.min_points, along=X[sel, b], gap=o.max_gap):
                P = X[sel[m]]
                cells = np.floor(P[:, b] / GRID).astype(int)
                c0 = cells.min()
                occ = np.bincount(cells - c0) > 0
                for r0, r1 in _runs(occ, int(o.max_gap / GRID)):
                    b0, b1 = (c0 + r0) * GRID, (c0 + r1) * GRID
                    inb = (P[:, b] >= b0) & (P[:, b] < b1)
                    Q = P[inb]
                    rec = {"axis": "xy"[axis], "side": s, "pos_m": round(c, 4), "b0": round(b0, 3),
                           "b1": round(b1, 3), "n": int(len(Q))}
                    near = np.zeros(0, int)
                    if len(Q):
                        b0, b1 = float(Q[:, b].min()), float(Q[:, b].max())
                        rec.update(b0=round(b0, 3), b1=round(b1, 3))
                        # every point in the band (white walls: few points pass the normal filter, mostly low)
                        near = np.flatnonzero((np.abs(X[:, axis] - c) < o.tol) & (X[:, b] >= b0) & (X[:, b] <= b1))
                        zl, zh = np.percentile((X[near] if len(near) else Q)[:, 2], [5, 95]) - floor_z
                        rec.update(z_lo=round(float(zl), 3), z_hi=round(float(zh), 3))
                    if len(Q) < o.min_points:
                        rec["reason"] = "too few points"
                    elif b1 - b0 < o.min_len:
                        rec["reason"] = f"too short ({b1 - b0:.2f} m)"
                    elif zh - zl < o.min_height_frac * height:
                        rec["reason"] = f"too low spread ({zh - zl:.2f} of {height:.2f} m)"
                    elif zh < top_min:
                        rec["reason"] = f"does not reach the upper wall (top {zh:.2f} m)"
                    else:
                        # a wall face cannot be seen from behind: observations of all its points (not just
                        # side-filtered ones) from cameras behind it mean it is not a wall
                        cams = np.concatenate([ci_s[starts[j]:starts[j + 1]] for j in near]) if len(near) else \
                            np.zeros(0, int)
                        if len(cams):
                            fb = float((s * (C[cams, axis] - c) < -0.05).mean())
                            rec["seen_from_behind"] = round(fb, 3)
                            if fb > o.max_behind_obs:
                                rec["reason"] = f"seen from behind ({fb:.0%} of observations)"
                    rec["_axis"], rec["_c"], rec["_b"] = axis, c, (b0, b1)
                    cands.append(rec)
    ok = [r for r in cands if "reason" not in r]
    # parallel faces on the same side with no cameras between them: the nearer one within front_max is an object in
    # front of a wall, a farther one beyond front_max is seen through an opening of the nearer wall
    why = {}
    for r in ok:
        for q in ok:
            if q is r or q["_axis"] != r["_axis"] or q["side"] != r["side"]:
                continue
            axis, s = r["_axis"], r["side"]
            depth = s * (r["_c"] - q["_c"])                  # > 0: q is behind r (farther from r's cameras)
            if depth <= 0.05:
                continue
            lo, hi = max(r["_b"][0], q["_b"][0]), min(r["_b"][1], q["_b"][1])
            if hi - lo <= 0:
                continue
            b = 1 - axis
            between = (C[:, b] > lo) & (C[:, b] < hi) & (s * (C[:, axis] - q["_c"]) > 0) \
                & (s * (C[:, axis] - r["_c"]) < 0)
            if between.any():
                continue
            if depth < o.front_max and hi - lo > 0.5 * (r["_b"][1] - r["_b"][0]):
                why.setdefault(id(r), f"object in front of wall at {q['pos_m']} ({depth:.2f} m)")
            elif depth >= o.front_max and hi - lo > 0.5 * (q["_b"][1] - q["_b"][0]):
                why.setdefault(id(q), f"behind wall at {r['pos_m']} (seen through an opening)")
    for r in ok:
        if id(r) in why:
            r["reason"] = why[id(r)]
    kept = [r for r in ok if "reason" not in r]
    rejected = [r for r in cands if "reason" in r]
    # snap ends to perpendicular walls
    for r in kept:
        b0, b1 = r["_b"]
        for q in kept:
            if q["_axis"] == r["_axis"]:
                continue
            qb0, qb1 = q["_b"]
            if not (qb0 - 0.3 <= r["_c"] <= qb1 + 0.3):
                continue
            if b0 - o.snap_end <= q["_c"] <= b0 + 0.3:
                b0 = q["_c"]
            if b1 - 0.3 <= q["_c"] <= b1 + o.snap_end:
                b1 = q["_c"]
        r["_b"] = (b0, b1)
    for k, r in enumerate(kept):
        axis, c, (b0, b1), s = r["_axis"], r["_c"], r["_b"], r["side"]
        p = _wall_plane(axis, s, c, b0, b1, floor_z, height, f"{ROOM}:w{k}")
        p.holes = _door_holes(p, X, behind_pts, axis, o, height)
        r["plane"] = p
        r["id"] = p.id
        if p.holes:
            r["holes"] = [[round(v, 3) for v in h] for h in p.holes]
    return kept, rejected


def _door_holes(p: Plane, X: np.ndarray, Y: np.ndarray, axis: int, o: DetectOpts, height: float):
    """Gaps >= hole_min in the wall's lower inliers (below DOOR_SCAN m) where points behind the wall show (seen
    through an opening). Hole top = lowest inlier above the gap (lintel), else full height."""
    sd = p.signed_dist(X)
    uv = p.uv(X[np.abs(sd) < o.tol])
    uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] <= p.size[0])]
    low = uv[uv[:, 1] < min(DOOR_SCAN, 0.8 * height)]
    nb = max(1, int(math.ceil(p.size[0] / GRID)))
    occ = np.zeros(nb, bool)
    occ[np.clip((low[:, 0] / GRID).astype(int), 0, nb - 1)] = True
    if len(Y) == 0:
        return []
    sdy = p.signed_dist(Y)
    uy = p.uv(Y)
    back = (sdy < -o.hole_behind) & (sdy > -4.0) & (uy[:, 1] > 0) & (uy[:, 1] < min(DOOR_SCAN, height))
    uy = uy[back, 0]
    holes = []
    i = 0
    while i < nb:
        if occ[i]:
            i += 1
            continue
        j = i
        while j < nb and not occ[j]:
            j += 1
        u0, u1 = i * GRID, min(j * GRID, p.size[0])
        if u1 - u0 >= o.hole_min and ((uy > u0) & (uy < u1)).sum() >= o.hole_min_pts:
            above = uv[(uv[:, 0] > u0) & (uv[:, 0] < u1) & (uv[:, 1] >= min(DOOR_SCAN, 0.8 * height))]
            top = float(np.percentile(above[:, 1], 5)) if len(above) >= 3 else float(height)
            holes.append((float(u0), float(u1), 0.0, top))
        i = j
    return holes


# ---------------------------------------------------------------- floor / ceiling
def footprint(X: np.ndarray, C: np.ndarray, floor_z: float, ceil_z: float | None, walls: list[Plane],
              band: float) -> tuple[np.ndarray, float, float] | None:
    """Room footprint grid (bool [ix, iy]) and its origin, from floor/ceiling inliers + cameras, cleared behind
    walls."""
    from scipy import ndimage
    m = np.abs(X[:, 2] - floor_z) < band
    if ceil_z is not None:
        m |= np.abs(X[:, 2] - ceil_z) < band
    P = np.r_[X[m, :2], C[:, :2]]
    if not len(P):
        return None
    x0, y0 = P.min(0) - 2 * GRID
    nx, ny = (np.ceil((P.max(0) + 2 * GRID - [x0, y0]) / GRID)).astype(int) + 1
    occ = np.zeros((nx, ny), bool)
    ij = np.floor((X[m, :2] - [x0, y0]) / GRID).astype(int)
    occ[ij[:, 0], ij[:, 1]] = True
    cam = np.zeros_like(occ)
    ij = np.floor((C[:, :2] - [x0, y0]) / GRID).astype(int)
    cam[ij[:, 0], ij[:, 1]] = True
    cam_near = ndimage.binary_dilation(cam, iterations=3)
    occ |= cam_near
    occ = ndimage.binary_closing(occ, iterations=2)
    occ = ndimage.binary_fill_holes(occ)
    cx = x0 + (np.arange(nx) + 0.5) * GRID
    cy = y0 + (np.arange(ny) + 0.5) * GRID
    GX, GY = np.meshgrid(cx, cy, indexing="ij")
    G = np.stack([GX.ravel(), GY.ravel(), np.full(GX.size, floor_z + 1.0)], 1)
    for w in walls:
        uv = w.uv(G)
        behind = (w.signed_dist(G) < -0.05) & (uv[:, 0] > -0.05) & (uv[:, 0] < w.size[0] + 0.05)
        # review 12-19: no depth limit behind the wall, so a wall's line could cut through where cameras stood;
        # the (dilated) camera cells are floor by definition and never cleared
        occ &= ~(behind.reshape(occ.shape) & ~cam_near)
    lab, _ = ndimage.label(occ)
    keep = set(lab[ij[:, 0], ij[:, 1]].tolist()) - {0}
    occ = np.isin(lab, list(keep))
    if not occ.any():
        return None
    return occ, float(x0), float(y0)


def _rect_holes(occ: np.ndarray) -> tuple[tuple[int, int, int, int], list[tuple[int, int, int, int]]]:
    """Bounding box (i0, i1, j0, j1) of occ and empty-cell rectangles inside it (row runs merged downwards)."""
    ii, jj = np.nonzero(occ)
    i0, i1, j0, j1 = ii.min(), ii.max() + 1, jj.min(), jj.max() + 1
    sub = occ[i0:i1, j0:j1]
    holes, open_ = [], {}
    for i in range(sub.shape[0] + 1):
        runs = set()
        if i < sub.shape[0]:
            row = ~sub[i]
            j = 0
            while j < len(row):
                if row[j]:
                    k = j
                    while k < len(row) and row[k]:
                        k += 1
                    runs.add((j, k))
                    j = k
                else:
                    j += 1
        for r in list(open_):
            if r not in runs:
                holes.append((open_.pop(r), i, r[0], r[1]))
        for r in runs:
            open_.setdefault(r, i)
    return (i0, i1, j0, j1), [(a + i0, b + i0, c + j0, d + j0) for a, b, c, d in holes]


MAX_HOLES = 40       # more empty-cell rectangles than this: coarser cells (contains_uv cost grows with holes)


def horizontal_planes(fp, floor_z: float, ceil_z: float | None) -> list[Plane]:
    """Floor (and ceiling) over the footprint bounding rectangle, empty cells as holes."""
    occ, x0, y0 = fp
    g = GRID
    (i0, i1, j0, j1), holes = _rect_holes(occ)
    while len(holes) > MAX_HOLES and min(occ.shape) > 2:      # coarsen: a cell is kept if any sub-cell is
        nx, ny = (occ.shape[0] + 1) // 2, (occ.shape[1] + 1) // 2
        pad = np.zeros((2 * nx, 2 * ny), bool)
        pad[:occ.shape[0], :occ.shape[1]] = occ
        occ = pad.reshape(nx, 2, ny, 2).any(axis=(1, 3))
        g *= 2
        (i0, i1, j0, j1), holes = _rect_holes(occ)
    o = np.array([x0 + i0 * g, y0 + j0 * g, floor_z])
    size = ((i1 - i0) * g, (j1 - j0) * g)
    hl = [((a - i0) * g, (b - i0) * g, (c - j0) * g, (d - j0) * g) for a, b, c, d in holes]
    ex, ey = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    out = [Plane(f"{ROOM}:floor", FLOOR, ROOM, np.array([0, 0, 1.0]), float(floor_z), o, ex, ey, size, list(hl))]
    if ceil_z is not None:
        oc = np.array([o[0], o[1], ceil_z])
        out.append(Plane(f"{ROOM}:ceiling", CEILING, ROOM, np.array([0, 0, -1.0]), float(-ceil_z), oc, ex, ey, size,
                         list(hl)))
    return out


def _floor_tilt(X, C, tl, floor_z, o: DetectOpts, max_deg: float = 6.0):
    """Rotation that makes the fitted floor plane level (about the camera centroid xy, z = floor), and its angle.
    None if the floor fit is poor or already level (< 0.05 deg)."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(C[:, :2]).query(X[:, :2])
    F = X[(tl >= o.min_track) & (d < 4.0) & (np.abs(X[:, 2] - floor_z) < 2 * o.floor_band)]
    if len(F) < 50:
        return None, 0.0
    n = np.array([0, 0, 1.0])
    for band in (2 * o.floor_band, o.floor_band, o.floor_band / 2):      # tighten around the fitted plane
        c = np.median(F, 0)
        sel = F[np.abs((F - c) @ n) < band]
        if len(sel) < 50:
            break
        _, _, vt = np.linalg.svd(sel - sel.mean(0), full_matrices=False)
        n = vt[2] if vt[2][2] > 0 else -vt[2]
    ang = math.degrees(math.acos(min(1.0, n[2])))
    if ang < 0.05 or ang > max_deg:
        return None, ang
    from ..colmap.pair_verify import _rotation_to_z
    return _rotation_to_z(n), ang


# ---------------------------------------------------------------- main
def frame_matrix(m: cmodel.Model, cam_height: float = 1.4, opts: DetectOpts | None = None) -> tuple[np.ndarray, dict]:
    """Level metric frame (section_frame) turned so the dominant wall axes are x / y."""
    o = opts or DetectOpts()
    M, rec = level_frame(m, cam_height)
    rec = dict(rec)
    pts = [p for p in m.points.values() if len(p.track) >= o.min_track] or list(m.points.values())
    rec["yaw"] = None
    if len(pts) >= 20:
        if len(pts) > o.max_normals:
            pts = [pts[i] for i in np.sort(np.random.default_rng(0).choice(len(pts), o.max_normals, replace=False))]
        X = apply(M, np.array([p.xyz for p in pts]))
        ims = list(m.images.values())
        C = apply(M, np.array([im.center for im in ims]))
        pi, ci = _track_pairs(pts, {im.id: i for i, im in enumerate(ims)})
        nrm, pl = _normals(X, o.k, _view_dirs(X, pi, ci, C))
        horiz = (np.abs(nrm[:, 2]) < math.sin(math.radians(o.horiz_deg))) & (pl < o.planarity)
        yaw, yrec = dominant_yaw(nrm[horiz], o.axis_min_frac)
        rec["yaw"] = yrec
        if yaw is not None:
            R = np.eye(4)
            R[:3, :3] = _rz(-yaw)
            M = R @ M
            Xh, nh = X[horiz] @ R[:3, :3].T, nrm[horiz] @ R[:3, :3].T
            d = _sharpen_yaw(Xh, nh, o)
            R[:3, :3] = _rz(-d)
            M = R @ M
            yrec["refine_deg"] = round(math.degrees(d), 3)
    return M, rec


def _sharpen_yaw(X: np.ndarray, nrm: np.ndarray, o: DetectOpts, span_deg: float = 1.5, step_deg: float = 0.05,
                 binw: float = 0.01) -> float:
    """Small yaw correction (rad) that makes wall points' coordinates along the axes most peaked (sum of squared 1 cm
    histogram counts). Normal-based yaw is biased by a few tenths of a degree on noisy points; over a 10 m wall that is
    several cm."""
    cos_ax = math.cos(math.radians(o.axis_tol_deg))
    best, best_s = 0.0, -1.0
    for d in np.radians(np.arange(-span_deg, span_deg + 1e-9, step_deg)):
        c, s_ = math.cos(d), math.sin(d)
        x = c * X[:, 0] + s_ * X[:, 1]
        y = -s_ * X[:, 0] + c * X[:, 1]
        sc = 0.0
        for v, al in ((x, np.abs(nrm[:, 0]) > cos_ax), (y, np.abs(nrm[:, 1]) > cos_ax)):
            if al.sum() < 10:
                continue
            h = np.bincount(np.floor((v[al] - v[al].min()) / binw).astype(np.int64))
            sc += float((h.astype(float) ** 2).sum())
        if sc > best_s:
            best, best_s = float(d), sc
    return best


def _ceiling(X, C, tl, floor_z, meas, cam_h, o: DetectOpts) -> tuple[float | None, dict]:
    """Ceiling = highest absolute-height peak (2 cm bins, after levelling) between ceil_min_cam x camera height and
    4 x camera height above the floor, covering >= ceil_min_area of the floor's 0.25 m cells; else measure_floor's
    camera-relative peak under the same tests. (P10-1: the camera-relative histogram blurs with camera height and the
    fixed 2.1 m floor dropped real 2.07 m ceilings in frame metres.)"""
    from ..colmap.scale_cue import BIN, _peak
    keep = tl >= o.min_track
    P = X[keep]
    zr = P[:, 2] - floor_z
    def cells(m):
        return {tuple(v) for v in np.floor(P[m, :2] / GRID).astype(int)}
    n_floor = len(cells(np.abs(zr) <= 3 * BIN))
    cands = []
    hi = 4.0 * cam_h
    for _ in range(4):                   # highest peak first; a small one (pipes, a skylight) fails the area test and
        c = _peak(zr, 1.2 * cam_h, hi, lowest=False)   # the next lower peak is tried (A3: 3.84 m at 7% over 2.99 m)
        if c is None:
            break
        cands.append(("absolute height", c))
        hi = c - 0.1
    if meas.get("ceiling_z") is not None:
        cands.append(("camera relative", float(meas["ceiling_z"]) - floor_z))
    info: dict = {"found": False, "tried": []}
    for how, c in cands:
        area = len(cells(np.abs(zr - c) <= 3 * BIN)) / max(n_floor, 1)
        t = {"from": how, "height_m": round(c, 3), "area_frac": round(area, 3)}
        if c < o.ceil_min_cam * cam_h:
            t["reason"] = f"below {o.ceil_min_cam} x camera height"
        elif area < o.ceil_min_area:
            t["reason"] = f"covers {area:.0%} of the floor cells (< {o.ceil_min_area:.0%})"
        info["tried"].append(t)
        if "reason" not in t:
            info.update(found=True, height_m=round(c, 3), source=how)
            return floor_z + c, info
    return None, info


def detect_planes(m: cmodel.Model, cam_height: float = 1.4, opts: DetectOpts | None = None,
                  log=lambda s: None) -> tuple[list[Plane], dict]:
    """COLMAP model (any unit/orientation) -> (planes in model coords, report)."""
    from ..colmap.scale_cue import measure_floor
    o = opts or DetectOpts()
    rep: dict = {"room": ROOM}
    if len(m.images) < 5 or len(m.points) < 50:
        rep["reason"] = "too few cameras/points"
        return [], rep
    F, frec = frame_matrix(m, cam_height, o)
    rep["frame"] = frec
    rep["frame_4x4"] = F.tolist()
    s = float(np.cbrt(np.linalg.det(F[:3, :3])))
    rep["m_per_unit"] = s
    ims = sorted(m.images.values(), key=lambda im: im.name)
    C = apply(F, np.array([im.center for im in ims]))
    row = {im.id: i for i, im in enumerate(ims)}
    pts = list(m.points.values())
    X_all = apply(F, np.array([p.xyz for p in pts]))
    tl = np.array([len(p.track) for p in pts])
    meas = measure_floor(C, X_all, tl, cam_height)
    if meas.get("ok"):                   # level from the floor itself (camera up can be off by a degree or two)
        Q, tilt = _floor_tilt(X_all, C, tl, float(meas["floor_z"]), o)
        rep["floor_tilt_deg"] = round(tilt, 3)
        if Q is not None:
            Rq = np.eye(4)
            Rq[:3, :3] = Q
            F = Rq @ F
            rep["frame_4x4"] = F.tolist()
            C = apply(F, np.array([im.center for im in ims]))
            X_all = apply(F, np.array([p.xyz for p in pts]))
            meas = measure_floor(C, X_all, tl, cam_height)
    rep["floor"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in meas.items()
                    if k in ("ok", "floor_z", "ceiling_z", "cam_height", "reason", "n_floor")}
    if frec.get("scale_from") != "camera height" or not meas.get("ok"):
        rep["reason"] = "no floor found: unit unknown, nothing detected"
        return [], rep
    floor_z = float(meas["floor_z"])
    # scale from the median camera height above this floor (the floor peak follows the cameras nearest each floor
    # point, so it leans to where the floor is best seen; P10-3)
    hc = C[:, 2] - floor_z
    h_med = float(np.median(hc))
    rep["cam_height_frame"] = {"median": round(h_med, 4), "p10": round(float(np.percentile(hc, 10)), 4),
                               "p90": round(float(np.percentile(hc, 90)), 4)}
    if h_med > 0 and 0.5 < cam_height / h_med < 2.0 and abs(cam_height / h_med - 1) > 1e-3:
        g = cam_height / h_med
        F = np.diag([g, g, g, 1.0]) @ F
        C, X_all, floor_z, s = C * g, X_all * g, floor_z * g, s * g
        meas = dict(meas)                # review 12-19: the camera-relative ceiling must follow the same rescale
        for key in ("floor_z", "ceiling_z"):
            if meas.get(key) is not None:
                meas[key] = float(meas[key]) * g
        rep.update(frame_4x4=F.tolist(), m_per_unit=s)
        rep["cam_height_frame"]["rescale"] = round(g, 5)
    ceil_z, rep["ceiling"] = _ceiling(X_all, C, tl, floor_z, meas, cam_height, o)
    if frec.get("yaw") is None or frec["yaw"].get("yaw_deg") is None:
        rep["walls_reason"] = (frec.get("yaw") or {}).get("reason", "no wall normals")
    # wall candidate points
    from scipy.spatial import cKDTree
    d_cam, _ = cKDTree(C[:, :2]).query(X_all[:, :2])
    top = ceil_z if ceil_z is not None else floor_z + 2.0 * cam_height
    good = (tl >= o.min_track) & (d_cam < MAX_R)
    if ceil_z is not None:
        height = ceil_z - floor_z
    else:                                # no ceiling: where the wall-height points end
        zr = X_all[good, 2] - floor_z
        zr = zr[(zr > 0.1) & (zr < top - floor_z)]
        height = float(np.percentile(zr, 95)) if len(zr) >= 20 else top - floor_z
    rep["height_m"] = round(height, 3)
    if ceil_z is not None and not CEIL_CAM_RATIO[0] <= height / cam_height <= CEIL_CAM_RATIO[1]:
        # P10-5: every metre threshold here assumes the camera height; a usual room is 1.6-2.1 camera heights tall
        w = (f"ceiling {height:.2f} m above the floor = {height / cam_height:.2f} x the assumed camera height "
             f"{cam_height:.2f} m (usual {CEIL_CAM_RATIO[0]}-{CEIL_CAM_RATIO[1]}): the camera height "
             "(register.route_free_camera_height) or the scale may be off; scale.known_length sets it from a tape "
             "measurement")
        rep.setdefault("warnings", []).append(w)
        log("warning: " + w)
    good = (tl >= o.min_track) & (d_cam < MAX_R)
    wsel = np.flatnonzero(good & (X_all[:, 2] > floor_z + 0.1) & (X_all[:, 2] < top - 0.1))
    if len(wsel) > o.max_normals:
        wsel = np.sort(np.random.default_rng(1).choice(wsel, o.max_normals, replace=False))
    kept, rejected = [], []
    if "walls_reason" not in rep and len(wsel) >= o.min_points:
        X = X_all[wsel]
        pi, ci = _track_pairs([pts[j] for j in wsel], row)
        nrm, pl = _normals(X, o.k, _view_dirs(X, pi, ci, C))
        kept, rejected = detect_walls(X, nrm, pl < o.planarity, pi, ci, C, floor_z, height, o,
                                      X_all[good & (X_all[:, 2] > floor_z + 0.1)], cam_height,
                                      ceil_z is not None)
    walls = [r["plane"] for r in kept]
    fp = footprint(X_all[good], C, floor_z, ceil_z, walls, o.floor_band)
    horiz = horizontal_planes(fp, floor_z, ceil_z) if fp is not None else []
    frame_planes = walls + horiz
    def clean(r):
        return {k: v for k, v in r.items() if not k.startswith("_") and k != "plane"}
    rep["walls"] = [clean(r) for r in kept]
    rep["rejected"] = [clean(r) for r in rejected]
    rep["frame_planes"] = frame_planes
    log(f"detected {len(walls)} walls ({len(rejected)} candidates rejected), floor at {floor_z:.2f} m"
        + (f", ceiling {ceil_z - floor_z:.2f} m above" if ceil_z is not None else ", no ceiling")
        + f" (1 model unit = {s:.4g} m)")
    for r in rejected:
        log(f"  rejected {r['axis']}{'+' if r['side'] > 0 else '-'} at {r['pos_m']:.2f} m: {r['reason']}")
    return to_frame(frame_planes, invert(F)), rep
