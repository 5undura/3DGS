"""Route-anchored registration: use the drawn walking route as strong pose information to set poses without incremental
SfM (experimental). Results/comparison: experiments/anchored/RESULTS.md. COLMAP command order is in stages/register.py
(register.mode: anchored).

Flow:
  1) route_headings: direction of travel along the route (priors.json) -> initial yaw per image. Stops (speed ~0) and
     sharp turns are flagged; flagged images get no route-yaw constraint (rotation comes from relative rotations only)
  2) select_pairs: only pairs within seq_window images in sequence + within route distance max_dist_m and yaw difference
     max_yaw_deg -> pairs.txt -> COLMAP matches_importer (geometric verification is COLMAP's own). Yaw = rotation from
     sequential pairs only (graph_yaw)
  3) solve_graph (no points): relative poses from inliers of verified pairs (essential / pure rotation via
     bearing-vector Procrustes) -> solve_rotations (relative rotations + roll 0 (gimbal) + weak route yaw, drop distant
     pairs with large residuals) -> translation_averaging (translation directions + route positions). scale_ratios
     (baseline ratios from point depth) shrank scale in v4, off by default
  4) initial_model (cameras/images without points) -> point_triangulator (poses fixed) -> drop weak_images -> finish
     (pose_prior_mapper --input_path, or repeated bundle_adjuster / windowed BA (windows, merge_windows)
     + image_registrator)
Focal length: video frames have no EXIF, so feature_extractor's initial value (1.2 x long side) is
wrong -> estimate_focal estimates it from F matrices (the f where the two singular values of K^T F K become equal, 1-D
search). Can also be set in config.

numpy + OpenCV + sqlite. Large sparse least squares uses scipy.sparse if available (otherwise dense numpy, slow with
many images).
"""
from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import model as cmodel
from .pair_verify import MAX_ID, pair_id, rot2qvec


# ---------------------------------------------------------------- 1) route -> initial poses
def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def route_headings(P: np.ndarray, t: np.ndarray, window_s: float = 1.0, stop_speed: float = 0.15,
                   turn_deg_s: float = 45.0, dilate_s: float = 0.5) -> dict:
    """Route positions P (N,3), times t (N,) -> {"yaw": (N,) rad, "speed": (N,) m/s, "flag": (N,) bool, "reason":
    [str]}. Heading = position difference over t±window_s. Flag where speed < stop_speed (stopped / turning in place) or
    yaw rate > turn_deg_s (widened by dilate_s seconds on each side). Yaw at stops is inherited from the nearest moving
    images."""
    P, t = np.asarray(P, float), np.asarray(t, float)
    n = len(P)
    if n == 0:
        return {"yaw": np.zeros(0), "speed": np.zeros(0), "flag": np.zeros(0, bool), "reason": []}
    lo = np.searchsorted(t, t - window_s, "left")
    hi = np.clip(np.searchsorted(t, t + window_s, "right") - 1, 0, n - 1)
    d = P[hi, :2] - P[lo, :2]
    dt = np.maximum(t[hi] - t[lo], 1e-6)
    speed = np.linalg.norm(d, axis=1) / dt
    yaw = np.arctan2(d[:, 1], d[:, 0])
    moving = speed >= stop_speed
    if moving.any():
        idx = np.flatnonzero(moving)
        for i in np.flatnonzero(~moving):                 # yaw of the nearest moving image
            yaw[i] = yaw[idx[np.argmin(np.abs(idx - i))]]
    rate = np.zeros(n)
    if n > 1:
        dy = _wrap(np.diff(yaw)) / np.maximum(np.diff(t), 1e-6)
        rate[1:] = np.abs(dy)
        rate[:-1] = np.maximum(rate[:-1], np.abs(dy))
    turn = rate > math.radians(turn_deg_s)
    raw = ~moving | turn
    flag = raw.copy()
    for i in np.flatnonzero(raw):
        flag |= np.abs(t - t[i]) <= dilate_s
    reason = ["stop" if not moving[i] else "turn" if turn[i] else ("near" if flag[i] else "") for i in range(n)]
    return {"yaw": yaw, "speed": speed, "flag": flag, "reason": reason}


def yaw_pitch_to_R(yaw: float, pitch: float = 0.0) -> np.ndarray:
    """yaw, pitch (roll 0) -> R world_from_cam (COLMAP camera: x right, y down, z forward). World z is up."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    z = np.array([cy * cp, sy * cp, sp])
    x = np.array([sy, -cy, 0.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def R_yaw(R_wc: np.ndarray) -> float:
    f = R_wc[:, 2]
    if math.hypot(f[0], f[1]) < 1e-6:                       # straight up/down: use the right axis
        x = R_wc[:, 0]
        return math.atan2(-x[0], x[1])
    return math.atan2(f[1], f[0])


# ---------------------------------------------------------------- 2) pair selection
def select_pairs(P: np.ndarray, yaw: np.ndarray, seq_window: int = 10, max_dist_m: float = 4.0,
                 max_yaw_deg: float = 60.0, max_per_image: int = 30) -> list[tuple[int, int]]:
    """Index pairs (i<j) in image order (= time). All pairs within seq_window images, plus pairs beyond that within
    horizontal distance max_dist_m and yaw difference max_yaw_deg, up to max_per_image nearest per image (kept if either
    side picks it)."""
    P = np.asarray(P, float)
    n = len(P)
    out = set()
    for i in range(n):
        for j in range(i + 1, min(n, i + seq_window + 1)):
            out.add((i, j))
    if n < 2 or max_per_image <= 0 or max_dist_m <= 0:
        return sorted(out)
    yaw = np.asarray(yaw, float)
    ct = math.cos(math.radians(max_yaw_deg))
    for i in range(n):
        d = np.linalg.norm(P[:, :2] - P[i, :2], axis=1)
        ok = (d <= max_dist_m) & (np.cos(yaw - yaw[i]) >= ct) & (np.abs(np.arange(n) - i) > seq_window)
        cand = np.flatnonzero(ok)
        for j in cand[np.argsort(d[cand], kind="stable")][:max_per_image]:
            out.add((min(i, j), max(i, j)))
    return sorted(out)


def write_pairs_file(path: Path, names: list[str], pairs: list[tuple[int, int]]) -> int:
    """COLMAP matches_importer --match_type pairs format: one 'name1 name2' per line."""
    Path(path).write_text("".join(f"{names[i]} {names[j]}\n" for i, j in pairs), encoding="utf-8")
    return len(pairs)


# ---------------------------------------------------------------- DB reading
@dataclass
class DbData:
    names: dict[int, str]                       # image_id -> name
    camera: tuple                               # (camera_id, model, width, height, params)
    image_camera: dict[int, int]
    keypoints: dict[int, np.ndarray]
    geoms: dict[tuple[int, int], dict] = field(default_factory=dict)    # (id1<id2) -> {"m": (k,2), "config", "F"}


def read_db(db: Path, min_inliers: int = 15, exclude: set | None = None) -> DbData:
    """exclude: pairs to skip (set of name pairs, unordered. anchored does not use opposite-direction pairs in the pose
    graph)."""
    with closing(sqlite3.connect(str(db))) as c:
        names = dict(c.execute("SELECT image_id, name FROM images"))
        imcam = dict(c.execute("SELECT image_id, camera_id FROM images"))
        cams = c.execute("SELECT camera_id, model, width, height, params FROM cameras").fetchall()
        kp = {i: np.frombuffer(b, np.float32).reshape(r, cc)[:, :2].astype(np.float64)
              for i, r, cc, b in c.execute("SELECT image_id, rows, cols, data FROM keypoints") if r}
        rows = c.execute("SELECT pair_id, rows, data, config, F FROM two_view_geometries WHERE rows >= ?",
                         (min_inliers,)).fetchall()
    cid, model, w, h, pb = cams[0]
    cam = (cid, model, w, h, np.frombuffer(pb, np.float64).copy())
    geoms = {}
    ex = {frozenset(p) for p in (exclude or ())}
    for pid, r, blob, cfg, F in rows:
        i2 = pid % MAX_ID
        i1 = (pid - i2) // MAX_ID
        if ex and frozenset((names.get(i1), names.get(i2))) in ex:
            continue
        geoms[(i1, i2)] = {"m": np.frombuffer(blob, np.uint32).reshape(r, 2), "config": cfg,
                           "F": None if F is None or len(F) != 72 else np.frombuffer(F, np.float64).reshape(3, 3)}
    return DbData(names, cam, imcam, kp, geoms)


# ---------------------------------------------------------------- focal length
def estimate_focal(Fs: list[np.ndarray], width: int, height: int, lo: float = 0.3, hi: float = 3.0,
                   steps: int = 200) -> tuple[float | None, dict]:
    """F matrices -> focal length (px). Principal point = image center. For each f, take the median of (s1-s2)/(s1+s2)
    over the singular values s1>=s2 of E = K^T F K; pick the f with the smallest value (log grid, lo..hi x long side)
    + 3-point parabola refinement."""
    Fs = [F for F in Fs if F is not None and np.all(np.isfinite(F))]
    if len(Fs) < 5:
        return None, {"n": len(Fs)}
    L = max(width, height)
    fs = L * np.exp(np.linspace(math.log(lo), math.log(hi), steps))
    cx, cy = width / 2.0, height / 2.0
    Fa = np.stack(Fs)
    cost = []
    for f in fs:
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        E = np.einsum("ji,njk,kl->nil", K, Fa, K)
        s = np.linalg.svd(E, compute_uv=False)
        cost.append(float(np.median((s[:, 0] - s[:, 1]) / np.maximum(s[:, 0] + s[:, 1], 1e-12))))
    cost = np.array(cost)
    k = int(np.argmin(cost))
    f = fs[k]
    if 0 < k < steps - 1:
        a, b, c = cost[k - 1], cost[k], cost[k + 1]
        den = a - 2 * b + c
        if den > 0:
            u = 0.5 * (a - c) / den
            f = float(math.exp(math.log(fs[k]) + u * (math.log(fs[1]) - math.log(fs[0]))))
    edge = k in (0, steps - 1)
    return (None if edge else float(f)), {"n": len(Fs), "cost": float(cost[k]), "at_edge": edge, "f_grid": float(fs[k])}


# ---------------------------------------------------------------- 3) relative poses
@dataclass
class RelPose:
    i: int                  # sequence index (collect_relposes orders so that i < j)
    j: int
    R: np.ndarray           # cam_j_from_cam_i
    d: np.ndarray | None    # direction of cam_j center in cam_i coordinates (unit). None if parallax is small
    n: int                  # number of inliers
    parallax_deg: float
    kp: tuple | None = None  # (feature index on i side, feature index on j side) inliers


def _bearings(pts: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    n = cv2.undistortPoints(pts.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    b = np.hstack([n, np.ones((len(n), 1))])
    return b / np.linalg.norm(b, axis=1, keepdims=True)


def _procrustes(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Rotation with b2 ~ R b1 (exact for pure rotation)."""
    U, _, Vt = np.linalg.svd(b2.T @ b1)
    D = np.diag([1, 1, np.linalg.det(U @ Vt)])
    return U @ D @ Vt


def relative_pose(p1: np.ndarray, p2: np.ndarray, K: np.ndarray, dist: np.ndarray,
                  min_parallax_deg: float = 1.0) -> tuple[np.ndarray, np.ndarray | None, float] | None:
    """Inlier matches -> (R cam2_from_cam1, direction of cam2 center in cam1 coordinates or None, median parallax in
    deg). None on failure. If parallax (direction difference left after removing rotation) < min_parallax_deg,
    translation is not trusted and rotation uses Procrustes."""
    if len(p1) < 8:
        return None
    b1, b2 = _bearings(p1, K, dist), _bearings(p2, K, dist)
    Rr = _procrustes(b1, b2)
    par_rot = float(np.degrees(np.median(np.arccos(np.clip(np.sum((b1 @ Rr.T) * b2, 1), -1, 1)))))
    if par_rot < min_parallax_deg:
        return Rr, None, par_rot
    n1, n2 = b1[:, :2] / b1[:, 2:], b2[:, :2] / b2[:, 2:]
    try:
        E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1.5 / K[0, 0])
        if E is None or E.shape != (3, 3):
            return Rr, None, par_rot
        _, R, t, mask2 = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask)
    except cv2.error:
        return Rr, None, par_rot
    if mask2 is None or int((mask2.ravel() > 0).sum()) < max(8, len(p1) // 4):
        return Rr, None, par_rot
    return R, (-R.T @ t).ravel() / max(1e-12, float(np.linalg.norm(t))), par_rot


def collect_relposes(dbd: DbData, order: list[str], K: np.ndarray, dist: np.ndarray, seq_graph: int = 5,
                     extra_per_image: int = 5, min_inliers: int = 30, min_parallax_deg: float = 1.0) -> list[RelPose]:
    """Pose graph edges: all pairs with sequence gap <= seq_graph + beyond that, extra_per_image pairs per image with
    the most inliers."""
    idx = {n: k for k, n in enumerate(order)}
    id2k = {iid: idx[nm] for iid, nm in dbd.names.items() if nm in idx}
    seq, other = [], {}
    for (a, b), g in dbd.geoms.items():
        if a not in id2k or b not in id2k or len(g["m"]) < min_inliers or g["config"] in (7,):   # 7 = WATERMARK
            continue
        ka, kb = id2k[a], id2k[b]
        if abs(ka - kb) <= seq_graph:
            seq.append((a, b))
        else:
            other.setdefault(ka, []).append((len(g["m"]), a, b))
            other.setdefault(kb, []).append((len(g["m"]), a, b))
    chosen = set(seq)
    for lst in other.values():
        for _, a, b in sorted(lst, reverse=True)[:extra_per_image]:
            chosen.add((a, b))
    out = []
    for a, b in sorted(chosen):
        if a not in dbd.keypoints or b not in dbd.keypoints:
            continue
        m = dbd.geoms[(a, b)]["m"]
        r = relative_pose(dbd.keypoints[a][m[:, 0]], dbd.keypoints[b][m[:, 1]], K, dist, min_parallax_deg)
        if r is None:
            continue
        ka, kb, Rr, d = id2k[a], id2k[b], r[0], r[1]
        ia, ib = m[:, 0], m[:, 1]
        if ka > kb:                                     # always i < j (time order): R -> R^T, direction -> -(R d)
            ka, kb, Rr, d, ia, ib = kb, ka, Rr.T, (None if d is None else -(Rr @ d)), ib, ia
        out.append(RelPose(ka, kb, Rr, d, len(m), r[2], (ia, ib)))
    return out


def _depths(R: np.ndarray, d: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Unit-baseline pair (cam2_from_cam1 = R, cam2 center in cam1 coords = d) -> point (cam1 depth, cam2 depth) (k,2).
    Midpoint triangulation."""
    r2 = b2 @ R                                          # cam2 rays into cam1 coordinates (R^T b2)
    a11 = np.sum(b1 * b1, 1)
    a12 = -np.sum(b1 * r2, 1)
    a22 = np.sum(r2 * r2, 1)
    c1, c2 = b1 @ d, -(r2 @ d)
    det = a11 * a22 - a12 * a12
    det = np.where(np.abs(det) < 1e-12, np.nan, det)
    l1 = (c1 * a22 - a12 * c2) / det
    l2 = (a11 * c2 - a12 * c1) / det
    return np.stack([l1, l2], 1)


def scale_ratios(dbd: DbData, rels: list[RelPose], order: list[str], K: np.ndarray, dist: np.ndarray,
                 min_common: int = 15, max_span: int = 12) -> list[tuple[int, int, float, int]]:
    """If two edges (i,j), (j,k) (i<j<k, both with translation direction) see the same feature in image j, the baseline
    ratio from that point's depth in j is s_jk / s_ij = z_ij / z_jk (median). Returns [(edge a index, edge b index,
    ratio, shared point count)]. Edge index = position in rels."""
    byname = {nm: iid for iid, nm in dbd.names.items()}
    idx_of = {k: byname[nm] for k, nm in enumerate(order) if nm in byname}
    into: dict[int, list] = {}
    outof: dict[int, list] = {}
    for e, r in enumerate(rels):
        if r.d is None or getattr(r, "kp", None) is None or r.j - r.i > max_span:
            continue
        into.setdefault(r.j, []).append(e)
        outof.setdefault(r.i, []).append(e)
    bear = {}

    def B(k):
        if k not in bear:
            bear[k] = _bearings(dbd.keypoints[idx_of[k]], K, dist)
        return bear[k]
    out = []
    for j in sorted(set(into) & set(outof)):
        for ea in into[j]:
            ra = rels[ea]
            za = _depths(ra.R, ra.d, B(ra.i)[ra.kp[0]], B(j)[ra.kp[1]])[:, 1]          # depth on j side
            ma = dict(zip(ra.kp[1].tolist(), za.tolist()))
            for eb in outof[j]:
                rb = rels[eb]
                zb = _depths(rb.R, rb.d, B(j)[rb.kp[0]], B(rb.j)[rb.kp[1]])[:, 0]
                common = [(ma[q], z) for q, z in zip(rb.kp[0].tolist(), zb.tolist()) if q in ma]
                if len(common) < min_common:
                    continue
                c = np.array(common)
                ok = np.isfinite(c).all(1) & (c[:, 0] > 0) & (c[:, 1] > 0)
                if ok.sum() < min_common:
                    continue
                out.append((ea, eb, float(np.exp(np.median(np.log(c[ok, 0] / c[ok, 1])))), int(ok.sum())))
    return out


# ---------------------------------------------------------------- rotation averaging
def _log(R: np.ndarray) -> np.ndarray:
    v, _ = cv2.Rodrigues(np.ascontiguousarray(R))
    return v.ravel()


def _exp(w: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))
    return R


def _solve_ls(rows: list, cols: list, vals: list, rhs: list, n: int) -> np.ndarray:
    """Sparse least squares (with scipy: normal equations via spsolve instead of lsqr; otherwise dense numpy)."""
    m = len(rhs)
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import spsolve
        A = csr_matrix((vals, (rows, cols)), shape=(m, n))
        AtA = (A.T @ A).tocsc()
        AtA = AtA + 1e-9 * _speye(n)
        return np.asarray(spsolve(AtA, A.T @ np.asarray(rhs, float))).ravel()
    except ImportError:
        # no scipy: accumulate the normal equations directly as dense n x n (building A as m x n is GBs at 1,380 images)
        r, c, v = np.asarray(rows), np.asarray(cols), np.asarray(vals, float)
        b = np.asarray(rhs, float)
        AtA = np.zeros((n, n))
        Atb = np.zeros(n)
        np.add.at(Atb, c, v * b[r])
        order = np.argsort(r, kind="stable")
        r, c, v = r[order], c[order], v[order]
        starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
        cnt = np.diff(np.r_[starts, len(r)])
        for k in range(1, int(cnt.max()) + 1):              # only a few non-zeros per row (3 or fewer here)
            for a in range(k):
                for bb in range(k):
                    sel = starts[cnt == k]
                    np.add.at(AtA, (c[sel + a], c[sel + bb]), v[sel + a] * v[sel + bb])
        AtA[np.diag_indices(n)] += 1e-9
        return np.linalg.solve(AtA, Atb)


def _speye(n):
    from scipy.sparse import identity
    return identity(n, format="csc")


def chain_rotations(n: int, rels: list[RelPose], R0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Initial rotations from a maximum-weight spanning tree grown from the edge with the most inliers. Returns (R
    (n,3,3), connected (n,) bool)."""
    R = np.tile(np.eye(3), (n, 1, 1))
    done = np.zeros(n, bool)
    adj: dict[int, list] = {}
    for r in rels:
        adj.setdefault(r.i, []).append((r.n, r.i, r.j, r.R))
        adj.setdefault(r.j, []).append((r.n, r.j, r.i, r.R.T))
    import heapq
    for start in range(n):
        if done[start] or start not in adj:
            continue
        R[start] = R0[start]
        done[start] = True
        heap = [(-w, a, b, Rab) for (w, a, b, Rab) in adj[start]]
        heapq.heapify(heap)
        while heap:
            _, a, b, Rba = heapq.heappop(heap)          # Rba = cam_b_from_cam_a
            if done[b]:
                continue
            R[b] = R[a] @ Rba.T                          # world_from_b = world_from_a @ a_from_b
            done[b] = True
            for (w, x, y, Rxy) in adj.get(b, []):
                if not done[y]:
                    heapq.heappush(heap, (-w, x, y, Rxy))
    return R, done


def rotation_averaging(n: int, rels: list[RelPose], yaw_prior: np.ndarray, yaw_w: np.ndarray,
                       R_init: np.ndarray, sigma_rel_deg: float = 1.0, sigma_roll_deg: float = 2.0,
                       sigma_pitch_deg: float = 60.0, huber_deg: float = 2.0, iters: int = 15) -> tuple[np.ndarray, dict]:
    """Fit R world_from_cam (n,3,3) to relative rotations + roll 0 (gimbal: camera right axis horizontal) + weak route
    yaw (weight yaw_w, 0 = off) + very weak pitch 0 (Gauss-Newton, world-side perturbation R <- exp(w) R, Huber IRLS).
    Relative rotation R_ij = cam_j_from_cam_i: (w_i - w_j) = -R_i log(R_ij^T R_j^T R_i)."""
    R = R_init.copy()
    sr, sroll, sp = math.radians(sigma_rel_deg), math.radians(sigma_roll_deg), math.radians(sigma_pitch_deg)
    hub = math.radians(huber_deg)
    res = np.zeros(len(rels))
    for it in range(iters):
        rows, cols, vals, rhs = [], [], [], []
        m = 0
        for k, r in enumerate(rels):
            e = _log(r.R.T @ R[r.j].T @ R[r.i])
            res[k] = np.linalg.norm(e)
            w = math.sqrt(min(1.0, hub / max(res[k], 1e-12))) / sr     # Huber weight (sqrt)
            g = -R[r.i] @ e
            for a in range(3):
                rows += [m, m]
                cols += [3 * r.i + a, 3 * r.j + a]
                vals += [w, -w]
                rhs.append(w * g[a])
                m += 1
        for i in range(n):
            x, f = R[i][:, 0], R[i][:, 2]
            # roll: x_z + (w x x)_z = 0 -> w0 * x1 - w1 * x0 = -x_z
            ws = 1.0 / sroll
            rows += [m, m]; cols += [3 * i, 3 * i + 1]; vals += [ws * x[1], -ws * x[0]]; rhs.append(-ws * x[2]); m += 1
            ws = 1.0 / sp
            rows += [m, m]; cols += [3 * i, 3 * i + 1]; vals += [ws * f[1], -ws * f[0]]; rhs.append(-ws * f[2]); m += 1
            if yaw_w[i] > 0:
                ws = math.sqrt(yaw_w[i])
                rows.append(m); cols.append(3 * i + 2); vals.append(ws)
                rhs.append(ws * float(_wrap(yaw_prior[i] - R_yaw(R[i])))); m += 1
        dw = _solve_ls(rows, cols, vals, rhs, 3 * n).reshape(n, 3)
        for i in range(n):
            R[i] = _exp(dw[i]) @ R[i]
        if np.max(np.linalg.norm(dw, axis=1)) < 1e-6:
            break
    for k, r in enumerate(rels):
        res[k] = np.linalg.norm(_log(r.R.T @ R[r.j].T @ R[r.i]))
    deg = np.degrees(res)
    return R, {"iters": it + 1, "rel_res_median_deg": float(np.median(deg)) if len(deg) else None,
               "rel_res_p90_deg": float(np.percentile(deg, 90)) if len(deg) else None,
               "rel_outliers_5deg": int((deg > 5).sum())}


def translation_averaging(R: np.ndarray, rels: list[RelPose], P: np.ndarray, sigma: np.ndarray,
                          sigma_dir_deg: float = 3.0, min_base_m: float = 0.05, iters: int = 5,
                          huber: float = 2.0, smooth_sigma_m: float = 0.0, ratios: list | None = None,
                          sigma_ratio: float = 0.15) -> tuple[np.ndarray, dict]:
    """Camera centers C (n,3) from relative translation directions d_ij (world = R_i d) and route positions P (sigma
    (n,3)). Unknown length s_ij per edge: C_j - C_i - s_ij d_ij = 0 (weight 1/(sigma_dir x route baseline)), position
    (C_i - P_i)/sigma. Edges whose length s comes out negative (flipped direction) are dropped in the next iteration.
    Residual Huber IRLS."""
    n = len(P)
    eidx = [k for k, r in enumerate(rels) if r.d is not None]
    pos = {k: q for q, k in enumerate(eidx)}
    E = [rels[k] for k in eidx]
    rat = [(pos[a], pos[b], rho, c) for a, b, rho, c in (ratios or []) if a in pos and b in pos]
    sd = math.radians(sigma_dir_deg)
    wts = np.ones(len(E))
    keep = np.ones(len(E), bool)
    C = P.copy()
    for it in range(iters):
        rows, cols, vals, rhs = [], [], [], []
        m = 0
        nv = 3 * n + len(E)
        for k, r in enumerate(E):
            if not keep[k]:
                continue
            b = max(min_base_m, float(np.linalg.norm(P[r.j] - P[r.i])))
            w = wts[k] / (sd * b)
            dw = R[r.i] @ r.d
            for a in range(3):
                rows += [m, m, m]
                cols += [3 * r.j + a, 3 * r.i + a, 3 * n + k]
                vals += [w, -w, -w * dw[a]]
                rhs.append(0.0)
                m += 1
        for qa, qb, rho, c in rat:                   # s_b - rho s_a = 0
            if not (keep[qa] and keep[qb]):
                continue
            ba = max(min_base_m, float(np.linalg.norm(P[E[qa].j] - P[E[qa].i])))
            w = 1.0 / (sigma_ratio * ba * max(rho, 0.1))
            rows += [m, m]; cols += [3 * n + qb, 3 * n + qa]; vals += [w, -w * rho]; rhs.append(0.0); m += 1
        for i in range(n):
            for a in range(3):
                w = 1.0 / sigma[i, a]
                rows.append(m); cols.append(3 * i + a); vals.append(w); rhs.append(w * P[i, a]); m += 1
        if smooth_sigma_m > 0:
            for i in range(1, n - 1):
                for a in range(3):
                    w = 1.0 / smooth_sigma_m
                    rows += [m, m, m]; cols += [3 * (i - 1) + a, 3 * i + a, 3 * (i + 1) + a]
                    vals += [w, -2 * w, w]; rhs.append(0.0); m += 1
        x = _solve_ls(rows, cols, vals, rhs, nv)
        C = x[:3 * n].reshape(n, 3)
        s = x[3 * n:]
        # residual (direction angle error)
        ang = np.zeros(len(E))
        for k, r in enumerate(E):
            v = C[r.j] - C[r.i]
            nv_ = np.linalg.norm(v)
            ang[k] = math.degrees(math.acos(max(-1.0, min(1.0, float(v @ (R[r.i] @ r.d)) / max(nv_, 1e-9)))))
        keep = keep & (s > 0)
        wts = np.minimum(1.0, huber * sigma_dir_deg / np.maximum(ang, 1e-9)) ** 0.5
    dp = np.linalg.norm(C - P, axis=1)
    return C, {"edges": len(E), "ratios": len(rat), "edges_used": int(keep.sum()), "dir_res_median_deg": float(np.median(ang)) if len(E) else None,
               "dir_res_p90_deg": float(np.percentile(ang, 90)) if len(E) else None,
               "moved_from_prior_median_m": float(np.median(dp)), "moved_from_prior_max_m": float(dp.max())}


# ---------------------------------------------------------------- 4) write initial model
def initial_model(dbd: DbData, order: list[str], R_wc: np.ndarray, C: np.ndarray, use: np.ndarray,
                  focal: float | None) -> cmodel.Model:
    """COLMAP model without points (cameras + images, DB image_id/camera_id unchanged). If focal is given, set the
    camera focal length and principal point (center) with zero distortion (point_triangulator uses this camera).
    frames.bin/rigs.bin are not written (4.2.1 creates a frame per image if missing: checked by reading with pycolmap
    4.2.1 Reconstruction. not yet verified with the Windows COLMAP.bat point_triangulator)."""
    cid, mdl, w, h, params = dbd.camera
    params = np.array(params, float)
    if focal:
        name = cmodel.CAM_NAMES.get(mdl)
        if name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            params[0], params[1], params[2] = focal, w / 2.0, h / 2.0
            params[3:] = 0.0
        elif name in ("PINHOLE", "OPENCV", "FULL_OPENCV"):
            params[0] = params[1] = focal
            params[2], params[3] = w / 2.0, h / 2.0
            params[4:] = 0.0
        else:
            raise ValueError(f"Changing focal length is not supported for camera model {name}")
    cams = {cid: cmodel.Camera(cid, mdl, int(w), int(h), params)}
    byname = {nm: iid for iid, nm in dbd.names.items()}
    images = {}
    for k, nm in enumerate(order):
        if not use[k] or nm not in byname:
            continue
        iid = byname[nm]
        Rcw = R_wc[k].T
        images[iid] = cmodel.Image(iid, rot2qvec(Rcw), -Rcw @ C[k], dbd.image_camera.get(iid, cid), nm)
    return cmodel.Model(cams, images, {})


def camera_K(dbd: DbData, focal: float | None) -> tuple[np.ndarray, np.ndarray]:
    from .pair_verify import camera_to_cv
    cid, mdl, w, h, params = dbd.camera
    if focal:
        return np.array([[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1.0]]), np.zeros(4)
    return camera_to_cv(cmodel.Camera(cid, mdl, w, h, params))


# ---------------------------------------------------------------- point thinning (experiment to shrink BA size)
def thin_points(m: cmodel.Model, max_per_image: int = 0, min_track: int = 2) -> tuple[cmodel.Model, dict]:
    """Drop points with track length < min_track; if max_per_image > 0, keep only points that rank within that count per
    image by track length (kept if any image picks it). Observations of dropped points become -1 in the images."""
    pts = {pid: p for pid, p in m.points.items() if len(p.track) >= min_track}
    if max_per_image > 0:
        tl = {pid: len(p.track) for pid, p in pts.items()}
        keep = set()
        for im in m.images.values():
            ids = [int(x) for x in im.pid if x >= 0 and int(x) in tl]
            keep.update(sorted(ids, key=lambda x: -tl[x])[:max_per_image])
        pts = {pid: p for pid, p in pts.items() if pid in keep}
    ids = np.array(sorted(pts), np.int64)
    images = {}
    for iid, im in m.images.items():
        pid = im.pid.copy()
        if len(pid):
            pid[~np.isin(pid, ids)] = -1
        images[iid] = cmodel.Image(im.id, im.q, im.t, im.camera_id, im.name, im.xy, pid)
    return cmodel.Model(m.cameras, images, pts, m.frames, m.rigs_bytes), {"points_before": len(m.points),
                                                                           "points_after": len(pts)}


def rel_residuals_deg(R: np.ndarray, rels: list[RelPose]) -> np.ndarray:
    return np.array([math.degrees(np.linalg.norm(_log(r.R.T @ R[r.j].T @ R[r.i]))) for r in rels])


def solve_rotations(n: int, rels: list[RelPose], yaw_route: np.ndarray, flag: np.ndarray, seq_graph: int = 5,
                    sigma_yaw_deg: float = 30.0, prune_deg: tuple = (15.0, 5.0), **kw) -> tuple[np.ndarray, np.ndarray, list, dict]:
    """Full rotation solve: spanning-tree init from sequential pairs only -> align overall yaw to route
    yaw -> rotation_averaging repeated, dropping non-sequential pairs whose residual exceeds prune_deg. Returns (R
    world_from_cam, connected, used edges, stats). Route yaw is applied weakly with sigma_yaw_deg only to non-flagged
    images (not stopped / sharp turn); large, since video sways around the heading."""
    R0 = np.array([yaw_pitch_to_R(y) for y in yaw_route])
    seq = [r for r in rels if abs(r.i - r.j) <= seq_graph]
    Rc, conn = chain_rotations(n, seq, R0)
    if conn.any():                                       # align each connected component to route yaw (circular mean)
        lab = _components(n, seq)
        for c in set(lab[conn]):
            ids = np.flatnonzero((lab == c) & conn)
            w = np.where(flag[ids], 0.1, 1.0)
            off = float(np.angle(np.sum(w * np.exp(1j * _wrap(yaw_route[ids] - np.array([R_yaw(Rc[i]) for i in ids]))))))
            Q = _exp([0, 0, off])
            Rc[ids] = np.einsum("ij,njk->nik", Q, Rc[ids])
    yw = np.where(flag | ~conn, 0.0, 1.0 / math.radians(sigma_yaw_deg) ** 2)
    used = [r for r in rels if conn[r.i] and conn[r.j]]
    R = Rc
    st = {}
    for thr in prune_deg:
        res = rel_residuals_deg(R, used)
        used = [r for r, e in zip(used, res) if abs(r.i - r.j) <= seq_graph or e <= thr]
        R, st = rotation_averaging(n, used, yaw_route, yw, R, **kw)
    st.update({"connected": int(conn.sum()), "edges": len(used), "edges_all": len(rels)})
    return R, conn, used, st


def _components(n: int, rels: list[RelPose]) -> np.ndarray:
    par = list(range(n))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for r in rels:
        par[f(r.i)] = f(r.j)
    return np.array([f(i) for i in range(n)])


def pose_error_stats(R_wc: np.ndarray, C: np.ndarray, use: np.ndarray, rels: list[RelPose]) -> dict:
    """Graph quality (no ground truth): images used, unconnected images."""
    deg = np.zeros(len(R_wc), int)
    for r in rels:
        deg[r.i] += 1
        deg[r.j] += 1
    return {"used": int(use.sum()), "isolated": int((deg == 0).sum())}


# ---------------------------------------------------------------- full bundle (called by stages/register.py)
@dataclass
class GraphParams:
    focal: float | None = None          # focal length px (None = estimate from F matrices, DB camera value on failure)
    seq_graph: int = 5                  # pose graph: all pairs with sequence gap at most this
    extra_per_image: int = 5            # other pairs: this many per image with the most inliers
    min_inliers: int = 30
    sigma_yaw_deg: float = 30.0         # weak route-yaw constraint (v4 synthetic video sways up to ±40° from heading)
    # drop from the initial model if pose graph position is farther than this from the route (prevents teleports)
    max_shift_m: float = 3.0
    # pairs not used in the graph (name pairs). Opposite-direction pairs: E-matrix rotation is unreliable (RESULTS.md
    # sec. 7)
    exclude: frozenset = frozenset()


def route_order(priors: dict, names: list[str] | None = None, fps: float = 30.0):
    """priors.json -> (image names in order, P (n,3), t (n,), sigma (n,3)). Order = name order (= time order, extract's
    f_<number>). If names is given, only images in it. If t is missing, number/fps."""
    fr = {f["image"]: f for f in priors.get("frames", [])}
    order = sorted(n for n in fr if names is None or n in set(names))
    P = np.array([fr[n]["xyz"] for n in order], float).reshape(-1, 3)
    T = np.array([float(fr[n].get("t", k / fps)) for k, n in enumerate(order)])
    S = np.array([fr[n].get("sigma", [1.0, 1.0, 1.0]) for n in order], float).reshape(-1, 3)
    S = np.maximum(S, 1e-3)
    return order, P, T, S


def _focal_from_db(dbd: DbData, order: list[str], lo_gap: int = 3, hi_gap: int = 10):
    idx = {n: k for k, n in enumerate(order)}
    id2k = {iid: idx[nm] for iid, nm in dbd.names.items() if nm in idx}
    Fs = [g["F"] for (a, b), g in dbd.geoms.items()
          if a in id2k and b in id2k and lo_gap <= abs(id2k[a] - id2k[b]) <= hi_gap and g["config"] in (2, 3)]
    _, _, w, h, _ = dbd.camera
    return estimate_focal(Fs, int(w), int(h))


def solve_graph(db: Path, priors: dict, names: list[str] | None = None, prm: GraphParams | None = None) -> dict:
    """Verified pairs in DB (two_view_geometries) + route -> initial pose per image (no points, pose graph only).
    Returns dict: order, R (n,3,3 world_from_cam), C (n,3), use (n,) bool, focal, K, dist, heading (route_headings),
    rels (used edges), stats (JSON-serializable)."""
    import time
    prm = prm or GraphParams()
    t0 = time.time()
    order, P, T, S = route_order(priors, names)
    n = len(order)
    if n < 3:
        raise ValueError(f"Only {n} images have route positions (need 3 or more)")
    head = route_headings(P, T)
    dbd = read_db(db, exclude=prm.exclude)
    focal, finfo = (prm.focal, {"given": True}) if prm.focal else _focal_from_db(dbd, order)
    K, dist = camera_K(dbd, focal)
    rels = collect_relposes(dbd, order, K, dist, seq_graph=prm.seq_graph, extra_per_image=prm.extra_per_image,
                            min_inliers=prm.min_inliers)
    if not rels:
        raise ValueError("No pose graph edges (check matching results)")
    t1 = time.time()
    R, conn, used, rst = solve_rotations(n, rels, head["yaw"], head["flag"], seq_graph=prm.seq_graph,
                                         sigma_yaw_deg=prm.sigma_yaw_deg)
    t2 = time.time()
    C, tst = translation_averaging(R, used, P, S)
    shift = np.linalg.norm(C - P, axis=1)
    far = conn & (shift > prm.max_shift_m)
    use = conn & ~far
    flag = np.asarray(head["flag"], bool)
    yaw_dev = np.degrees(np.abs(_wrap(np.array([R_yaw(r) for r in R]) - head["yaw"])))
    st = {"frames": n, "focal": None if focal is None else round(float(focal), 2), "focal_info": finfo,
          "relposes": len(rels), "relposes_with_direction": int(sum(r.d is not None for r in rels)),
          "rotation": rst, "translation": tst, "connected": int(conn.sum()), "used": int(use.sum()),
          "dropped_far": int(far.sum()), "route_flagged": int(flag.sum()),
          "route_flag_reasons": {k: int(sum(1 for r in head["reason"] if r == k)) for k in ("stop", "turn", "near")},
          "yaw_off_route_median_deg": round(float(np.median(yaw_dev[conn])), 2) if conn.any() else None,
          "yaw_off_route_p90_deg": round(float(np.percentile(yaw_dev[conn], 90)), 2) if conn.any() else None,
          "seconds": {"relposes": round(t1 - t0, 2), "rotations": round(t2 - t1, 2),
                      "translations": round(time.time() - t2, 2)}}
    return {"order": order, "R": R, "C": C, "use": use, "focal": focal, "K": K, "dist": dist, "heading": head,
            "rels": used, "dbd": dbd, "stats": st}


def pair_ids(db: Path, name_pairs) -> dict:
    """Name pairs -> DB pair_id (only when both images exist). Returns {frozenset(name pair): pair_id}."""
    with closing(sqlite3.connect(str(db))) as c:
        ids = {n: i for i, n in c.execute("SELECT image_id, name FROM images")}
    out = {}
    for a, b in name_pairs:
        if a in ids and b in ids:
            out[frozenset((a, b))] = pair_id(ids[a], ids[b])
    return out


def delete_pairs(db: Path, pids) -> int:
    """Delete pairs from two_view_geometries (use on a copy only). Returns number of rows deleted."""
    with closing(sqlite3.connect(str(db))) as c, c:
        cur = c.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", [(int(p),) for p in pids])
        return cur.rowcount if cur.rowcount is not None else 0


def graph_yaw(g: dict) -> np.ndarray:
    """Yaw for pair selection: rotation-averaged value for connected images, otherwise route yaw."""
    yaw = np.array(g["heading"]["yaw"], float).copy()
    for i in np.flatnonzero(g["use"]):
        yaw[i] = R_yaw(g["R"][i])
    return yaw


def reference_from_graph(g: dict):
    """Reference poses for pair_verify.verify_pairs (only rotation is reliable -> use with the direction check off)."""
    from .pair_verify import Reference
    poses = {nm: (g["R"][k], g["C"][k]) for k, nm in enumerate(g["order"]) if g["use"][k]}
    return Reference(poses, g["K"], g["dist"], {"poses": len(poses), "source": "anchored"})


def observation_counts(m: cmodel.Model) -> dict[str, int]:
    return {im.name: int((np.asarray(im.pid) >= 0).sum()) for im in m.images.values()}


def weak_images(m: cmodel.Model, min_obs: int) -> set[str]:
    """Names of images with fewer than min_obs 3D point observations (pose not confirmed by points -> drop and
    re-register later)."""
    return {nm for nm, c in observation_counts(m).items() if c < min_obs}


# ---------------------------------------------------------------- windowed BA (BA speed experiment a)
def windows(order: list[str], size: int, step: int | None = None) -> list[tuple[list[str], list[str]]]:
    """Overlapping windows in video order [(window images, center images taken from this window)]. Center = window minus
    (size-step)/2 at each end (first window extends to the front, last window to the back end). Every image is in the
    center of exactly one window."""
    n = len(order)
    if n == 0:
        return []
    size = max(2, min(size, n))
    step = max(1, min(step or size // 2, size))
    starts = list(range(0, max(1, n - size + 1), step))
    if starts[-1] + size < n:
        starts.append(n - size)
    ends = [s0 + size for s0 in starts]
    bounds = [0] + [(starts[w + 1] + ends[w]) // 2 for w in range(len(starts) - 1)] + [n]
    out = [(order[s0:e0], order[bounds[w]:bounds[w + 1]]) for w, (s0, e0) in enumerate(zip(starts, ends))]
    return out


def submodel(m: cmodel.Model, names: set[str]) -> cmodel.Model:
    """Model with only the names images (keep only points seen by 2+ remaining images)."""
    return cmodel.remove_images(m, {im.name for im in m.images.values() if im.name not in names})[0]


def _umeyama(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    A = U @ D @ Vt
    var = xs.var(0).sum()
    s = float(np.trace(np.diag(S) @ D) / var) if var > 1e-12 else 1.0
    return s, A, mu_d - s * A @ mu_s


def merge_windows(base: cmodel.Model, results: list[tuple[list[str], cmodel.Model]]) -> tuple[cmodel.Model, dict]:
    """For each window, align its BA'd model to the window's input poses (base) by a similarity transform, then put only
    the center image poses into base (points are discarded -> redone by point_triangulator). results: [(center images,
    BA'd window model)]."""
    from .pair_verify import transform_model
    byname = {im.name: im for im in base.images.values()}
    images = {iid: cmodel.Image(im.id, im.q, im.t, im.camera_id, im.name) for iid, im in base.images.items()}
    moved = []
    for core, wm in results:
        common = [im.name for im in wm.images.values() if im.name in byname]
        if len(common) < 3:
            continue
        src = np.array([next(i for i in wm.images.values() if i.name == nm).center for nm in common])
        dst = np.array([byname[nm].center for nm in common])
        s, A, b = _umeyama(src, dst)
        wt = transform_model(cmodel.Model(wm.cameras, wm.images, {}, None, None), s, A, b)
        for im in wt.images.values():
            if im.name in core:
                old = byname[im.name]
                images[old.id] = cmodel.Image(old.id, im.q, im.t, old.camera_id, old.name)
                moved.append(float(np.linalg.norm(im.center - old.center)))
    st = {"windows": len(results), "moved_median_m": round(float(np.median(moved)), 3) if moved else None,
          "moved_max_m": round(float(np.max(moved)), 3) if moved else None}
    cams = {cid: c for cid, c in base.cameras.items()}
    if results:                                  # camera (focal length, distortion) from the middle window's BA
        cams = dict(results[len(results) // 2][1].cameras)
    return cmodel.Model(cams, images, {}), st


# ---------------------------------------------------------------- 5) section scale linking / route timing check
# (RESULTS.md sec. 7) Where points do not connect (e.g. turning at an end), the model splits into several rigid
# segments, each taking its scale from the route -> if knot times are wrong (route spacing is wrong), segment scale
# freezes wrong (v4 +2 s: front segment 10% small). Fixes:
# a) opposite-direction pairs (select_cross_pairs): images seeing the same wall from opposite sides (yaw difference >
   # 60°, sight lines meet ahead).
# The only pairs linking front and back segments by 3D points. Corridor ends look alike, so many false pairs; with
# rotation known (graph/model), RANSAC only the translation direction and filter by inlier ratio (verify_cross_pairs).
# v4: candidates 1,362 -> 281, 0 false
# b) timing_check: within a rigid segment, per knot interval (route distance / model distance) = k (route spacing / true
   # spacing);
# between segments, scale ratio from a)'s 3D-3D correspondences. If interval k values differ -> knot time error -> warn,
# estimate new knot times
# c) retime_knots: keep the strokes, only re-divide the knots' arc-length along the stroke, rebuild the route and redo
   # from the graph
def select_cross_pairs(P: np.ndarray, yaw: np.ndarray, max_dist_m: float = 6.0, min_yaw_deg: float = 60.0,
                       max_depth_m: float = 10.0, max_per_image: int = 30, min_gap: int = 20) -> list[tuple[int, int]]:
    """Opposite-direction pair candidates (i<j): route horizontal distance within max_dist_m, yaw difference >
    min_yaw_deg, sequence gap > min_gap, and the two (horizontal) sight lines meet 0.3~max_depth_m in front of both
    images (they see the same wall part). Up to max_per_image nearest per image."""
    P, yaw = np.asarray(P, float), np.asarray(yaw, float)
    n = len(P)
    ct = math.cos(math.radians(min_yaw_deg))
    U = np.stack([np.cos(yaw), np.sin(yaw)], 1)
    out = set()
    for i in range(n):
        d = np.linalg.norm(P[:, :2] - P[i, :2], axis=1)
        ok = (d <= max_dist_m) & (np.cos(yaw - yaw[i]) < ct) & (np.abs(np.arange(n) - i) > min_gap)
        cand = []
        for j in np.flatnonzero(ok):
            M = np.stack([U[i], -U[j]], 1)
            if abs(np.linalg.det(M)) < 1e-6:
                continue
            lam = np.linalg.solve(M, P[j, :2] - P[i, :2])
            if 0.3 < lam[0] < max_depth_m and 0.3 < lam[1] < max_depth_m:
                cand.append((d[j], int(j)))
        for _, j in sorted(cand)[:max_per_image]:
            out.add((min(i, j), max(i, j)))
    return sorted(out)


def direction_given_rotation(b1: np.ndarray, b2: np.ndarray, R21: np.ndarray, thr_rad: float, iters: int = 200,
                             seed: int = 0) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Translation direction only, with known rotation (R21 = cam2_from_cam1): direction c of cam2 center in cam1 coords
    (unit). Two-point RANSAC (c = n_a x n_b, n = b1 x R21^T b2), residual = angle of cam2 ray off the epipolar plane.
    Sign chosen for positive depth. Returns (c, inliers, median parallax deg)."""
    if len(b1) < 5:
        return None
    r2 = b2 @ R21                                            # cam2 rays into cam1 orientation
    nrm = np.cross(b1, r2)
    nn = np.linalg.norm(nrm, axis=1)
    rng = np.random.default_rng(seed)

    def resid(c):
        pl = np.cross(c[None], b1)
        pl /= np.maximum(np.linalg.norm(pl, axis=1, keepdims=True), 1e-12)
        return np.abs(np.sum(pl * r2, 1))
    a = rng.integers(0, len(b1), iters)
    b = (a + rng.integers(1, len(b1), iters)) % len(b1)
    H = np.cross(nrm[a], nrm[b])                             # hypotheses (iters, 3)
    hn = np.linalg.norm(H, axis=1)
    H = H[hn > 1e-12] / hn[hn > 1e-12, None]
    if not len(H):
        return None
    pl = np.cross(H[:, None, :], b1[None])                   # (h, n, 3)
    pl /= np.maximum(np.linalg.norm(pl, axis=2, keepdims=True), 1e-12)
    cnt = (np.abs(np.einsum("hnk,nk->hn", pl, r2)) < thr_rad).sum(1)
    best = resid(H[int(np.argmax(cnt))]) < thr_rad
    if best.sum() < 3:
        return None
    sel = best & (nn > 1e-9)
    c = np.linalg.svd(nrm[sel] / nn[sel, None])[2][-1]
    lam = np.array([np.linalg.lstsq(np.stack([u, -v], 1), c, rcond=None)[0] for u, v in zip(b1[sel], r2[sel])])
    if np.sum((lam[:, 0] < 0) & (lam[:, 1] < 0)) > np.sum((lam[:, 0] > 0) & (lam[:, 1] > 0)):
        c = -c
    inl = resid(c) < thr_rad
    par = float(np.degrees(np.median(np.arccos(np.clip(np.sum(b1[inl] * r2[inl], 1), -1, 1))))) if inl.any() else 0.0
    return c, inl, par


def verify_cross_pairs(dbd: DbData, order: list[str], R_wc: dict, K: np.ndarray, dist: np.ndarray,
                       pairs: list[tuple[int, int]], min_inliers: int = 15, min_frac: float = 0.7,
                       min_parallax_deg: float = 3.0, thr_px: float = 2.0) -> list[dict]:
    """Opposite-direction pair check: from DB verified matches + known rotations (R_wc: name -> world_from_cam), solve
    translation direction only, keeping pairs with >= min_inliers inliers, ratio >= min_frac,
    parallax >= min_parallax_deg. Returns [{"i", "j", "n", "frac", "parallax_deg", "dir_w" (world i->j direction), "kp":
    (i feature indices, j feature indices)}]."""
    byname = {nm: iid for iid, nm in dbd.names.items()}
    out = []
    for i, j in pairs:
        ni, nj = order[i], order[j]
        if ni not in R_wc or nj not in R_wc or ni not in byname or nj not in byname:
            continue
        a, b = byname[ni], byname[nj]
        g = dbd.geoms.get((min(a, b), max(a, b)))
        if g is None or len(g["m"]) < min_inliers or a not in dbd.keypoints or b not in dbd.keypoints:
            continue
        m = g["m"] if a < b else g["m"][:, ::-1]
        b1 = _bearings(dbd.keypoints[a][m[:, 0]], K, dist)
        b2 = _bearings(dbd.keypoints[b][m[:, 1]], K, dist)
        Ri, Rj = R_wc[ni], R_wc[nj]
        r = direction_given_rotation(b1, b2, Rj.T @ Ri, thr_px / K[0, 0], seed=i * 7919 + j)
        if r is None:
            continue
        c, inl, par = r
        if inl.sum() < min_inliers or inl.mean() < min_frac or par < min_parallax_deg:
            continue
        out.append({"i": int(i), "j": int(j), "n": int(inl.sum()), "frac": round(float(inl.mean()), 3),
                    "parallax_deg": round(par, 1), "dir_w": Ri @ c, "kp": (m[inl, 0], m[inl, 1])})
    return out


def rigid_segments(m: cmodel.Model, order: list[str], min_shared: int = 20, window: int = 6) -> list[list[int]]:
    """Segments connected by 3D points in the model: among time-ordered registered images, cut where points seen by both
    the previous window images and the next window images number fewer than min_shared. Returns list of sequence indices
    per segment (by order)."""
    idx = {nm: k for k, nm in enumerate(order)}
    ims = sorted((idx[im.name], im) for im in m.images.values() if im.name in idx)
    if not ims:
        return []
    S = [set(int(x) for x in im.pid if x >= 0) for _, im in ims]
    segs, cur = [], [ims[0][0]]
    for a in range(len(ims) - 1):
        left = set().union(*S[max(0, a - window + 1):a + 1])
        right = set().union(*S[a + 1:a + 1 + window])
        if len(left & right) < min_shared:
            segs.append(cur)
            cur = []
        cur.append(ims[a + 1][0])
    segs.append(cur)
    return segs


def _arc(C: np.ndarray, smooth: int = 2) -> np.ndarray:
    """Horizontal cumulative distance of time-ordered centers (n,3) (after a moving average over smooth images each
    side)."""
    if len(C) < 2:
        return np.zeros(len(C))
    Q = C[:, :2]
    if smooth > 0 and len(Q) > 2 * smooth + 1:
        k = np.ones(2 * smooth + 1) / (2 * smooth + 1)
        Q = np.stack([np.convolve(np.pad(Q[:, a], smooth, mode="edge"), k, mode="valid") for a in range(2)], 1)
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]


def _sim3_scale(XA: np.ndarray, XB: np.ndarray, thr: float = 0.3, iters: int = 300, seed: int = 0):
    """s of XA ~ s R XB + t (3-point RANSAC + inlier Umeyama). Returns (s, inlier count, inlier spread m) or None."""
    n = len(XA)
    if n < 6:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        sel = rng.choice(n, 3, replace=False)
        if np.linalg.norm(np.cross(XB[sel[1]] - XB[sel[0]], XB[sel[2]] - XB[sel[0]])) < 1e-4:
            continue
        s, A, b = _umeyama(XB[sel], XA[sel])
        inl = np.linalg.norm(s * XB @ A.T + b - XA, axis=1) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 6:
        return None
    for _ in range(3):
        s, A, b = _umeyama(XB[best], XA[best])
        best = np.linalg.norm(s * XB @ A.T + b - XA, axis=1) < thr
        if best.sum() < 6:
            return None
    spread = float(np.sqrt(np.sum(XB[best].var(0))))
    return float(s), int(best.sum()), spread


def timing_check(m: cmodel.Model, order: list[str], T: np.ndarray, knots_t: list[float], knots_s: list[float],
                 crosses: list[dict] | None = None, min_part_m: float = 2.0,
                 min_part_frames: int = 8, min_shared: int = 20, min_corr: int = 20, min_spread_m: float = 1.0,
                 warn_frac: float = 0.08) -> dict:
    """Route timing check + per-interval scale estimate. For each knot interval I (knots_t[a]~knots_t[a+1]), k_I = route
    spacing / true spacing (relative).
      Within a segment: log(route distance / model distance) = log k_I - log σ_seg (σ = model scale, one per segment)
      Between segments: similarity scale between 3D points of the same features in opposite-direction pairs (crosses)
      = σ_A / σ_B
    Weighted least squares (weights = route distance, correspondence count), gauge = route-distance-weighted mean log k
    = 0. Returns dict: intervals [{t0, t1, k, n_parts, linked}], segments, links, spread (max/min k - 1), warn, ..."""
    idx = {nm: k for k, nm in enumerate(order)}
    ims = {idx[im.name]: im for im in m.images.values() if im.name in idx}
    segs = rigid_segments(m, order, min_shared=min_shared)
    seg_of = {k: s for s, ks in enumerate(segs) for k in ks}
    kt, ks = [float(x) for x in knots_t], [float(x) for x in knots_s]
    nI = max(0, len(kt) - 1)

    def s_at(t):
        return float(np.interp(t, kt, ks)) if kt else 0.0

    def interval(t):
        if nI == 0:
            return None
        return int(min(nI - 1, max(0, np.searchsorted(kt, t, "right") - 1)))
    parts = []
    for s, kk in enumerate(segs):
        C = np.array([ims[k].center for k in kk])
        a = _arc(C)
        lab = np.array([interval(T[k]) if interval(T[k]) is not None else -1 for k in kk])
        for I in sorted(set(lab.tolist()) - {-1}):
            sel = np.flatnonzero(lab == I)
            if len(sel) < min_part_frames:
                continue
            k0, k1 = kk[sel[0]], kk[sel[-1]]
            dr = abs(s_at(T[k1]) - s_at(T[k0]))
            da = a[sel[-1]] - a[sel[0]]
            if dr < min_part_m or da <= 1e-6:
                continue
            parts.append({"segment": s, "interval": I, "frames": [order[k0], order[k1]], "route_m": round(dr, 3),
                          "model_m": round(float(da), 3), "w": min(dr, da)})
    links = []
    if crosses:
        pts = {}                                        # (seg A, seg B) -> [(XA, XB)]
        for c in crosses:
            i, j = c["i"], c["j"]
            if i not in ims or j not in ims or seg_of.get(i) is None or seg_of.get(j) is None:
                continue
            sA, sB = seg_of[i], seg_of[j]
            if sA == sB:
                continue
            pa, pb = ims[i].pid, ims[j].pid
            for ki, kj in zip(*c["kp"]):
                if ki < len(pa) and kj < len(pb) and pa[ki] >= 0 and pb[kj] >= 0 and pa[ki] != pb[kj]:
                    key, xa, xb = ((sA, sB), m.points[int(pa[ki])].xyz, m.points[int(pb[kj])].xyz) if sA < sB else \
                        ((sB, sA), m.points[int(pb[kj])].xyz, m.points[int(pa[ki])].xyz)
                    pts.setdefault(key, []).append((xa, xb))
        for (sA, sB), lst in sorted(pts.items()):
            XA, XB = np.array([p[0] for p in lst]), np.array([p[1] for p in lst])
            r = _sim3_scale(XA, XB)
            ok = r is not None and r[1] >= min_corr and r[2] >= min_spread_m
            links.append({"a": sA, "b": sB, "corr": len(lst), "scale": None if r is None else round(r[0], 4),
                          "inliers": None if r is None else r[1], "spread_m": None if r is None else round(r[2], 2),
                          "used": bool(ok)})
    # unknowns: log k (nI) + log σ (segment count). Observations: parts, links. Gauge: Σ w log k = 0
    nS = len(segs)
    rows, rhs, wts = [], [], []
    for p in parts:
        r = np.zeros(nI + nS)
        r[p["interval"]] = 1.0
        r[nI + p["segment"]] = -1.0
        rows.append(r); rhs.append(math.log(p["route_m"] / p["model_m"])); wts.append(math.sqrt(p["w"]))
    for lk in links:
        if lk["used"]:
            r = np.zeros(nI + nS)
            r[nI + lk["a"]] = 1.0
            r[nI + lk["b"]] = -1.0
            rows.append(r); rhs.append(math.log(lk["scale"])); wts.append(math.sqrt(lk["inliers"]))
    # connectivity: interval-segment bipartite graph (parts) + segment-segment (links). Compare only the largest
    # component
    par = list(range(nI + nS))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for p in parts:
        par[f(p["interval"])] = f(nI + p["segment"])
    for lk in links:
        if lk["used"]:
            par[f(nI + lk["a"])] = f(nI + lk["b"])
    observed = sorted({p["interval"] for p in parts})
    comp = {}
    for I in observed:
        comp.setdefault(f(I), []).append(I)
    main = max(comp.values(), key=lambda v: (len(v), sum(ks[I + 1] - ks[I] for I in v)), default=[])
    logk = np.full(nI, np.nan)
    if rows and main:
        rw = np.array(wts)
        Aw = np.array(rows) * rw[:, None]
        bw = np.array(rhs) * rw
        g = np.zeros(nI + nS)
        for I in main:
            g[I] = abs(ks[I + 1] - ks[I])
        g /= max(g.sum(), 1e-9)
        Aw = np.vstack([Aw, 10.0 * g])
        bw = np.r_[bw, 0.0]
        x = np.linalg.lstsq(Aw, bw, rcond=None)[0]
        for I in main:
            logk[I] = x[I]
    ivs = []
    for I in range(nI):
        ivs.append({"t0": kt[I], "t1": kt[I + 1], "route_m": round(abs(ks[I + 1] - ks[I]), 3),
                    "k": None if not np.isfinite(logk[I]) else round(float(math.exp(logk[I])), 4),
                    "n_parts": sum(1 for p in parts if p["interval"] == I)})
    ksel = [math.exp(v) for v in logk if np.isfinite(v)]
    spread = (max(ksel) / min(ksel) - 1.0) if len(ksel) >= 2 else 0.0
    return {"intervals": ivs, "segments": [[order[s[0]], order[s[-1]], len(s)] for s in segs], "parts": parts,
            "links": links, "spread": round(spread, 4), "warn": bool(spread > warn_frac),
            "warn_frac": warn_frac, "compared_intervals": len(ksel)}


def retime_knots(knots_t: list[float], knots_s: list[float], ks: list[float | None]) -> list[float]:
    """Re-divide the knots' arc-length along the stroke by interval k (route spacing / true spacing): true interval
    distance ∝ route distance / k, first and last knot distances unchanged (total stroke length kept). Intervals without
    k (not comparable) use 1 (route unchanged)."""
    d = np.diff(np.asarray(knots_s, float))
    kk = np.array([1.0 if k is None else float(k) for k in ks])
    nd = d / kk
    tot = d.sum()
    if abs(nd.sum()) < 1e-12:
        return [float(x) for x in knots_s]
    nd *= tot / nd.sum()
    return [float(x) for x in np.r_[knots_s[0], knots_s[0] + np.cumsum(nd)]]


def anchor_time_shifts(knots_t: list[float], knots_s: list[float], new_s: list[float]) -> list[float]:
    """Time at which the re-divided route (new_s, same times knots_t) reaches the original knot distance knots_s[a],
    minus the original time."""
    t = np.asarray(knots_t, float)
    ns = np.asarray(new_s, float)
    out = []
    for a, s in enumerate(knots_s):
        if np.all(np.diff(ns) >= 0):
            ta = float(np.interp(s, ns, t))
        else:
            ta = float(t[a])
        out.append(round(ta - float(t[a]), 3))
    return out
