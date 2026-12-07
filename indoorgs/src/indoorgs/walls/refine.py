"""Refit the real positions of floor plan planes from registration points (COLMAP points3D).

Tape/box plans are off by a few cm to tens of cm, and registration scale fitted with position priors (σ≈0.5 m) can be
off by a few %. So each plane's position (shift along the normal) and small tilt are refit from sparse points before
use.

Public API
  assign_points(planes, xyz, search, uv_margin)  -> (N,) plane index (-1 = no plane)
  refine_planes(planes, xyz, ...)                 -> (fitted plane list, per-plane info dict list)
  room_widths(planes_before, planes_after)        width between opposing walls (plan vs fit) - to check overall scale
    error
  flatness(xyz, planes, band)                     |distance| RMS/median of points near planes (point-based flatness)

Fitting (per plane)
  Fit s = a + b·u + c·v with plane 2D coords (u, v) (relative to plane center) and signed distance s to the plan plane.
  1) RANSAC: 3-point hypotheses, drop those with tilt atan(√(b²+c²)) over 2·max_tilt, maximize count of |residual| <
    inlier_thr.
  2) Refine with IRLS (Huber, k = inlier_thr/2).
  3) If tilt exceeds max_tilt_deg, shrink (b, c) to that angle and refit a only (clamped=True).
  Fitted plane normal = n - b·U - c·V (normalized). shift_m = shift a at the plane center (along plan normal, + = into
  the room). Coverage: fraction of in-plane (contains_uv) cells of a cell-size grid that hold inliers.
  Points in the edge band (edge_band, 0.15 m from the outer border) mix with neighbouring planes, so they are not used
  for fitting/coverage. If inliers < min_points, coverage < min_coverage, or |shift| ≥ 0.9·search, the plan plane is
  kept (source "plan").

Scale check and far-plane re-search (e2e_v4 proposals 1/2, scale_search)
  scale_check: if both opposing planes are fitted, fitted width / plan width per axis (wall normal direction x/y/..,
  floor-ceiling z). Overall scale s = Σ fit·plan / Σ plan² (tape error is in cm, so long pairs weigh more). Warn if
  |s-1| or an axis ratio exceeds SCALE_WARN. Then a 2nd pass for unfitted planes only: around the plan plane scaled by
  s about camera center c (_scaled_plane), fit points within search + scale_tol·(distance from c to plane) (max
  max_search) with the same criteria (inliers/coverage/tilt, else relaxed). Rejected if cameras lie behind the fitted
  plane (outside the room). Accepted planes get source "fit_scaled" (not used for seeds/snap by default).
"""
from __future__ import annotations

import math

import numpy as np

from .planes import Plane, WALL, better_face

__all__ = ["assign_points", "refine_planes", "room_widths", "flatness", "face_coverage", "edge_distance",
           "scale_check", "SCALE_WARN"]

SCALE_WARN = 0.02          # scale warning if fitted width / plan width is farther than this from 1 (e2e_v4: 0.913)
# scales farther than this are blamed on misfitted planes and not used for the far-plane 2nd search (wider search
# only)
MAX_SCALE_DEV = 0.15
CAM_BEHIND_MARGIN = 0.05   # cameras more than this (m) behind (outside) a 2nd-pass plane
CAM_BEHIND_MAX_FRAC = 0.01  # above this fraction (and 2 images) reject the plane (fake plane crossing the camera path)


def assign_points(planes: list[Plane], xyz: np.ndarray, search: float = 0.30, uv_margin: float = 0.10) -> np.ndarray:
    """Per point, index of the nearest plane with |signed distance| < search inside the extent (uv_margin allowed,
    door holes excluded). Walls shared by two rooms (back-to-back planes) are split by the point's side instead of
    distance (planes.better_face)."""
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    best_sd = np.full(len(xyz), np.nan)
    idx = np.full(len(xyz), -1, np.int64)
    normals = np.array([p.n for p in planes], float).reshape(-1, 3)
    for k, p in enumerate(planes):
        sd = p.signed_dist(xyz)
        cand = np.flatnonzero(np.abs(sd) < search)
        if len(cand) == 0:
            continue
        cur = idx[cand]
        has = cur >= 0
        win = better_face(sd[cand], p.n, best_sd[cand], normals[np.maximum(cur, 0)], has)
        cand = cand[win]
        if len(cand) == 0:
            continue
        ok = p.contains_uv(p.uv(xyz[cand]), uv_margin)
        cand = cand[ok]
        best_sd[cand] = sd[cand]
        idx[cand] = k
    return idx


def face_coverage(p: Plane, uv: np.ndarray, cell: float = 0.5) -> float:
    """Fraction of in-plane grid cells holding at least one uv point."""
    nu = max(1, int(math.ceil(p.size[0] / cell)))
    nv = max(1, int(math.ceil(p.size[1] / cell)))
    cu = (np.arange(nu) + 0.5) * p.size[0] / nu
    cv = (np.arange(nv) + 0.5) * p.size[1] / nv
    CU, CV = np.meshgrid(cu, cv, indexing="ij")
    valid = p.contains_uv(np.stack([CU.ravel(), CV.ravel()], 1)).reshape(nu, nv)
    if not valid.any():
        return 0.0
    uv = np.asarray(uv, float).reshape(-1, 2)
    if len(uv) == 0:
        return 0.0
    iu = np.clip((uv[:, 0] / p.size[0] * nu).astype(int), 0, nu - 1)
    iv = np.clip((uv[:, 1] / p.size[1] * nv).astype(int), 0, nv - 1)
    hit = np.zeros((nu, nv), bool)
    hit[iu, iv] = True
    return float((hit & valid).sum() / valid.sum())


def edge_distance(p: Plane, uv: np.ndarray) -> np.ndarray:
    """Distance to the plane's outer border (walls: rectangle, floor/ceiling: room polygon). Door hole edges don't
    count."""
    uv = np.atleast_2d(np.asarray(uv, float))
    if p.polygon is None:
        return np.minimum.reduce([uv[:, 0], p.size[0] - uv[:, 0], uv[:, 1], p.size[1] - uv[:, 1]])
    P = p.point(uv[:, 0], uv[:, 1])
    x, y = P[:, 0], P[:, 1]
    best = np.full(len(uv), np.inf)
    n = len(p.polygon)
    for i in range(n):
        a = np.array(p.polygon[i], float)
        b = np.array(p.polygon[(i + 1) % n], float)
        ab = b - a
        t = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / max(ab @ ab, 1e-12), 0, 1)
        best = np.minimum(best, np.hypot(x - a[0] - t * ab[0], y - a[1] - t * ab[1]))
    return best


def _wlsq(A: np.ndarray, s: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = np.sqrt(w)
    sol, *_ = np.linalg.lstsq(A * sw[:, None], s * sw, rcond=None)
    return sol


def _irls(A, s, w, sol, thr, iters=15):
    """Huber IRLS (k = thr/2, residuals over 3·thr dropped). Starts from sol."""
    k = thr / 2
    for _ in range(iters):
        r = np.abs(A @ sol - s)
        hw = np.where(r <= k, 1.0, k / np.maximum(r, 1e-12)) * (r < 3 * thr)
        if (hw > 0).sum() < A.shape[1]:
            break
        new = _wlsq(A, s, w * hw)
        if np.allclose(new, sol, atol=1e-7):
            sol = new
            break
        sol = new
    return sol


def _clamp_tilt(A, s, w, u, v, sol, thr, max_tan):
    t = math.hypot(sol[1], sol[2])
    if t <= max_tan:
        return sol, False
    sol = sol.copy()
    sol[1:] *= max_tan / t
    for _ in range(10):
        r = s - sol[1] * u - sol[2] * v
        m = np.abs(r - sol[0]) < thr
        if not m.any():
            break
        sol[0] = float(np.average(r[m], weights=w[m]))
    return sol, True


def _cell_keys(u, v, cell):
    iu = np.floor((u - u.min()) / cell).astype(np.int64)
    iv = np.floor((v - v.min()) / cell).astype(np.int64)
    return iu, iv, int(iu.max()) + 1, int(iv.max()) + 1


def _refit(A, s, w, keep, sol, thr, cols):
    """IRLS on keep points, solving only cols (e.g. [0], [0, 1], [0, 1, 2]); other coefficients 0."""
    cols = list(cols)
    sub = _irls(A[keep][:, cols], s[keep], w[keep], sol[cols], thr)
    out = np.zeros(3)
    out[cols] = sub
    return out


def _front_patches(u, v, s, w, sol, *, cell, min_cell_pts, front_min, max_protrude, max_front_area):
    """Stage 1 (per blob): median residual per blob of occupied cells joined by 8-neighbourhood. A blob clearly in
    front of the others (area-weighted median of bounding boxes) (diff > max(front_min, 2·(se_k + se_rest))) with
    bounding box under max_front_area of the total = a protruding object. With sparse wall points and dense poster
    points, the tilt fits the poster, hiding it from per-cell residuals (wall_ab corr:w0: a 0.74° tilt explained the
    poster as a slope), so blobs are compared using tilt-free residuals."""
    from scipy import ndimage

    r = s - sol[0]
    cand = np.abs(r - np.median(r)) < max_protrude
    iu, iv, nu, nv = _cell_keys(u, v, cell)
    cnt = np.zeros((nu, nv), np.int64)
    np.add.at(cnt, (iu[cand], iv[cand]), 1)
    occ = cnt >= min_cell_pts
    lab, nl = ndimage.label(occ, structure=np.ones((3, 3)))
    excl = np.zeros(len(s), bool)
    if nl < 2:
        return excl
    oi, oj = np.nonzero(occ)
    box_all = (oi.max() - oi.min() + 1) * (oj.max() - oj.min() + 1)
    pl = lab[iu, iv]
    meds, ses, boxes = [], [], []
    for li, sl in enumerate(ndimage.find_objects(lab), start=1):
        m = cand & (pl == li)
        rk = r[m]
        meds.append(float(np.median(rk)))
        sig = 1.4826 * float(np.median(np.abs(rk - np.median(rk)))) + 0.003
        ses.append(1.25 * sig / math.sqrt(len(rk)))
        boxes.append((sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start))
    meds, ses, boxes = np.array(meds), np.array(ses), np.array(boxes, float)
    for k in range(nl):
        if boxes[k] >= max_front_area * box_all:
            continue
        o = np.arange(nl) != k
        mo = meds[o]
        order = np.argsort(mo)
        cw = np.cumsum(boxes[o][order])
        jm = order[np.searchsorted(cw, 0.5 * cw[-1])]
        rest = mo[jm]
        se_rest = ses[o][jm]
        if meds[k] - rest > max(front_min, 2 * (ses[k] + se_rest)):
            excl |= cand & (pl == k + 1)
    return excl


def _backmost(u, v, s, w, sol, thr, *, cell=0.25, min_cell_pts=3, front_min=0.006, max_protrude=0.12,
              max_front_area=0.5, iters=12, offset_only=False):
    """Drop point clusters in front of (inside the room from) the fitted plane (posters, frames and other protruding
    objects) and refit to the backmost layer. (11-28 wall_ab bug 2: white walls have no points, so poster-front points
    outnumbered wall points -> plane tilted 0.76° and moved 1 cm forward)

    Stage 1 _front_patches (per blob, tilt-free residuals). Stage 2 (per cell, current fit): split the plane into cell
    (m) cells, median residual m_c per cell (>= min_cell_pts points). m_c > max(front_min, 2·se_c) (se_c = 1.25·σ/√n_c,
    σ = residual MAD) marks a 'front cell'. Front cells are grouped by 8-neighbourhood; a group is dropped only if its
    bounding box is under max_front_area of the bounding box of all occupied cells. Refit with IRLS after each drop
    (until unchanged). So only a 'front layer on part of the plane' counts as an object: walls spread wide,
    posters/frames cluster. Point counts are ignored (white walls have few points, posters may have more). Stage 2
    also drops 'back cells' on part of the plane by the same rule (recessed doors/windows) -> the widely spread layer
    is the wall. Layers covering most of the wall are never dropped. If remaining points span under half the plane
    width (height), tilt in that direction is fixed to 0. offset_only: tilt fixed to 0, a only. Returns (sol, dropped
    point mask, dropped front cell count)."""
    from scipy import ndimage

    n = len(s)
    A = np.stack([np.ones(n), u, v], 1)
    su0 = (u.max() - u.min()) if n else 0.0
    sv0 = (v.max() - v.min()) if n else 0.0

    def cols_for(keep):
        if offset_only:
            return [0]
        c = [0]
        if su0 > 0 and np.ptp(u[keep]) >= 0.5 * su0:
            c.append(1)
        if sv0 > 0 and np.ptp(v[keep]) >= 0.5 * sv0:
            c.append(2)
        return c

    excl = _front_patches(u, v, s, w, sol, cell=cell, min_cell_pts=min_cell_pts, front_min=front_min,
                          max_protrude=max_protrude, max_front_area=max_front_area)
    if excl.any() and (~excl).sum() >= 10:
        sol = _refit(A, s, w, ~excl, sol, thr, cols_for(~excl))
    else:
        excl = np.zeros(n, bool)
    patch_excl = excl.copy()
    iu, iv, nu, nv = _cell_keys(u, v, cell)
    key = iu * nv + iv
    n_front = 0
    for _ in range(iters):
        r = s - A @ sol
        cand = (np.abs(r) < max_protrude) & ~patch_excl
        if cand.sum() < 10:
            break
        sig = 1.4826 * np.median(np.abs(r[cand] - np.median(r[cand]))) + 1e-4
        ks, inv, cnt = np.unique(key[cand], return_inverse=True, return_counts=True)
        rc = r[cand]
        med = np.array([np.median(rc[inv == i]) for i in range(len(ks))])
        occ = cnt >= min_cell_pts
        if occ.sum() < 2:
            break
        se = 1.25 * sig / np.sqrt(np.maximum(cnt, 1))
        thr_c = np.maximum(front_min, 2 * se)
        occ_g = np.zeros((nu, nv), bool)
        occ_g[ks[occ] // nv, ks[occ] % nv] = True
        oi, oj = np.nonzero(occ_g)
        box_all = (oi.max() - oi.min() + 1) * (oj.max() - oj.min() + 1)
        drop_g = np.zeros((nu, nv), bool)
        # drop the front layer (protruding objects) and, by the same rule, back layers on part of the plane (recessed
        # doors/windows): widely spread layer = wall
        for side in (occ & (med > thr_c), occ & (med < -thr_c)):
            fr_g = np.zeros((nu, nv), bool)
            fr_g[ks[side] // nv, ks[side] % nv] = True
            lab, nl = ndimage.label(fr_g, structure=np.ones((3, 3)))
            for li, sl in enumerate(ndimage.find_objects(lab), start=1):
                if sl is None:
                    continue
                box = (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)
                if box < max_front_area * box_all:
                    drop_g[sl][lab[sl] == li] = True
        new_excl = patch_excl.copy()
        ci = np.flatnonzero(cand)
        new_excl[ci] |= drop_g[iu[ci], iv[ci]]
        if np.array_equal(new_excl, excl):
            break
        keep = ~new_excl
        if keep.sum() < 10:
            break
        sol = _refit(A, s, w, keep, sol, thr, cols_for(keep))
        excl = new_excl
        n_front = int(drop_g.sum())
    return sol, excl, n_front


def _fit_face(u, v, s, w, thr, max_tan, rng, iters=200, backmost=True, offset_only=False):
    """Robust fit of s = a + b u + c v. Returns: (a, b, c, inlier mask, clamped, dropped front point mask).
    offset_only: a only with zero tilt (when points lie on one strip of the plane so the tilt is unknown)."""
    n = len(s)
    A = np.stack([np.ones(n), u, v], 1)
    if offset_only:
        A1 = A[:, :1]
        best = np.array([np.median(s)])
        best_cnt = -1
        for _ in range(min(iters, n)):
            c = s[rng.integers(n)]
            cnt = int((np.abs(s - c) < thr).sum())
            if cnt > best_cnt:
                best_cnt, best = cnt, np.array([c])
        sol1 = _irls(A1, s, w, best, thr)
        sol = np.array([sol1[0], 0.0, 0.0])
        excl = np.zeros(n, bool)
        if backmost:
            sol, excl, _ = _backmost(u, v, s, w, sol, thr, offset_only=True)
        inl = np.abs(A @ sol - s) < thr
        return float(sol[0]), 0.0, 0.0, inl, False, excl
    best_cnt, best = -1, None
    for _ in range(iters):
        i3 = rng.choice(n, 3, replace=False)
        try:
            sol = np.linalg.solve(A[i3], s[i3])
        except np.linalg.LinAlgError:
            continue
        if math.hypot(sol[1], sol[2]) > 2 * max_tan:
            continue
        cnt = int((np.abs(A @ sol - s) < thr).sum())
        if cnt > best_cnt:
            best_cnt, best = cnt, sol
    if best is None:   # all hypotheses hit the tilt limit: zero tilt, median
        best = np.array([np.median(s), 0.0, 0.0])
    sol = _irls(A, s, w, best, thr)
    excl = np.zeros(n, bool)
    if backmost:
        sol, excl, _ = _backmost(u, v, s, w, sol, thr)
    keep = ~excl
    sol, clamped = _clamp_tilt(A[keep], s[keep], w[keep], u[keep], v[keep], sol, thr, max_tan)
    inl = np.abs(A @ sol - s) < thr
    return float(sol[0]), float(sol[1]), float(sol[2]), inl, clamped, excl


def _span(x: np.ndarray, size: float) -> float:
    """Span of points along one plane axis (5-95 percentile) / plane size."""
    if len(x) < 2 or size <= 0:
        return 0.0
    lo, hi = np.percentile(x, [5, 95])
    return float((hi - lo) / size)


def _fit_plane(p: Plane, P: np.ndarray, w: np.ndarray, *, relaxed: bool, inlier_thr: float, max_tan: float, rng,
               min_points: int, min_coverage: float, cell: float, search: float, backmost: bool,
               relax_min_points: int, relax_min_coverage: float, relax_max_se: float, relax_min_span: float,
               relax_min_inlier_frac: float) -> tuple[Plane | None, dict]:
    """Fit one plane. Returns (fitted plane or None, info). relaxed: accept with few points if they spread wide over
    the plane and fit well."""
    info: dict = {"n_points": 0, "coverage": 0.0, "shift_m": 0.0, "tilt_deg": 0.0, "clamped": False,
                  "rms_before_m": None, "rms_after_m": None}
    need = relax_min_points if relaxed else min_points
    if len(P) < max(3, need):
        info["reason"] = f"too few points ({len(P)} < {need})"
        return None, info
    uv = p.uv(P)
    s = p.signed_dist(P)
    uc, vc = p.size[0] / 2, p.size[1] / 2
    su_all, sv_all = _span(uv[:, 0], p.size[0]), _span(uv[:, 1], p.size[1])
    # points on one strip only (baseboard etc.): tilt unknown -> 0
    offset_only = relaxed and min(su_all, sv_all) < 0.5
    a, b, c, inl, clamped, excl = _fit_face(uv[:, 0] - uc, uv[:, 1] - vc, s, w, inlier_thr, max_tan, rng,
                                           backmost=backmost, offset_only=offset_only)
    res = s - (a + b * (uv[:, 0] - uc) + c * (uv[:, 1] - vc))
    cov = face_coverage(p, uv[inl], cell)
    n_in = int(inl.sum())
    tilt = math.degrees(math.atan(math.hypot(b, c)))
    rms = float(np.sqrt(np.mean(res[inl] ** 2))) if n_in else None
    info.update(n_points=n_in, coverage=round(cov, 4), shift_m=a, tilt_deg=tilt, clamped=clamped,
                rms_before_m=float(np.sqrt(np.mean(s[inl] ** 2))) if n_in else None, rms_after_m=rms,
                n_front_excluded=int(excl.sum()), offset_only=bool(offset_only))
    if abs(a) >= 0.9 * search:
        info["reason"] = f"shift hit search limit ({a:+.3f} m, search {search})"
        info["at_bound"] = True
        return None, info
    ok = n_in >= min_points and cov >= min_coverage
    if not ok and relaxed:
        su, sv = (_span(uv[inl, 0], p.size[0]), _span(uv[inl, 1], p.size[1])) if n_in else (0.0, 0.0)
        se = (rms / math.sqrt(n_in)) if n_in else 1.0
        frac = n_in / max(1, len(P))
        info.update(span_u=round(su, 3), span_v=round(sv, 3), offset_se_m=se, inlier_frac=round(frac, 3))
        ok = (n_in >= relax_min_points and cov >= relax_min_coverage and se <= relax_max_se
              and frac >= relax_min_inlier_frac and max(su, sv) >= relax_min_span)
        if not ok:
            info["reason"] = (f"failed relaxed criteria (inliers {n_in}, coverage {cov:.2f}, span {max(su, sv):.2f}, "
                              f"se {se * 100:.2f}cm, inlier ratio {frac:.2f})")
            return None, info
        info["relaxed"] = True
    elif not ok:
        info["reason"] = (f"too few inliers ({n_in} < {min_points})" if n_in < min_points
                          else f"low coverage ({cov:.2f} < {min_coverage})")
        return None, info
    n_new = p.n - b * p.U - c * p.V
    a0 = a - b * uc - c * vc          # shift at the plane origin (Plane.shifted is origin-based)
    return p.shifted(a0, n_new), info


def _drop_edge_on_neighbours(p: Plane, k: int, sel: np.ndarray, xyz: np.ndarray, fit1, band_k: float,
                             edge_band: float, inlier_thr: float, uv_margin: float) -> None:
    """In sel (point mask of plane k), always drop points in edge band band_k; points in edge_band lying on an already
    fitted neighbour (fit1 = [(plane, index)]) within ±inlier_thr are taken as that plane's and dropped (in place).
    Points off neighbours (baseboards, door frames) stay."""
    if not sel.any():
        return
    j = np.flatnonzero(sel)
    ed = edge_distance(p, p.uv(xyz[j]))
    drop = ed < band_k
    mid = np.flatnonzero((ed < edge_band) & ~drop)
    for q, kq in fit1:
        if kq == k:
            continue
        if len(mid) == 0:
            break
        X = xyz[j[mid]]
        on = (np.abs(q.signed_dist(X)) < inlier_thr) & q.contains_uv(q.uv(X), uv_margin)
        drop[mid[on]] = True
        mid = mid[~on]
    sel[j[drop]] = False


def _infer_from_neighbours(k: int, planes: list[Plane], out: list[Plane], infos: list[dict], xyz: np.ndarray,
                           owner: np.ndarray, *, max_dev: float, inlier_thr: float, max_angle_deg: float = 2.0,
                           min_overlap: float = 0.3) -> tuple[Plane | None, dict]:
    """When trusting plan dimensions (trust_plan_dims), shift unfitted plane k by the same amount as a fitted parallel
    plane (opposing wall, back-to-back shared wall, collinear wall) moved (assumes the room translated as a whole =
    plan widths/wall thickness are right). Candidates: source "fit" planes with normals parallel within max_angle_deg
    (same or opposite side) and horizontal extents overlapping by more than min_overlap. The nearest in plan distance
    is used (plan dimension errors accumulate with distance). If plane k has a few points (>= 10 within ±3·inlier_thr
    of the estimate) and their median differs from the estimate by more than max_dev, it is not used (plan trusted
    less)."""
    p = planes[k]
    cos_min = math.cos(math.radians(max_angle_deg))
    c_p = p.point(p.size[0] / 2, p.size[1] / 2)
    best = None
    for j, q in enumerate(planes):
        if j == k or infos[j].get("source") != "fit" or q.kind != p.kind:
            continue
        cs = float(p.n @ q.n)
        if abs(cs) < cos_min:
            continue
        # overlap: compare p's horizontal extent mapped onto q's U axis (skipped for floor/ceiling polygons)
        if p.kind == WALL:
            ends = np.array([p.point(0, 0), p.point(p.size[0], 0)])
            qu = np.sort(q.uv(ends)[:, 0])
            ov = min(qu[1], q.size[0]) - max(qu[0], 0.0)
            if ov < min_overlap * min(p.size[0], q.size[0]):
                continue
        dist = abs(float(q.signed_dist(c_p)))
        if best is None or dist < best[0]:
            best = (dist, j, cs)
    info: dict = {}
    if best is None:
        info["reason_infer"] = "no fitted parallel plane"
        return None, info
    dist, j, cs = best
    q, q2 = planes[j], out[j]
    x0 = c_p - q.signed_dist(c_p) * q.n                  # p center onto plan plane q
    shift_q = -float(q2.signed_dist(x0))                  # how far q moved along its inward normal (at that spot)
    shift = shift_q * cs
    pts = xyz[owner == k]
    if len(pts):
        sd = p.signed_dist(pts) - shift
        near = np.abs(sd) < 3 * inlier_thr
        if near.sum() >= 10 and abs(float(np.median(sd[near]))) > max_dev:
            info["reason_infer"] = (f"median of {int(near.sum())} plane points off estimate by "
                                    f"{float(np.median(sd[near])) * 100:+.1f}cm "
                                    f"(> {max_dev * 100:.1f}cm)")
            return None, info
        info["n_check_points"] = int(near.sum())
    info.update(inferred_from=q.id, inferred_dist_m=round(dist, 3), shift_m=shift, tilt_deg=0.0)
    return p.shifted(shift), info


def _axis_label(n: np.ndarray, tol_deg: float) -> str:
    """Axis name of a horizontal normal: x (plan horizontal), y (plan vertical), else '<angle>deg' (0-180, grouped by
    tol_deg)."""
    ang = math.degrees(math.atan2(float(n[1]), float(n[0]))) % 180.0
    if min(ang, 180.0 - ang) <= tol_deg:
        return "x"
    if abs(ang - 90.0) <= tol_deg:
        return "y"
    return f"{round(ang / tol_deg) * tol_deg:.0f}deg"


def scale_check(planes: list[Plane], fitted: list[Plane], infos: list[dict], *, sources=("fit",),
                tol: float = SCALE_WARN, axis_tol_deg: float = 10.0, skip_axes=()) -> dict:
    """For opposing plane pairs (same room, opposite normals) both fitted by sources: fitted width / plan width =
    model scale / plan scale. Wall pairs use the normal axis (x, y, '<angle>deg'), floor-ceiling uses z. Per-axis and
    overall ratio = Σ fit·plan / Σ plan² (long pairs weigh more). Returns {"scale", "plan_over_fit", "axes": {axis:
    {"ratio", "n_pairs", "plan_m"}}, "pairs", "tol", "warn", "message"}. skip_axes: axes to skip (if plan size is
    estimated, ("z",): plan ceiling height is a guessed real m while the model is in plan coords, not comparable).
    scale is None without pairs. ("infer" planes copy a fitted plane's shift, so their width always equals the plan;
    not used.)"""
    src = {i["id"]: i.get("source") for i in infos}
    after = {q.id: q for q in fitted}
    ok = lambda pid: src.get(pid) in sources  # noqa: E731
    pairs = []
    for r in room_widths(planes, fitted):
        if ok(r["a"]) and ok(r["b"]):
            a = next(p for p in planes if p.id == r["a"])
            pairs.append({**r, "axis": _axis_label(a.n, axis_tol_deg)})
    rooms = sorted({p.room for p in planes})
    for room in rooms:
        fl = [p for p in planes if p.room == room and p.kind == "floor"]
        ce = [p for p in planes if p.room == room and p.kind == "ceiling"]
        if not fl or not ce or not ok(fl[0].id) or not ok(ce[0].id):
            continue
        f0, c0 = fl[0], ce[0]
        cen = f0.point(f0.size[0] / 2, f0.size[1] / 2)
        plan_h = float(c0.signed_dist(cen))
        f1, c1 = after[f0.id], after[c0.id]
        fit_h = float(c1.signed_dist(f1.point(f1.size[0] / 2, f1.size[1] / 2)))
        if plan_h > 0:
            pairs.append({"room": room, "a": f0.id, "b": c0.id, "plan_m": plan_h, "fit_m": fit_h,
                          "ratio": fit_h / plan_h, "axis": "z"})
    pairs = [q for q in pairs if q["axis"] not in skip_axes]
    axes: dict = {}
    for q in pairs:
        ax = axes.setdefault(q["axis"], {"fp": 0.0, "pp": 0.0, "n_pairs": 0, "plan_m": 0.0})
        ax["fp"] += q["fit_m"] * q["plan_m"]
        ax["pp"] += q["plan_m"] ** 2
        ax["n_pairs"] += 1
        ax["plan_m"] = max(ax["plan_m"], q["plan_m"])
    out_axes = {k: {"ratio": v["fp"] / v["pp"], "n_pairs": v["n_pairs"], "plan_m": v["plan_m"]} for k, v in axes.items()}
    pp = sum(v["pp"] for v in axes.values())
    sc = (sum(v["fp"] for v in axes.values()) / pp) if pp > 0 else None
    bad = [k for k, v in out_axes.items() if abs(v["ratio"] - 1) > tol]
    warn = sc is not None and (abs(sc - 1) > tol or bool(bad))
    msg = ""
    if sc is None:
        msg = "no opposing plane pair with both fitted (scale not checked)"
    elif warn:
        msg = (f"model scale differs from plan: fitted/plan width {sc:.3f} ("
               + ", ".join(f"{k} {v['ratio']:.3f}" for k, v in sorted(out_axes.items()))
               + f", tol ±{tol * 100:.0f}%). Check path (priors) scale or plan dimensions; "
               "affects plan/Unity placement only, not training")
    return {"scale": sc, "plan_over_fit": (1.0 / sc) if sc else None, "axes": out_axes,
            "pairs": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in q.items()} for q in pairs],
            "sources": list(sources), "tol": tol, "warn": bool(warn), "message": msg}


def _scaled_plane(p: Plane, c: np.ndarray, s: float) -> Plane:
    """Plan plane scaled by s about point c (similarity; normal unchanged, origin/size/door holes/polygon scaled by
    s)."""
    c = np.asarray(c, float)
    o = c + s * (p.origin - c)
    holes = [tuple(float(s * x) for x in h) for h in p.holes]
    poly = None if p.polygon is None else [(float(c[0] + s * (x - c[0])), float(c[1] + s * (y - c[1])))
                                           for x, y in p.polygon]
    return Plane(p.id, p.kind, p.room, p.n.copy(), float(p.n @ o), o, p.U.copy(), p.V.copy(),
                 (s * p.size[0], s * p.size[1]), holes, poly)


def _scaled_pass(planes, out, infos, xyz, w_all, centers, kw, *, search, scale, scale_tol, max_search, edge_band,
                 relax_edge_band, relaxed, inlier_thr, uv_margin) -> dict:
    """Refit unfitted planes (source "plan") with a widened search around their scale-shifted position (modifies
    out/infos in place). Returns: record of settings used."""
    if centers is not None and len(centers):
        c = np.median(np.asarray(centers, float).reshape(-1, 3), axis=0)
        c_from = "cameras"
    else:
        c = np.median(xyz, axis=0) if len(xyz) else np.zeros(3)
        c_from = "points"
    s = 1.0 if scale is None or abs(scale - 1) > MAX_SCALE_DEV else float(scale)
    used = {"scale": s, "centre": [round(float(v), 3) for v in c], "centre_from": c_from, "scale_tol": scale_tol,
            "max_search_m": max_search, "tried": [], "accepted": []}
    if scale is not None and s != scale:
        used["scale_ignored"] = f"scale {scale:.3f} off by > {MAX_SCALE_DEV * 100:.0f}%, using 1 (wider search only)"
    normals = np.array([q.n for q in out], float)
    for k, p in enumerate(planes):
        if infos[k]["source"] != "plan":
            continue
        dist = float(p.signed_dist(c))
        if dist <= 0:
            continue
        search_k = min(max_search, search + scale_tol * dist)
        pred = (1 - s) * dist                     # inward shift predicted by scale (m)
        if search_k <= search * 1.05 and abs(pred) < 0.1 * search:
            continue
        p2 = _scaled_plane(p, c, s)
        sd2 = p2.signed_dist(xyz)
        cand = np.flatnonzero(np.abs(sd2) < search_k)
        if len(cand):
            cand = cand[p2.contains_uv(p2.uv(xyz[cand]), uv_margin)]
        # points closer to another plane (fitted planes at fitted position) belong to it (shared walls by side)
        for j, q in enumerate(out):
            if j == k or len(cand) == 0:
                continue
            X = xyz[cand]
            sdq = q.signed_dist(X)
            near_q = (np.abs(sdq) < search) & q.contains_uv(q.uv(X), uv_margin)
            q_wins = near_q & ~better_face(sd2[cand], p.n, sdq, np.repeat(normals[j][None], len(cand), 0),
                                           np.ones(len(cand), bool))
            cand = cand[~q_wins]
        sel = np.zeros(len(xyz), bool)
        sel[cand] = True
        sel0 = sel.copy()
        if edge_band > 0 and sel.any():
            j = np.flatnonzero(sel)
            sel[j[edge_distance(p2, p2.uv(xyz[j])) < edge_band]] = False
        kw2 = {**kw, "search": search_k}
        rec = {"id": p.id, "search_m": round(search_k, 3), "pred_shift_m": round(pred, 3), "n_points": int(sel0.sum())}
        fitted, info = _fit_plane(p2, xyz[sel], w_all[sel], relaxed=False, **kw2)
        band_used = edge_band
        if fitted is None and relaxed and not info.get("at_bound"):
            sel = sel0.copy()
            band_used = min(edge_band, relax_edge_band)
            fit1 = [(q, kq) for kq, q in enumerate(out) if infos[kq]["source"] in ("fit", "fit_scaled")]
            _drop_edge_on_neighbours(p2, k, sel, xyz, fit1, band_used, edge_band, inlier_thr, uv_margin)
            fitted, info = _fit_plane(p2, xyz[sel], w_all[sel], relaxed=True, **kw2)
        if fitted is not None and centers is not None and len(centers):
            sdc = fitted.signed_dist(np.asarray(centers, float).reshape(-1, 3))
            n_behind = int((sdc < -CAM_BEHIND_MARGIN).sum())
            if n_behind > max(2, CAM_BEHIND_MAX_FRAC * len(sdc)):
                info["reason"] = f"{n_behind} cameras behind fitted plane (outside room), rejected as fake plane"
                fitted = None
        if fitted is None:
            rec["reason"] = info.get("reason")
            infos[k]["reason_scaled"] = info.get("reason")
            used["tried"].append(rec)
            continue
        c_plan = p.point(p.size[0] / 2, p.size[1] / 2)
        total = -float(fitted.signed_dist(c_plan))   # inward shift measured at the plan plane center
        infos[k] = {**{x: infos[k][x] for x in ("id", "kind", "room", "n_assigned")}, **info,
                    "edge_band": band_used, "source": "fit_scaled", "shift_m": total,
                    "shift_from_scaled_m": info.get("shift_m"), "pred_shift_m": pred, "search_m": search_k,
                    "scale_used": s}
        infos[k].pop("reason", None)
        out[k] = fitted
        normals[k] = fitted.n
        rec.update(shift_m=round(total, 3), coverage=info.get("coverage"), tilt_deg=round(info.get("tilt_deg", 0), 2))
        used["tried"].append(rec)
        used["accepted"].append(p.id)
    return used


def refine_planes(planes: list[Plane], xyz: np.ndarray, *, weights: np.ndarray | None = None,
                  search: float = 0.30, max_tilt_deg: float = 3.0, min_points: int = 40,
                  min_coverage: float = 0.25, uv_margin: float = 0.10, inlier_thr: float = 0.03,
                  cell: float = 0.5, edge_band: float = 0.15, backmost: bool = True, relaxed: bool = True,
                  relax_edge_band: float = 0.05, relax_min_points: int = 20, relax_min_coverage: float = 0.08,
                  relax_max_se: float = 0.004, relax_min_span: float = 0.6, relax_min_inlier_frac: float = 0.6,
                  trust_plan_dims: bool = False, infer_max_dev: float = 0.015,
                  scale_search: bool = False, centers: np.ndarray | None = None, scale_tol: float = 0.05,
                  max_search: float = 1.5, report: dict | None = None, scale_skip_axes=(),
                  rng=0) -> tuple[list[Plane], list[dict]]:
    """Plan planes -> planes fitted to points. Planes that can't be fitted stay as plan planes (info["source"] ==
    "plan").

    11-28 wall_ab fixes:
    - backmost (default on): drop points on fronts of protruding objects (posters, frames) and fit the backmost layer
      (wall) (_backmost).
    - relaxed (default on): if the default criteria (min_points, min_coverage, edge band edge_band) fail, retry with
      the edge band shrunk to relax_edge_band (baseboard/corner points). If coverage is still short, accept only if
      inliers >= relax_min_points, coverage >= relax_min_coverage, shift std error (rms/√n) <= relax_max_se, inlier
      ratio >= relax_min_inlier_frac, and points spread over >= relax_min_span of plane width or height
      (info["relaxed"]). If points lie on one strip (width or height under half the plane), shift only with zero tilt
      (info["offset_only"]).
    - trust_plan_dims (default off, only when trusting a tape plan): shift still-unfitted planes like a fitted
      parallel plane (opposing wall, shared wall) (source "infer", info["inferred_from"]). Skipped if the plane has a
      few points disagreeing with the estimate (stays plan).

    e2e_v4 (scale check, far planes):
    - if report is a dict, fill "scale_check" (scale from "fit" planes only, used for the 2nd search).
    - scale_search (default off; enable via walls.scale_search in the stage): shift remaining "plan" planes by scale
      about the camera center (median of centers, else of points), then refit within search + scale_tol·distance (max
      max_search) with the same criteria (source "fit_scaled", before infer). Attempts and accepts recorded in
      report["scale_search"]."""
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    w_all = np.ones(len(xyz)) if weights is None else np.asarray(weights, float).reshape(-1)
    rng = np.random.default_rng(rng)
    max_tan = math.tan(math.radians(max_tilt_deg))
    owner = assign_points(planes, xyz, search, uv_margin)
    kw = dict(inlier_thr=inlier_thr, max_tan=max_tan, rng=rng, min_points=min_points, min_coverage=min_coverage,
              cell=cell, search=search, backmost=backmost, relax_min_points=relax_min_points,
              relax_min_coverage=relax_min_coverage, relax_max_se=relax_max_se, relax_min_span=relax_min_span,
              relax_min_inlier_frac=relax_min_inlier_frac)
    out, infos = [], []
    for k, p in enumerate(planes):                       # 1) default criteria
        sel = owner == k
        base = {"id": p.id, "kind": p.kind, "room": p.room, "source": "plan", "n_assigned": int(sel.sum())}
        if edge_band > 0 and sel.any():     # edge-band points are ambiguous between two planes -> not used for fitting
            j = np.flatnonzero(sel)
            sel[j[edge_distance(p, p.uv(xyz[j])) < edge_band]] = False
        fitted, info = _fit_plane(p, xyz[sel], w_all[sel], relaxed=False, **kw)
        info = {**base, **info, "edge_band": edge_band}
        if fitted is not None:
            info["source"] = "fit"
        out.append(fitted if fitted is not None else p)
        infos.append(info)
    # 2) use more edge-band points (+ relaxed criteria for unfitted planes)
    if relaxed:
        fit1 = [(q, k) for k, q in enumerate(out) if infos[k]["source"] == "fit"]
        for k, p in enumerate(planes):
            was_fit = infos[k]["source"] == "fit"
            if infos[k].get("at_bound"):
                continue
            sel = owner == k
            band_k = min(edge_band, relax_edge_band)
            _drop_edge_on_neighbours(p, k, sel, xyz, fit1, band_k, edge_band, inlier_thr, uv_margin)
            fitted, info = _fit_plane(p, xyz[sel], w_all[sel], relaxed=not was_fit, **kw)
            if fitted is None:
                if not was_fit:
                    infos[k]["reason_relaxed"] = info.get("reason")
                continue
            infos[k] = {**{x: infos[k][x] for x in ("id", "kind", "room", "n_assigned")}, **info,
                        "edge_band": band_k, "source": "fit"}
            infos[k].pop("reason", None)
            out[k] = fitted
    sc = scale_check(planes, out, infos, skip_axes=scale_skip_axes)
    if report is not None:
        report["scale_check"] = sc
    if scale_search:
        used = _scaled_pass(planes, out, infos, xyz, w_all, centers, kw, search=search, scale=sc["scale"],
                            scale_tol=scale_tol, max_search=max_search, edge_band=edge_band,
                            relax_edge_band=relax_edge_band, relaxed=relaxed, inlier_thr=inlier_thr,
                            uv_margin=uv_margin)
        if report is not None:
            report["scale_search"] = used
    if trust_plan_dims:
        for k, p in enumerate(planes):
            if infos[k]["source"] != "plan" or infos[k].get("at_bound"):
                continue
            q, inf = _infer_from_neighbours(k, planes, out, infos, xyz, owner, max_dev=infer_max_dev,
                                            inlier_thr=inlier_thr)
            if q is None:
                infos[k]["reason_infer"] = inf.get("reason_infer")
                continue
            infos[k].update(inf)
            infos[k]["source"] = "infer"
            out[k] = q
    return out, infos


def room_widths(planes_before: list[Plane], planes_after: list[Plane], min_angle_deg: float = 175.0) -> list[dict]:
    """Plan width and fitted width per opposing (opposite normal) wall pair in the same room. ratio = fit/plan (far
    from 1 suggests scale error). Width = signed distance from wall a's center point to wall b."""
    cos_min = math.cos(math.radians(min_angle_deg))
    after = {p.id: p for p in planes_after}
    out = []
    walls = [p for p in planes_before if p.kind == WALL]
    for i, a in enumerate(walls):
        for b in walls[i + 1:]:
            if a.room != b.room or float(a.n @ b.n) > cos_min:
                continue
            ca = a.point(a.size[0] / 2, a.size[1] / 2)
            plan_w = float(b.signed_dist(ca))
            if plan_w <= 0:
                continue
            a2, b2 = after.get(a.id, a), after.get(b.id, b)
            fit_w = float(b2.signed_dist(a2.point(a2.size[0] / 2, a2.size[1] / 2)))
            out.append({"room": a.room, "a": a.id, "b": b.id, "plan_m": plan_w, "fit_m": fit_w,
                        "ratio": fit_w / plan_w})
    return out


def flatness(xyz: np.ndarray, planes: list[Plane], band: float = 0.05, uv_margin: float = 0.0) -> dict:
    """Nearest-plane |distance| stats of points within band. {"overall": {...}, "planes": {id: {...}}}; values n,
    rms_m, median_m."""
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    owner = assign_points(planes, xyz, band, uv_margin)

    def stats(d):
        if len(d) == 0:
            return {"n": 0, "rms_m": None, "median_m": None}
        return {"n": int(len(d)), "rms_m": float(np.sqrt(np.mean(d ** 2))), "median_m": float(np.median(np.abs(d)))}

    per, alld = {}, []
    for k, p in enumerate(planes):
        d = p.signed_dist(xyz[owner == k])
        per[p.id] = stats(d)
        alld.append(d)
    return {"overall": stats(np.concatenate(alld) if alld else np.zeros(0)), "planes": per}
