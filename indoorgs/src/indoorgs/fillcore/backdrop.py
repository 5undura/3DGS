"""Build the backdrop layer + pick only holes. Port of tools/fill/fill_section.py steps 1-5 and merge_holes.py.

Two ways to define planes
- Estimate from points (as in fill_section): floor plane by RANSAC on low points along camera-down, floor-plan grid
  from floor points/cameras, ceiling = 99th percentile of points above cameras inside the floor plan. COLMAP scale
  differs per section, so lengths scale with 'camera height above floor'.
- Floor plan (plan.json) rooms: when the section is registered in plan coords (priors.json). Up = +z, floor = floor_z,
  ceiling = ceiling_z, floor plan = room floor polygon. If ceiling height is missing, estimate from points.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Callable

import numpy as np

from .. import plyio

FLOOR, CEILING, WALL = 0, 1, 2
REF_CAM_HEIGHT = 0.67      # camera height above floor in corridor 1 COLMAP. Reference for all lengths (fill_section.py)
OFFSET = 0.012             # distance pushed just behind (outside) the plane (x scale)


@dataclass
class Samples:
    """Sample points on planes (model coords)."""
    P: np.ndarray              # (N,3) positions on the plane
    N: np.ndarray              # (N,3) normals pointing into the room
    kind: np.ndarray           # (N,) FLOOR / CEILING / WALL
    up: np.ndarray             # up direction
    ax1: np.ndarray            # first axis of floor/ceiling splats (corridor direction)
    S: float                   # scale (camera height / 0.67)
    SP: float                  # sample spacing
    info: dict = field(default_factory=dict)


# ---------------- estimate from points ----------------

TALL_SUPPORT = 0.05     # share of points above the floor+camera height that must lie above 4 x camera height


def ceiling_height(z: np.ndarray, hcam: float) -> float:
    """Ceiling height above the floor from point heights z (only points above camera height). 99th percentile,
    kept to 1.6-4.0 x camera height against floaters, unless enough points lie above 4 x (halls, stairwells,
    atriums): then up to 10 x. A clip of a real 8 m ceiling to 5.6 m put an opaque slab in mid-air."""
    if len(z) <= 100:
        return 2.4 * hcam
    H = float(np.percentile(z, 99))
    if H > 4.0 * hcam and np.mean(z > 4.0 * hcam) >= TALL_SUPPORT:
        return min(H, 10.0 * hcam)
    return float(np.clip(H, 1.6 * hcam, 4.0 * hcam))

def _pca_axis(Cc, up):
    if len(Cc) >= 2 and np.linalg.norm(Cc) > 0:
        ax1 = np.linalg.svd(Cc, full_matrices=False)[2][0]
    else:
        ax1 = np.array([1.0, 0, 0])
    ax1 = ax1 - (ax1 @ up) * up
    if np.linalg.norm(ax1) < 1e-9:
        ax1 = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    return ax1 / np.linalg.norm(ax1)


def samples_from_points(C, cam_down, X, err, seed: int = 0, log: Callable = lambda m: None) -> Samples:
    """C: camera centers (M,3), cam_down: world direction of camera y axis (image down) (M,3), X: points (K,3), err:
    reprojection error"""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    up0 = -np.mean(cam_down, 0); up0 /= np.linalg.norm(up0)
    good = err < 2.0
    spread = np.median(np.linalg.norm(C - np.median(C, 0), axis=1))
    dist, _ = cKDTree(C).query(X)
    near = good & (dist < 3 * max(spread, 1e-9))
    Xn = X[near]
    if len(Xn) < 50:
        raise ValueError(f"too few points near cameras ({len(Xn)})")
    h0 = (Xn - np.median(C, 0)) @ up0
    low = Xn[h0 < np.percentile(h0, 30)]
    # 1) floor plane RANSAC
    best = (0, None)
    thr0 = np.percentile(np.abs(h0 - np.median(h0)), 50) * 0.05
    for _ in range(3000):
        s = low[rng.choice(len(low), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if abs(n @ up0) < np.cos(np.radians(25)):
            continue
        k = (np.abs((low - s[0]) @ n) < thr0).sum()
        if k > best[0]:
            best = (k, (n, s[0]))
    if best[1] is None:
        raise ValueError("floor plane not found")
    n, p0 = best[1]
    Q = low[np.abs((low - p0) @ n) < thr0]
    c0 = Q.mean(0)
    up = np.linalg.svd(Q - c0, full_matrices=False)[2][2]
    if up @ up0 < 0:
        up = -up
    hcam = float(np.median((C - c0) @ up))
    if hcam <= 0:
        raise ValueError("cameras are below the floor (floor plane estimation failed)")
    S = hcam / REF_CAM_HEIGHT
    log(f"floor plane: {len(Q)} pts, cam height {hcam:.3f}, scale {S:.2f}")
    Cc = C - C.mean(0); Cc -= np.outer(Cc @ up, up)
    ax1 = _pca_axis(Cc, up); ax2 = np.cross(up, ax1)
    Mw = np.stack([ax1, ax2, up], 1)
    F = lambda p: (p - c0) @ Mw
    Xf, Cf = F(Xn), F(C)
    # 2) floor-plan grid + ceiling
    cell = 0.04 * S
    xy = Xf[np.abs(Xf[:, 2]) < 0.03 * S, :2]
    allxy = np.concatenate([xy, Cf[:, :2]])
    mn = allxy.min(0) - 0.5 * S; mx = allxy.max(0) + 0.5 * S
    Wd = np.ceil((mx - mn) / cell).astype(int)
    g = np.zeros(Wd[::-1], bool)
    ij = ((allxy - mn) / cell).astype(int); g[ij[:, 1], ij[:, 0]] = True
    g = ndi.binary_closing(g, np.ones((7, 7)), iterations=2); g = ndi.binary_fill_holes(g)
    lab, nl = ndi.label(g)
    g = lab == (1 + np.argmax(ndi.sum(g, lab, range(1, nl + 1))))
    g = ndi.binary_opening(g, np.ones((5, 5)))
    gi = np.clip(((Xf[:, :2] - mn) / cell).astype(int), 0, np.array(g.shape[::-1]) - 1)
    inside = g[gi[:, 1], gi[:, 0]]
    H = ceiling_height(Xf[inside & (Xf[:, 2] > hcam), 2], hcam)
    log(f"floor plan area {g.sum() * cell * cell:.2f}, ceiling {H:.3f} (camera height x {H / hcam:.2f})")
    # 3) samples
    SP = 0.025 * S
    xs = np.arange(mn[0], mn[0] + g.shape[1] * cell, SP); ys = np.arange(mn[1], mn[1] + g.shape[0] * cell, SP)
    XX, YY = np.meshgrid(xs, ys)
    ins = g[np.clip(((YY - mn[1]) / cell).astype(int), 0, g.shape[0] - 1),
            np.clip(((XX - mn[0]) / cell).astype(int), 0, g.shape[1] - 1)]
    fx, fy = XX[ins], YY[ins]
    P = [np.stack([fx, fy, np.zeros_like(fx)], 1), np.stack([fx, fy, np.full_like(fx, H)], 1)]
    N = [np.tile([0, 0, 1.], (len(fx), 1)), np.tile([0, 0, -1.], (len(fx), 1))]
    K = [np.full(len(fx), FLOOR), np.full(len(fx), CEILING)]
    zs = np.arange(SP / 2, H, SP); wp, wn = [], []
    for di, dj, nrm in [(0, 1, (-1, 0)), (0, -1, (1, 0)), (1, 0, (0, -1)), (-1, 0, (0, 1))]:
        edge = g & ~np.roll(g, (-di, -dj), (0, 1)); r, c = np.nonzero(edge)
        cx = mn[0] + (c + 0.5) * cell + dj * cell / 2; cy = mn[1] + (r + 0.5) * cell + di * cell / 2
        for t in np.arange(-cell / 2 + SP / 4, cell / 2, SP):
            ex = cx + (t if di != 0 else 0); ey = cy + (t if dj != 0 else 0)
            for zz in zs:
                wp.append(np.stack([ex, ey, np.full_like(ex, zz)], 1)); wn.append(np.tile([nrm[0], nrm[1], 0.], (len(ex), 1)))
    if wp:
        Wp = np.concatenate(wp); P.append(Wp); N.append(np.concatenate(wn)); K.append(np.full(len(Wp), WALL))
    P = np.concatenate(P); N = np.concatenate(N)
    return Samples(c0 + P @ Mw.T, N @ Mw.T, np.concatenate(K), up, ax1, S, SP,
                   dict(mode="points", camera_height=hcam, ceiling=H, footprint_area=float(g.sum() * cell * cell)))


# ---------------- floor plan rooms ----------------
def points_in_polygon(x, y, poly) -> np.ndarray:
    """Even-odd rule (same as schemas.Room.contains), vectorized."""
    inside = np.zeros(np.shape(x), bool)
    pts = list(poly)
    for i in range(len(pts)):
        (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % len(pts)]
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (x < xc)
    return inside


def rooms_of_cameras(rooms, C, min_frac: float = 0.05) -> list:
    """Rooms containing at least min_frac of the cameras (at least 1)."""
    out = []
    for r in rooms:
        k = int(points_in_polygon(C[:, 0], C[:, 1], r.floor).sum())
        if k >= max(1, min_frac * len(C)):
            out.append(r)
    return out


def samples_from_plan(rooms, C, X=None, log: Callable = lambda m: None) -> Samples:
    """Section registered in plan coords (z up). rooms: list of schemas.Room (rooms this section captured)."""
    if not rooms:
        raise ValueError("no room contains the cameras")
    up = np.array([0, 0, 1.0])
    hs = []
    for r in rooms:
        m = points_in_polygon(C[:, 0], C[:, 1], r.floor)
        if m.any():
            hs.append(np.median(C[m, 2]) - r.floor_z)
    hcam = float(np.median(hs)) if hs else 1.4
    if hcam <= 0:
        raise ValueError(f"cameras are below the floor (floor_z) (height {hcam:.2f})")
    S = hcam / REF_CAM_HEIGHT
    SP = 0.025 * S
    Cc = C - C.mean(0); Cc[:, 2] = 0
    ax1 = _pca_axis(Cc, up)
    P, N, K, ceil_info = [], [], [], {}
    for r in rooms:
        poly = np.asarray(r.floor, float)
        fz = r.floor_z
        if r.ceiling_z is not None:
            cz = float(r.ceiling_z)
        else:
            z = np.zeros(0)
            if X is not None:
                m = points_in_polygon(X[:, 0], X[:, 1], poly) & (X[:, 2] > fz + hcam)
                z = X[m, 2] - fz
            cz = fz + ceiling_height(z, hcam)
            log(f"room {r.id}: no ceiling_z, estimated {cz:.2f} from points")
        ceil_info[r.id] = (fz, cz)
        mn, mx = poly.min(0), poly.max(0)
        XX, YY = np.meshgrid(np.arange(mn[0] + SP / 2, mx[0], SP), np.arange(mn[1] + SP / 2, mx[1], SP))
        ins = points_in_polygon(XX, YY, poly)
        fx, fy = XX[ins], YY[ins]
        P += [np.stack([fx, fy, np.full_like(fx, fz)], 1), np.stack([fx, fy, np.full_like(fx, cz)], 1)]
        N += [np.tile([0, 0, 1.], (len(fx), 1)), np.tile([0, 0, -1.], (len(fx), 1))]
        K += [np.full(len(fx), FLOOR), np.full(len(fx), CEILING)]
        zs = np.arange(fz + SP / 2, cz, SP)
        for i in range(len(poly)):                         # CCW polygon -> inward normal = left of edge direction
            a, b = poly[i], poly[(i + 1) % len(poly)]
            L = np.linalg.norm(b - a)
            if L < 1e-9:
                continue
            d = (b - a) / L; nin = np.array([-d[1], d[0], 0.0])
            ts = np.arange(SP / 2, L, SP)
            ex, ey = a[0] + d[0] * ts, a[1] + d[1] * ts
            EX, ZZ = np.meshgrid(ex, zs); EY, _ = np.meshgrid(ey, zs)
            P.append(np.stack([EX.ravel(), EY.ravel(), ZZ.ravel()], 1))
            N.append(np.tile(nin, (EX.size, 1))); K.append(np.full(EX.size, WALL))
    log(f"plan rooms {[r.id for r in rooms]}, cam height {hcam:.2f}, scale {S:.2f}")
    return Samples(np.concatenate(P), np.concatenate(N), np.concatenate(K), up, ax1, S, SP,
                   dict(mode="plan", camera_height=hcam, rooms={k: list(v) for k, v in ceil_info.items()}))


# ---------------- color by photo projection ----------------
def _pinhole(cam: dict) -> tuple:
    if cam["model"] not in (0, 1):
        raise ValueError("only undistorted PINHOLE/SIMPLE_PINHOLE cameras supported (use the model in data/)")
    pp = cam["params"]
    return tuple(float(x) for x in ((pp[0], pp[0], pp[1], pp[2]) if cam["model"] == 0 else pp[:4]))


def colorize(sm: Samples, images: list[dict], cam: dict, image_dir: Path, step: int = 6,
             log: Callable = lambda m: None, cams: dict | None = None) -> np.ndarray:
    """Per sample, median color of the 6 most frontal/closest photos at 1/4 size. Unseen samples take the nearest
    color. (N,3) 0..1. cams: {camera id: camera} when photos come from more than one camera (P14-4); an image whose
    "cam" is in it is projected with that camera, the rest with cam."""
    import cv2
    from scipy.spatial import cKDTree

    fxp, fyp, cxp, cyp = _pinhole(cam)
    Pw, Nw, S = sm.P, sm.N, sm.S
    bestS = np.full((len(Pw), 6), np.inf); cols = np.zeros((len(Pw), 6, 3), np.float32)
    views = sorted(images, key=lambda d: d["name"])[::max(1, step)]
    used = 0
    for im in views:
        fp = Path(image_dir) / im["name"]
        if not fp.is_file():
            continue
        # cv2.imread can't read non-ASCII (Korean) paths -> fromfile + imdecode
        img = cv2.imdecode(np.fromfile(str(fp), np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        if img is None:
            continue
        used += 1
        c = cams[im["cam"]] if cams and im.get("cam") in cams else cam
        fxp, fyp, cxp, cyp = _pinhole(c)
        h, w = img.shape[:2]; rs = c["w"] / w
        Xc = Pw @ im["R"].T + im["t"]; zc = Xc[:, 2]; ok = zc > 0.05 * S
        zsafe = np.maximum(zc, 1e-6)
        u = (fxp * Xc[:, 0] / zsafe + cxp) / rs; v = (fyp * Xc[:, 1] / zsafe + cyp) / rs
        ok &= (u > 2) & (u < w - 3) & (v > 2) & (v < h - 3)
        Cw = -im["R"].T @ im["t"]; vd = Cw - Pw; dd = np.linalg.norm(vd, axis=1)
        cs = np.einsum("ij,ij->i", vd, Nw) / np.maximum(dd, 1e-12)
        ok &= cs > 0.15
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            continue
        sc = dd[idx] / cs[idx] ** 0.5
        cc = img[v[idx].astype(int), u[idx].astype(int)][:, ::-1].astype(np.float32) / 255
        worst = np.argmax(bestS[idx], 1); bt = sc < bestS[idx, worst]
        bestS[idx[bt], worst[bt]] = sc[bt]; cols[idx[bt], worst[bt]] = cc[bt]
    have = np.isfinite(bestS)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            col = np.nanmedian(np.where(have[..., None], cols, np.nan), 1)
    okc = ~np.isnan(col[:, 0])
    if not okc.any():
        log(f"warning: no colors from {used} photos, using gray")
        return np.full((len(Pw), 3), 0.5, np.float32)
    if (~okc).any():
        col[~okc] = col[okc][cKDTree(Pw[okc]).query(Pw[~okc])[1]]
    log(f"color: {used} photos, unseen samples {(~okc).mean() * 100:.1f}%")
    return col.astype(np.float32)


# ---------------- backdrop splats ----------------
def to_splats(sm: Samples, col: np.ndarray, names: list[str] | None = None) -> plyio.GaussianPly:
    """Opaque flat splats (just behind the plane). If names is given, use those properties (same as training PLY),
    else Brush SH2 order."""
    Nw = sm.N
    pos = sm.P - Nw * OFFSET * sm.S
    t1 = np.where(np.abs(Nw @ sm.up)[:, None] > 0.9, np.tile(sm.ax1, (len(Nw), 1)), np.tile(sm.up, (len(Nw), 1)))
    t1 = t1 - np.einsum("ij,ij->i", t1, Nw)[:, None] * Nw; t1 /= np.linalg.norm(t1, axis=1)[:, None]
    Rm = np.stack([t1, np.cross(Nw, t1), Nw], 2)
    q = plyio.mat_to_quat(Rm)
    ply = plyio.make(len(pos), names or plyio.brush_names(2),
                     ["comment IndoorGS backdrop (tools/fill/fill_section.py)"])
    d = ply.data
    for i in range(3):
        d[f"f_dc_{i}"] = (col[:, i] - 0.5) / plyio.SH_C0
    d["opacity"] = np.log(0.99 / 0.01)
    for i in range(4):
        d[f"rot_{i}"] = q[:, i]
    d["scale_0"] = np.log(sm.SP * 0.7); d["scale_1"] = np.log(sm.SP * 0.7); d["scale_2"] = np.log(2e-4 * sm.S)
    for i, k in enumerate("xyz"):
        d[k] = pos[:, i]
    if "nx" in d.dtype.names:
        pass   # trainers write normals as 0. Keep 0
    return ply


# ---------------- pick only holes (merge_holes.py) ----------------
def hole_mask(train: plyio.GaussianPly, backdrop_xyz: np.ndarray, kind: np.ndarray, thr: float = 1.0,
              rmul: float = 3.0, keep_walls: bool = False, log: Callable = lambda m: None) -> np.ndarray:
    """A backdrop point is a hole if the opacity sum of training splats (opacity > 0.05) within radius (backdrop
    spacing x rmul) < thr. Wall backdrop excluded by default (corridor 1: floor-plan boundary walls were 80% off the
    real walls, showing smeared through semi-transparent walls)."""
    from scipy.spatial import cKDTree

    Q = backdrop_xyz
    if len(Q) < 2:
        return np.zeros(len(Q), bool)
    sp = float(np.median(cKDTree(Q).query(Q, k=2)[0][:, 1]))
    r = sp * rmul
    op = train.opacity()
    keep = op > 0.05
    cover = np.zeros(len(Q))
    if keep.any():
        tree = cKDTree(train.xyz[keep]); opk = op[keep]
        for s in range(0, len(Q), 20000):
            lists = tree.query_ball_point(Q[s:s + 20000], r)
            lens = np.fromiter(map(len, lists), np.int64, len(lists))
            flat = np.fromiter(chain.from_iterable(lists), np.intp, int(lens.sum()))
            cover[s:s + len(lists)] = np.bincount(np.repeat(np.arange(len(lists)), lens), weights=opk[flat],
                                                  minlength=len(lists))
    hole = cover < thr
    if not keep_walls:
        hole &= kind != WALL
    log(f"pick holes: spacing {sp:.4f}, radius {r:.4f}, thr {thr}: holes {hole.sum():,}/{len(Q):,} "
        f"(floor {(hole & (kind == FLOOR)).sum():,}, ceiling {(hole & (kind == CEILING)).sum():,}, "
        f"wall {(hole & (kind == WALL)).sum():,})")
    return hole
