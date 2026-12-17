"""Coverage map (N3, 12-05): per plane cell, how many images and how many distinct viewpoints
(incidence, azimuth, distance bins) saw it. Predicts holes before training, and computes the area newly covered by
extra images (e.g. 2,499 LingBot poses) to judge whether more images are worth it, without registration.
numpy + cv2 (images).

Planes: walls/planes.json planes (walls.planes.Plane), or depth floor/ceiling (planes_from_depth).
Cameras: (R_cw, C) + one intrinsics.
Visible (cell center x camera): in front of the camera, inside the image, distance < max_dist,
incidence < max_incidence_deg, camera on the inner side of the plane, not occluded by another plane
(same test as seed.py: occluded if the ray crosses another plane > 2 cm before the point).
Viewpoint bins: incidence [0,20,40,60,80]° x 8 azimuth bins (one azimuth bin below 20°)
x distance [0,1.5,3,6,inf) = 128 bins.

New coverage (base -> base + extra, area fraction):
  new_seen   = 0 images in base, 1+ combined
  new_angle  = combined has an (incidence, azimuth) bin base lacked (distance ignored)
  new_bin    = new bin including distance
  holes_fixed = < k images in base -> k+ combined
Expected holes (holes): cells with < k images (default k = 3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .walls.planes import CEILING, FLOOR, WALL, Plane

EPS_OCC = 0.02


@dataclass
class CovCfg:
    cell: float = 0.25
    max_dist: float = 8.0
    max_incidence_deg: float = 80.0
    k_holes: int = 3
    theta_edges: tuple = (0.0, 20.0, 40.0, 60.0, 80.0)
    n_azimuth: int = 8
    dist_edges: tuple = (0.0, 1.5, 3.0, 6.0, math.inf)

    @property
    def n_bins(self) -> int:
        return (len(self.theta_edges) - 1) * self.n_azimuth * (len(self.dist_edges) - 1)


@dataclass
class Cameras:
    R: np.ndarray                 # (M,3,3) cam_from_world
    C: np.ndarray                 # (M,3)
    K: np.ndarray                 # 3x3 (in image pixel size)
    wh: tuple[int, int]
    names: list[str] = field(default_factory=list)
    # per-camera intrinsics when the images come from several lenses: (M,3,3) and (M,2). None = K, wh for all
    Ks: np.ndarray | None = None
    whs: np.ndarray | None = None

    def k_of(self, i: int) -> tuple[np.ndarray, tuple[int, int]]:
        if self.Ks is None:
            return self.K, self.wh
        return self.Ks[i], (int(self.whs[i][0]), int(self.whs[i][1]))

    def _per(self) -> tuple[np.ndarray, np.ndarray]:
        if self.Ks is not None:
            return self.Ks, self.whs
        return np.repeat(self.K[None], len(self.C), 0), np.repeat(np.array([self.wh], float), len(self.C), 0)

    def __len__(self) -> int:
        return len(self.C)

    def subset(self, idx) -> "Cameras":
        idx = np.asarray(idx, int)
        return Cameras(self.R[idx], self.C[idx], self.K, self.wh, [self.names[i] for i in idx] if self.names else [],
                       None if self.Ks is None else self.Ks[idx], None if self.whs is None else self.whs[idx])

    def join(self, other: "Cameras") -> "Cameras":
        Ks = whs = None
        if self.Ks is not None or other.Ks is not None:
            (a, aw), (b, bw) = self._per(), other._per()
            Ks, whs = np.concatenate([a, b]), np.concatenate([aw, bw])
        return Cameras(np.concatenate([self.R, other.R]), np.concatenate([self.C, other.C]), self.K, self.wh,
                       self.names + other.names, Ks, whs)


def cameras_from_model(m) -> Cameras:
    """COLMAP model -> Cameras (name order = capture order). Intrinsics of the first camera (distortion ignored);
    with several cameras (photos from several lenses) each image keeps its own (Ks, whs)."""
    from .colmap.pair_verify import camera_to_cv
    ims = sorted(m.images.values(), key=lambda im: im.name)
    cam = m.cameras[ims[0].camera_id]
    K, _ = camera_to_cv(cam)
    Ks = whs = None
    if len({im.camera_id for im in ims}) > 1:
        kc = {cid: camera_to_cv(m.cameras[cid])[0] for cid in {im.camera_id for im in ims}}
        Ks = np.array([kc[im.camera_id] for im in ims])
        whs = np.array([(m.cameras[im.camera_id].width, m.cameras[im.camera_id].height) for im in ims], float)
    return Cameras(np.array([im.R for im in ims]), np.array([im.center for im in ims]), K, (cam.width, cam.height),
                   [im.name for im in ims], Ks, whs)


def cameras_from_external(ep, m, names: list[str] | None = None) -> tuple[Cameras, dict]:
    """External poses (LingBot etc.) -> model coordinates (similarity on shared images,
    pose_compare.align_sim3). names = only those images.
    Intrinsics from the model camera (same video). Returns (Cameras, fit stats)."""
    from .colmap import pose_compare as pc
    s, A, b, st = pc.align_sim3(pc.from_external(ep), pc.from_model(m))
    base = cameras_from_model(m)
    nm = [n for n in (names if names is not None else pc.order_names(ep.c2w)) if n in ep.c2w]
    R_wc = np.array([A @ ep.c2w[n][:3, :3] for n in nm]).reshape(-1, 3, 3)
    C = np.array([s * A @ ep.c2w[n][:3, 3] + b for n in nm]).reshape(-1, 3)
    Ks = whs = None
    if base.Ks is not None:
        at = {n: i for i, n in enumerate(base.names)}
        Ks = np.array([base.Ks[at[n]] if n in at else base.K for n in nm]).reshape(-1, 3, 3)
        whs = np.array([base.whs[at[n]] if n in at else base.wh for n in nm], float).reshape(-1, 2)
    return Cameras(np.transpose(R_wc, (0, 2, 1)), C, base.K, base.wh, nm, Ks, whs), st


def plane_cells(planes: list[Plane], cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell-grid centers per plane (minus door holes and outside the polygon).
    Returns (X (N,3), plane index (N,), uv (N,2))."""
    X, F, UV = [], [], []
    for k, p in enumerate(planes):
        su, sv = p.size
        if su <= 0 or sv <= 0:
            continue
        us = np.arange(cell / 2, su, cell)
        vs = np.arange(cell / 2, sv, cell)
        if not len(us) or not len(vs):
            continue
        Ug, Vg = np.meshgrid(us, vs, indexing="ij")
        uv = np.stack([Ug.ravel(), Vg.ravel()], 1)
        uv = uv[p.contains_uv(uv)]
        if not len(uv):
            continue
        X.append(p.point(uv[:, 0], uv[:, 1]))
        F.append(np.full(len(uv), k, np.int64))
        UV.append(uv)
    if not X:
        return np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros((0, 2))
    return np.concatenate(X), np.concatenate(F), np.concatenate(UV)


def planes_from_depth(rec: dict, cams_xy: np.ndarray, margin: float = 1.5) -> list[Plane]:
    """depth_planes record (whole section) -> rectangular floor/ceiling planes (camera xy range + margin).
    For coverage without wall planes."""
    sec = rec.get("section") or rec
    lo = cams_xy.min(0) - margin
    hi = cams_xy.max(0) + margin
    size = (float(hi[0] - lo[0]), float(hi[1] - lo[1]))
    out = []
    if sec.get("floor_z") is not None:
        z = float(sec["floor_z"])
        out.append(Plane("depth:floor", FLOOR, "depth", np.array([0, 0, 1.0]), z, np.array([lo[0], lo[1], z]),
                         np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), size))
    if sec.get("ceiling_z") is not None:
        z = float(sec["ceiling_z"])
        out.append(Plane("depth:ceiling", CEILING, "depth", np.array([0, 0, -1.0]), -z, np.array([lo[0], lo[1], z]),
                         np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), size))
    return out


def _bin_ids(cosi: np.ndarray, vu: np.ndarray, vv: np.ndarray, dist: np.ndarray, cfg: CovCfg) -> np.ndarray:
    th = np.degrees(np.arccos(np.clip(cosi, -1, 1)))
    nt = len(cfg.theta_edges) - 1
    nd = len(cfg.dist_edges) - 1
    tb = np.clip(np.searchsorted(cfg.theta_edges, th, side="right") - 1, 0, nt - 1)
    az = np.arctan2(vv, vu)
    ab = np.floor((az + math.pi) / (2 * math.pi) * cfg.n_azimuth).astype(int) % cfg.n_azimuth
    ab[tb == 0] = 0                                                   # near head-on: no azimuth
    db = np.clip(np.searchsorted(cfg.dist_edges, dist, side="right") - 1, 0, nd - 1)
    return (tb * cfg.n_azimuth + ab) * nd + db


def coverage(planes: list[Plane], X: np.ndarray, face: np.ndarray, cams: Cameras, cfg: CovCfg | None = None) -> dict:
    """Cell x camera visibility -> {"n_views" (N,), "bins" (N, n_bins) bool, "min_dist" (N,), "best_cos" (N,)}."""
    cfg = cfg or CovCfg()
    N, M = len(X), len(planes)
    n_views = np.zeros(N, np.int32)
    bins = np.zeros((N, cfg.n_bins), bool)
    min_dist = np.full(N, np.inf)
    best_cos = np.zeros(N)
    if not N or not len(cams):
        return {"n_views": n_views, "bins": bins, "min_dist": min_dist, "best_cos": best_cos}
    normals = np.array([p.n for p in planes])
    Nf = normals[face]
    Uf = np.array([p.U for p in planes])[face]
    Vf = np.array([p.V for p in planes])[face]
    SD = np.stack([p.signed_dist(X) for p in planes], 1)
    cos_min = math.cos(math.radians(cfg.max_incidence_deg))
    for ci, (R, C) in enumerate(zip(cams.R, cams.C)):
        K, (w, h) = cams.k_of(ci)
        t = -R @ C
        sdC = np.array([p.signed_dist(C) for p in planes])
        D = C - X                                                     # cell -> camera
        dist = np.linalg.norm(D, axis=1)
        cand = (dist < cfg.max_dist) & (dist > 1e-6) & (sdC[face] > 0)
        idx = np.flatnonzero(cand)
        if not len(idx):
            continue
        v = D[idx] / dist[idx, None]
        cosi = np.einsum("ij,ij->i", v, Nf[idx])
        ok = cosi > cos_min
        idx, v, cosi = idx[ok], v[ok], cosi[ok]
        Xc = X[idx] @ R.T + t
        z = Xc[:, 2]
        fr = z > 0.1
        idx, v, cosi, Xc, z = idx[fr], v[fr], cosi[fr], Xc[fr], z[fr]
        px = K[0, 0] * Xc[:, 0] / z + K[0, 2]
        py = K[1, 1] * Xc[:, 1] / z + K[1, 2]
        ins = (px >= 0) & (px <= w) & (py >= 0) & (py <= h)
        idx, v, cosi = idx[ins], v[ins], cosi[ins]
        if not len(idx):
            continue
        occl = np.zeros(len(idx), bool)
        L = dist[idx]
        for q, pq in enumerate(planes):
            if sdC[q] == 0:
                continue
            sp = SD[idx, q]
            j = np.flatnonzero((np.sign(sp) != np.sign(sdC[q])) & (face[idx] != q) & ~occl)
            if not len(j):
                continue
            tt = sdC[q] / (sdC[q] - sp[j])
            bf = tt * L[j] < L[j] - EPS_OCC
            j, tt = j[bf], tt[bf]
            if not len(j):
                continue
            H = C + tt[:, None] * (X[idx[j]] - C)
            occl[j[pq.contains_uv(pq.uv(H))]] = True
        vis = ~occl
        idx, v, cosi, L = idx[vis], v[vis], cosi[vis], L[vis]
        if not len(idx):
            continue
        n_views[idx] += 1
        b = _bin_ids(cosi, np.einsum("ij,ij->i", v, Uf[idx]), np.einsum("ij,ij->i", v, Vf[idx]), L, cfg)
        bins[idx, b] = True
        min_dist[idx] = np.minimum(min_dist[idx], L)
        best_cos[idx] = np.maximum(best_cos[idx], cosi)
    return {"n_views": n_views, "bins": bins, "min_dist": min_dist, "best_cos": best_cos}


def angle_bins(bins: np.ndarray, cfg: CovCfg) -> np.ndarray:
    nd = len(cfg.dist_edges) - 1
    return bins.reshape(len(bins), -1, nd).any(2)


def _frac(mask: np.ndarray, w: np.ndarray) -> float:
    return round(float(w[mask].sum() / max(w.sum(), 1e-12)), 4)


def summarize(planes: list[Plane], face: np.ndarray, cov: dict, cfg: CovCfg, cell_area: float) -> dict:
    """Coverage summary of one camera set: seen area, expected hole area, viewpoints per cell (total and per plane kind)."""
    nv = cov["n_views"]
    nb = cov["bins"].sum(1)
    w = np.full(len(nv), cell_area)
    kinds = np.array([planes[f].kind for f in face]) if len(face) else np.zeros(0, str)
    out = {"cells": int(len(nv)), "area_m2": round(float(w.sum()), 2), "seen": _frac(nv >= 1, w),
           "holes": _frac(nv < cfg.k_holes, w), "views_median": float(np.median(nv)) if len(nv) else 0.0,
           "bins_median": float(np.median(nb)) if len(nb) else 0.0, "by_kind": {}}
    for k in (WALL, FLOOR, CEILING):
        m = kinds == k
        if m.any():
            out["by_kind"][k] = {"area_m2": round(float(w[m].sum()), 2), "seen": _frac(nv[m] >= 1, w[m]),
                                 "holes": _frac(nv[m] < cfg.k_holes, w[m]), "views_median": float(np.median(nv[m])),
                                 "bins_median": float(np.median(nb[m]))}
    return out


def gain(planes: list[Plane], face: np.ndarray, base: dict, union: dict, cfg: CovCfg, cell_area: float) -> dict:
    """base -> union new coverage (area fraction): new_seen, new_angle, new_bin, holes_fixed (total and per plane kind)."""
    b0, b1 = base["n_views"], union["n_views"]
    a0, a1 = angle_bins(base["bins"], cfg), angle_bins(union["bins"], cfg)
    masks = {"new_seen": (b0 == 0) & (b1 > 0), "new_angle": (a1 & ~a0).any(1),
             "new_bin": (union["bins"] & ~base["bins"]).any(1),
             "holes_fixed": (b0 < cfg.k_holes) & (b1 >= cfg.k_holes)}
    w = np.full(len(b0), cell_area)
    kinds = np.array([planes[f].kind for f in face]) if len(face) else np.zeros(0, str)
    out = {k: _frac(m, w) for k, m in masks.items()}
    out["by_kind"] = {k: {n: _frac(m[kinds == k], w[kinds == k]) for n, m in masks.items()}
                      for k in (WALL, FLOOR, CEILING) if (kinds == k).any()}
    out["masks"] = masks
    return out


def per_plane(planes: list[Plane], face: np.ndarray, cov: dict, cfg: CovCfg) -> list[dict]:
    nv = cov["n_views"]
    out = []
    for k, p in enumerate(planes):
        m = face == k
        if not m.any():
            continue
        out.append({"id": p.id, "kind": p.kind, "cells": int(m.sum()), "seen": round(float((nv[m] >= 1).mean()), 4),
                    "holes": round(float((nv[m] < cfg.k_holes).mean()), 4), "views_median": float(np.median(nv[m]))})
    return out


# ---------------------------------------------------------------- images (cv2)
def _color(nv: np.ndarray, k: int) -> np.ndarray:
    """View count -> BGR. 0 = black, 1..k-1 = red..orange (expected hole), k+ = greens (brighter = more)."""
    import cv2
    c = np.zeros((len(nv), 3), np.uint8)
    low = (nv > 0) & (nv < k)
    c[low] = np.array([0, 60, 230], np.uint8)
    c[low, 1] = (60 + 120 * nv[low] / max(k, 1)).astype(np.uint8)
    hi = nv >= k
    if hi.any():
        x = np.clip(np.log1p(nv[hi] - k + 1) / math.log(64), 0, 1)
        cm = cv2.applyColorMap((x * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_VIRIDIS).reshape(-1, 3)
        c[hi] = cm
    return c


def _gain_color(g: dict) -> np.ndarray:
    m = g["masks"]
    n = len(m["new_seen"])
    c = np.full((n, 3), 70, np.uint8)
    c[m["new_bin"]] = (120, 160, 120)
    c[m["new_angle"]] = (0, 200, 255)          # yellow: new angle
    c[m["holes_fixed"]] = (255, 160, 0)        # blue: hole filled
    c[m["new_seen"]] = (60, 255, 60)           # green: newly seen
    return c


def _label(img, txt, org, scale=0.5):
    import cv2
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def topdown_png(path, planes: list[Plane], X: np.ndarray, face: np.ndarray, layers: list[tuple[str, np.ndarray]],
                cfg: CovCfg, cams_xy: dict[str, np.ndarray] | None = None, max_px: int = 1600,
                kind: str = FLOOR) -> None:
    """Top-down image: floor (kind) cells (one per layer, color (N,3) BGR), walls as lines (mean cell color),
    camera dots."""
    import cv2
    kinds = np.array([planes[f].kind for f in face])
    xy = X[:, :2]
    lo, hi = xy.min(0) - 0.5, xy.max(0) + 0.5
    ppm = min(60.0, max_px / max(hi[0] - lo[0], 1e-3))
    W = int((hi[0] - lo[0]) * ppm) + 1
    H = int((hi[1] - lo[1]) * ppm) + 1
    panels = []
    for title, col in layers:
        img = np.full((H + 24, W, 3), 30, np.uint8)

        def px(p):
            return int((p[0] - lo[0]) * ppm), int(24 + (hi[1] - p[1]) * ppm)
        r = max(1, int(cfg.cell * ppm / 2))
        for i in np.flatnonzero(kinds == kind):
            x, y = px(xy[i])
            cv2.rectangle(img, (x - r, y - r), (x + r, y + r), tuple(int(v) for v in col[i]), -1)
        for k, p in enumerate(planes):
            if p.kind != WALL:
                continue
            m = face == k
            if not m.any():
                continue
            c = col[m].astype(float).mean(0)
            a = p.origin
            b = p.origin + p.size[0] * p.U
            cv2.line(img, px(a), px(b), tuple(int(v) for v in c), max(2, r))
        for name, cxy in (cams_xy or {}).items():
            cc = (255, 255, 255) if name == "base" else (255, 0, 255)
            for q in cxy[:: max(1, len(cxy) // 400)]:
                cv2.circle(img, px(q), 1, cc, -1)
        _label(img, title, (5, 17))
        panels.append(img)
    cv2.imwrite(str(path), np.concatenate(panels, 0))


def elevation_png(path, planes: list[Plane], uv: np.ndarray, face: np.ndarray, layers: list[tuple[str, np.ndarray]],
                  cfg: CovCfg, max_px: int = 2400) -> None:
    """Unrolled wall image: walls laid out in one row (u across, v down), cell colors. One row per layer, downward."""
    import cv2
    walls = [k for k, p in enumerate(planes) if p.kind == WALL and (face == k).any()]
    if not walls:
        return
    total = sum(planes[k].size[0] for k in walls) + 0.3 * len(walls)
    hmax = max(planes[k].size[1] for k in walls)
    ppm = min(60.0, max_px / max(total, 1e-3))
    W = int(total * ppm) + 1
    H = int(hmax * ppm) + 1
    r = max(1, int(cfg.cell * ppm / 2))
    panels = []
    for title, col in layers:
        img = np.full((H + 40, W, 3), 30, np.uint8)
        x0 = 0.0
        for k in walls:
            p = planes[k]
            for i in np.flatnonzero(face == k):
                x = int((x0 + uv[i, 0]) * ppm)
                y = int(24 + (hmax - uv[i, 1]) * ppm)
                cv2.rectangle(img, (x - r, y - r), (x + r, y + r), tuple(int(v) for v in col[i]), -1)
            _label(img, p.id, (int(x0 * ppm) + 2, H + 36), 0.35)
            x0 += p.size[0] + 0.3
        _label(img, title, (5, 17))
        panels.append(img)
    cv2.imwrite(str(path), np.concatenate(panels, 0))


def run(planes: list[Plane], base: Cameras, extra: Cameras | None = None, cfg: CovCfg | None = None,
        out_dir=None, title: str = "") -> dict:
    """One coverage run: base (+ extra) -> summary JSON dict
    (+ coverage.json, topdown.png, elevation.png, holes.png in out_dir)."""
    import json
    import time
    from pathlib import Path
    cfg = cfg or CovCfg()
    t0 = time.time()
    X, face, uv = plane_cells(planes, cfg.cell)
    area = cfg.cell ** 2
    cb = coverage(planes, X, face, base, cfg)
    res = {"title": title, "cell": cfg.cell, "k_holes": cfg.k_holes, "base_cameras": len(base),
           "base": summarize(planes, face, cb, cfg, area), "planes": per_plane(planes, face, cb, cfg)}
    layers_td = [(f"base {len(base)} views (k={cfg.k_holes})", _color(cb["n_views"], cfg.k_holes))]
    cams_xy = {"base": base.C[:, :2]}
    if extra is not None and len(extra):
        cu = coverage(planes, X, face, base.join(extra), cfg)
        g = gain(planes, face, cb, cu, cfg, area)
        res.update({"extra_cameras": len(extra), "union": summarize(planes, face, cu, cfg, area),
                    "gain": {k: v for k, v in g.items() if k != "masks"}})
        layers_td += [(f"base+extra {len(base) + len(extra)}", _color(cu["n_views"], cfg.k_holes)),
                      ("gain: green=new seen, blue=hole fixed, yellow=new angle", _gain_color(g))]
        cams_xy["extra"] = extra.C[:, :2]
    res["seconds"] = round(time.time() - t0, 1)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        holes = np.where((cb["n_views"] < cfg.k_holes)[:, None], np.array([0, 0, 255], np.uint8),
                         np.array([90, 90, 90], np.uint8))
        topdown_png(out / "topdown.png", planes, X, face, layers_td, cfg, cams_xy)
        topdown_png(out / "topdown_ceiling.png", planes, X, face, layers_td, cfg, cams_xy, kind=CEILING)
        elevation_png(out / "elevation.png", planes, uv, face, layers_td, cfg)
        elevation_png(out / "holes_walls.png", planes, uv, face, [(f"holes likely (< {cfg.k_holes} views)", holes)], cfg)
        topdown_png(out / "holes_floor.png", planes, X, face, [(f"holes likely (< {cfg.k_holes} views)", holes)], cfg)
        (out / "coverage.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res
