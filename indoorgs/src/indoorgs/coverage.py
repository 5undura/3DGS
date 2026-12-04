"""덮임 지도 (N3, 12-05): 면 칸마다 몇 장·몇 가지 시점(입사각·방위·거리 칸)에서 보였나. 학습 전에 구멍 자리 예측,
추가 사진(예: 2,499장 LingBot 자세)이 새로 덮는 면적 계산 (정합 없이 "사진을 늘릴 가치" 판단). numpy + cv2(그림).

면: walls/planes.json 의 면(walls.planes.Plane), 또는 깊이 바닥·천장 (planes_from_depth). 카메라: (R_cw, C) + 하나의 내부 값.
보임 (칸 가운데 점 x 카메라): 카메라 앞·사진 안·거리 < max_dist·입사각 < max_incidence_deg·카메라가 면 안쪽·
다른 면에 안 가림 (seed.py 와 같은 판정: 선분이 다른 면을 점보다 2 cm 넘게 앞에서 지나면 가림).
시점 칸: 입사각 [0,20,40,60,80]° x 방위 8칸 (입사각 20° 미만은 방위 하나) x 거리 [0,1.5,3,6,∞) = 128칸.

새 덮임 (base -> base + extra, 면적 비율):
  new_seen   = base 에서 0장, 합치면 1장 이상
  new_angle  = 합치면 base 에 없던 (입사각·방위) 칸이 생김 (거리는 안 봄)
  new_bin    = 거리까지 본 새 칸
  holes_fixed = base 에서 k 장 미만 -> 합치면 k 장 이상
구멍 예상 (holes): k 장 미만 칸 (기본 k = 3).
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
    K: np.ndarray                 # 3x3 (사진 크기 기준)
    wh: tuple[int, int]
    names: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.C)

    def subset(self, idx) -> "Cameras":
        idx = np.asarray(idx, int)
        return Cameras(self.R[idx], self.C[idx], self.K, self.wh, [self.names[i] for i in idx] if self.names else [])

    def join(self, other: "Cameras") -> "Cameras":
        return Cameras(np.concatenate([self.R, other.R]), np.concatenate([self.C, other.C]), self.K, self.wh,
                       self.names + other.names)


def cameras_from_model(m) -> Cameras:
    """COLMAP 모델 -> Cameras (이름 순 = 촬영 순). 내부 값은 첫 카메라 (왜곡은 무시, 덮임 지도에는 충분)."""
    from .colmap.pair_verify import camera_to_cv
    ims = sorted(m.images.values(), key=lambda im: im.name)
    cam = m.cameras[ims[0].camera_id]
    K, _ = camera_to_cv(cam)
    return Cameras(np.array([im.R for im in ims]), np.array([im.center for im in ims]), K, (cam.width, cam.height),
                   [im.name for im in ims])


def cameras_from_external(ep, m, names: list[str] | None = None) -> tuple[Cameras, dict]:
    """바깥 자세(LingBot 등) -> 모델 좌표 (공통 사진 닮음 변환, pose_compare.align_sim3). names 를 주면 그 사진만.
    내부 값은 모델 카메라 (같은 영상). 돌려줌 (Cameras, 맞춤 통계)."""
    from .colmap import pose_compare as pc
    s, A, b, st = pc.align_sim3(pc.from_external(ep), pc.from_model(m))
    base = cameras_from_model(m)
    nm = [n for n in (names if names is not None else pc.order_names(ep.c2w)) if n in ep.c2w]
    R_wc = np.array([A @ ep.c2w[n][:3, :3] for n in nm]).reshape(-1, 3, 3)
    C = np.array([s * A @ ep.c2w[n][:3, 3] + b for n in nm]).reshape(-1, 3)
    return Cameras(np.transpose(R_wc, (0, 2, 1)), C, base.K, base.wh, nm), st


def plane_cells(planes: list[Plane], cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """면마다 cell 격자 칸 가운데 (문 구멍·다각형 밖 제외). 돌려줌 (X (N,3), 면 번호 (N,), uv (N,2))."""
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
    """depth_planes 기록 (구간 전체) -> 바닥·천장 사각형 면 (카메라 xy 범위 + margin). 벽 면이 없을 때 덮임 지도용."""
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
    ab[tb == 0] = 0                                                   # 거의 정면이면 방위 없음
    db = np.clip(np.searchsorted(cfg.dist_edges, dist, side="right") - 1, 0, nd - 1)
    return (tb * cfg.n_azimuth + ab) * nd + db


def coverage(planes: list[Plane], X: np.ndarray, face: np.ndarray, cams: Cameras, cfg: CovCfg | None = None) -> dict:
    """칸 x 카메라 보임 -> {"n_views" (N,), "bins" (N, n_bins) bool, "min_dist" (N,), "best_cos" (N,)}."""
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
    K = cams.K
    w, h = cams.wh
    cos_min = math.cos(math.radians(cfg.max_incidence_deg))
    for R, C in zip(cams.R, cams.C):
        t = -R @ C
        sdC = np.array([p.signed_dist(C) for p in planes])
        D = C - X                                                     # 칸 -> 카메라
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
    """한 카메라 묶음의 덮임 요약: 전체·면 종류별 본 면적·구멍 예상 면적·칸당 시점 수."""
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
    """base -> union 새 덮임 (면적 비율): new_seen, new_angle, new_bin, holes_fixed (전체·면 종류별)."""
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


# ---------------------------------------------------------------- 그림 (cv2)
def _color(nv: np.ndarray, k: int) -> np.ndarray:
    """시점 수 -> BGR. 0 = 검정, 1..k-1 = 빨강~주황 (구멍 예상), k 이상 = 초록 계열 (많을수록 밝음)."""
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
    c[m["new_angle"]] = (0, 200, 255)          # 노랑: 새 각도
    c[m["holes_fixed"]] = (255, 160, 0)        # 파랑: 구멍 메움
    c[m["new_seen"]] = (60, 255, 60)           # 초록: 처음 보임
    return c


def _label(img, txt, org, scale=0.5):
    import cv2
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def topdown_png(path, planes: list[Plane], X: np.ndarray, face: np.ndarray, layers: list[tuple[str, np.ndarray]],
                cfg: CovCfg, cams_xy: dict[str, np.ndarray] | None = None, max_px: int = 1600,
                kind: str = FLOOR) -> None:
    """위에서 본 그림: 바닥(kind) 칸 (layers 마다 한 칸, 색 (N,3) BGR), 벽은 선 (그 벽 칸 색 평균), 카메라 점."""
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
    """벽을 펼친 그림: 벽마다 (u 가로, v 세로) 한 줄로 이어 붙임, 칸 색. layers 마다 아래로."""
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
    """덮임 지도 한 번: base (+ extra) -> 요약 JSON dict (+ out_dir 에 coverage.json, topdown.png, elevation.png, holes.png)."""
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
