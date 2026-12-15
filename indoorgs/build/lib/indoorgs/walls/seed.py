"""Seed initial points on floor plan planes (fitted planes) before training.

Brush/LichtFeld start Gaussians from the xyz/rgb in sparse/0/points3D.bin. White walls have almost no points, which
causes holes and fog, so we add grid-sampled points on the planes, colored from the photos.

Public API
  sample_faces(planes, spacing, rng)        -> (xyz, plane index)   grid + small jitter, excluding door holes/outside
    polygon
  seed_points(planes, model, image_dir, ...) -> (xyz, rgb uint8, info)
  write_seeded_model(model, xyz, rgb, out_dir) new model folder (original points + new points; original model untouched)

Visibility test (one point x one camera)
  In front of the camera (z_cam > 0.1), projects inside the photo, distance < max_dist, incidence to plane normal <
  max_incidence_deg, camera on the inner side of the plane (signed_dist(C) > 0), not occluded by another plane:
  occluded if the camera->point segment crosses another plane (contains_uv, margin 0, door holes open) more than 2 cm
  in front of the point. If there are more than max_cameras cameras, use only every k-th (k = ceil(count /
  max_cameras)), in name order. Keep only points seen from >= min_views; color = per-channel median of the max_views
  views with the highest score (cos incidence / distance) (bilinear interpolation, BGR->RGB).
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from ..colmap import model as cm
from .planes import Plane

__all__ = ["sample_faces", "seed_points", "write_seeded_model", "camera_intrinsics"]

EPS_OCC = 0.02


def sample_faces(planes: list[Plane], spacing: float = 0.08, rng=0, jitter: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Per-plane spacing grid (cell centers) + ±jitter·spacing jitter. Points outside contains_uv (door holes, outside
    polygon) are dropped."""
    rng = np.random.default_rng(rng)
    P, F = [], []
    for k, p in enumerate(planes):
        su, sv = p.size
        if su <= 0 or sv <= 0:
            continue
        us = np.arange(spacing / 2, su, spacing)
        vs = np.arange(spacing / 2, sv, spacing)
        U, V = np.meshgrid(us, vs, indexing="ij")
        uv = np.stack([U.ravel(), V.ravel()], 1)
        uv = uv + rng.uniform(-jitter, jitter, uv.shape) * spacing
        uv[:, 0] = np.clip(uv[:, 0], 0, su)
        uv[:, 1] = np.clip(uv[:, 1], 0, sv)
        uv = uv[p.contains_uv(uv)]
        if len(uv) == 0:
            continue
        X = p.point(uv[:, 0], uv[:, 1])
        X = X - (p.signed_dist(X))[:, None] * p.n     # remove numeric error: exactly on the plane
        P.append(X)
        F.append(np.full(len(X), k, np.int64))
    if not P:
        return np.zeros((0, 3)), np.zeros(0, np.int64)
    return np.concatenate(P), np.concatenate(F)


def camera_intrinsics(cam: cm.Camera) -> tuple[float, float, float, float]:
    """fx, fy, cx, cy. Only undistorted SIMPLE_PINHOLE(0)/PINHOLE(1) (image_undistorter output)."""
    if cam.model == 0:
        f, cx, cy = cam.params[:3]
        return float(f), float(f), float(cx), float(cy)
    if cam.model == 1:
        fx, fy, cx, cy = cam.params[:4]
        return float(fx), float(fy), float(cx), float(cy)
    raise ValueError(f"unsupported camera model {cm.CAM_NAMES.get(cam.model, cam.model)}: "
                     "need undistorted SIMPLE_PINHOLE/PINHOLE (use the image_undistorter output model)")


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    im = img.astype(np.float32)
    top = im[y0, x0] * (1 - fx) + im[y0, x1] * fx
    bot = im[y1, x0] * (1 - fx) + im[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def _near_existing(existing: np.ndarray, X: np.ndarray, r: float) -> np.ndarray:
    """Points of X within r of existing points (cKDTree if scipy is available, else a voxel hash)."""
    if len(existing) == 0 or len(X) == 0:
        return np.zeros(len(X), bool)
    try:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(existing).query(X, k=1, distance_upper_bound=r)
        return d <= r
    except ImportError:
        pass
    key = np.floor(existing / r).astype(np.int64)
    cells: dict = {}
    for i, kk in enumerate(map(tuple, key)):
        cells.setdefault(kk, []).append(i)
    out = np.zeros(len(X), bool)
    kx = np.floor(X / r).astype(np.int64)
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for i, (x, y, z) in enumerate(map(tuple, kx)):
        for a, b, c in offs:
            ids = cells.get((x + a, y + b, z + c))
            if ids and np.min(np.sum((existing[ids] - X[i]) ** 2, 1)) <= r * r:
                out[i] = True
                break
    return out


def seed_points(planes: list[Plane], model: cm.Model, image_dir, *, spacing: float = 0.08, min_views: int = 2,
                max_views: int = 8, max_dist: float = 8.0, max_incidence_deg: float = 75.0,
                skip_near_existing: float = 0.0, max_points: int = 1_500_000, max_cameras: int = 300,
                rng=0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Points on planes + photo colors. Returns (xyz (M,3) float64, rgb (M,3) uint8, info)."""
    image_dir = Path(image_dir)
    gen = np.random.default_rng(rng)
    X, face = sample_faces(planes, spacing, gen)
    n_sampled = len(X)
    info: dict = {"n_sampled": n_sampled, "spacing": spacing}
    if skip_near_existing > 0 and model.points and len(X):
        ex = np.array([p.xyz for p in model.points.values()], float)
        near = _near_existing(ex, X, skip_near_existing)
        info["n_skipped_near_existing"] = int(near.sum())
        X, face = X[~near], face[~near]
    if len(X) > max_points:
        keep = np.sort(gen.choice(len(X), max_points, replace=False))
        info["n_subsampled_away"] = int(len(X) - max_points)
        X, face = X[keep], face[keep]
    N, M = len(X), len(planes)

    # plane normals and signed distances (each point to its own plane)
    normals = np.array([p.n for p in planes]) if M else np.zeros((0, 3))
    Nf = normals[face] if N else np.zeros((0, 3))
    SD = np.stack([p.signed_dist(X) for p in planes], 1) if (M and N) else np.zeros((N, M))  # point x plane

    names = sorted(model.images.values(), key=lambda im: im.name)
    step = max(1, math.ceil(len(names) / max_cameras)) if max_cameras else 1
    used = names[::step]
    info.update(n_cameras=len(names), camera_step=step, n_cameras_used=0, missing_images=[])

    K = max(1, max_views)
    score = np.full((N, K), -np.inf, np.float32)
    col = np.full((N, K, 3), np.nan, np.float32)
    nview = np.zeros(N, np.int32)
    cos_min = math.cos(math.radians(max_incidence_deg))

    for im in used:
        path = image_dir / im.name
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR) if path.is_file() else None
        if img is None:
            info["missing_images"].append(im.name)
            continue
        info["n_cameras_used"] += 1
        cam = model.cameras[im.camera_id]
        fx, fy, cx, cy = camera_intrinsics(cam)
        sx, sy = img.shape[1] / cam.width, img.shape[0] / cam.height   # when the photo was downscaled
        R, t = im.R, np.asarray(im.t, float)
        C = -R.T @ t
        sdC = np.array([p.signed_dist(C) for p in planes])               # camera's signed distance to each plane
        # 1) cheap tests
        D = X - C
        dist = np.linalg.norm(D, axis=1)
        cand = (dist < max_dist) & (dist > 1e-6) & (sdC[face] > 0)
        idx = np.flatnonzero(cand)
        if len(idx) == 0:
            continue
        cosi = -np.einsum("ij,ij->i", D[idx], Nf[idx]) / dist[idx]
        ok = cosi > cos_min
        idx, cosi = idx[ok], cosi[ok]
        Xc = X[idx] @ R.T + t
        z = Xc[:, 2]
        front = z > 0.1
        idx, cosi, Xc, z = idx[front], cosi[front], Xc[front], z[front]
        px = fx * Xc[:, 0] / z + cx
        py = fy * Xc[:, 1] / z + cy
        inside = (px >= 0) & (px <= cam.width) & (py >= 0) & (py <= cam.height)   # COLMAP: pixel center = i + 0.5
        idx, cosi, px, py = idx[inside], cosi[inside], px[inside], py[inside]
        if len(idx) == 0:
            continue
        # 2) occlusion: for the segment to cross plane q, camera and point must be on opposite sides of q
        occl = np.zeros(len(idx), bool)
        L = dist[idx]
        for q, pq in enumerate(planes):
            sp = SD[idx, q]
            cross = (np.sign(sp) != np.sign(sdC[q])) & (face[idx] != q) & ~occl
            if sdC[q] == 0:
                continue
            j = np.flatnonzero(cross)
            if len(j) == 0:
                continue
            tt = sdC[q] / (sdC[q] - sp[j])                      # intersection fraction along the segment (0..1)
            before = tt * L[j] < L[j] - EPS_OCC
            j, tt = j[before], tt[before]
            if len(j) == 0:
                continue
            H = C + tt[:, None] * (X[idx[j]] - C)
            hit = pq.contains_uv(pq.uv(H))
            occl[j[hit]] = True
        vis = ~occl
        idx, cosi, px, py, L = idx[vis], cosi[vis], px[vis], py[vis], L[vis]
        if len(idx) == 0:
            continue
        nview[idx] += 1
        rgb = _bilinear(img, px * sx - 0.5, py * sy - 0.5)[:, ::-1]   # BGR -> RGB
        sc = (cosi / np.maximum(L, 0.3)).astype(np.float32)
        slot = np.argmin(score[idx], axis=1)
        better = sc > score[idx, slot]
        ii, ss = idx[better], slot[better]
        score[ii, ss] = sc[better]
        col[ii, ss] = rgb[better]

    keep = nview >= min_views
    info["n_rejected_visibility"] = int((~keep).sum())
    Xk = X[keep]
    with np.errstate(all="ignore"):
        rgb = np.nanmedian(col[keep], axis=1) if keep.any() else np.zeros((0, 3))
    rgb = np.clip(np.round(np.nan_to_num(rgb)), 0, 255).astype(np.uint8)
    fk = face[keep]
    info["n_added"] = int(len(Xk))
    info["planes"] = {p.id: {"sampled": int((face == k).sum()), "added": int((fk == k).sum())}
                      for k, p in enumerate(planes)}
    return Xk, rgb, info


def write_seeded_model(model: cm.Model, xyz: np.ndarray, rgb: np.ndarray, out_dir, overwrite: bool = False) -> Path:
    """Write to a new model folder: cameras/images/frames/rigs unchanged, points3D = original + new points (new ids,
    error 0, empty tracks). The original model is not changed. If out_dir already has a model, it is overwritten only
    when overwrite=True."""
    out = Path(out_dir)
    if not overwrite and ((out / "points3D.bin").exists() or (out / "images.bin").exists()):
        raise FileExistsError(f"model already exists (no overwrite): {out}")
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    rgb = np.asarray(rgb).reshape(-1, 3).astype(np.uint8)
    if len(xyz) != len(rgb):
        raise ValueError("xyz and rgb counts differ")
    points = dict(model.points)
    start = (max(points) + 1) if points else 1
    empty = np.zeros((0, 2), np.uint32)
    for i in range(len(xyz)):
        pid = start + i
        points[pid] = cm.Point3D(pid, xyz[i].copy(), rgb[i].copy(), 0.0, empty)
    cm.write_model(cm.Model(model.cameras, model.images, points, model.frames, model.rigs_bytes), out)
    return out
