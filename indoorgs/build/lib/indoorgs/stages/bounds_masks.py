"""Pixel masks for merge.split_bounds_finetune: where a section's camera sees splats that the wall-bounds cut removed
(doorways: the other space seen through the door) and nothing kept in front of them, the pixel is left out of the
retraining (Brush reads data/masks/<image name>.png, black = ignored), so kept splats are not pulled into a dark
plane to imitate the space behind the door."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..colmap.model import read_model


def write_png_gray(path: Path, img: np.ndarray) -> None:
    """8-bit grayscale PNG (numpy + zlib only)."""
    h, w = img.shape
    raw = b"".join(b"\x00" + img[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def cut_masks(sparse: Path, kept: np.ndarray, cut: np.ndarray, out_dir: Path, cell: int = 32, margin: float = 0.05,
              dilate: int = 1, max_points: int = 1_500_000, seed: int = 0) -> dict:
    """kept, cut: (N,3) opaque splat centers in the section's own (COLMAP) frame. For each image: coarse z-buffer
    (cell px) of kept points, hole-filled with a 3x3 minimum; a cell is masked if a cut point lies in front of the
    kept surface by more than margin (m). Masks dilated by dilate cells, written full size to out_dir/<name>.png."""
    rng = np.random.default_rng(seed)
    if len(kept) > max_points:
        kept = kept[rng.choice(len(kept), max_points, replace=False)]
    if len(cut) > max_points // 2:
        cut = cut[rng.choice(len(cut), max_points // 2, replace=False)]
    m = read_model(sparse)
    out_dir.mkdir(parents=True, exist_ok=True)
    frac = []
    for im in m.images.values():
        cam = m.cameras[im.camera_id]
        fx, fy, cx, cy = cam.params[:4] if len(cam.params) >= 4 else (cam.params[0], cam.params[0], *cam.params[1:3])
        W, H = cam.width, cam.height
        gw, gh = (W + cell - 1) // cell, (H + cell - 1) // cell
        R, t = im.R, np.asarray(im.t, float)

        def proj(X):
            C = X @ R.T + t
            z = C[:, 2]
            ok = z > 0.05
            u = (fx * C[ok, 0] / z[ok] + cx) / cell
            v = (fy * C[ok, 1] / z[ok] + cy) / cell
            ok2 = (u >= 0) & (u < gw) & (v >= 0) & (v < gh)
            return u[ok2].astype(int), v[ok2].astype(int), z[ok][ok2]
        zb = np.full((gh, gw), np.inf)
        u, v, z = proj(kept)
        np.minimum.at(zb, (v, u), z)
        zb = ndimage.minimum_filter(zb, 3)
        mask = np.zeros((gh, gw), bool)
        u, v, z = proj(cut)
        vis = z < zb[v, u] - margin
        mask[v[vis], u[vis]] = True
        if dilate:
            mask = ndimage.binary_dilation(mask, iterations=dilate)
        full = np.repeat(np.repeat(np.where(mask, 0, 255).astype(np.uint8), cell, 0), cell, 1)[:H, :W]
        write_png_gray(out_dir / (Path(im.name).stem + ".png"), full)
        frac.append(float(mask.mean()))
    return {"images": len(frac), "masked_mean": round(float(np.mean(frac)) if frac else 0.0, 4),
            "masked_max": round(float(np.max(frac)) if frac else 0.0, 4)}


# ---------------- doorway masks (used by merge.bounds_finetune) ----------------

def door_crossings(bounds: dict, cams: dict, door_half: float = 0.5, step_max: float = 1.0) -> list[dict]:
    """Doorways on room rectangles: where any video's (time-ordered, placed) camera path crosses a room side.
    Nearby crossings on one side are merged. -> [{"room", "side", "ax", "b", "s"}] (building coords)."""
    out = []
    for n, (x0, x1, y0, y1) in bounds["rects"].items():
        for side, ax, b, (s0, s1) in (("x0", 0, x0, (y0, y1)), ("x1", 0, x1, (y0, y1)),
                                      ("y0", 1, y0, (x0, x1)), ("y1", 1, y1, (x0, x1))):
            oth = 1 - ax
            ss = []
            for C in cams.values():
                if C is None or len(C) < 2:
                    continue
                d = C[:, ax] - b
                k = np.flatnonzero((np.sign(d[:-1]) != np.sign(d[1:])) & (np.abs(d[:-1] - d[1:]) < step_max))
                sc = (C[k, oth] + C[k + 1, oth]) / 2
                ss += [float(v) for v in sc if s0 - door_half < v < s1 + door_half]
            for v in sorted(ss):
                if out and out[-1]["room"] == n and out[-1]["side"] == side and abs(out[-1]["s"] - v) < 2 * door_half:
                    out[-1]["n"] += 1
                    out[-1]["s"] += (v - out[-1]["s"]) / out[-1]["n"]
                    continue
                out.append({"room": n, "side": side, "ax": ax, "b": float(b), "s": v, "n": 1})
    return out


def door_quads(doors: list[dict], half: float = 0.45, z0: float = -0.1, z1: float = 2.2) -> np.ndarray:
    """(k,4,3) vertical rectangles (building coords) covering each doorway opening."""
    Q = []
    for d in doors:
        ax, oth = d["ax"], 1 - d["ax"]
        q = np.zeros((4, 3))
        q[:, ax] = d["b"]
        q[:, oth] = [d["s"] - half, d["s"] + half, d["s"] + half, d["s"] - half]
        q[:, 2] = [z0, z0, z1, z1]
        Q.append(q)
    return np.array(Q).reshape(-1, 4, 3)


def _clip_near(P: np.ndarray, near: float) -> np.ndarray:
    """Sutherland-Hodgman clip of a polygon (camera coords) against z >= near."""
    out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        ia, ib = a[2] >= near, b[2] >= near
        if ia:
            out.append(a)
        if ia != ib:
            t = (near - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


def _fill_poly(poly: np.ndarray, gw: int, gh: int) -> np.ndarray:
    """Convex polygon (grid coords) -> bool (gh, gw), cell centers inside."""
    xs, ys = np.meshgrid(np.arange(gw) + 0.5, np.arange(gh) + 0.5)
    inside = np.ones((gh, gw), bool)
    area = np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    sgn = 1.0 if area > 0 else -1.0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        inside &= sgn * ((b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])) >= 0
    return inside


def door_masks(sparse: Path, quads_local: np.ndarray, out_dir: Path, kept: np.ndarray | None = None, cell: int = 8,
               zcell: int = 4, margin: float = 0.15, dilate: int = 1, max_points: int = 2_000_000, seed: int = 0) -> dict:
    """Mask (black) every pixel whose ray passes through a doorway quad (section-local coords), per image. With kept
    (N,3 splat centers kept by the cut), a pixel is masked only if the doorway is not hidden behind kept geometry:
    quad depth <= z-buffer (zcell x cell px, 3x3 minimum fill) + margin."""
    m = read_model(sparse)
    out_dir.mkdir(parents=True, exist_ok=True)
    if kept is not None and len(kept) > max_points:
        kept = kept[np.random.default_rng(seed).choice(len(kept), max_points, replace=False)]
    frac = []
    for im in m.images.values():
        cam = m.cameras[im.camera_id]
        fx, fy, cx, cy = cam.params[:4]
        W, H = cam.width, cam.height
        gw, gh = (W + cell - 1) // cell, (H + cell - 1) // cell
        R, t = im.R, np.asarray(im.t, float)
        mask = np.zeros((gh, gw), bool)
        zb = None
        for q in quads_local:
            Cq = q @ R.T + t
            C = _clip_near(Cq, 0.05)
            if len(C) < 3:
                continue
            uv = np.c_[(fx * C[:, 0] / C[:, 2] + cx) / cell, (fy * C[:, 1] / C[:, 2] + cy) / cell]
            if uv[:, 0].max() < 0 or uv[:, 0].min() > gw or uv[:, 1].max() < 0 or uv[:, 1].min() > gh:
                continue
            inq = _fill_poly(uv, gw, gh)
            if kept is not None and inq.any():
                if zb is None:
                    Ck = kept @ R.T + t
                    ok = Ck[:, 2] > 0.05
                    u = (fx * Ck[ok, 0] / Ck[ok, 2] + cx) / (cell * zcell)
                    v = (fy * Ck[ok, 1] / Ck[ok, 2] + cy) / (cell * zcell)
                    zw, zh = (gw + zcell - 1) // zcell, (gh + zcell - 1) // zcell
                    k2 = (u >= 0) & (u < zw) & (v >= 0) & (v < zh)
                    zc = np.full((zh, zw), np.inf)
                    np.minimum.at(zc, (v[k2].astype(int), u[k2].astype(int)), Ck[ok, 2][k2])
                    zc = ndimage.minimum_filter(zc, 3)
                    zb = np.repeat(np.repeat(zc, zcell, 0), zcell, 1)[:gh, :gw]
                nrm = np.cross(Cq[1] - Cq[0], Cq[3] - Cq[0])
                dpl = nrm @ Cq[0]
                ys, xs = np.nonzero(inq)
                r = np.c_[((xs + 0.5) * cell - cx) / fx, ((ys + 0.5) * cell - cy) / fy, np.ones(len(xs))]
                den = r @ nrm
                zq = np.where(np.abs(den) > 1e-9, dpl / np.where(np.abs(den) > 1e-9, den, 1), np.inf)
                vis = zq <= zb[ys, xs] + margin
                inq[:] = False
                inq[ys[vis], xs[vis]] = True
            mask |= inq
        if dilate and mask.any():
            mask = ndimage.binary_dilation(mask, iterations=dilate)
        full = np.repeat(np.repeat(np.where(mask, 0, 255).astype(np.uint8), cell, 0), cell, 1)[:H, :W]
        write_png_gray(out_dir / (Path(im.name).stem + ".png"), full)
        frac.append(float(mask.mean()))
    return {"images": len(frac), "masked_mean": round(float(np.mean(frac)) if frac else 0.0, 4),
            "masked_max": round(float(np.max(frac)) if frac else 0.0, 4)}
