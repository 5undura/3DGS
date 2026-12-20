"""LingBot depth -> model-space points, floor/ceiling planes (N2), seed points on white surfaces (N4).
numpy + cv2 (faster with scipy).

Flow (register.lingbot_depth, depth_step at the end of register):
1) Read depth (external_poses.read_lingbot_depth, float16 every k frames). Processing-size pixels -> original image
   coords (undo pad/crop) -> rays through the model camera (with distortion). LingBot depth is z depth (optical axis);
   its scale is the run's arbitrary unit.
2) Per-frame scale: median of (model z depth of registered (triangulated) points seen by the image / LingBot depth at
   that pixel) = s_f. With fewer than min_pts points: neighborhood (8 frames each side) external pose -> model scale
   x (median point/pose scale ratio); failing that, median s_f of neighboring frames, then the global median.
   Compared with the external pose -> model similarity scale (s_sim3): depth_pose_ratio = median s_f / s_sim3
   (1 means depth and pose translation share a scale); frame spread and per-chunk drift are recorded.
3) Point = R^T (s_f · z · ray) + C (model coords). Normal = cross product of depth-grid neighbor differences (toward
   camera). Depth edges, far points and low confidence are dropped.
   Confidence is cut by an in-frame percentile (conf_q) (LingBot conf = 1 + exp(x); absolute size unknown).
4) Floor/ceiling: RANSAC plane on points with vertical normals (within normal_vert_deg), tilt within max_tilt_deg.
   Up-facing normal = floor candidate, down-facing = ceiling candidate. Picks the best-supported plane (unlike
   scale_cue's "lowest peak", less fooled by mirror images in reflective floors).
   Pipe/beam undersides are also recorded as ceiling candidates. Per room (floor plan polygon) + whole section.
5) Seed points (seed_from_depth): for each fitted plane (planes.json fit/infer/fit_scaled) and depth floor/ceiling,
   depth points near it (±0.5 m) are binned into cells on the plane; only cells whose median signed distance is within
   plane_tol and seen by >= min_frames distinct frames are candidates (cell median position/color) -> only where the
   3D cell has fewer than min_sfm SfM/plane seeds. Cap = SfM points x max_frac.

Coordinates are register's final model coords (floor plan units, z up). Not real meters: if the plan size is
estimated, these are units before merge rescaling.
ceiling_height_model is a size cue independent of the hand-height assumption (merge scaling does not use it yet;
recorded only).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .colmap import external_poses as xp
from .fsutil import replace_retry
from .colmap import model as cmodel

DEPTH_POINTS = "depth_points.npz"     # in colmap/: depth points in model coords (used by walls depth_seed, coverage)
DEPTH_PLANES = "depth_planes.json"    # in colmap/: same content as register.json depth_planes


@dataclass
class DepthCfg:
    conf_q: float = 0.5           # keep only confidence at or above this in-frame quantile (0.5 = top half)
    px_step: int = 4              # one point every N depth pixels (512x288 / 4 = 9,216 points/frame)
    max_dist: float = 8.0         # drop points farther than this from the camera (model units; far depth is noisy)
    min_pts: int = 20             # minimum registered points for a frame scale
    max_points: int = 2_000_000   # total point cap (spread evenly over frames)
    normal_k: int = 3             # neighbor step for normals (depth pixels)
    edge_rel: float = 0.08        # neighbor depth diff / depth above this is treated as an edge and dropped
    normal_vert_deg: float = 20.0 # floor/ceiling candidates: normal within this angle of vertical
    plane_tol: float = 0.03       # RANSAC plane inlier distance (model units)
    max_tilt_deg: float = 5.0     # floor/ceiling plane tilt limit
    ransac_iters: int = 300
    ransac_points: int = 200_000  # point cap for RANSAC (random)
    scale_mode: str = "frame"     # frame (per frame, from registered points) | global (median frame scale, for comparison)


# ---------------------------------------------------------------- rays
def cam_normalized(cam: cmodel.Camera, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Original image coords (COLMAP pixel-corner convention) -> normalized coords (undistorted).
    PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV."""
    from .colmap.pair_verify import camera_to_cv
    K, dist = camera_to_cv(cam)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if not np.any(dist):
        return (x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1]
    k1, k2, p1, p2 = (float(v) for v in dist[:4])
    xd, yd = (x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1]
    xn, yn = xd.copy(), yd.copy()
    for _ in range(30):                                   # fixed-point iteration (COLMAP/OpenCV model; converges for wide 4K FOV)
        r2 = xn * xn + yn * yn
        rad = 1 + k1 * r2 + k2 * r2 * r2
        dx = 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
        dy = p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
        xn, yn = (xd - dx) / rad, (yd - dy) / rad
    return xn, yn


def _sample_nearest(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    out = np.zeros(len(ui), np.float32)
    out[ok] = img[vi[ok], ui[ok]]
    return out, ok


def _image_size(cam: cmodel.Camera, ds: xp.DepthSet) -> tuple[int, int]:
    return (int(cam.width), int(cam.height)) if cam.width else tuple(ds.image_wh)


def _resize(ds: xp.DepthSet) -> str:
    """How LingBot resized the images for this depth (2.0 cover resize, 1.0 width crop: external_poses.cover_crop)."""
    return (getattr(ds, "info", None) or {}).get("resize", xp.RESIZE_COVER)


# ---------------------------------------------------------------- scale
class PointTable:
    """3D point id -> xyz lookup as a sorted id array (np.searchsorted per frame, not a dict lookup per keypoint)."""

    def __init__(self, pts: dict):
        ids = np.fromiter(pts.keys(), np.int64, len(pts))
        o = np.argsort(ids, kind="stable")
        self.ids = ids[o]
        X = np.array([np.asarray(v, float) for v in pts.values()], float).reshape(-1, 3)
        self.xyz = X[o]

    def find(self, pid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(found mask, row in xyz for the found ones)"""
        pid = np.asarray(pid, np.int64)
        if not len(self.ids):
            return np.zeros(len(pid), bool), np.zeros(0, np.intp)
        pos = np.clip(np.searchsorted(self.ids, pid), 0, len(self.ids) - 1)
        ok = self.ids[pos] == pid
        return ok, pos[ok]


def frame_scale(im: cmodel.Image, cam: cmodel.Camera, depth: np.ndarray, conf: np.ndarray, conf_thr: float,
                pts: dict | PointTable, ds: xp.DepthSet) -> tuple[float | None, int, float | None]:
    """One frame: median of registered-point model z depth / LingBot depth. Returns (s_f, n points, relative MAD).
    pts: {point id: xyz} or a PointTable of it (build that once when calling per frame)."""
    if not isinstance(pts, PointTable):
        pts = PointTable(pts)
    sel = np.flatnonzero(im.pid >= 0) if len(im.pid) else np.zeros(0, int)
    found, rows = pts.find(np.asarray(im.pid)[sel])
    sel = sel[found]
    if len(sel) < 3:
        return None, len(sel), None
    X = pts.xyz[rows]
    xy = np.asarray(im.xy, float)[sel]
    z = (X @ im.R.T + np.asarray(im.t, float))[:, 2]
    u, v = xp.image_to_depth_px(xy[:, 0], xy[:, 1], _image_size(cam, ds), ds.input_wh, ds.depth_wh,
                                 _resize(ds))
    d, ok = _sample_nearest(depth, u, v)
    c, _ = _sample_nearest(conf, u, v)
    ok &= (d > 1e-6) & (c >= conf_thr) & (z > 0.05)
    if ok.sum() < 3:
        return None, int(ok.sum()), None
    r = z[ok] / d[ok]
    med = float(np.median(r))
    mad = float(1.4826 * np.median(np.abs(r / med - 1.0)))
    return med, int(ok.sum()), mad


def _fill_scales(order: list[str], s: dict[str, float | None], win: int = 5) -> tuple[dict[str, float], int]:
    """Frames with no scale (too few points): median of available values within win frames each side, else global median.
    Returns (filled dict, number filled)."""
    have = [s[n] for n in order if s.get(n)]
    glob = float(np.median(have)) if have else 1.0
    out, filled = {}, 0
    for i, n in enumerate(order):
        if s.get(n):
            out[n] = float(s[n])
            continue
        near = [s[m] for m in order[max(0, i - win):i + win + 1] if s.get(m)]
        out[n] = float(np.median(near)) if near else glob
        filled += 1
    return out, filled


def local_pose_scales(ep, model: cmodel.Model, names: list[str], win: int = 8, min_span: float = 0.3) -> dict[str, float]:
    """External pose -> model scale from the frame neighborhood only (win frames each side, all images): Umeyama scale of
    camera centers from both sources. LingBot depth scale is assumed equal to the pose translation scale at that time;
    used for frames with few registered points. Neighborhood motion
    smaller than min_span (model units) (stationary) -> None."""
    from .colmap.revisit import umeyama
    cen = {im.name: im.center for im in model.images.values()}
    order = [n for n in ep.names if n in ep.c2w and n in cen]
    pos = {n: i for i, n in enumerate(order)}
    A = np.array([ep.c2w[n][:3, 3] for n in order], float).reshape(-1, 3)
    B = np.array([cen[n] for n in order], float).reshape(-1, 3)
    out = {}
    for n in names:
        i = pos.get(n)
        if i is None:
            continue
        a, b = max(0, i - win), min(len(order), i + win + 1)
        if b - a < 4:
            continue
        Bw = B[a:b]
        if np.sqrt(((Bw - Bw.mean(0)) ** 2).sum(1).mean()) < min_span:
            continue
        sc, _, _ = umeyama(A[a:b], Bw)
        if np.isfinite(sc) and sc > 0:
            out[n] = float(sc)
    return out


def scale_report(order: list[str], s_f: dict, n_f: dict, mad_f: dict, s_sim3: float | None, chunks: int = 8) -> dict:
    vals = np.array([s_f[n] for n in order if s_f.get(n)], float)
    rep: dict = {"frames": len(order), "frames_with_scale": int(len(vals)), "sim3": _r(s_sim3, 6)}
    if not len(vals):
        rep["message"] = "no depth frames with registered points -> cannot measure scale"
        return rep
    med = float(np.median(vals))
    dev = vals / med - 1.0
    rep.update({"median": _r(med, 6), "frame_rel_mad": _r(float(1.4826 * np.median(np.abs(dev))), 4),
                "frames_off_5pct": int((np.abs(dev) > 0.05).sum()),
                "within_frame_mad_median": _r(float(np.median([mad_f[n] for n in order if mad_f.get(n) is not None])), 4),
                "points_median": int(np.median([n_f[n] for n in order if s_f.get(n)]))})
    if s_sim3:
        rep["depth_pose_ratio"] = _r(med / s_sim3, 4)
    seq = [s_f[n] for n in order if s_f.get(n)]
    parts = np.array_split(np.asarray(seq), min(chunks, max(1, len(seq) // 5)))
    ch = [float(np.median(p)) / med for p in parts if len(p)]
    rep["chunks_rel"] = [round(c, 4) for c in ch]
    rep["drift_rel"] = _r(max(ch) - min(ch), 4) if ch else None
    msg = f"frame scale spread {rep['frame_rel_mad'] * 100:.1f}%, frames >5% off {rep['frames_off_5pct']}/{len(vals)}"
    if s_sim3:
        msg += f", depth/pose scale ratio {rep['depth_pose_ratio']:.3f}"
    msg += f", chunk drift {rep['drift_rel'] * 100:.1f}%"
    rep["message"] = msg
    return rep


def _r(v, nd=4):
    return None if v is None else round(float(v), nd)


# ---------------------------------------------------------------- points
def _normals(P: np.ndarray, D: np.ndarray, k: int, edge_rel: float) -> tuple[np.ndarray, np.ndarray]:
    """Camera-space point grid P (h,w,3) -> normals (h,w,3, toward camera), usable mask (h,w).
    Border k cells and depth edges are unusable."""
    h, w = D.shape
    n = np.zeros_like(P)
    ok = np.zeros((h, w), bool)
    if h <= 2 * k or w <= 2 * k:
        return n, ok
    dx = P[k:-k, 2 * k:] - P[k:-k, :-2 * k]
    dy = P[2 * k:, k:-k] - P[:-2 * k, k:-k]
    c = np.cross(dx, dy)
    nn = np.linalg.norm(c, axis=2)
    dc = D[k:-k, k:-k]
    edge = (np.abs(D[k:-k, 2 * k:] - D[k:-k, :-2 * k]) > edge_rel * dc) | \
           (np.abs(D[2 * k:, k:-k] - D[:-2 * k, k:-k]) > edge_rel * dc)
    good = (nn > 1e-12) & ~edge & (D[k:-k, 2 * k:] > 0) & (D[k:-k, :-2 * k] > 0) & (D[2 * k:, k:-k] > 0) & \
        (D[:-2 * k, k:-k] > 0) & (dc > 0)
    c = c / np.maximum(nn, 1e-12)[..., None]
    flip = np.einsum("ijk,ijk->ij", c, P[k:-k, k:-k]) > 0         # toward camera (n · P < 0)
    c[flip] *= -1
    n[k:-k, k:-k] = c
    ok[k:-k, k:-k] = good
    return n, ok


def _smooth(D: np.ndarray, valid: np.ndarray, r: int = 2) -> np.ndarray:
    """Box average over valid pixels only (reduces normal noise)."""
    import cv2
    Dv = np.where(valid, D, 0).astype(np.float32)
    num = cv2.boxFilter(Dv, -1, (2 * r + 1, 2 * r + 1), normalize=False)
    den = cv2.boxFilter(valid.astype(np.float32), -1, (2 * r + 1, 2 * r + 1), normalize=False)
    return np.where(den > 0.5, num / np.maximum(den, 1e-6), 0).astype(np.float32)


def _read_rgb(path: Path, wh: tuple[int, int]):
    """Image (RGB) and ratio to original size. 4K is read at 1/2 (color only). (None, 1) if unreadable."""
    import cv2
    if not path.is_file():
        return None, 1.0
    flag = cv2.IMREAD_REDUCED_COLOR_2 if wh[0] >= 2000 else cv2.IMREAD_COLOR
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), flag)
    if img is None:
        return None, 1.0
    return img[..., ::-1], img.shape[1] / float(wh[0])


def build_depth_points(model: cmodel.Model, ds: xp.DepthSet, cfg: DepthCfg | None = None, ep=None,
                       frames_dir: Path | None = None, log=print, rng=0) -> tuple[dict, dict]:
    """Depth -> model-space points.
    Returns (points {xyz f32, nrm f16, conf f16, frame i32, rgb u8, names, cam_C, scale},
    scale_report). If ep (ExternalPoses) is given, compares with the external pose -> model similarity scale."""
    cfg = cfg or DepthCfg()
    gen = np.random.default_rng(rng)
    by_name = {im.name: im for im in model.images.values()}
    order = [n for n in ds.names if n in by_name]
    if not order:
        raise ValueError("no depth frame is a registered image in the model (check image names)")
    pts = PointTable({pid: p.xyz for pid, p in model.points.items()})
    # 1) frame scale
    thr, s_raw, n_f, mad_f = {}, {}, {}, {}
    di = {n: i for i, n in enumerate(ds.names)}
    for n in order:
        i = di[n]
        D = ds.depth[i].astype(np.float32)
        Cf = ds.conf[i].astype(np.float32)
        pos = Cf[D > 0]
        thr[n] = float(np.quantile(pos, cfg.conf_q)) if len(pos) else np.inf
        im = by_name[n]
        s, k, mad = frame_scale(im, model.cameras[im.camera_id], D, Cf, thr[n], pts, ds)
        s_raw[n] = s if (s and k >= cfg.min_pts) else None
        n_f[n], mad_f[n] = k, mad
    s_sim3 = None
    if ep is not None:
        try:
            from .colmap import pose_compare as pc
            s_sim3, _, _, _ = pc.align_sim3(pc.from_external(ep), pc.from_model(model))
        except Exception as e:  # noqa: BLE001
            log(f"note: could not compute external pose -> model similarity ({e})")
    rep = scale_report(order, s_raw, n_f, mad_f, s_sim3)
    # Frames with too few registered points: neighborhood pose scale x (median point/pose ratio) -> else neighbor frames
    s_fill = dict(s_raw)
    if ep is not None:
        sp = local_pose_scales(ep, model, order)
        both = [s_raw[n] / sp[n] for n in order if s_raw.get(n) and sp.get(n)]
        if sp:
            r = float(np.median(both)) if len(both) >= 3 else (rep.get("median", 0) / s_sim3 if s_sim3 else None)
            if r:
                for n in order:
                    if not s_raw.get(n) and sp.get(n):
                        s_fill[n] = r * sp[n]
            if len(both) >= 3:
                b = np.asarray(both)
                rep["pose_local_vs_points_rel_mad"] = _r(float(1.4826 * np.median(np.abs(b / np.median(b) - 1))), 4)
            rep["from_pose_local"] = int(sum(1 for n in order if not s_raw.get(n) and s_fill.get(n)))
    s_use, filled = _fill_scales(order, s_fill)
    if cfg.scale_mode == "global" and rep.get("median"):
        s_use = {n: float(rep["median"]) for n in order}
    if not any(s_raw.values()) and s_sim3:
        s_use = {n: float(s_sim3) for n in order}
        rep["fallback"] = "sim3"
    rep["filled_frames"] = filled
    # 2) points
    cam0 = model.cameras[by_name[order[0]].camera_id]
    wh = _image_size(cam0, ds)
    dw, dh = ds.depth_wh
    U, V = np.meshgrid(np.arange(dw, dtype=float), np.arange(dh, dtype=float))
    rays_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    per_frame = max(1000, cfg.max_points // max(1, len(order)))
    XS, NS, CS, FS, RGB, resid = [], [], [], [], [], []
    k = int(cfg.normal_k)
    st = int(max(1, cfg.px_step))
    sub = (slice(st // 2, None, st), slice(st // 2, None, st))
    cams = np.zeros((len(order), 3))
    for fi, n in enumerate(order):
        im = by_name[n]
        cam = model.cameras[im.camera_id]
        if im.camera_id not in rays_cache:
            x, y = xp.depth_to_image_px(U, V, _image_size(cam, ds), ds.input_wh, ds.depth_wh, _resize(ds))
            rays_cache[im.camera_id] = cam_normalized(cam, x, y)
        xn, yn = rays_cache[im.camera_id]
        i = di[n]
        D = ds.depth[i].astype(np.float32)
        Cf = ds.conf[i].astype(np.float32)
        valid = (D > 0) & np.isfinite(D) & (Cf >= thr[n])
        s = s_use[n]
        Ds = _smooth(D, D > 0) * s
        P = np.stack([xn * Ds, yn * Ds, Ds], -1)
        nrm, nok = _normals(P, Ds, k, cfg.edge_rel)
        Dm = D * s
        m = valid & nok & (Dm > 0.05) & (Dm * np.sqrt(1 + xn ** 2 + yn ** 2) <= cfg.max_dist)
        msub = np.zeros_like(m)
        msub[sub] = m[sub]
        idx = np.flatnonzero(msub.ravel())
        if len(idx) > per_frame:
            idx = np.sort(gen.choice(idx, per_frame, replace=False))
        if not len(idx):
            cams[fi] = im.center
            continue
        Pc = np.stack([xn.ravel()[idx] * Dm.ravel()[idx], yn.ravel()[idx] * Dm.ravel()[idx], Dm.ravel()[idx]], 1)
        R = im.R
        C = im.center
        cams[fi] = C
        XS.append((Pc @ R + C).astype(np.float32))                 # R^T Pc + C
        NS.append((nrm.reshape(-1, 3)[idx] @ R).astype(np.float16))
        CS.append((Cf.ravel()[idx] / max(thr[n], 1e-6)).astype(np.float16))
        FS.append(np.full(len(idx), fi, np.int32))
        rgb = np.full((len(idx), 3), 128, np.uint8)
        if frames_dir is not None:
            img, f = _read_rgb(Path(frames_dir) / n, wh)
            if img is not None:
                x, y = xp.depth_to_image_px(U.ravel()[idx], V.ravel()[idx], wh, ds.input_wh, ds.depth_wh,
                                                   _resize(ds))
                xi = np.clip((x * f).astype(int), 0, img.shape[1] - 1)
                yi = np.clip((y * f).astype(int), 0, img.shape[0] - 1)
                rgb = img[yi, xi].astype(np.uint8)
        RGB.append(rgb)
    if not XS:
        raise ValueError("no usable depth points (check confidence/distance thresholds)")
    out = {"xyz": np.concatenate(XS), "nrm": np.concatenate(NS), "conf": np.concatenate(CS),
           "frame": np.concatenate(FS), "rgb": np.concatenate(RGB), "names": order, "cam_C": cams,
           "scale": np.array([s_use[n] for n in order])}
    rep["points"] = int(len(out["xyz"]))
    return out, rep


def save_points(path: Path, dp: dict, meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "_tmp.npz")
    np.savez(tmp, xyz=dp["xyz"].astype(np.float32), nrm=dp["nrm"].astype(np.float16),
             conf=dp["conf"].astype(np.float16), frame=dp["frame"].astype(np.int32), rgb=dp["rgb"].astype(np.uint8),
             names=np.array(dp["names"]), cam_C=np.asarray(dp["cam_C"], float), scale=np.asarray(dp["scale"], float),
             meta=np.array(json.dumps(meta or {}, ensure_ascii=False)))
    replace_retry(tmp, path)
    return path


def load_points(path: Path) -> dict:
    with np.load(Path(path), allow_pickle=False) as z:
        d = {k: np.asarray(z[k]) for k in ("xyz", "nrm", "conf", "frame", "rgb", "cam_C", "scale")}
        d["names"] = [str(v) for v in z["names"]]
        d["meta"] = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return d


# ---------------------------------------------------------------- floor / ceiling
def ransac_plane(P: np.ndarray, tol: float, max_tilt_deg: float, iters: int, rng,
                 up=np.array([0.0, 0.0, 1.0])) -> tuple[np.ndarray, float, np.ndarray] | None:
    """Near-horizontal plane RANSAC + least-squares refinement. Returns (n (up), d (n·x = d), inlier mask) or None."""
    if len(P) < 30:
        return None
    cmax = math.cos(math.radians(max_tilt_deg))
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if n @ up < 0:
            n = -n
        if n @ up < cmax:
            continue
        inl = np.abs(P @ n - n @ a) <= tol
        cnt = int(inl.sum())
        if cnt > best_n:
            best, best_n = (n, float(n @ a)), cnt
    if best is None:
        return None
    n, d = best
    for _ in range(3):                                   # least-squares refinement (re-pick inliers)
        inl = np.abs(P @ n - d) <= tol
        if inl.sum() < 3:
            break
        Q = P[inl]
        mu = Q.mean(0)
        _, _, Vt = np.linalg.svd(Q - mu, full_matrices=False)
        n2 = Vt[-1]
        if n2 @ up < 0:
            n2 = -n2
        if n2 @ up < cmax:
            break
        n, d = n2, float(n2 @ mu)
    inl = np.abs(P @ n - d) <= tol
    return n, d, inl


def plane_z(n: np.ndarray, d: float, xy: np.ndarray) -> np.ndarray:
    """z on plane n·x = d (from xy)."""
    xy = np.atleast_2d(xy)
    return (d - n[0] * xy[:, 0] - n[1] * xy[:, 1]) / n[2]


def fit_horizontal(xyz: np.ndarray, nrm: np.ndarray, ref_xy: np.ndarray, cfg: DepthCfg, kind: str, rng,
                   n_cand: int = 3) -> dict:
    """kind floor: up-facing normals, ceiling: down-facing. Best-supported plane + candidates
    (rerun after removing inliers of the ones found earlier)."""
    c = math.cos(math.radians(cfg.normal_vert_deg))
    nz = nrm[:, 2].astype(np.float32)
    m = nz >= c if kind == "floor" else nz <= -c
    P = xyz[m].astype(float)
    out: dict = {"ok": False, "n_candidates_points": int(len(P))}
    if len(P) > cfg.ransac_points:
        P = P[rng.choice(len(P), cfg.ransac_points, replace=False)]
    cands = []
    rest = P
    for _ in range(n_cand):
        r = ransac_plane(rest, cfg.plane_tol, cfg.max_tilt_deg, cfg.ransac_iters, rng)
        if r is None:
            break
        n, d, inl = r
        cnt = int(inl.sum())
        if cands and cnt < 0.1 * cands[0]["n"]:
            break
        z_ref = float(np.median(plane_z(n, d, ref_xy)))
        rms = float(np.sqrt(np.mean((rest[inl] @ n - d) ** 2)))
        cands.append({"z": z_ref, "n": cnt, "frac": cnt / max(len(P), 1), "tilt_deg": math.degrees(math.acos(min(1.0, n[2]))),
                      "rms": rms, "normal": n, "d": d})
        rest = rest[~inl]
        if len(rest) < 30:
            break
    if not cands:
        out["reason"] = "no plane found among vertical-normal points"
        return out
    best = max(cands, key=lambda q: q["n"])
    out.update({"ok": True, "z": round(best["z"], 4), "n_inliers": best["n"], "frac": round(best["frac"], 3),
                "tilt_deg": round(best["tilt_deg"], 2), "rms": round(best["rms"], 4),
                "normal": [round(float(v), 5) for v in best["normal"]], "d": round(best["d"], 5),
                "candidates": [{"z": round(q["z"], 4), "frac": round(q["frac"], 3), "tilt_deg": round(q["tilt_deg"], 2)}
                               for q in sorted(cands, key=lambda q: q["z"])]})
    return out


def _group_planes(xyz, nrm, cams, frame, cfg: DepthCfg, rng) -> dict:
    ref = cams[:, :2] if len(cams) else xyz[:1, :2]
    fl = fit_horizontal(xyz, nrm, ref, cfg, "floor", rng)
    ce = fit_horizontal(xyz, nrm, ref, cfg, "ceiling", rng)
    g: dict = {"points": int(len(xyz)), "cameras": int(len(cams)), "floor": fl, "ceiling": ce}
    if fl.get("ok"):
        n, d = np.asarray(fl["normal"]), fl["d"]
        h = cams[:, 2] - plane_z(n, d, cams[:, :2]) if len(cams) else np.zeros(0)
        g["floor_z"] = fl["z"]
        if len(h):
            parts = [p for p in np.array_split(h, min(6, max(1, len(h) // 10))) if len(p)]
            g["camera_height"] = round(float(np.median(h)), 4)
            g["camera_height_p10_p90"] = [round(float(np.percentile(h, 10)), 4), round(float(np.percentile(h, 90)), 4)]
            g["camera_height_chunks"] = [round(float(np.median(p)), 4) for p in parts]
    if ce.get("ok"):
        g["ceiling_z"] = ce["z"]
    if fl.get("ok") and ce.get("ok"):
        g["ceiling_height"] = round(ce["z"] - fl["z"], 4)
    return g


def depth_planes(dp: dict, cfg: DepthCfg | None = None, plan=None, rooms: list[str] | None = None, rng=0) -> dict:
    """Depth points -> floor/ceiling (whole section + per room).
    With plan (schemas.Plan) and rooms, uses the points/cameras inside each room polygon separately."""
    cfg = cfg or DepthCfg()
    gen = np.random.default_rng(rng)
    xyz, nrm, frame = dp["xyz"], dp["nrm"], dp["frame"]
    cams = np.asarray(dp["cam_C"], float)
    rec: dict = {"section": _group_planes(xyz, nrm, cams, frame, cfg, gen), "rooms": {}}
    if plan is not None:
        from .walls.planes import in_polygon
        for r in plan.rooms:
            if rooms is not None and r.id not in rooms:
                continue
            pm = in_polygon(xyz[:, 0], xyz[:, 1], r.floor)
            cm_ = in_polygon(cams[:, 0], cams[:, 1], r.floor) if len(cams) else np.zeros(0, bool)
            if pm.sum() < 200 or cm_.sum() < 3:
                continue
            rec["rooms"][r.id] = _group_planes(xyz[pm], nrm[pm], cams[cm_], frame[pm], cfg, gen)
    s = rec["section"]
    rec.update({"floor_z_model": s.get("floor_z"), "ceiling_z_model": s.get("ceiling_z"),
                "ceiling_height_model": s.get("ceiling_height"), "camera_height_model": s.get("camera_height")})
    return rec


# ---------------------------------------------------------------- seed points (N4)
def _key1(k: np.ndarray, base: np.ndarray) -> np.ndarray:
    return (k[:, 0] * base[1] + k[:, 1]) * base[2] + k[:, 2]


def _horizontal_planes(horizontal: list[dict], xyz: np.ndarray) -> list:
    """{"kind", "z", "polygon"} -> walls.planes.Plane (rectangle covering the point extent if no polygon)."""
    from .walls.planes import CEILING, FLOOR, Plane
    out = []
    lo = xyz[:, :2].min(0) - 1 if len(xyz) else np.zeros(2)
    hi = xyz[:, :2].max(0) + 1 if len(xyz) else np.ones(2)
    for k, h in enumerate(horizontal or []):
        z = float(h["z"])
        poly = [tuple(map(float, q)) for q in h["polygon"]] if h.get("polygon") else None
        a, b = (np.min(poly, 0), np.max(poly, 0)) if poly else (lo, hi)
        fl = h["kind"] == "floor"
        n = np.array([0.0, 0.0, 1.0 if fl else -1.0])
        out.append(Plane(f"depth:{h['kind']}{k}", FLOOR if fl else CEILING, "depth", n, float(n[2] * z),
                         np.array([a[0], a[1], z]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                         (float(b[0] - a[0]), float(b[1] - a[1])), [], poly))
    return out


def seed_from_depth(dp: dict, planes: list, sfm_xyz: np.ndarray, extra_xyz: np.ndarray | None = None, *,
                    horizontal: list[dict] | None = None, cell: float = 0.10, min_sfm: int = 2,
                    max_frac: float = 0.2, plane_tol: float = 0.04, min_frames: int = 2, normal_deg: float = 30.0,
                    zone: float = 0.5, min_cell_points: int = 5, max_dist: float = 4.0, names: set[str] | None = None,
                    rng=0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Depth points -> seed points. For each plane
    (planes: walls.planes.Plane, horizontal: [{"kind", "z", "polygon"}] = depth floor/ceiling):
      bin depth points in the plane zone (|signed dist| < zone, inside the plane extent, normal within normal_deg)
      into cells on the plane -> candidate if the cell has >= min_cell_points depth points, median signed distance
      within plane_tol, and >= min_frames distinct frames (cell median position/color).
      (The median is over the whole zone before filtering, so a wrong plane (e.g. 15 cm off) does not end up keeping
      only the noise points that happen to fall within tol)
    -> only where the candidate's 3D cell has fewer than min_sfm SfM (+extra = plane seeds) -> cap SfM points x max_frac
    (cells with more frames / higher confidence first). Depth points beyond max_dist from the camera are not used
    (depth error grows with distance: 1-3% x 5 m = 5-15 cm).
    With names, only those frames' depth (images kept in data_clean). Returns (xyz, rgb, info)."""
    gen = np.random.default_rng(rng)
    xyz = np.asarray(dp["xyz"], float)
    nrm = np.asarray(dp["nrm"], np.float32)
    frame = np.asarray(dp["frame"])
    rgb_all = np.asarray(dp["rgb"])
    conf_all = np.asarray(dp["conf"], np.float32)
    info: dict = {"depth_points": int(len(xyz)), "cell": cell, "min_sfm": min_sfm, "plane_tol": plane_tol,
                  "min_frames": min_frames, "max_frac": max_frac}
    keep = np.ones(len(xyz), bool)
    if names is not None:
        okf = np.array([n in names for n in dp["names"]], bool)
        if len(okf):
            keep &= okf[frame]
    camc = np.asarray(dp.get("cam_C", np.zeros((0, 3))), float)
    if max_dist and len(camc) and len(camc) > int(frame.max(initial=-1)):
        far = np.linalg.norm(xyz - camc[frame], axis=1) > max_dist
        info["too_far"] = int((keep & far).sum())
        keep &= ~far
    cosn = math.cos(math.radians(normal_deg))
    allp = list(planes) + _horizontal_planes(horizontal, xyz)
    cand_x, cand_c, cand_s = [], [], []
    used = np.zeros(len(xyz), bool)
    cells_ok = cells_off = cells_few = 0
    for p in allp:
        sd = p.signed_dist(xyz)
        j = np.flatnonzero(keep & (np.abs(sd) < zone))
        if not len(j):
            continue
        uv = p.uv(xyz[j])
        ins = p.contains_uv(uv, margin=0.05) & (np.abs(nrm[j] @ p.n) >= cosn)
        j, uv = j[ins], uv[ins]
        if not len(j):
            continue
        used[j] = True
        key = np.floor(uv / cell).astype(np.int64)
        key1 = (key[:, 0] - key[:, 0].min()) * (key[:, 1].max() - key[:, 1].min() + 1) + (key[:, 1] - key[:, 1].min())
        order = np.argsort(key1, kind="stable")
        ks = key1[order]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        ends = np.r_[starts[1:], len(ks)]
        for a, b in zip(starts, ends):
            ii = j[order[a:b]]
            if len(ii) < min_cell_points:
                cells_few += 1
                continue
            msd = float(np.median(sd[ii]))
            if abs(msd) > plane_tol:
                cells_off += 1
                continue
            good = ii[np.abs(sd[ii]) <= plane_tol]
            nf = len(np.unique(frame[good])) if len(good) else 0
            if nf < min_frames:
                cells_few += 1
                continue
            cells_ok += 1
            cand_x.append(np.median(xyz[good], axis=0))
            cand_c.append(np.median(rgb_all[good].astype(float), axis=0))
            cand_s.append(nf + float(np.median(conf_all[good])))
    info.update(planes_checked=len(allp), near_plane_points=int(used.sum()),
                not_near_any_plane=int((keep & ~used).sum()), cells_on_plane=cells_ok, cells_off_plane=cells_off,
                cells_few_frames=cells_few)
    if not cand_x:
        info.update(n_added=0, cap=int(max_frac * len(sfm_xyz)), reason="no depth cells match a plane")
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8), info
    X = np.array(cand_x, float)
    Cc = np.array(cand_c, float)
    S = np.array(cand_s, float)
    # 3D cells: SfM/plane seed counts; one candidate per cell (where two planes overlap at corners)
    occ = [np.asarray(sfm_xyz, float).reshape(-1, 3)]
    if extra_xyz is not None and len(extra_xyz):
        occ.append(np.asarray(extra_xyz, float).reshape(-1, 3))
    O = np.concatenate(occ)
    lo = np.floor(np.minimum(X.min(0), O.min(0)) / cell) - 1 if len(O) else np.floor(X.min(0) / cell) - 1
    kx = (np.floor(X / cell) - lo).astype(np.int64)
    ko = (np.floor(O / cell) - lo).astype(np.int64) if len(O) else np.zeros((0, 3), np.int64)
    base = np.maximum(kx.max(0), ko.max(0) if len(ko) else 0) + 2
    kx1 = _key1(kx, base)
    uo, co = np.unique(_key1(ko, base), return_counts=True) if len(ko) else (np.zeros(0, np.int64), np.zeros(0, int))
    pos = np.searchsorted(uo, kx1)
    hit = (pos < len(uo)) & (uo[np.minimum(pos, max(len(uo) - 1, 0))] == kx1) if len(uo) else np.zeros(len(kx1), bool)
    occ_n = np.zeros(len(kx1), np.int64)
    occ_n[hit] = co[pos[hit]]
    sparse = occ_n < min_sfm
    info["cells_dense_skipped"] = int((~sparse).sum())
    X, Cc, S, kx1 = X[sparse], Cc[sparse], S[sparse], kx1[sparse]
    _, first = np.unique(kx1, return_index=True)
    first.sort()
    X, Cc, S = X[first], Cc[first], S[first]
    cap = int(max_frac * len(sfm_xyz))
    if len(X) > cap:
        idx = np.argsort(-S + gen.uniform(0, 1e-3, len(S)))[:cap]
        idx.sort()
        info["capped_away"] = int(len(X) - cap)
        X, Cc = X[idx], Cc[idx]
    info["cap"] = cap
    info["n_added"] = int(len(X))
    return X, np.clip(np.round(Cc), 0, 255).astype(np.uint8), info


# ---------------------------------------------------------------- whole section at once (register depth_step, scripts)
def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def scale_cue_compare(rec: dict, scale_cue: dict | None) -> dict | None:
    """Compare SfM floor peak (register.json scale_cue) with depth floor/ceiling (meaningful only in same model coords)."""
    if not scale_cue or not scale_cue.get("ok"):
        return None
    out = {}
    if rec.get("floor_z_model") is not None and scale_cue.get("floor_z") is not None:
        fz = float(scale_cue["floor_z"]) + float(scale_cue.get("z_shift_m") or 0.0)
        out["floor_z_diff"] = round(rec["floor_z_model"] - fz, 4)
    if rec.get("camera_height_model") and scale_cue.get("cam_height"):
        out["camera_height_ratio"] = round(rec["camera_height_model"] / float(scale_cue["cam_height"]), 4)
    if rec.get("ceiling_height_model") and scale_cue.get("room_height"):
        out["ceiling_height_ratio"] = round(rec["ceiling_height_model"] / float(scale_cue["room_height"]), 4)
    return out or None


def section_depth_cues(model: cmodel.Model, ds: xp.DepthSet, *, ep=None, frames_dir: Path | None = None,
                       cfg: DepthCfg | None = None, plan=None, log=print) -> tuple[dict, dict]:
    """Depth -> (depth_planes record, depth points). With plan, per room containing cameras."""
    import time
    t0 = time.time()
    cfg = cfg or DepthCfg()
    dp, srep = build_depth_points(model, ds, cfg, ep=ep, frames_dir=frames_dir, log=log)
    rooms = None
    if plan is not None:
        from .walls.planes import rooms_for_cameras
        rooms = rooms_for_cameras(plan, dp["cam_C"])
    rec = depth_planes(dp, cfg, plan=plan, rooms=rooms)
    rec = {"ok": rec.get("floor_z_model") is not None, **rec, "scale": srep,
           "frames": len(dp["names"]), "stride": int(ds.info.get("stride", 1)), "points": int(len(dp["xyz"])),
           "settings": {k: getattr(cfg, k) for k in ("conf_q", "px_step", "max_dist", "plane_tol", "max_tilt_deg",
                                                    "normal_vert_deg")},
           "units": "model", "seconds": round(time.time() - t0, 1),
           "note": "model coord units (floor plan coords). ceiling_height_model is a size cue independent of "
                    "hand height, not used by merge scaling yet"}
    return _jsonable(rec), dp
