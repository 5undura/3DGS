"""Training input preparation (12-16, docs/RELATED_WORK.md): data folder (images/ + sparse/0) -> a new folder the
trainer reads, with up to three changes. All off by default (train.exposure, train.sor, train.flat_seed; joint.exposure).

1. exposure  per image and color channel one gain, from SfM tracks: a 3D point seen in several images should have one
             color, so  log(pixel) = log(gain_i) + log(color_p)  is solved by least squares (linear light, pixels
             near black or white left out, one robust round dropping residuals > 3 MAD). Weak prior gain = 1 and,
             in name order, neighbour frames alike (video auto exposure drifts slowly). Gains are normalised so their
             mean log is 0 and clipped to [1/2, 2]. Images whose gains are all within 2 % keep a link to the original;
             the rest are written corrected (same name and format). LighthouseGS (WACV 2026) learns the same per-image
             affine color inside training and loses 2.2 dB without it; Brush has no such option, so it is done here.
             exposure_mode luma (default) keeps one gain per image (geometric mean of the channels): per-channel
             gains clipped at 1/2 tinted corridor12's white walls yellow (docs/RESULT_PREP.md). max_size writes the
             images at that longer side (joint: joint.width) and rescales cameras and 2D points to match.
2. sor       statistical outlier removal of SfM points (IndoorGS, CVPR 2025: K = 5 neighbours, mean distance
             > mean + 1.3 std -> removed). Points without a track (wall seeds) are never removed.
3. flat_seed wall seed points (points without a track, written by walls.seed into data_seed) start as flat, nearly
             opaque Gaussians in an init.ply that Brush reads instead of points3D (docs/BRUSH_INIT_CHECK.md): thin
             axis along the local normal (PCA of 8 neighbours), in-plane size = spacing, opacity flat_seed_opacity.
             The other points get what Brush would give them (half the mean distance to the 2 nearest, clipped to
             [1e-3, 0.1 x median extent], random rotation, opacity uniform 0.1 ~ 0.25 sigmoid), so only the seeds
             differ. Brush still prunes and grows them like any other splat (no per-group control).

The output folder carries prep.json (source, options, source model identity, results). It is rebuilt when any of
those change; a folder without prep.json is never deleted.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from ..colmap import model as cm

MARK = "prep.json"
TMP_MARK = ".prep_tmp"
VERSION = 2
GAIN_MIN, GAIN_MAX = 0.5, 2.0
KEEP_TOL = 0.02                 # |log gain| below this in every channel -> original image linked
SAMPLES = 300                   # observations used per image
PRIOR_W = 0.01                  # gain = 1 prior (weak: images with observations follow the data)
SMOOTH_W = 0.1                  # neighbour frames (name order) alike (for images with few observations)
DARK, BRIGHT = 6, 249           # 8-bit pixel range used


def model_identity(sparse: Path) -> dict:
    d, _ = cm.find_model(sparse)
    return {f.name: [f.stat().st_size, int(f.stat().st_mtime)] for f in sorted(d.iterdir()) if f.is_file()}


def _link(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _srgb_to_lin(v):
    v = np.asarray(v, float) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb8(x):
    x = np.clip(x, 0, 1)
    v = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(np.round(v * 255), 0, 255).astype(np.uint8)


def _read(path: Path, reduce: int = 2):
    import cv2
    # raw pixel order as COLMAP saw it: EXIF orientation ignored at every size (IMREAD_COLOR alone would rotate,
    # the reduced flags would not)
    flag = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4}[reduce]
    try:
        buf = np.fromfile(str(path), np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, flag | cv2.IMREAD_IGNORE_ORIENTATION) if buf.size else None


def _rmtree(path: Path) -> None:
    """rmtree that also removes read-only entries (Windows: hard links to read-only originals share the flag; only
    the link is removed)."""
    import stat

    import sys

    def again(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=again)
    else:
        shutil.rmtree(path, onerror=again)


# ---------------------------------------------------------------- 1. exposure
def _workers() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def _patches(path: Path, xy: np.ndarray, reduce: int):
    """3x3 mean 8-bit RGB at xy (full-resolution pixel coords) and a mask of patches inside [DARK, BRIGHT]."""
    img = _read(path, reduce)
    if img is None:
        return None
    h, w = img.shape[:2]
    xy = xy / reduce
    u = np.clip(np.round(xy[:, 0] - 0.5).astype(int), 1, w - 2)
    v = np.clip(np.round(xy[:, 1] - 0.5).astype(int), 1, h - 2)
    patch = np.zeros((len(xy), 3))
    ok = np.ones(len(xy), bool)
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            px = img[v + dv, u + du][:, ::-1].astype(float)          # BGR -> RGB
            ok &= (px.min(1) >= DARK) & (px.max(1) <= BRIGHT)
            patch += px
    return patch / 9.0, ok


def sample_observations(model: cm.Model, image_dir: Path, samples: int = SAMPLES, reduce: int = 2, seed: int = 0):
    """-> (image index (M,), point index (M,), linear RGB (M, 3), image names in name order). Points seen in >= 2
    images only; 3x3 mean at the observation; pixels with any channel near black or white dropped. Images are read
    in threads (cv2 decodes without the GIL)."""
    from concurrent.futures import ThreadPoolExecutor
    rng = np.random.default_rng(seed)
    multi = {pid for pid, p in model.points.items() if len(p.track) >= 2}
    ims = sorted(model.images.values(), key=lambda im: im.name)
    jobs = []
    for k, im in enumerate(ims):
        ok = np.array([int(q) in multi for q in im.pid], bool) if len(im.pid) else np.zeros(0, bool)
        sel = np.flatnonzero(ok)
        if not len(sel):
            continue
        if len(sel) > samples:
            sel = np.sort(rng.choice(sel, samples, replace=False))
        jobs.append((k, im, sel))
    with ThreadPoolExecutor(_workers()) as ex:
        res = list(ex.map(lambda j: _patches(image_dir / j[1].name, j[1].xy[j[2]], reduce), jobs))
    pidx: dict[int, int] = {}
    I, P, V = [], [], []
    for (k, im, sel), r in zip(jobs, res, strict=True):
        if r is None:
            continue
        patch, good = r
        for j in np.flatnonzero(good):
            I.append(k)
            P.append(pidx.setdefault(int(im.pid[sel[j]]), len(pidx)))
            V.append(_srgb_to_lin(patch[j]))
    return (np.array(I, np.int64), np.array(P, np.int64), np.array(V, float).reshape(-1, 3),
            [im.name for im in ims])


def solve_gains(I, P, V, n_images: int, prior_w: float = PRIOR_W, smooth_w: float = SMOOTH_W,
                cuts=None) -> np.ndarray:
    """log(V) = x_i + y_p  ->  gains exp(x) (n_images, 3): the image's brightness relative to the mean.
    Images without observations get gains from the neighbour/prior terms only."""
    from scipy.sparse import coo_matrix, vstack
    from scipy.sparse.linalg import lsqr
    n_pts = int(P.max()) + 1 if len(P) else 0
    m = len(I)
    out = np.zeros((n_images, 3))
    if m == 0:
        return np.ones((n_images, 3))
    rows = np.r_[np.arange(m), np.arange(m)]
    cols = np.r_[I, n_images + P]
    A_obs = coo_matrix((np.ones(2 * m), (rows, cols)), shape=(m, n_images + n_pts))
    A_pri = coo_matrix((np.full(n_images, prior_w), (np.arange(n_images), np.arange(n_images))),
                       shape=(n_images, n_images + n_pts))
    k = np.arange(n_images - 1)
    if cuts is not None:                     # no neighbour tie across these name-order boundaries (joint sections)
        k = k[~np.asarray(cuts, bool)]
    r = np.arange(len(k))                    # one row per kept neighbour pair
    A_sm = coo_matrix((np.r_[np.full(len(k), smooth_w), np.full(len(k), -smooth_w)], (np.r_[r, r], np.r_[k, k + 1])),
                      shape=(len(k), n_images + n_pts))
    for c in range(3):
        b_obs = np.log(np.maximum(V[:, c], 1e-4))
        keep = np.ones(m, bool)
        for _ in range(2):
            W = coo_matrix((keep.astype(float), (np.arange(m), np.arange(m))), shape=(m, m))
            A = vstack([W @ A_obs, A_pri, A_sm]).tocsr()
            b = np.r_[b_obs * keep, np.zeros(n_images + len(k))]
            x = lsqr(A, b, atol=1e-8, btol=1e-8, iter_lim=5000)[0]
            r = np.abs(x[I] + x[n_images + P] - b_obs)
            mad = np.median(r[keep]) + 1e-9
            keep = r <= max(3 * 1.4826 * mad, 0.05)          # 5 % floor: exact data has mad ~ 0
        out[:, c] = x[:n_images]
    seen = np.bincount(I, minlength=n_images) > 0
    out -= out[seen].mean(0) if seen.any() else 0.0
    return np.exp(out)


def apply_gain(img_bgr: np.ndarray, gain_rgb) -> np.ndarray:
    """8-bit BGR / gain in linear light, through a 256-entry table per channel (exact, no full-size float copy)."""
    lin = _srgb_to_lin(np.arange(256))
    out = np.empty_like(img_bgr)
    for c, g in zip((2, 1, 0), np.asarray(gain_rgb, float), strict=True):      # RGB gains -> BGR channels
        out[:, :, c] = _lin_to_srgb8(lin / g)[img_bgr[:, :, c]]
    return out


def _write_image(path: Path, img) -> None:
    import cv2
    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext if ext else ".png", img, params)
    if not ok:
        raise ValueError(f"could not encode {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def _emit(src: Path, dst: Path, gain, size) -> bool:
    """dst = src with gain (linear RGB divisor or None) and resized to size (w, h) or None; link when neither.
    -> True when written."""
    if gain is None and size is None:
        _link(src, dst)
        return False
    import cv2
    img = _read(src, 1)
    if img is None:
        raise ValueError(f"could not read {src}")
    if size is not None and (img.shape[1], img.shape[0]) != tuple(size):
        img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)
    if gain is not None:
        img = apply_gain(img, gain)
    _write_image(dst, img)
    return True


def _emit_all(jobs, log=lambda m: None) -> int:
    """jobs: [(src, dst, gain, size)] in threads -> number written."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(_workers()) as ex:
        return sum(ex.map(lambda j: _emit(*j), jobs))


def target_sizes(model: cm.Model, max_size: int | None) -> dict[int, tuple[int, int]]:
    """camera id -> (w, h) for cameras whose longer side is above max_size (aspect kept)."""
    out = {}
    if not max_size:
        return out
    for c in model.cameras.values():
        big = max(c.width, c.height)
        if big > max_size:
            s = max_size / big
            out[c.id] = (max(1, round(c.width * s)), max(1, round(c.height * s)))
    return out


# camera models whose first 3 params are f, cx, cy (others: fx, fy, cx, cy); distortion terms are unitless
_ONE_FOCAL = {0, 2, 3, 8, 9}


def rescale_model(model: cm.Model, sizes: dict[int, tuple[int, int]]) -> None:
    """Cameras in sizes get the new width/height and scaled focal/principal point; their images' 2D points scaled
    (COLMAP pixel corner at 0, so a plain scale is exact)."""
    for cid, (w, h) in sizes.items():
        c = model.cameras[cid]
        sx, sy = w / c.width, h / c.height
        p = np.array(c.params, float)
        if c.model in _ONE_FOCAL:
            p[0] *= sx
            p[1] *= sx
            p[2] *= sy
        else:
            p[0] *= sx
            p[1] *= sy
            p[2] *= sx
            p[3] *= sy
        c.params, c.width, c.height = p, w, h
        for im in model.images.values():
            if im.camera_id == cid and len(im.xy):
                im.xy = im.xy * np.array([sx, sy])


def exposure(model: cm.Model, src_images: Path, dst_images: Path, log=lambda m: None, mode: str = "luma",
             sizes: dict | None = None) -> dict:
    """mode luma: one gain per image (geometric mean of the channel gains; no color change). rgb: one per channel
    (also evens out white balance, but a clipped channel tints the image: corridor12 yellow walls, RESULT_PREP).
    sizes: camera id -> (w, h) to write at (rescale_model is the caller's job)."""
    sizes = sizes or {}
    I, P, V, names = sample_observations(model, src_images)
    cam_of = {im.name: im.camera_id for im in model.images.values()}
    if len(I) < 50:
        log(f"exposure: only {len(I)} usable observations -> images unchanged")
        _emit_all([(src_images / n, dst_images / n, None, sizes.get(cam_of[n])) for n in names])
        return {"applied": False, "observations": len(I)}
    pre = [re.match(r"^(.*?)f_\d+_\d+$", Path(n).stem) for n in names]
    pre = [m.group(1) if m else "" for m in pre]                # joint names c1_f_...: section prefix
    g = solve_gains(I, P, V, len(names), cuts=[a != b for a, b in zip(pre[:-1], pre[1:], strict=True)])
    if mode == "luma":
        g = np.repeat(np.exp(np.log(g).mean(1, keepdims=True)), 3, axis=1)
    raw = g.copy()
    g = np.clip(g, GAIN_MIN, GAIN_MAX)
    stops = np.log2(g.mean(1))
    jobs = []
    changed = 0
    for n, gi in zip(names, g, strict=True):
        keep = bool(np.all(np.abs(np.log(gi)) < KEEP_TOL))
        changed += not keep
        jobs.append((src_images / n, dst_images / n, None if keep else gi, sizes.get(cam_of[n])))
    _emit_all(jobs)
    rec = {"applied": True, "mode": mode, "observations": len(I), "points": int(P.max() + 1), "images": len(names),
           "corrected": changed, "clipped": int((raw != g).any(1).sum()),
           "stops": {"p5": round(float(np.percentile(stops, 5)), 3), "median": round(float(np.median(stops)), 3),
                     "p95": round(float(np.percentile(stops, 95)), 3)},
           "gains": {n: [round(float(v), 4) for v in gi] for n, gi in zip(names, g, strict=True)}}
    log(f"exposure ({mode}): {len(names)} images, {len(I):,} observations of {rec['points']:,} points; brightness "
        f"p5/median/p95 {rec['stops']['p5']:+.2f}/{rec['stops']['median']:+.2f}/{rec['stops']['p95']:+.2f} stops; "
        f"{changed} images corrected, {rec['clipped']} clipped to [{GAIN_MIN}, {GAIN_MAX}]")
    return rec


# ---------------------------------------------------------------- 2. sor
def sor_keep(xyz: np.ndarray, k: int = 5, beta: float = 1.3) -> np.ndarray:
    from scipy.spatial import cKDTree
    if len(xyz) <= k:
        return np.ones(len(xyz), bool)
    d, _ = cKDTree(xyz).query(xyz, k + 1)
    md = d[:, 1:].mean(1)
    return md <= md.mean() + beta * md.std()


def sor(model: cm.Model, k: int, beta: float, log=lambda m: None) -> tuple[cm.Model, dict]:
    ids = [pid for pid, p in model.points.items() if len(p.track)]
    xyz = np.array([model.points[i].xyz for i in ids]).reshape(-1, 3)
    keep = sor_keep(xyz, k, beta)
    drop = {ids[j] for j in np.flatnonzero(~keep)}
    pts = {pid: p for pid, p in model.points.items() if pid not in drop}
    for im in model.images.values():
        if len(im.pid):
            gone = np.isin(im.pid, np.fromiter(drop, np.int64, len(drop))) if drop else np.zeros(len(im.pid), bool)
            im.pid = np.where(gone, -1, im.pid)
    rec = {"k": k, "beta": beta, "tracked": len(ids), "removed": len(drop)}
    log(f"sor: {len(drop):,} of {len(ids):,} SfM points removed (K {k}, mean + {beta} std)")
    return cm.Model(model.cameras, model.images, pts, model.frames, model.rigs_bytes), rec


# ---------------------------------------------------------------- 3. flat seed
SH_C0 = 0.28209479177387814


def _brush_like_scale(xyz: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree
    lo, hi = np.percentile(xyz, [12.5, 87.5], axis=0)              # bounds_from_pos(0.75)
    median_size = float(np.median(hi - lo))
    d, _ = cKDTree(xyz).query(xyz, 3)
    s = np.clip(0.5 * d[:, 1:].mean(1), 1e-3, max(median_size * 0.1, 1e-3))
    return np.log(s)


def _normals(P: np.ndarray, k: int = 8) -> np.ndarray:
    from scipy.spatial import cKDTree
    _, nb = cKDTree(P).query(P, min(k, len(P)))
    Q = P[nb] - P[nb].mean(1, keepdims=True)
    _, _, vt = np.linalg.svd(Q, full_matrices=False)
    return vt[:, -1, :]


def _quat_from_normal(n: np.ndarray) -> np.ndarray:
    """Rotation whose local z axis is n (w, x, y, z)."""
    from ..plyio import mat_to_quat
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    a = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    x = np.cross(a, n)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(n, x)
    return mat_to_quat(np.stack([x, y, n], 2))


FLAT_THIN = 0.005      # m, seed thickness along the normal


def flat_seed_ply(model: cm.Model, path: Path, spacing: float, opacity: float, thin: float = FLAT_THIN,
                  seed: int = 0) -> dict:
    from .. import plyio
    rng = np.random.default_rng(seed)
    pts = list(model.points.values())
    xyz = np.array([p.xyz for p in pts], float).reshape(-1, 3)
    rgb = np.array([p.rgb for p in pts], float).reshape(-1, 3) / 255.0
    is_seed = np.array([len(p.track) == 0 for p in pts], bool)
    n = len(pts)
    if n < 4:
        raise ValueError(f"flat_seed: the model has {n} points (needs at least 4 for neighbour sizes)")
    ply = plyio.make(n, plyio.brush_names(0))
    d = ply.data
    d["x"], d["y"], d["z"] = xyz.T
    for c in range(3):
        d[f"f_dc_{c}"] = (rgb[:, c] - 0.5) / SH_C0
    sc = np.repeat(_brush_like_scale(xyz)[:, None], 3, 1)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    lo, hi = np.log(0.1 / 0.9), np.log(0.25 / 0.75)
    op = rng.uniform(lo, hi, n)
    if is_seed.sum() >= 3:
        S = xyz[is_seed]
        q[is_seed] = _quat_from_normal(_normals(S))
        sc[is_seed] = np.log([spacing, spacing, thin])
        op[is_seed] = np.log(opacity / (1 - opacity))
    for i in range(3):
        d[f"scale_{i}"] = sc[:, i]
    for i in range(4):
        d[f"rot_{i}"] = q[:, i]
    d["opacity"] = op
    plyio.write(path, ply)
    return {"points": n, "seeds": int(is_seed.sum()), "spacing": spacing, "thin": thin, "opacity": opacity}


# ---------------------------------------------------------------- folder
def summary(rec: dict) -> dict:
    """prep.json without per-image gains (for stats.json / joint.json)."""
    out = {"options": rec.get("options")}
    for k in ("exposure", "sor", "flat_seed"):
        if k in rec:
            out[k] = {a: b for a, b in rec[k].items() if a != "gains"}
    return out


def wanted(opts: dict) -> bool:
    return bool(opts.get("exposure") or opts.get("sor") or opts.get("flat_seed"))


def build(data_dir: Path, out_dir: Path, opts: dict, log=lambda m: None) -> dict:
    """data_dir (images/ + sparse/0) -> out_dir with the changes in opts:
    {"exposure": bool, "exposure_mode": "luma"|"rgb", "max_size": int|None, "sor": bool, "sor_k": int, "sor_beta": float, "flat_seed": bool, "seed_spacing": float,
     "flat_seed_opacity": float}. Reuses out_dir if prep.json matches. Returns prep.json content."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    ident = {"version": VERSION, "source": str(data_dir.resolve()), "options": opts,
             "source_model": model_identity(data_dir / "sparse" / "0")}
    if out_dir.exists():
        mark = out_dir / MARK
        if not mark.exists():
            raise FileExistsError(f"{out_dir} exists but has no {MARK}; check it by hand")
        old = json.loads(mark.read_text(encoding="utf-8"))
        if all(old.get(k) == v for k, v in ident.items()) and (out_dir / "sparse" / "0").exists():
            log(f"training input {out_dir.name} up to date (prep.json)")
            return old
        _rmtree(out_dir)
    tmp = out_dir.with_name(out_dir.name + "_tmp")
    if tmp.exists():
        if not (tmp / TMP_MARK).exists():
            raise FileExistsError(f"{tmp} exists but was not made by this step; check it by hand")
        _rmtree(tmp)
    (tmp / "images").mkdir(parents=True)
    (tmp / TMP_MARK).write_text("half-built training input (trainers/prep.py); safe to delete\n", encoding="utf-8")
    m = cm.read_model(data_dir / "sparse" / "0")
    rec = dict(ident)
    src_images = data_dir / "images"
    sizes = target_sizes(m, opts.get("max_size"))
    if opts.get("exposure"):
        rec["exposure"] = exposure(m, src_images, tmp / "images", log, opts.get("exposure_mode", "luma"), sizes)
    else:
        _emit_all([(src_images / im.name, tmp / "images" / im.name, None, sizes.get(im.camera_id))
                   for im in m.images.values()])
    if sizes:
        rescale_model(m, sizes)
        rec["resized"] = {str(k): list(v) for k, v in sizes.items()}
        log(f"images written at longer side {opts.get('max_size')} ({len(sizes)} cameras rescaled)")
    if opts.get("sor"):
        m, rec["sor"] = sor(m, int(opts.get("sor_k", 5)), float(opts.get("sor_beta", 1.3)), log)
    cm.write_model(m, tmp / "sparse" / "0")
    for f in data_dir.iterdir():                     # top-level files (init.ply from finetune etc.)
        if f.is_file() and f.name != MARK and not (opts.get("flat_seed") and f.suffix.lower() == ".ply"):
            _link(f, tmp / f.name)
    if opts.get("flat_seed"):
        rec["flat_seed"] = flat_seed_ply(m, tmp / "init.ply", float(opts.get("seed_spacing", 0.08)),
                                         float(opts.get("flat_seed_opacity", 0.9)),
                                         float(opts.get("seed_thin", FLAT_THIN)))
        log(f"flat_seed: {rec['flat_seed']['seeds']:,} wall seeds as flat Gaussians (opacity "
            f"{rec['flat_seed']['opacity']}) of {rec['flat_seed']['points']:,} points -> init.ply")
    (tmp / MARK).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    (tmp / TMP_MARK).unlink()
    tmp.rename(out_dir)
    return rec
