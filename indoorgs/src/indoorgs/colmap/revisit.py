"""Re-select revisit links (images of the same place captured again) + measure consistency. numpy + OpenCV + sqlite
only.

Corridor 1 real video (docs/RESULT_5070_CORRIDOR12.md 3-4): pair verification deleted all distant pairs of images
without a pass-1 reference pose (20,491 of 43,859 "no reference"), so the two visits were placed 15~20 cm apart
= doubled fire hydrant / evacuation map. PSNR and diagnose passed. Ported from a team member's script
experiments/real_corridor12/1_refine_poses.py:

  select   re-check distant pairs in db.db (more than seq_keep apart in name order) with the pass-2 model. If at least
           min_points matches have 3D points in both images, keep only pairs whose median 3D point distance <
           max_offset_m (= same place). Identical items posted elsewhere (evacuation maps, signs = look-alike places)
           are > 1 m apart and dropped (corridor 1: 9,040 dropped). With too few 3D points, keep only if the current
           pose's epipolar error < epi_keep_px. Drop if either image is not in the model
  measure  epipolar error (px) of kept "same place" pairs — large when doubled (corridor 1 before fix median 25~59 px,
  after 0.8~0.9 px)
           + 3D offset (m): 0 if the two visits are linked (same 3D point). If triangulated separately and offset, that
           distance = doubling size. An offset along the pair's baseline (walking along a corridor looking ahead) is
           invisible to epipolar error (synthetic revisit scene: 20 cm offset gave 0.5 px) -> check both
           (experiments/real_fixes/RESULTS_register.md)
  align_back  similarity-transform the corrected model back to original coords (6 rounds, dropping cameras that moved a
  lot)

Shared by register's revisit correction (refine_revisits) and diagnose's revisit consistency check.
"""
from __future__ import annotations

import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import model as cmodel
from .pair_verify import MAX_ID, camera_to_cv, transform_model

MIN_POINTS = 10          # matches with 3D points in both images needed to measure 3D offset
MIN_BASELINE = 0.03      # skip epipolar error if baseline is shorter than this (model units) (direction undetermined)


@dataclass
class PairData:
    names: dict[int, str]                    # image_id -> name
    order: dict[int, int]                    # image_id -> name-order index (= time order)
    kp: dict[int, np.ndarray]                # image_id -> undistorted normalized coords (N,2)
    pairs: dict[int, tuple[int, int, np.ndarray]] = field(default_factory=dict)   # pair_id -> (id1, id2, matches (M,2))


def seq_no(name: str) -> int | None:
    """Index in f_<index>_<source frame>.jpg (the #300-style number in reports)."""
    a = Path(name).name.split("_")
    try:
        return int(a[1])
    except (IndexError, ValueError):
        return None


def ro_uri(db_path) -> str:
    """Read-only SQLite URI for a path. Percent-encoded: a '#' or '%' in a folder name ('scan #2') otherwise cut the
    URI, so SQLite opened a new empty file next to the folder (review 14)."""
    from urllib.parse import quote
    return "file:" + quote(Path(db_path).resolve().as_posix(), safe="/:") + "?mode=ro"


def read_pairs(db_path: Path, cam: cmodel.Camera, min_inliers: int = 15, min_gap: int = 0,
               cameras: dict | None = None) -> PairData:
    """Pairs in DB two_view_geometries with >= min_inliers inliers and name-order gap > min_gap + keypoints of those
    images. cameras: {camera_id: Camera} of the model (photo folders with one camera per lens, P14-4); keypoints of an
    image whose DB camera_id is in it are undistorted with that camera, the rest with cam."""
    cv = {None: camera_to_cv(cam)}
    uri = ro_uri(db_path)
    with closing(sqlite3.connect(uri, uri=True)) as c:
        cam_of = dict(c.execute("SELECT image_id, camera_id FROM images"))
        names = dict(c.execute("SELECT image_id, name FROM images"))
        order = {i: k for k, (n, i) in enumerate(sorted((n, i) for i, n in names.items()))}
        pairs = {}
        for pid, r, d in c.execute("SELECT pair_id, rows, data FROM two_view_geometries WHERE rows >= ?",
                                   (min_inliers,)):
            b = pid % MAX_ID
            a = (pid - b) // MAX_ID
            if a not in order or b not in order or abs(order[a] - order[b]) <= min_gap:
                continue
            pairs[pid] = (a, b, np.frombuffer(d, np.uint32).reshape(r, 2).copy())
        need = {i for a, b, _ in pairs.values() for i in (a, b)}
        kp = {}
        for i, r, cc, d in c.execute("SELECT image_id, rows, cols, data FROM keypoints"):
            if i in need and r:
                x = np.frombuffer(d, np.float32).reshape(r, cc)[:, :2].astype(np.float64)
                cid = cam_of.get(i) if cameras and cam_of.get(i) in cameras else None
                if cid not in cv:
                    cv[cid] = camera_to_cv(cameras[cid])
                K, dist = cv[cid]
                kp[i] = cv2.undistortPoints(x.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    return PairData(names, order, kp, pairs)


def epipolar_px(A: cmodel.Image, B: cmodel.Image, xa: np.ndarray, xb: np.ndarray, focal: float,
                min_baseline: float = MIN_BASELINE) -> float:
    """Median distance (px, symmetric Sampson-like) between epipolar lines from the two poses and matches (normalized
    coords). nan if baseline is short."""
    Ra, Rb = A.R, B.R
    R = Rb @ Ra.T
    t = B.t - R @ A.t
    n = float(np.linalg.norm(t))
    if n < min_baseline or len(xa) == 0:
        return float("nan")
    t = t / n
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
    x1 = np.c_[xa, np.ones(len(xa))]
    x2 = np.c_[xb, np.ones(len(xb))]
    l2, l1 = x1 @ E.T, x2 @ E
    d = np.abs(np.sum(x2 * l2, 1)) / np.sqrt(l2[:, 0] ** 2 + l2[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2 + 1e-18)
    return float(np.median(d) * focal)


def _point_lookup(model: cmodel.Model):
    if not model.points:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    ids = np.fromiter(model.points.keys(), np.int64, len(model.points))
    xyz = np.array([p.xyz for p in model.points.values()], float)
    o = np.argsort(ids)
    return ids[o], xyz[o]


def offset_3d(model_pts, A: cmodel.Image, B: cmodel.Image, m: np.ndarray, min_points: int = MIN_POINTS) -> float | None:
    """Median distance (model units) between the 3D points where the same feature was placed on the two visits. None if
    too few matches have 3D points in both."""
    ids, xyz = model_pts
    if not len(ids) or len(A.pid) == 0 or len(B.pid) == 0:
        return None
    ok = (m[:, 0] < len(A.pid)) & (m[:, 1] < len(B.pid))
    m = m[ok]
    pa, pb = np.asarray(A.pid)[m[:, 0]], np.asarray(B.pid)[m[:, 1]]
    sel = (pa >= 0) & (pb >= 0)
    if sel.sum() < min_points:
        return None
    ia = np.clip(np.searchsorted(ids, pa[sel]), 0, len(ids) - 1)
    ib = np.clip(np.searchsorted(ids, pb[sel]), 0, len(ids) - 1)
    good = (ids[ia] == pa[sel]) & (ids[ib] == pb[sel])
    if good.sum() < min_points:
        return None
    return float(np.median(np.linalg.norm(xyz[ia[good]] - xyz[ib[good]], axis=1)))


def assess(model: cmodel.Model, pd: PairData, max_offset: float, min_points: int = MIN_POINTS,
           pids: list[int] | None = None) -> list[dict]:
    """Per pair {"pid", "a", "b", "off", "epi", "kind"}. kind: same (3D offset < max_offset = same place),
    lookalike (similar-looking other place), unknown (too few 3D points), missing (one side not in model). Model and DB
    image_ids must match."""
    by_id = model.images
    cam = next(iter(model.cameras.values()))
    K, _ = camera_to_cv(cam)
    f0 = float(K[0, 0])
    focal: dict = {}            # per camera (photo folders with one camera per lens, P14-4): px in that pair's own units

    def f_of(im) -> float:
        c = model.cameras.get(im.camera_id)
        if c is None:
            return f0
        if im.camera_id not in focal:
            focal[im.camera_id] = float(camera_to_cv(c)[0][0, 0])
        return focal[im.camera_id]
    pts = _point_lookup(model)
    out = []
    for pid in (pd.pairs if pids is None else pids):
        if pid not in pd.pairs:
            continue
        a, b, m = pd.pairs[pid]
        A, B = by_id.get(a), by_id.get(b)
        if A is None or B is None or A.name != pd.names[a] or B.name != pd.names[b]:
            out.append({"pid": pid, "a": a, "b": b, "off": None, "epi": float("nan"), "kind": "missing"})
            continue
        e = float("nan")
        if a in pd.kp and b in pd.kp:
            ok = (m[:, 0] < len(pd.kp[a])) & (m[:, 1] < len(pd.kp[b]))
            e = epipolar_px(A, B, pd.kp[a][m[ok, 0]], pd.kp[b][m[ok, 1]], (f_of(A) + f_of(B)) / 2)
        off = offset_3d(pts, A, B, m, min_points)
        kind = "unknown" if off is None else "same" if off < max_offset else "lookalike"
        out.append({"pid": pid, "a": a, "b": b, "off": off, "epi": e, "kind": kind})
    return out


def select(recs: list[dict], epi_keep_px: float) -> tuple[list[int], list[int], dict]:
    """assess result -> (pair_ids to delete, "same place" pair_ids for evaluation, stats). With too few 3D points,
    judged by epipolar error."""
    drop, same = [], []
    st = defaultdict(int)
    for r in recs:
        k = r["kind"]
        if k == "same":
            same.append(r["pid"])
            st["kept_same_place"] += 1
        elif k == "lookalike":
            drop.append(r["pid"])
            st["drop_lookalike"] += 1
        elif k == "missing":
            drop.append(r["pid"])
            st["drop_not_registered"] += 1
        elif not math.isnan(r["epi"]) and r["epi"] < epi_keep_px:
            st["kept_epipolar"] += 1
        else:
            drop.append(r["pid"])
            st["drop_unchecked"] += 1
    st = {"far_pairs": len(recs), **dict(st), "dropped": len(drop)}
    return drop, same, st


def summarize(recs: list[dict], warn_px: float = 5.0) -> dict:
    """Summary of epipolar error and 3D offset of same-place pairs."""
    e = np.array([r["epi"] for r in recs if r["kind"] == "same" and not math.isnan(r["epi"])], float)
    if not len(e):
        return {"pairs": 0}
    o = np.array([r["off"] for r in recs if r["kind"] == "same" and r.get("off") is not None], float)
    out = {"pairs": int(len(e)), "median_px": round(float(np.median(e)), 2),
           "p90_px": round(float(np.percentile(e, 90)), 2), "over_10px_frac": round(float(np.mean(e > 10)), 4),
           "over_warn_frac": round(float(np.mean(e > warn_px)), 4), "warn_px": warn_px}
    if len(o):
        out.update({"off_median_m": round(float(np.median(o)), 4), "off_p90_m": round(float(np.percentile(o, 90)), 4)})
    return out


def blocks(recs: list[dict], names: dict[int, str], block: int = 50, warn_px: float = 5.0, min_pairs: int = 3,
           top: int = 10, warn_m: float | None = None) -> list[dict]:
    """Group same-place pairs into image-number blocks of block images (e.g. #250s <-> #300s); return groups with median
    epipolar error > warn_px or median 3D offset > warn_m (largest first, up to top)."""
    g = defaultdict(list)
    for r in recs:
        if r["kind"] != "same" or math.isnan(r["epi"]):
            continue
        i, j = seq_no(names[r["a"]]), seq_no(names[r["b"]])
        if i is None or j is None:
            continue
        i, j = sorted((i, j))
        g[(i // block * block, j // block * block)].append((r["epi"], r.get("off") or 0.0))
    out = []
    for (a, b), v in g.items():
        if len(v) < min_pairs:
            continue
        me = float(np.median([x for x, _ in v]))
        mo = float(np.median([y for _, y in v]))
        if me > warn_px or (warn_m is not None and mo > warn_m):
            out.append({"a": f"#{a}~{a + block - 1}", "b": f"#{b}~{b + block - 1}", "pairs": len(v),
                        "median_px": round(me, 1), "off_median_m": round(mo, 3)})
    out.sort(key=lambda d: (-d["off_median_m"] if warn_m is not None else 0.0, -d["median_px"]))
    return out[:top]


def delete_pairs(db_path: Path, pids: list[int]) -> None:
    with closing(sqlite3.connect(str(db_path))) as c, c:
        c.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", [(int(p),) for p in pids])


def umeyama(X: np.ndarray, Y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Y ~= s R X + t (similarity, least squares)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / max(np.mean(np.sum(Xc ** 2, 1)), 1e-18))
    return s, R, my - s * R @ mx


def align_back(new: cmodel.Model, base: cmodel.Model, iters: int = 6, keep_pct: float = 60.0,
               min_keep: float = 0.1) -> tuple[cmodel.Model, dict]:
    """Bring new into base coords (similarity between same-name camera centers). iters rounds dropping cameras that
    moved a lot: next round uses only cameras with remaining difference <= max(keep_pct percentile, min_keep). Returns
    (transformed model, stats)."""
    bn = {im.name: im.center for im in base.images.values()}
    ims = [im for im in new.images.values() if im.name in bn]
    if len(ims) < 3:
        raise ValueError(f"only {len(ims)} images shared with the pre-correction model")
    X = np.array([im.center for im in ims])
    Y = np.array([bn[im.name] for im in ims])
    w = np.ones(len(X), bool)
    for _ in range(iters):
        s, R, t = umeyama(X[w], Y[w])
        r = np.linalg.norm(s * X @ R.T + t - Y, axis=1)
        w = r <= max(np.percentile(r, keep_pct), min_keep)
        if w.sum() < 3:
            w = np.argsort(r)[:3]
            w = np.isin(np.arange(len(r)), w)
    return transform_model(new, s, R, t), {
        "scale": round(s, 5), "common": len(ims), "moved_median": round(float(np.median(r)), 4),
        "moved_p95": round(float(np.percentile(r, 95)), 4), "moved_max": round(float(r.max()), 4)}
