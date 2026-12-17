"""Merge seam image alignment (merge.seam_image_align, 12-04). Finds the B -> A similarity of two sections from images.

Why: placing each section separately from the floor plan (evacuation map) + wall lines leaves 10-20 cm / 1-2 deg at
the seam (corridor width 3.2 vs 2 m, plan_align scale x1.12), and the trajectory split cuts right at the seam, so the
step shows (5090 pass 2 corridors 1+2: "seam joined oddly"). The old Unity merge (place.py + hand matrices) kept the
overlap, so it showed less. Here B is attached directly to A's model coordinates using the overlapping images.

Steps (section outputs are read only; temp work in merged/seam_work/<B>__<A>/):
1 select    Images whose camera centers, placed by the start placement (floor plan, layout.json, manual position),
            are within horizontal dist of the other section's cameras (if too few: near plan doors where both
            sections have cameras within dist). One per 25 cm x 8-heading cell, up to max_images per section.
2 features  Copy to seam_work/.../img_a, img_b (hard links first), then feature_extractor once per section
            (--ImageReader.single_camera 1, so one folder per model camera -> one DB camera each). Camera values are
            set from each section model via sqlite, with prior_focal_length 1 (so image_registrator does not
            re-estimate focal length).
            Section db.db features are not used: they are in pre-undistortion frame coordinates and do not match
            the training-coordinate model (PINHOLE in data/). Only dozens of images, so re-extraction is quick.
3 pairs     A x B (per B image, the 15 nearest A images within horizontal dist + 1 m and ~107 deg heading)
            + A x A, B x B (8 within 2 m and 60 deg)
4 fix A     Point-less model (init) with A images at A model poses -> point_triangulator (--refine_intrinsics 0,
            Mapper.ba_refine_* 0) -> image_registrator attaches B images in A coordinates (A poses unchanged).
            point_triangulator adds points incl. attached B, then image_registrator again, up to REG_ROUNDS
            (when B images see little of what A saw: with one round, 7 of 33 in the synthetic test).
5 adjust    bundle_adjuster (focal, distortion, principal point fixed) -> point_triangulator -> bundle_adjuster
            (BA_ROUNDS) = seam model J. Single-image poses (PnP) lock onto far points A saw in only a few images
            and are off by 10-20 cm / 2-4 deg (synthetic) -> use poses after adjustment. Recorded as direct for reference.
6 fit       T_A = (A images in J -> original A model poses), T_B = (B images in J -> original B model poses), fitted
            separately, S = T_A T_B^-1 (absorbs small A drift from adjustment). fit_sim3: rotation = mean near the
            medoid of per-image R R'^T (roll is determined even in a straight corridor), then scale and shift by least
            squares with that rotation; drop outliers beyond POS_TOL / ROT_TOL and refit. Used only if B inliers
            >= min_images, inlier ratio >= 0.5, residual RMS on both sides <= max_resid, spread (std) >= MIN_SPREAD.
            Rejected if it differs from the start placement at the seam by more than max_change m / MAX_CHANGE_DEG deg
            / scale ratio MAX_SCALE_RATIO (guards against wrong attachment in symmetric corridors).
            Synthetic (RESULTS_seam_image.md): median seam error ~2 cm (independent of start placement; ~1% scale
            error remains).
Result S (4x4) = B model coordinates -> A model coordinates. merge uses M_B = M_A S (instead of B's floor plan
transform and wall line alignment).
Same input (both models' images.bin, selected images, settings) -> result.json is reused (re-running merge for a
manual position does not re-run COLMAP).
COLMAP option names: only those stages/register.py already uses.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import database, model as cmodel, runner

SEAM_DIR = "seam_work"
VIEW_CELL = 0.25           # selection cell (m) x 8 headings
PAIR_K_AB = 15
PAIR_K_AA = 8
PAIR_AA_DIST = 2.0
POS_TOL = 0.10             # inlier position tolerance (m)
ROT_TOL = 2.0              # inlier rotation tolerance (deg)
MIN_SPREAD = 0.5           # below this inlier camera spread (std from center, m) the scale is not trusted
MIN_POINTS = 50            # fail if A has fewer triangulated points
MAX_CHANGE_DEG = 20.0      # max rotation change from the start placement (deg)
MAX_SCALE_RATIO = 1.4      # max scale ratio vs the start placement
BA_ROUNDS = 2              # bundle_adjuster rounds (point_triangulator re-run in between)
REG_ROUNDS = 3             # image_registrator rounds (point_triangulator in between, incl. attached B)
TIMEOUT = 3600             # per COLMAP command (s)
VERSION = 4   # 4: one DB camera per model camera (12-07)


@dataclass
class Source:
    """One section: training-coordinate model (data_clean, else data) and its image folder."""
    name: str
    model_dir: Path
    image_dir: Path


@dataclass
class Opts:
    dist: float = 3.0              # seam images: horizontal distance to the other section's cameras (m, start placement)
    max_images: int = 40           # max seam images per section
    min_images: int = 6            # min inliers among attached B images
    max_resid: float = 0.05        # max inlier position residual RMS (m)
    max_change: float = 3.0        # max seam position change from the start placement (m)
    # "near": seam images from the start placement (floor plan). "ends": no start placement (colmap/auto_place.py):
    # images sampled with extra weight at both ends of each video, all A x B pairs, no start-placement checks
    select: str = "near"
    min_spread: float = MIN_SPREAD # min inlier camera spread (m); lower for "ends" (overlap is only a few metres)


def section_source(name: str, paths) -> Source | None:
    for root in (paths.data_clean, paths.data):
        try:
            d, _ = cmodel.find_model(root / "sparse" / "0")
        except FileNotFoundError:
            continue
        return Source(name, d, root / "images")
    return None


# ---------------------------------------------------------------- selection, pairs
def _apply(M, X):
    M = np.asarray(M, float)
    return X @ M[:3, :3].T + M[:3, 3]


def _scale(M) -> float:
    return float(np.cbrt(abs(np.linalg.det(np.asarray(M, float)[:3, :3]))))


def cam_table(m: cmodel.Model) -> tuple[list[str], np.ndarray, np.ndarray, list[int]]:
    """(names, R_wc (N,3,3), centers (N,3), camera ids) in name order."""
    ims = sorted(m.images.values(), key=lambda im: im.name)
    Rw = np.array([im.R.T for im in ims]).reshape(-1, 3, 3)
    C = np.array([im.center for im in ims]).reshape(-1, 3)
    return [im.name for im in ims], Rw, C, [im.camera_id for im in ims]


def thin(C: np.ndarray, F: np.ndarray, d: np.ndarray, idx: np.ndarray, max_n: int, cell: float = VIEW_CELL) -> np.ndarray:
    """From idx, one per horizontal cell x 8 headings (closest to the other section);
    if still over max_n, spread evenly in video (name) order."""
    if not len(idx):
        return idx
    order = idx[np.argsort(d[idx], kind="stable")]
    ang = np.floor((np.degrees(np.arctan2(F[order, 1], F[order, 0])) % 360) / 45).astype(int)
    key = np.c_[np.floor(C[order, :2] / cell).astype(int), ang]
    _, first = np.unique(key, axis=0, return_index=True)
    keep = np.sort(order[first])
    if len(keep) > max_n:
        keep = keep[np.round(np.linspace(0, len(keep) - 1, max_n)).astype(int)]
    return keep


def pick_seam(CA: np.ndarray, FA: np.ndarray, CB: np.ndarray, FB: np.ndarray, opts: Opts,
              doors: list | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """Plan-coordinate (m) camera centers and forward directions -> (A image indices, B image indices, method)."""
    from scipy.spatial import cKDTree
    dA = cKDTree(CB[:, :2]).query(CA[:, :2])[0]
    dB = cKDTree(CA[:, :2]).query(CB[:, :2])[0]
    ia, ib = np.flatnonzero(dA < opts.dist), np.flatnonzero(dB < opts.dist)
    how = "cameras"
    if (len(ia) < opts.min_images or len(ib) < opts.min_images) and doors:
        best = None
        for did, c in doors:
            ra = np.hypot(CA[:, 0] - c[0], CA[:, 1] - c[1])
            rb = np.hypot(CB[:, 0] - c[0], CB[:, 1] - c[1])
            ja, jb = np.flatnonzero(ra < opts.dist), np.flatnonzero(rb < opts.dist)
            if len(ja) >= opts.min_images and len(jb) >= opts.min_images and (
                    best is None or min(len(ja), len(jb)) > best[0]):
                best = (min(len(ja), len(jb)), did, ja, jb, ra, rb)
        if best is not None:
            _, did, ia, ib, dA, dB = best
            how = f"door {did}"
    return thin(CA, FA, dA, ia, opts.max_images), thin(CB, FB, dB, ib, opts.max_images), how


def make_pairs(CA, FA, CB, FB, dist: float) -> list[tuple[int, int, str]]:
    """(i, j, 'ab'|'aa'|'bb'): ab = A i x B j, aa = A i x A j, bb = B i x B j.
    Input: selected images only (plan coordinates)."""
    out = []
    for j in range(len(CB)):
        r = np.hypot(*(CA[:, :2] - CB[j, :2]).T)
        ok = np.flatnonzero((r < dist + 1.0) & ((FA[:, :2] @ FB[j, :2]) /
                                                 np.maximum(np.linalg.norm(FA[:, :2], axis=1) * np.linalg.norm(FB[j, :2]), 1e-9)
                                                 >= -0.3))
        out += [(int(i), j, "ab") for i in ok[np.argsort(r[ok])][:PAIR_K_AB]]
    for C, F, tag in ((CA, FA, "aa"), (CB, FB, "bb")):
        seen = set()
        for i in range(len(C)):
            r = np.hypot(*(C[:, :2] - C[i, :2]).T)
            cosf = (F[:, :2] @ F[i, :2]) / np.maximum(np.linalg.norm(F[:, :2], axis=1) * np.linalg.norm(F[i, :2]), 1e-9)
            ok = np.flatnonzero((r < PAIR_AA_DIST) & (cosf >= 0.5) & (np.arange(len(C)) != i))
            for k in ok[np.argsort(r[ok])][:PAIR_K_AA]:
                key = (min(i, int(k)), max(i, int(k)))
                if key not in seen:
                    seen.add(key)
                    out.append((key[0], key[1], tag))
    return out


# ---------------------------------------------------------------- similarity
def sample_ends(n: int, max_n: int, end_frac: float = 0.15) -> np.ndarray:
    """Indices (capture order 0..n-1): a third of max_n from each end_frac of the video at both ends, the rest
    evenly over the whole video. Consecutive videos usually overlap where one ends and the next starts."""
    if n <= max_n:
        return np.arange(n)
    k = max(1, max_n // 3)
    e = max(k, int(round(end_frac * n)))
    head = np.linspace(0, e - 1, k).round()
    tail = np.linspace(n - e, n - 1, k).round()
    mid = np.linspace(0, n - 1, max(1, max_n - 2 * k)).round()
    idx = np.unique(np.concatenate([head, tail, mid]).astype(int))
    return idx


def all_pairs(na: int, nb: int, k_seq: int = PAIR_K_AA) -> list[tuple[int, int, str]]:
    """Every A x B pair + each image with its k_seq following images inside A and inside B (capture order)."""
    out = [(i, j, "ab") for i in range(na) for j in range(nb)]
    for tag, n in (("aa", na), ("bb", nb)):
        out += [(i, j, tag) for i in range(n) for j in range(i + 1, min(n, i + 1 + k_seq))]
    return out


def _ang(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Angle between rotations (deg). Ra (N,3,3), Rb (3,3) or (N,3,3)."""
    tr = np.einsum("nij,ij->n", Ra, Rb) if Rb.ndim == 2 else np.einsum("nij,nij->n", Ra, Rb)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def _proj_rot(A: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(A)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def fit_sim3(RwA: np.ndarray, CA: np.ndarray, RwB: np.ndarray, CB: np.ndarray, pos_tol: float = POS_TOL,
             rot_tol: float = ROT_TOL, min_n: int = 3, iters: int = 6) -> tuple[np.ndarray | None, dict]:
    """Poses of the same images in A coordinates (R_wc, center) and in B coordinates -> 4x4 with X_A = s R X_B + t.
    Rotation = mean within rot_tol of the medoid of per-image R_wcA R_wcB^T; scale and shift = least squares on
    centers with that rotation (inliers only).
    pos_tol is in A units. Returns (4x4 or None, record: inlier indices, residuals)."""
    n = len(CA)
    rec: dict = {"n": int(n)}
    if n < max(min_n, 2):
        return None, {**rec, "reason": f"{n} images (min {max(min_n, 2)})"}
    Ri = np.einsum("nij,nkj->nik", RwA, RwB)
    D = np.array([_ang(Ri, Ri[k]) for k in range(n)])
    R = _proj_rot(Ri[int(np.argmin(np.median(D, 1)))])
    inl_r = _ang(Ri, R) < rot_tol
    if inl_r.sum() < min_n:
        return None, {**rec, "reason": f"{int(inl_r.sum())} images with consistent rotation"}
    R = _proj_rot(Ri[inl_r].sum(0))
    BR = CB @ R.T
    iu, ju = np.triu_indices(n, 1)
    ok = inl_r[iu] & inl_r[ju]
    db = np.linalg.norm(BR[iu] - BR[ju], axis=1)
    da = np.linalg.norm(CA[iu] - CA[ju], axis=1)
    big = ok & (db > max(1e-9, 0.3 * np.median(db[ok]) if ok.any() else 0))
    if not big.any():
        return None, {**rec, "reason": "cameras collapsed to one point (scale undetermined)"}
    s = float(np.median(da[big] / db[big]))
    t = np.median(CA - s * BR, 0)
    inl = inl_r.copy()
    for _ in range(iters):
        res = np.linalg.norm(CA - (s * BR + t), axis=1)
        new = inl_r & (res < pos_tol)
        if new.sum() < min_n:
            return None, {**rec, "reason": f"{int(new.sum())} images with consistent position (tol {pos_tol:.3g})",
                          "res_median": float(np.median(res))}
        Rn = _proj_rot(Ri[new].sum(0))
        BRn = CB @ Rn.T
        a0, b0 = CA[new].mean(0), BRn[new].mean(0)
        bc = BRn[new] - b0
        den = float((bc * bc).sum())
        if den < 1e-12:
            return None, {**rec, "reason": "inlier cameras collapsed to one point"}
        s = float(((CA[new] - a0) * bc).sum() / den)
        t = a0 - s * b0
        R, BR = Rn, BRn
        if np.array_equal(new, inl):
            break
        inl = new
    res = np.linalg.norm(CA - (s * BR + t), axis=1)
    rr = _ang(Ri, R)
    S = np.eye(4)
    S[:3, :3] = s * R
    S[:3, 3] = t
    rec.update(inliers=int(inl.sum()), inlier_idx=np.flatnonzero(inl).tolist(), scale=s,
               res_rms=float(np.sqrt(np.mean(res[inl] ** 2))), res_median=float(np.median(res[inl])),
               res_max=float(res[inl].max()), rot_median_deg=float(np.median(rr[inl])), rot_max_deg=float(rr[inl].max()),
               spread=float(np.sqrt(np.sum(CA[inl].var(0)))))
    return S, rec


def compare(S_new: np.ndarray, S_old: np.ndarray, MA: np.ndarray, p_b: np.ndarray) -> dict:
    """Difference of two B model -> plan transforms (MA S_new, MA S_old): seam point p_b position (m),
    rotation, yaw, scale ratio."""
    Mn, Mo = np.asarray(MA) @ S_new, np.asarray(MA) @ S_old
    sn, so = _scale(Mn), _scale(Mo)
    dR = (Mn[:3, :3] / sn) @ (Mo[:3, :3] / so).T
    yaw = math.degrees(math.atan2(dR[1, 0], dR[0, 0]))
    rot = float(_ang(dR[None], np.eye(3))[0])
    return {"shift_m": round(float(np.linalg.norm(_apply(Mn, p_b) - _apply(Mo, p_b))), 4),
            "dz_m": round(float((_apply(Mn, p_b) - _apply(Mo, p_b))[2]), 4),
            "rot_deg": round(rot, 3), "yaw_deg": round(yaw, 3), "scale_ratio": round(sn / so, 5)}


# ---------------------------------------------------------------- DB, files
def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def flat(name: str) -> str:
    return name.replace("\\", "__").replace("/", "__")


def set_camera(db: Path, camera_id: int, cam: cmodel.Camera) -> None:
    """Set DB camera values to the model camera
    (COLMAP 4.2.1 cameras table: model, width, height, params f64, prior_focal_length)."""
    with closing(sqlite3.connect(str(db))) as c, c:
        c.execute("UPDATE cameras SET model=?, width=?, height=?, params=?, prior_focal_length=1 WHERE camera_id=?",
                  (int(cam.model), int(cam.width), int(cam.height), np.asarray(cam.params, np.float64).tobytes(),
                   int(camera_id)))


def db_camera_size(db: Path, camera_id: int) -> tuple[int, int] | None:
    with closing(sqlite3.connect(str(db))) as c:
        r = c.execute("SELECT width, height FROM cameras WHERE camera_id=?", (int(camera_id),)).fetchone()
    return None if r is None else (int(r[0]), int(r[1]))


def _sha(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- one pair
def align_pair(exe: str | None, a: Source, b: Source, MA: np.ndarray, MB: np.ndarray, work: Path, opts: Opts,
               log=lambda m: None, extract_args=(), match_args=(), doors: list | None = None,
               b_scale_guess: bool = False) -> tuple[np.ndarray | None, dict]:
    """B -> A model similarity (4x4) and record. MA, MB = start placement (model -> plan coordinates).
    doors = [(id, (x, y))]. b_scale_guess: MB's size is a guess (no floor in B); B's side is then measured in metres
    from A's scale and the fitted similarity instead (review 12-17: B's guessed size set its tolerance and spread)."""
    t0 = time.time()
    rec: dict = {"ref": a.name, "applied": False}
    if not exe:
        return None, {**rec, "reason": "COLMAP not found (tools.colmap)"}
    try:
        ma, mb = cmodel.read_model(a.model_dir), cmodel.read_model(b.model_dir)
    except (FileNotFoundError, OSError, ValueError) as e:
        return None, {**rec, "reason": f"model read failed: {e}"}
    na, RwA, CA, cidA = cam_table(ma)
    nb, RwB, CB, cidB = cam_table(mb)
    if len(na) < opts.min_images or len(nb) < opts.min_images:
        return None, {**rec, "reason": f"too few model images ({len(na)}, {len(nb)})"}
    PA, PB = _apply(MA, CA), _apply(MB, CB)
    FA = RwA[:, :, 2] @ np.asarray(MA, float)[:3, :3].T
    FB = RwB[:, :, 2] @ np.asarray(MB, float)[:3, :3].T
    ends = opts.select == "ends"
    if ends:
        ia, ib, how = sample_ends(len(na), opts.max_images), sample_ends(len(nb), opts.max_images), "ends"
    else:
        ia, ib, how = pick_seam(PA, FA, PB, FB, opts, doors)
    rec.update(how=how, images_a=int(len(ia)), images_b=int(len(ib)))
    if len(ia) < opts.min_images or len(ib) < opts.min_images:
        return None, {**rec, "reason": f"too few seam images (A {len(ia)}, B {len(ib)}, min {opts.min_images}, "
                                       f"cameras within {opts.dist} m)"}
    miss = [n for n, src in [(na[i], a) for i in ia] + [(nb[j], b) for j in ib] if not (src.image_dir / n).is_file()]
    if miss:
        return None, {**rec, "reason": f"{len(miss)} images missing (e.g. {miss[0]})"}
    # one DB camera per section model camera (joint training set corridor12 has two cameras c1_, c2_; 12-07 final_v2)
    grpA = {int(c): [i for i in ia if cidA[i] == c] for c in sorted({cidA[i] for i in ia})}
    grpB = {int(c): [j for j in ib if cidB[j] == c] for c in sorted({cidB[j] for j in ib})}
    rec["cameras"] = [len(grpA), len(grpB)]
    key = hashlib.sha1(json.dumps({"v": VERSION, "exe": str(exe), "a": _sha(a.model_dir / "images.bin") if (a.model_dir / "images.bin").exists() else str(a.model_dir),
                                   "b": _sha(b.model_dir / "images.bin") if (b.model_dir / "images.bin").exists() else str(b.model_dir),
                                   "ia": [na[i] for i in ia], "ib": [nb[j] for j in ib],
                                   "cam": [[ma.cameras[c].params.tolist() for c in grpA], [mb.cameras[c].params.tolist() for c in grpB]],
                                   "o": [opts.min_images, opts.max_resid, opts.select] + ([True] if b_scale_guess else []), "x": [list(map(str, extract_args)),
                                                                                  list(map(str, match_args))]},
                                  sort_keys=True).encode()).hexdigest()
    res_f = work / "result.json"
    if res_f.exists():
        try:
            old = json.loads(res_f.read_text(encoding="utf-8"))
            if old.get("key") == key and "rec" in old:
                S = None if old.get("S") is None else np.asarray(old["S"], float)
                r = dict(old["rec"])
                if S is not None and not ends:
                    r["vs_start"] = compare(S, np.linalg.inv(MA) @ MB, MA, CB[ib].mean(0))
                    S, r = _judge(S, r, opts)
                r["cached"] = True
                log(f"seam image alignment {b.name} -> {a.name}: reusing previous result ({res_f})")
                return S, {**rec, **r}
        except (ValueError, KeyError, TypeError):
            pass
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)            # temp output of this merge (not section output)
    work.mkdir(parents=True, exist_ok=True)
    clog = work / "colmap.log"

    def colmap(*args) -> runner.ToolResult:
        log(f"seam image alignment {b.name} -> {a.name}: COLMAP {args[0]}")
        return runner.run([exe, *args], log_file=clog, timeout=TIMEOUT)

    def fail(msg: str, cache: bool = True) -> tuple[None, dict]:
        """cache: store in result.json only failures that repeat with the same input
        (COLMAP command failures are not stored: fixing paths or the install changes them)."""
        r = {**rec, "reason": f"{msg} (COLMAP log: {clog})", "seconds": round(time.time() - t0, 1)}
        if cache:
            _save(res_f, key, None, r)
        return None, r

    dirs = {"a": work / "img_a", "b": work / "img_b", "all": work / "img_all"}
    dirs["all"].mkdir()
    for tag, src, names, idx in (("a", a, na, ia), ("b", b, nb, ib)):
        dirs[tag].mkdir()
        for i in idx:
            _link(src.image_dir / names[i], dirs[tag] / f"{tag}__{flat(names[i])}")
            _link(src.image_dir / names[i], dirs["all"] / f"{tag}__{flat(names[i])}")
    db = work / "db.db"
    dbcam: dict[tuple[str, int], int] = {}
    for tag, m, src, names, grp in (("a", ma, a, na, grpA), ("b", mb, b, nb, grpB)):
        for c, idx in grp.items():
            cam = m.cameras[c]
            gdir = work / f"img_{tag}_cam{c}"
            gdir.mkdir()
            for i in idx:
                _link(src.image_dir / names[i], gdir / f"{tag}__{flat(names[i])}")
            r = colmap("feature_extractor", "--database_path", db, "--image_path", gdir,
                       "--ImageReader.single_camera", "1", "--ImageReader.camera_model", cmodel.CAM_NAMES[cam.model],
                       *map(str, extract_args))
            if not r.ok:
                return fail(f"feature_extractor failed ({tag} camera {c}, code {r.code})", cache=False)
            ids = database.read_images(db)
            got = {ids.get(f"{tag}__{flat(names[i])}") for i in idx}
            if None in got:
                return fail(f"images missing from DB (feature extraction failed, {tag} camera {c})")
            dc = {v[1] for v in got}
            if len(dc) != 1 or dc & set(dbcam.values()):
                return fail(f"not one DB camera per model camera ({tag} camera {c}: {sorted(dc)})")
            cid = dc.pop()
            if db_camera_size(db, cid) != (cam.width, cam.height):
                return fail(f"{tag} camera {c} image size {db_camera_size(db, cid)} != model camera {cam.width}x{cam.height}")
            set_camera(db, cid, cam)
            dbcam[(tag, c)] = cid
    ids = database.read_images(db)
    a_ids = {na[i]: ids.get(f"a__{flat(na[i])}") for i in ia}
    b_ids = {nb[j]: ids.get(f"b__{flat(nb[j])}") for j in ib}
    pa, pb = PA[ia], PB[ib]
    pairs = all_pairs(len(ia), len(ib)) if ends else make_pairs(pa, FA[ia], pb, FB[ib], opts.dist)
    lines = []
    for i, j, kind in pairs:
        n1 = f"b__{flat(nb[ib[i]])}" if kind == "bb" else f"a__{flat(na[ia[i]])}"
        n2 = f"a__{flat(na[ia[j]])}" if kind == "aa" else f"b__{flat(nb[ib[j]])}"
        lines.append(f"{n1} {n2}\n")
    (work / "pairs.txt").write_text("".join(lines), encoding="utf-8")
    rec["pairs"] = {t: sum(1 for p in pairs if p[2] == t) for t in ("ab", "aa", "bb")}
    r = colmap("matches_importer", "--database_path", db, "--match_list_path", work / "pairs.txt", "--match_type", "pairs",
               *map(str, match_args))
    if not r.ok:
        return fail(f"matches_importer failed (code {r.code})", cache=False)
    cams = {}
    for c in grpA:
        cam, d = ma.cameras[c], dbcam[("a", c)]
        cams[d] = cmodel.Camera(d, cam.model, cam.width, cam.height, np.asarray(cam.params, float))
    by_name = {im.name: im for im in ma.images.values()}
    images = {}
    for i in ia:
        iid = a_ids[na[i]][0]
        src = by_name[na[i]]
        images[iid] = cmodel.Image(iid, np.asarray(src.q, float), np.asarray(src.t, float), dbcam[("a", int(cidA[i]))],
                                   f"a__{flat(na[i])}")
    cmodel.write_model(cmodel.Model(cams, images, {}), work / "init")
    (work / "tri").mkdir()
    r = colmap("point_triangulator", "--database_path", db, "--image_path", dirs["a"], "--input_path", work / "init",
               "--output_path", work / "tri", "--clear_points", "1", "--refine_intrinsics", "0",
               "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0")
    if not (r.ok and (work / "tri" / "images.bin").exists()):
        return fail(f"point_triangulator failed (code {r.code})", cache=False)
    tri = cmodel.read_model(work / "tri")
    rec["points_a"] = tri.num_points
    if tri.num_points < MIN_POINTS:
        return fail(f"A seam triangulation: {tri.num_points} points (min {MIN_POINTS})")
    # attach B -> re-triangulate incl. attached B -> attach more
    # (widens coverage when B images see little of what A saw; poses unchanged)
    cur, reg_dir, nreg = work / "tri", None, -1
    for k in range(1, REG_ROUNDS + 1):
        rd = work / f"reg{k}"
        rd.mkdir()
        r = colmap("image_registrator", "--database_path", db, "--input_path", cur, "--output_path", rd)
        if not (r.ok and (rd / "images.bin").exists()):
            if reg_dir is None:
                return fail(f"image_registrator failed (code {r.code})", cache=False)
            break
        m = cmodel.read_model(rd)
        n = sum(1 for im in m.images.values() if im.name.startswith("b__") and _registered(m, im))
        rec.setdefault("registered_rounds", []).append(n)
        if n <= nreg:
            break
        reg_dir, nreg = rd, n
        if k == REG_ROUNDS or n >= len(ib):
            break
        td = work / f"tri{k + 1}"
        td.mkdir()
        r = colmap("point_triangulator", "--database_path", db, "--image_path", dirs["all"], "--input_path", rd,
                   "--output_path", td, "--clear_points", "1", "--refine_intrinsics", "0",
                   "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0")
        if not (r.ok and (td / "images.bin").exists()):
            break
        cur = td
    reg = cmodel.read_model(reg_dir)
    byname = {im.name: im for im in reg.images.values()}
    # A poses must stay unchanged (fixed check)
    moved = [float(np.linalg.norm(byname[f"a__{flat(na[i])}"].center - CA[i])) for i in ia
             if f"a__{flat(na[i])}" in byname]
    rec["a_moved_max"] = round(max(moved) * _scale(MA), 5) if moved else None
    got = [j for j in ib if f"b__{flat(nb[j])}" in byname and _registered(reg, byname[f"b__{flat(nb[j])}"])]
    rec["registered_b"] = len(got)
    if len(got) < opts.min_images:
        return fail(f"{len(got)} B images attached to A (min {opts.min_images})")
    sA, sB = _scale(MA), _scale(MB)
    # (reference) attached poses as is: per-image PnP, images seeing only far points are off 10-20 cm / 2-4 deg (synthetic)
    _, drec = _fit_side(reg, "b", nb, got, RwB, CB, POS_TOL / sB, opts.min_images)
    S0 = None
    if drec.get("S") is not None:
        S0 = np.linalg.inv(drec.pop("S"))      # (B model -> reg = A model)
        rec["direct"] = {**_side_rec(drec, sB, len(got)), "scale_b_to_a": round(_scale(S0), 6)}
    # Bundle adjustment: A and B poses and points together (focal etc. fixed) -> adjusted model J.
    # Fit A original <- J and B original <- J separately, S = T_A T_B^-1. Both fits absorb small A drift
    # (gauge freedom). A residual = mismatch between the A model and the seam images
    cur = reg_dir
    for k in range(1, BA_ROUNDS + 1):
        bd = work / f"ba{k}"
        bd.mkdir()
        r = colmap("bundle_adjuster", "--input_path", cur, "--output_path", bd, "--BundleAdjustment.refine_focal_length", "0",
                   "--BundleAdjustment.refine_extra_params", "0", "--BundleAdjustment.refine_principal_point", "0",
                   "--BundleAdjustmentCeres.max_num_iterations", "100")
        if not (r.ok and (bd / "images.bin").exists()):
            if k == 1:
                return fail(f"bundle_adjuster failed (code {r.code})", cache=False)
            break
        cur = bd
        if k < BA_ROUNDS:
            td = work / f"ba{k}_tri"
            td.mkdir()
            r = colmap("point_triangulator", "--database_path", db, "--image_path", dirs["all"], "--input_path", bd,
                       "--output_path", td, "--clear_points", "1", "--refine_intrinsics", "0",
                       "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0")
            if not (r.ok and (td / "images.bin").exists()):
                break
            cur = td
    J = cmodel.read_model(cur)
    jn = {im.name for im in J.images.values() if _registered(J, im)}
    ja = [i for i in ia if f"a__{flat(na[i])}" in jn]
    jb = [j for j in got if f"b__{flat(nb[j])}" in jn]
    TA, arec = _fit_side(J, "a", na, ja, RwA, CA, POS_TOL / sA, opts.min_images)
    TB, brec = _fit_side(J, "b", nb, jb, RwB, CB, POS_TOL / sB, opts.min_images)
    if TA is None or TB is None:
        return fail(f"no fit after bundle adjustment: A {arec.get('reason', '-')}, B {brec.get('reason', '-')}")
    S = TA @ np.linalg.inv(TB)
    if b_scale_guess and _scale(S) > 0:
        sB_fit = sA * _scale(S)                        # B model units -> A model units -> metres
        rec["b_scale_vs_guess"] = round(sB_fit / sB, 4)
        sB = sB_fit
        TB, brec = _fit_side(J, "b", nb, jb, RwB, CB, POS_TOL / sB, opts.min_images)
        if TB is None:
            return fail(f"no fit after bundle adjustment with B measured from A: {brec.get('reason', '-')}")
        S = TA @ np.linalg.inv(TB)
    arec.pop("S", None)
    brec.pop("S", None)
    ra, rb = _side_rec(arec, sA, len(ja)), _side_rec(brec, sB, len(jb))
    r = {**rec, "inliers": rb["inliers"], "inlier_frac": rb["inlier_frac"],
         "resid_cm": {k: round(max(ra["resid_cm"][k], rb["resid_cm"][k]), 2) for k in ("rms", "median", "max")},
         "resid_deg": {k: round(max(ra["resid_deg"][k], rb["resid_deg"][k]), 3) for k in ("median", "max")},
         "spread_m": min(ra["spread_m"], rb["spread_m"]), "a_side": ra, "b_side": rb,
         "scale_b_to_a": round(_scale(S), 6),
         "outliers": [nb[jb[k]] for k in range(len(jb)) if k not in set(brec["inlier_idx"])][:20],
         "b_to_a_4x4": [[round(float(v), 9) for v in row] for row in S], "seconds": round(time.time() - t0, 1)}
    if S0 is not None:
        r["direct"]["vs_ba"] = compare(S0, S, MA, CB[ib].mean(0))
    _save(res_f, key, S, r)
    if not ends:
        r["vs_start"] = compare(S, np.linalg.inv(MA) @ MB, MA, CB[ib].mean(0))
    return _judge(S, r, opts)


def _fit_side(J: cmodel.Model, tag: str, names: list[str], idx: list[int], Rw: np.ndarray, C: np.ndarray,
              pos_tol: float, min_n: int) -> tuple[np.ndarray | None, dict]:
    """Similarity from that section's image poses in J -> original model poses (original = T J)."""
    byname = {im.name: im for im in J.images.values()}
    ims = [byname[f"{tag}__{flat(names[i])}"] for i in idx]
    if len(ims) < max(min_n, 2):
        return None, {"reason": f"{len(ims)} images"}
    T, rec = fit_sim3(Rw[idx], C[idx], np.array([im.R.T for im in ims]), np.array([im.center for im in ims]),
                      pos_tol=pos_tol, min_n=min_n)
    rec["S"] = T
    return T, rec


def _side_rec(f: dict, s: float, n: int) -> dict:
    """fit_sim3 record -> for layout.json (original model units x s = m)."""
    return {"images": n, "inliers": f["inliers"], "inlier_frac": round(f["inliers"] / max(n, 1), 3),
            "resid_cm": {"rms": round(100 * f["res_rms"] * s, 2), "median": round(100 * f["res_median"] * s, 2),
                         "max": round(100 * f["res_max"] * s, 2)},
            "resid_deg": {"median": round(f["rot_median_deg"], 3), "max": round(f["rot_max_deg"], 3)},
            "spread_m": round(f["spread"] * s, 3)}


def _registered(reg: cmodel.Model, im: cmodel.Image) -> bool:
    """Whether an image got a pose in the image_registrator result. With frames.bin, whether a frame contains it;
    otherwise presence in images.bin counts as registered (COLMAP writes only registered ones)."""
    if reg.frames is None:
        return True
    return any(st == cmodel.SENSOR_CAMERA and did == im.id for fr in reg.frames for st, _, did in fr.data)


def _judge(S: np.ndarray, r: dict, opts: Opts) -> tuple[np.ndarray | None, dict]:
    r = dict(r)
    vs = r.get("vs_start", {})
    why = []
    if r["inliers"] < opts.min_images:
        why.append(f"inlier {r['inliers']} < {opts.min_images}")
    if r["inlier_frac"] < 0.5:
        why.append(f"inlier ratio {r['inlier_frac']} < 0.5")
    if r["resid_cm"]["rms"] > 100 * opts.max_resid:
        why.append(f"residual RMS {r['resid_cm']['rms']} cm > {100 * opts.max_resid:g}")
    if r["spread_m"] < opts.min_spread:
        why.append(f"camera spread {r['spread_m']} m < {opts.min_spread}")
    if vs and vs["shift_m"] > opts.max_change:
        why.append(f"seam off start placement by {vs['shift_m']} m > {opts.max_change}")
    if vs and vs["rot_deg"] > MAX_CHANGE_DEG:
        why.append(f"rotation off start placement by {vs['rot_deg']} deg > {MAX_CHANGE_DEG}")
    if vs and not (1 / MAX_SCALE_RATIO <= vs["scale_ratio"] <= MAX_SCALE_RATIO):
        why.append(f"scale ratio vs start placement {vs['scale_ratio']}")
    if why:
        r.update(applied=False, reason="rejected: " + ", ".join(why))
        return None, r
    r.update(applied=True)
    r.pop("reason", None)
    return S, r


def _save(f: Path, key: str, S, r: dict) -> None:
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"key": key, "S": None if S is None else np.asarray(S).tolist(),
                                 "rec": {k: v for k, v in r.items() if k not in ("applied", "vs_start", "cached")}},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass
