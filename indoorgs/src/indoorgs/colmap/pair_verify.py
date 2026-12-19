"""Verify COLMAP DB pairs against pass-1 registration poses + fit the final model directly to position priors
(floor-plan coordinates).

Basis: experiments/prior_matching/RESULTS.md (synthetic corridor v4, all 15 runs registered 255 images, 0 wrong images,
0 teleports). Ported from the prototype experiments/prior_matching/prior_verify.py, pm.align_to_priors. Uses only numpy
+ OpenCV + sqlite + colmap.model.

Order of use inside register:
    ref = load_reference(colmap/sparse_pass1, priors)   # pass-1 models (sequential pairs + position
    priors) -> per-image pose (leveled + floor-plan coords) stats = verify_pairs(colmap/db_verified.db, ref)    # delete
    inconsistent pairs from two_view_geometries in a DB copy new, st = align_model_to_priors(model, priors)      # level
    the pass-2 result and refit to priors

Note: re-running *_matcher on a DB with deleted pairs revives them (COLMAP 4.2.1 controllers/feature_matching_utils.cc:
pairs with matches but no two_view_geometries are re-verified). So delete in a copy and run only mapper on the copy.
Leveling is valid only for video that keeps the horizon level, like a gimbal (Osmo Pocket 3).
"""
from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import model as cmodel

MAX_ID = 2147483647          # COLMAP pair_id = id1 * MAX_ID + id2 (id1 < id2), kMaxNumImages


@dataclass
class Reference:
    poses: dict[str, tuple[np.ndarray, np.ndarray]]      # image name -> (R_world_from_cam, center), floor-plan coords
    K: np.ndarray
    dist: np.ndarray                                     # OpenCV distortion coefficients (k1 k2 p1 p2)
    info: dict = field(default_factory=dict)
    # image name -> pass-1 model index (largest first 0, 1, ..). Interpolated poses get that model too
    group: dict[str, int] = field(default_factory=dict)
    # image name -> (K, dist) when the models have more than one camera (photos from several lenses).
    # Missing names use K, dist
    cams: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def kd(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        return self.cams.get(name, (self.K, self.dist))


def pair_id(i1: int, i2: int) -> int:
    a, b = (i1, i2) if i1 < i2 else (i2, i1)
    return a * MAX_ID + b


def camera_to_cv(cam: cmodel.Camera) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP camera -> (K, dist). Model ids: 0 SIMPLE_PINHOLE, 1 PINHOLE, 2 SIMPLE_RADIAL, 3 RADIAL, 4 OPENCV."""
    p = np.asarray(cam.params, float)
    if cam.model in (0, 2, 3):
        K = np.array([[p[0], 0, p[1]], [0, p[0], p[2]], [0, 0, 1.0]])
        k = list(p[3:5]) + [0.0] * (2 - len(p[3:5]))
        return K, np.array([k[0], k[1], 0.0, 0.0])
    if cam.model in (1, 4):
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
        d = np.zeros(4)
        d[:len(p[4:8])] = p[4:8]
        return K, d
    raise ValueError(f"camera model {cmodel.CAM_NAMES.get(cam.model, cam.model)} not supported "
                     "(SIMPLE_PINHOLE/PINHOLE/SIMPLE_RADIAL/RADIAL/OPENCV)")


def rot2qvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (w x y z), w >= 0."""
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
                  [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3.0
    w, v = np.linalg.eigh(K)
    q = v[[3, 0, 1, 2], np.argmax(w)]
    return -q if q[0] < 0 else q


# if right axes stay within this (RMS 3°) of one line, yaw did not change
MIN_YAW_SPREAD = math.sin(math.radians(3.0)) ** 2


def up_direction(R_wc: np.ndarray, C: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    """Up direction (unit vector) in model coordinates, assuming a gimbal camera (level horizon), and the method used.
    - "right_axes": direction most perpendicular to the camera right axes. Needs cameras looking in several directions
      (yaw).
    - If yaw barely changes (walking one way, or only turning back 180°), right axes collapse onto one line and rotation
      about it is undetermined (pose noise picks it, tens of degrees to 100° off). Then, within the plane perpendicular
      to the right axis: "path_level": direction in which camera centers spread least (route is horizontal) /
      "camera_up": else mean camera up axis."""
    rx = R_wc[:, :, 0]
    up_mean = -R_wc[:, :, 1].mean(0)                # opposite of camera down axis (y)
    w, v = np.linalg.eigh(rx.T @ rx)
    g, how = v[:, 0], "right_axes"
    if w[1] < MIN_YAW_SPREAD * len(rx):
        B = v[:, :2]                                # plane perpendicular to the right axis
        g, how = B @ (B.T @ up_mean), "camera_up"
        if C is not None and len(C) >= 3:
            e, u = np.linalg.eigh(B.T @ np.cov(np.asarray(C, float).T) @ B)
            if e[1] > 9.0 * max(e[0], 0.0) and e[1] > 0:
                g, how = B @ u[:, 0], "path_level"
        n = float(np.linalg.norm(g))
        g = g / n if n > 1e-9 else v[:, 0]
    if g @ up_mean < 0:
        g = -g
    return g, how


def level_rotation(R_wc: np.ndarray, C: np.ndarray | None = None) -> np.ndarray:
    """Rotation Q turning the up direction from up_direction to +z. R_wc: (N,3,3) world_from_cam, C: (N,3) camera
    centers (optional)."""
    return _rotation_to_z(up_direction(R_wc, C)[0])


def _rotation_to_z(g: np.ndarray) -> np.ndarray:
    ax = np.cross(g, [0, 0, 1.0])
    sn, cs = float(np.linalg.norm(ax)), float(g[2])
    if sn < 1e-9:
        return np.eye(3) if cs > 0 else np.diag([1.0, -1.0, -1.0])
    ax /= sn
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + sn * Kx + (1 - cs) * Kx @ Kx


def _rot_deg(Q: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Q) - 1) / 2))))


def fit_to_priors(C: np.ndarray, P: np.ndarray, iters: int = 5, scale_m: float = 1.0):
    """Fit (leveled) camera centers C to prior positions P: vertical-axis rotation + scale + translation,
    Cauchy-weighted least squares. Images with NaN P are skipped. On a straight route, position priors alone leave tilt
    about the corridor axis undetermined, so use with leveling. Returns (s, Rz, b, stats) — new coords = s * Rz @ x + b.
    None if fewer than 3 images have priors."""
    ok = ~np.isnan(P[:, 0])
    if ok.sum() < 3:
        return None
    # priors all at one spot (a piece after the last checkpoint) or cameras all at one spot (turning in place) fix
    # no scale: s came out 0 or ~1e-17 and every camera collapsed onto the prior (review 12-19)
    spread = lambda X: float(np.linalg.norm(X[:, :2] - X[:, :2].mean(0), axis=1).max())  # noqa: E731
    if spread(P[ok]) < 0.05 * scale_m or spread(C[ok]) < 1e-9:
        return None
    w = ok.astype(float)
    Pn = np.nan_to_num(P)
    for _ in range(iters):
        ca, pa = (w[:, None] * C).sum(0) / w.sum(), (w[:, None] * Pn).sum(0) / w.sum()
        za = (C[:, 0] - ca[0]) + 1j * (C[:, 1] - ca[1])
        zb = (Pn[:, 0] - pa[0]) + 1j * (Pn[:, 1] - pa[1])
        k = (w * np.conj(za)) @ zb / max(1e-12, abs((w * np.conj(za)) @ za))
        s, th = abs(k), float(np.angle(k))
        Rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1.0]])
        b = pa - s * Rz @ ca
        r = np.linalg.norm(s * C @ Rz.T + b - Pn, axis=1)
        w = ok / (1.0 + (r / scale_m) ** 2)
    return float(s), Rz, b, {"scale": float(s), "yaw_deg": math.degrees(th),
                             "resid_median_m": float(np.median(r[ok])), "n_priors": int(ok.sum())}


def _prior_map(priors: dict) -> dict[str, np.ndarray]:
    return {f["image"]: np.asarray(f["xyz"], float) for f in priors.get("frames", [])}


def similarity_to_priors(R_wc: np.ndarray, C: np.ndarray, P: np.ndarray, level: bool = True):
    """Similarity transform fitting priors after leveling. Returns (s, A, b, stats), new coords = s * A @ x + b. None on
    failure."""
    g, how = up_direction(R_wc, C) if level else (np.array([0, 0, 1.0]), "none")
    Q = _rotation_to_z(g)
    fit = fit_to_priors(C @ Q.T, P)
    if fit is None:
        return None
    s, Rz, b, st = fit
    st["leveled_deg"] = round(_rot_deg(Q), 3)
    st["level_method"] = how
    return s, Rz @ Q, b, st


def slerp_pose(Ra: np.ndarray, Ca: np.ndarray, Rb: np.ndarray, Cb: np.ndarray,
               t: float) -> tuple[np.ndarray, np.ndarray]:
    """Between two poses (R world_from_cam by geodesic interpolation = slerp, center by linear interpolation). t=0 -> a,
    t=1 -> b."""
    rv, _ = cv2.Rodrigues(np.ascontiguousarray(Ra.T @ Rb))
    Rt, _ = cv2.Rodrigues(rv * float(t))
    return Ra @ Rt, (1.0 - t) * Ca + t * Cb


def interpolate_gaps(model_poses: dict[str, tuple[np.ndarray, np.ndarray]], order: list[str], max_gap: int,
                     skip: set[str] | dict | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Using one model's poses (model_poses), interpolate poses of images missing from that model from neighbors in
    image order (order = name = time). Only when the two neighbors are at most max_gap apart (longer gaps are skipped).
    Names in skip are not created. Returns {name: (R_world_from_cam, center)} (new ones only)."""
    idx = {n: k for k, n in enumerate(order)}
    have = sorted(idx[n] for n in model_poses if n in idx)
    out = {}
    skip = skip or set()
    for ia, ib in zip(have, have[1:]):
        if ib - ia < 2 or ib - ia > max_gap:
            continue
        (Ra, Ca), (Rb, Cb) = model_poses[order[ia]], model_poses[order[ib]]
        for j in range(ia + 1, ib):
            nm = order[j]
            if nm in skip or nm in model_poses:
                continue
            out[nm] = slerp_pose(Ra, Ca, Rb, Cb, (j - ia) / (ib - ia))
    return out


def load_reference(sparse_dir: Path, priors: dict, max_far_m: float = 1.5, min_model: int = 10,
                   level: bool = True, order: list[str] | None = None, interp_max_gap: int = 0) -> Reference:
    """Collect image poses from all models in sparse_dir/<n> (min_model images or more). Each model is leveled and refit
    to priors. Images more than max_far_m from their prior are dropped (misplaced in pass 1). On overlap, the larger
    model wins. Given order (all image names, time order) and interp_max_gap >= 2 (pass 1 run on every Nth image only),
    images missing from a model are interpolated from neighbors in the same model (interpolate_gaps; gap
    <= interp_max_gap only, models are not mixed). Interpolated poses are also dropped if more than max_far_m from the
    prior. Actually placed poses always win (interpolation only fills empty names)."""
    pri = _prior_map(priors)
    models = []
    for d in sorted(p for p in Path(sparse_dir).iterdir() if p.is_dir()):
        try:
            m = cmodel.read_model(d)
        except (FileNotFoundError, OSError, ValueError):
            continue
        if len(m.images) >= min_model:
            models.append(m)
    if not models:
        raise ValueError(f"{sparse_dir}: no model with {min_model}+ images")
    models.sort(key=lambda m: -len(m.images))
    poses, far, tilt, unfit = {}, 0, [], 0
    group: dict[str, int] = {}
    per_model = []                                      # per-model poses (floor-plan coords): for interpolation
    for gi, m in enumerate(models):
        ims = list(m.images.values())
        R = np.array([im.R.T for im in ims])            # world_from_cam
        C = np.array([im.center for im in ims])
        P = np.array([pri.get(im.name, np.full(3, np.nan)) for im in ims])
        sim = similarity_to_priors(R, C, P, level)
        if sim is None:
            unfit += 1                                  # piece that could not be fit to priors: coords untrusted, skip
            continue
        s, A, b, st = sim
        tilt.append(st["leveled_deg"])
        R, C = np.einsum("ij,njk->nik", A, R), s * C @ A.T + b
        mine = {}
        for im, r, c in zip(ims, R, C):
            if im.name in pri and np.linalg.norm(c - pri[im.name]) > max_far_m:
                if im.name not in poses:
                    far += 1
                continue
            mine[im.name] = (r, c)
            if im.name not in poses:
                poses[im.name] = (r, c)
                group[im.name] = gi
        per_model.append((gi, mine, {im.name for im in ims}))
    n_interp, far_interp = 0, 0
    if order and interp_max_gap >= 2:
        # largest model first. Images in the model but dropped as too far are not interpolated
        for gi, mine, names_in_model in per_model:
            for nm, (r, c) in interpolate_gaps(mine, order, interp_max_gap,
                                               skip=set(poses) | names_in_model).items():
                if nm in pri and np.linalg.norm(c - pri[nm]) > max_far_m:
                    far_interp += 1
                    continue
                poses[nm] = (r, c)
                group[nm] = gi
                n_interp += 1
    K, dist = camera_to_cv(next(iter(models[0].cameras.values())))
    cams = {}
    if len({cid for m in models for cid in m.cameras}) > 1 or len(models[0].cameras) > 1:
        cv = {}
        for mi, m in enumerate(models):
            for im in m.images.values():
                if (mi, im.camera_id) not in cv:
                    cv[mi, im.camera_id] = camera_to_cv(m.cameras[im.camera_id])
                cams.setdefault(im.name, cv[mi, im.camera_id])
    return Reference(poses, K, dist, {"models": [len(m.images) for m in models], "poses": len(poses),
                                      "far_dropped": far, "unfit_models": unfit, "leveled_deg": tilt,
                                      "focal": float(K[0, 0]), "interpolated": n_interp,
                                      "interp_far_dropped": far_interp}, group, cams)


def _relative_pose(p1, p2, K, dist, K2=None, dist2=None):
    """Inlier matches -> (R cam2_from_cam1, direction of cam2 center in cam1 coords). None on failure.
    K2, dist2 = second image's camera (default the first's)"""
    if K2 is None:
        K2, dist2 = K, dist
    n1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    n2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), K2, dist2).reshape(-1, 2)
    try:
        E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=4.0 / (K[0, 0] + K2[0, 0]))
        if E is None or E.shape != (3, 3):
            return None
        _, R, t, _ = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask)
    except cv2.error:
        return None
    return R, (-R.T @ t).ravel()


def _angle(c: float) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def verify_pairs(db_path: Path, ref: Reference, seq_keep: int = 10, rot_tol_deg: float = 30.0,
                 dir_tol_deg: float = 45.0, min_baseline_m: float = 1.0, drop_unknown: bool = True,
                 min_inliers: int = 15, keep_pairs: set | None = None, ref_loose: Reference | None = None,
                 prior_pos: dict | None = None, unknown_max_m: float = 0.0, route_yaw: dict | None = None,
                 unknown_yaw_tol_deg: float = 90.0) -> dict:
    """Delete pairs inconsistent with pass-1 poses from two_view_geometries in db_path (modifies the DB -> use on a copy
    only). Returns stats.
    - pairs within seq_keep images in name order (= time order) are kept
    - if both images have reference poses: delete if the inlier relative rotation differs from the reference by more
      than rot_tol_deg, or the reference baseline is >= min_baseline_m and the translation direction differs by more
      than dir_tol_deg. Delete if no relative pose
    - if either lacks a reference pose: if both are in ref_loose (reference interpolated over longer gaps), same check
      (kept_loose / drop_loose); else if both have prior_pos (route position) and horizontal distance <= unknown_max_m,
      keep (kept_prior, else drop_prior_far). With route_yaw (route heading), delete if the match relative rotation
      angle and the heading difference differ by more than unknown_yaw_tol_deg (links two visits walked in opposite
      directions that look alike) or heading is unknown (stopped) (drop_prior_yaw). Otherwise delete if drop_unknown
      (register's revisit correction re-checks with the pass-2 model)
    - pairs with fewer than min_inliers inliers are unused by mapper, so left alone (not counted in pairs)
    - pairs in keep_pairs (set of pair_id) were checked separately and are kept (anchored's opposite-direction pairs)"""
    with closing(sqlite3.connect(str(db_path))) as c:
        st = _verify_pairs_db(c, ref, seq_keep, rot_tol_deg, dir_tol_deg, min_baseline_m, drop_unknown, min_inliers,
                              keep_pairs, ref_loose, prior_pos, unknown_max_m, route_yaw, unknown_yaw_tol_deg)
    drop = st.pop("_drop")
    with closing(sqlite3.connect(str(db_path))) as c, c:
        c.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", [(p,) for p in drop])
    st["dropped"] = len(drop)
    return st


KP_CACHE = 256          # images whose keypoints stay in memory while verifying (pairs come in pair_id = image order)


def _verify_pairs_db(c, ref, seq_keep, rot_tol_deg, dir_tol_deg, min_baseline_m, drop_unknown, min_inliers,
                     keep_pairs, ref_loose, prior_pos, unknown_max_m, route_yaw, unknown_yaw_tol_deg) -> dict:
    """verify_pairs body on an open connection: keypoints are read per image when a pair needs them (float32 x, y,
    small LRU) and pairs are streamed from the cursor, so a large database is never all in memory. Returns stats plus
    "_drop" (pair ids to delete)."""
    from collections import OrderedDict
    ims = dict(c.execute("SELECT image_id, name FROM images"))
    order = {i: k for k, (n, i) in enumerate(sorted((n, i) for i, n in ims.items()))}
    has_kp = {i for i, r in c.execute("SELECT image_id, rows FROM keypoints") if r}
    cache: OrderedDict = OrderedDict()

    def kp(i):
        if i in cache:
            cache.move_to_end(i)
            return cache[i]
        r, cc, b = c.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (i,)).fetchone()
        a = np.frombuffer(b, np.float32).reshape(r, cc)[:, :2].copy()
        cache[i] = a
        if len(cache) > KP_CACHE:
            cache.popitem(last=False)
        return a

    n_pairs = c.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows >= ?", (min_inliers,)).fetchone()[0]
    rows = c.execute("SELECT pair_id, rows, data FROM two_view_geometries WHERE rows >= ?", (min_inliers,))
    st = {"pairs": int(n_pairs), "kept_sequential": 0, "kept": 0, "drop_rot": 0, "drop_dir": 0, "drop_unknown": 0,
          "drop_no_pose": 0, "ref_poses": len(ref.poses)}
    if ref_loose is not None:
        st.update({"kept_loose": 0, "drop_loose": 0})
    if prior_pos and unknown_max_m > 0:
        st.update({"kept_prior": 0, "drop_prior_far": 0, "drop_prior_yaw": 0})
    drop = []
    for pid, r, blob in rows:
        i2 = pid % MAX_ID
        i1 = (pid - i2) // MAX_ID
        if i1 not in order or i2 not in order:
            continue
        if abs(order[i1] - order[i2]) <= seq_keep:
            st["kept_sequential"] += 1
            continue
        if keep_pairs and pid in keep_pairs:
            st["kept"] += 1
            continue
        a, b = ref.poses.get(ims[i1]), ref.poses.get(ims[i2])
        loose = False
        if (a is None or b is None) and ref_loose is not None:
            la, lb = a or ref_loose.poses.get(ims[i1]), b or ref_loose.poses.get(ims[i2])
            if la is not None and lb is not None:
                a, b, loose = la, lb, True
        if (a is None or b is None) and prior_pos and unknown_max_m > 0:
            pa, pb = prior_pos.get(ims[i1]), prior_pos.get(ims[i2])
            if pa is not None and pb is not None:
                why = None
                if float(np.hypot(pa[0] - pb[0], pa[1] - pb[1])) > unknown_max_m:
                    why = "drop_prior_far"
                elif route_yaw is not None:
                    ya, yb = route_yaw.get(ims[i1]), route_yaw.get(ims[i2])
                    rel = None
                    if ya is not None and yb is not None and i1 in has_kp and i2 in has_kp:
                        m = np.frombuffer(blob, np.uint32).reshape(r, 2)
                        rel = _relative_pose(kp(i1)[m[:, 0]].astype(np.float64), kp(i2)[m[:, 1]].astype(np.float64),
                                             *ref.kd(ims[i1]), *ref.kd(ims[i2]))
                    if rel is None:
                        why = "drop_prior_yaw"
                    else:
                        dyaw = abs((math.degrees(ya - yb) + 180.0) % 360.0 - 180.0)
                        if abs(_angle((np.trace(rel[0]) - 1) / 2) - dyaw) > unknown_yaw_tol_deg:
                            why = "drop_prior_yaw"
                if why:
                    drop.append(pid)
                    st[why] += 1
                else:
                    st["kept_prior"] += 1
                continue
        if a is None or b is None:
            if drop_unknown:
                drop.append(pid)
                st["drop_unknown"] += 1
            else:
                st["kept"] += 1
                st["kept_unknown"] = st.get("kept_unknown", 0) + 1
            continue
        m = np.frombuffer(blob, np.uint32).reshape(r, 2)
        rel = None
        if i1 in has_kp and i2 in has_kp:
            rel = _relative_pose(kp(i1)[m[:, 0]].astype(np.float64), kp(i2)[m[:, 1]].astype(np.float64),
                                 *ref.kd(ims[i1]), *ref.kd(ims[i2]))
        why = None
        if rel is None:
            why = "drop_no_pose"
        else:
            (R1, C1), (R2, C2) = a, b
            Rp = R2.T @ R1                               # reference cam2_from_cam1
            c2 = R1.T @ (C2 - C1)                        # cam2 center in cam1 coords
            base = float(np.linalg.norm(c2))
            if _angle((np.trace(Rp.T @ rel[0]) - 1) / 2) > rot_tol_deg:
                why = "drop_rot"
            elif base >= min_baseline_m and _angle(float(c2 @ rel[1]) / base) > dir_tol_deg:
                why = "drop_dir"
        if why:
            drop.append(pid)
            st["drop_loose" if loose else why] += 1
        else:
            st["kept_loose" if loose else "kept"] += 1
    st["_drop"] = drop
    return st


def route_headings(priors: dict, half: int = 5, min_move_m: float = 0.3) -> dict[str, float]:
    """Route heading yaw (radians) per image from route positions (priors, name order = time order). None if horizontal
    move over half images each side is below min_move_m (stopped / turning in place)."""
    fr = sorted(priors.get("frames", []), key=lambda f: f["image"])
    P = np.array([f["xyz"][:2] for f in fr], float)
    out = {}
    for k, f in enumerate(fr):
        a, b = P[max(0, k - half)], P[min(len(P) - 1, k + half)]
        d = b - a
        if float(np.hypot(*d)) >= min_move_m:
            out[f["image"]] = math.atan2(d[1], d[0])
    return out


def transform_model(model: cmodel.Model, s: float, A: np.ndarray, b: np.ndarray) -> cmodel.Model:
    """New model with similarity x' = s * A @ x + b applied to the whole model (image poses, frames.bin rig poses, 3D
    points). cam_from_world (R, t) -> (R A^T, s t - R A^T b). Same for frames.bin rig_from_world
    (COLMAP 4.x uses frames.bin poses if present. Our rig has one camera, so cam_from_rig = identity)."""
    images = {}
    for iid, im in model.images.items():
        R2 = im.R @ A.T
        images[iid] = cmodel.Image(im.id, rot2qvec(R2), s * im.t - R2 @ b, im.camera_id, im.name, im.xy, im.pid.copy())
    points = {pid: cmodel.Point3D(p.id, s * A @ p.xyz + b, p.rgb, p.error, p.track) for pid, p in model.points.items()}
    frames = None
    if model.frames is not None:
        frames = []
        for fr in model.frames:
            R = cmodel.qvec2rot(fr.pose[:4])
            R2 = R @ A.T
            t2 = s * np.asarray(fr.pose[4:7], float) - R2 @ b
            frames.append(cmodel.Frame(fr.id, fr.rig_id, tuple(map(float, (*rot2qvec(R2), *t2))), list(fr.data)))
    return cmodel.Model(dict(model.cameras), images, points, frames, model.rigs_bytes)


def align_model_to_priors(model: cmodel.Model, priors: dict, level: bool = True) -> tuple[cmodel.Model, dict]:
    """Final model to floor-plan coords: leveling (up = direction most perpendicular to camera right axes)
    + vertical-axis rotation, scale, translation fit to prior positions by robust least squares. Returns the new model
    (points and cameras transformed) and stats. ValueError if fewer than 3 images have priors."""
    pri = _prior_map(priors)
    ims = list(model.images.values())
    if not ims:
        raise ValueError("model has no images")
    R = np.array([im.R.T for im in ims])
    C = np.array([im.center for im in ims])
    P = np.array([pri.get(im.name, np.full(3, np.nan)) for im in ims])
    sim = similarity_to_priors(R, C, P, level)
    if sim is None:
        raise ValueError(f"fewer than 3 images with priors ({int((~np.isnan(P[:, 0])).sum())})")
    s, A, b, st = sim
    new = transform_model(model, s, A, b)
    C2 = s * C @ A.T + b
    d = np.linalg.norm(C2 - P, axis=1)
    ok = ~np.isnan(d)
    st.update({"level": level, "far_1m": int((d[ok] > 1.0).sum()),
               "transform": {"scale": s, "rotation": A.tolist(), "translation": b.tolist()}})
    return new, st
