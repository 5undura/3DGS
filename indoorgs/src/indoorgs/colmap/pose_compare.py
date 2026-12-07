"""Compare two pose sources (COLMAP model, external poses, route position priors). numpy (+ OpenCV, sqlite for revisit).
Shared by the experiment tool experiments/lingbot/compare_poses.py and register.mode external.

Poses are all {name: (R_world_from_cam (3,3), center C (3,))} (PoseMap).

- align_sim3: source -> reference similarity. Rotation = robust mean of camera orientations (iteratively dropping
  outliers); scale and translation by robust least squares on centers with that rotation (Umeyama-like, rotation from
  orientations only). On a straight corridor positions alone leave rotation about the corridor axis undetermined, so
  orientations are used
- align_to_priors: fit to route positions (priors.json) = pair_verify.similarity_to_priors (gimbal level + yaw, scale,
  translation), same as register
- pose_errors: per-image position (reference units) and rotation (deg) difference after alignment
- teleports: places where a move between sequence neighbors exceeds k x the median step (divided by index gap)
  + rotation jumps
- revisit_pairs / revisit_relative: relative pose difference between sources for image pairs far apart in time
  (index gap > min_gap) but close in place
- revisit_epipolar: epipolar error (px) of each source's poses on distant COLMAP DB pair matches = source-independent
  revisit consistency
- chunk_scale: per section (chunk images) route distance / source distance = scale drift
"""
from __future__ import annotations

import math

import numpy as np

from . import model as cmodel
from .pair_verify import rot2qvec, similarity_to_priors
from .revisit import epipolar_px, seq_no

PoseMap = dict  # name -> (R_wc, C)


# ---------------------------------------------------------------- conversion
def from_model(m: cmodel.Model) -> PoseMap:
    return {im.name: (im.R.T, im.center) for im in m.images.values()}


def from_external(ep) -> PoseMap:
    return {n: (np.asarray(T[:3, :3], float), np.asarray(T[:3, 3], float)) for n, T in ep.c2w.items()}


def apply_sim(p: PoseMap, s: float, A: np.ndarray, b: np.ndarray) -> PoseMap:
    """x' = s A x + b. R_wc' = A R_wc."""
    return {n: (A @ R, s * A @ C + b) for n, (R, C) in p.items()}


def order_names(names) -> list[str]:
    """Sorted by index in f_<index>_... (name order if absent)."""
    return sorted(names, key=lambda n: (seq_no(n) if seq_no(n) is not None else 10 ** 9, n))


def _arr(p: PoseMap, names: list[str]):
    R = np.array([p[n][0] for n in names], float).reshape(-1, 3, 3)
    C = np.array([p[n][1] for n in names], float).reshape(-1, 3)
    return R, C


def _angle_deg(R: np.ndarray) -> np.ndarray:
    """Angles (deg) of rotations (n,3,3)."""
    tr = np.trace(R, axis1=1, axis2=2)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def _polar(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


# ---------------------------------------------------------------- alignment
def align_sim3(src: PoseMap, dst: PoseMap, iters: int = 8, min_rot_deg: float = 2.0, min_pos: float | None = None,
               use_rotation: bool = True) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """Similarity (s, A, b) aligning src to dst: dst ~= s A src + b. Needs 3+ shared images (ValueError).
    use_rotation: rotation from mean camera orientation (default). False: Umeyama on centers only (robust iterations).
    Robust: each round drop images with residual > max(3 x median, threshold). If min_pos is None, dst median step
    x 2."""
    names = [n for n in order_names(src) if n in dst]
    if len(names) < 3:
        raise ValueError(f"only {len(names)} images shared by both sources (need 3+)")
    Rs, Cs = _arr(src, names)
    Rd, Cd = _arr(dst, names)
    if min_pos is None:
        st = np.linalg.norm(np.diff(Cd, axis=0), axis=1)
        min_pos = 2.0 * float(np.median(st)) if len(st) and np.median(st) > 0 else 1e-3
    w = np.ones(len(names), bool)
    A = np.eye(3)
    for _ in range(iters):
        if use_rotation:
            A = _polar(np.einsum("nij,nkj->ik", Rd[w], Rs[w]))           # sum R_d R_s^T
            ra = _angle_deg(np.einsum("ij,njk,nlk->nil", A, Rs, Rd))      # angle of A R_s R_d^T
        else:
            ra = np.zeros(len(names))
        Xs = Cs @ A.T
        if use_rotation:
            mx, my = Xs[w].mean(0), Cd[w].mean(0)
            xc, yc = Xs[w] - mx, Cd[w] - my
            s = float((xc * yc).sum() / max((xc * xc).sum(), 1e-18))
            b = my - s * mx
        else:
            from .revisit import umeyama
            s, A, b = umeyama(Cs[w], Cd[w])
            Xs = Cs @ A.T
        rp = np.linalg.norm(s * Xs + b - Cd, axis=1)
        keep = (rp <= max(3.0 * float(np.median(rp[w])), min_pos)) & (ra <= max(3.0 * float(np.median(ra[w])), min_rot_deg))
        if keep.sum() < 3 or np.array_equal(keep, w):
            break
        w = keep
    st = {"common": len(names), "inliers": int(w.sum()), "scale": float(s),
          "pos_resid_median": float(np.median(rp[w])), "rot_resid_median_deg": float(np.median(ra[w])),
          "method": "rotation+position" if use_rotation else "umeyama"}
    return float(s), A, b, st


def align_to_priors(p: PoseMap, priors: dict, level: bool = True) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """Fit to route positions (gimbal level + yaw, scale, translation; same as register's fit). ValueError if fewer than
    3 images have priors."""
    pri = {f["image"]: np.asarray(f["xyz"], float) for f in priors.get("frames", [])}
    names = [n for n in order_names(p)]
    R, C = _arr(p, names)
    P = np.array([pri.get(n, np.full(3, np.nan)) for n in names], float).reshape(-1, 3)
    sim = similarity_to_priors(R, C, P, level)
    if sim is None:
        raise ValueError(f"fewer than 3 images with route positions ({int((~np.isnan(P[:, 0])).sum())})")
    s, A, b, st = sim
    d = np.linalg.norm(s * C @ A.T + b - P, axis=1)
    ok = ~np.isnan(d)
    st = {**st, "resid_p90_m": float(np.percentile(d[ok], 90)), "far_1m": int((d[ok] > 1.0).sum()),
          "n": int(ok.sum())}
    return float(s), A, b, st


# ---------------------------------------------------------------- errors
def _stats(v: np.ndarray, nd: int = 4) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": round(float(np.median(v)), nd), "p90": round(float(np.percentile(v, 90)), nd),
            "max": round(float(v.max()), nd), "mean": round(float(v.mean()), nd)}


def pose_errors(a: PoseMap, b: PoseMap, worst: int = 10) -> dict:
    """Per-image position/rotation difference between two sources in the same coords. Returns {"pos": stats, "rot_deg":
    stats, "worst": [...], "per_frame": {name: [m, deg]}}."""
    names = [n for n in order_names(a) if n in b]
    if not names:
        return {"pos": {"n": 0}, "rot_deg": {"n": 0}, "worst": [], "per_frame": {}}
    Ra, Ca = _arr(a, names)
    Rb, Cb = _arr(b, names)
    dp = np.linalg.norm(Ca - Cb, axis=1)
    dr = _angle_deg(np.einsum("nji,njk->nik", Ra, Rb))
    o = np.argsort(-dp)[:worst]
    return {"pos": _stats(dp), "rot_deg": _stats(dr, 2),
            "worst": [{"image": names[i], "pos": round(float(dp[i]), 3), "rot_deg": round(float(dr[i]), 2)} for i in o],
            "per_frame": {n: [round(float(x), 4), round(float(y), 3)] for n, x, y in zip(names, dp, dr)}}


def teleports(p: PoseMap, k: float = 6.0, rot_jump_deg: float = 25.0, top: int = 20) -> dict:
    """Teleport if a move between index neighbors exceeds median step (per index) x k x index gap; rotation jump if
    rotation exceeds rot_jump_deg per index."""
    names = order_names(p)
    if len(names) < 3:
        return {"frames": len(names), "median_step": None, "teleports": 0, "rot_jumps": 0, "list": [], "rot_list": []}
    R, C = _arr(p, names)
    seq = np.array([seq_no(n) if seq_no(n) is not None else i for i, n in enumerate(names)], float)
    gap = np.maximum(np.diff(seq), 1.0)
    d = np.linalg.norm(np.diff(C, axis=0), axis=1)
    per = d / gap
    med = float(np.median(per)) if len(per) else 0.0
    ang = _angle_deg(np.einsum("nji,njk->nik", R[:-1], R[1:])) / gap
    bad = np.flatnonzero(d > k * max(med, 1e-9) * gap)
    rb = np.flatnonzero(ang > rot_jump_deg)
    lst = [{"a": names[i], "b": names[i + 1], "step": round(float(d[i]), 4),
            "ratio": round(float(d[i] / max(med * gap[i], 1e-12)), 1)} for i in bad]
    lst.sort(key=lambda x: -x["ratio"])
    rl = [{"a": names[i], "b": names[i + 1], "deg_per_frame": round(float(ang[i]), 1)} for i in rb]
    return {"frames": len(names), "median_step": med, "teleports": int(len(bad)), "rot_jumps": int(len(rb)),
            "list": lst[:top], "rot_list": rl[:top], "k": k}


# ---------------------------------------------------------------- revisit
def revisit_pairs(p: PoseMap, min_gap: int = 30, radius: float = 1.0, max_angle_deg: float = 60.0,
                  max_pairs: int = 5000) -> list[tuple[str, str]]:
    """Pairs far apart in time (index gap > min_gap) but close in place (center distance < radius) with view direction
    difference within max_angle_deg (nearest first)."""
    names = order_names(p)
    if len(names) < 2:
        return []
    R, C = _arr(p, names)
    seq = np.array([seq_no(n) if seq_no(n) is not None else i for i, n in enumerate(names)])
    z = R[:, :, 2]
    cands = []
    for i in range(len(names)):
        d = np.linalg.norm(C[i + 1:] - C[i], axis=1)
        j = np.flatnonzero((d < radius) & (np.abs(seq[i + 1:] - seq[i]) > min_gap)
                           & (z[i + 1:] @ z[i] > math.cos(math.radians(max_angle_deg)))) + i + 1
        cands += [(float(np.linalg.norm(C[jj] - C[i])), names[i], names[jj]) for jj in j]
    cands.sort()
    return [(a, b) for _, a, b in cands[:max_pairs]]


def _rel(p: PoseMap, a: str, b: str):
    Ra, Ca = p[a]
    Rb, Cb = p[b]
    return Ra.T @ Rb, Ra.T @ (Cb - Ca)


def revisit_relative(a: PoseMap, b: PoseMap, pairs: list[tuple[str, str]]) -> dict:
    """Relative pose difference of revisit pairs between two sources aligned to the same coords and scale (translation
    diff: reference units, rotation diff: deg)."""
    dt, dr, used = [], [], []
    for x, y in pairs:
        if x in a and y in a and x in b and y in b:
            Ra, ta = _rel(a, x, y)
            Rb, tb = _rel(b, x, y)
            dt.append(float(np.linalg.norm(ta - tb)))
            dr.append(float(_angle_deg((Ra.T @ Rb)[None])[0]))
            used.append((x, y))
    return {"pairs": len(used), "trans": _stats(np.array(dt)), "rot_deg": _stats(np.array(dr), 2)}


def _image(n: str, R_wc: np.ndarray, C: np.ndarray, iid: int) -> cmodel.Image:
    Rcw = R_wc.T
    return cmodel.Image(iid, rot2qvec(Rcw), -Rcw @ C, 1, n)


def revisit_epipolar(p: PoseMap, pd, focal: float, ok_px: float = 2.0, min_baseline: float = 0.03) -> dict:
    """Epipolar error (px) of this source's poses for each distant DB pair read by revisit.read_pairs. Only pairs where
    both images have poses. Returns {"pairs", "median_px", "p90_px", "ok_frac" (fraction <= ok_px), "per_pair":
    {pair_id: px}}. Pairs with baseline shorter than min_baseline (this source's units) are nan (excluded). Compare two
    sources on the same pair list."""
    out = {}
    for pid, (ia, ib, m) in pd.pairs.items():
        na, nb = pd.names.get(ia), pd.names.get(ib)
        if na not in p or nb not in p or ia not in pd.kp or ib not in pd.kp:
            continue
        ok = (m[:, 0] < len(pd.kp[ia])) & (m[:, 1] < len(pd.kp[ib]))
        e = epipolar_px(_image(na, *p[na], 1), _image(nb, *p[nb], 2), pd.kp[ia][m[ok, 0]], pd.kp[ib][m[ok, 1]],
                        focal, min_baseline)
        if np.isfinite(e):
            out[pid] = e
    v = np.array(list(out.values()), float)
    if not len(v):
        return {"pairs": 0, "per_pair": {}}
    return {"pairs": int(len(v)), "median_px": round(float(np.median(v)), 2), "p90_px": round(float(np.percentile(v, 90)), 2),
            "ok_frac": round(float(np.mean(v <= ok_px)), 4), "ok_px": ok_px, "per_pair": out}


def common_epipolar(results: dict[str, dict], ok_px: float = 2.0) -> dict:
    """Re-summarize per-source revisit_epipolar results over only pairs present in all sources (fair comparison)."""
    keys = None
    for r in results.values():
        k = set(r.get("per_pair", {}))
        keys = k if keys is None else keys & k
    keys = sorted(keys or [])
    out = {"pairs": len(keys)}
    for nm, r in results.items():
        v = np.array([r["per_pair"][k] for k in keys], float)
        out[nm] = {"median_px": round(float(np.median(v)), 2), "p90_px": round(float(np.percentile(v, 90)), 2),
                   "ok_frac": round(float(np.mean(v <= ok_px)), 4)} if len(v) else {}
    return out


# ---------------------------------------------------------------- scale
def chunk_scale(p: PoseMap, ref: dict, chunk: int = 100, min_ref_m: float = 1.0) -> dict:
    """Per chunk images, reference distance / source distance (straight line between section start and end centers).
    ref: {name: xyz} (route, COLMAP). Returns {"ratios": [{"a","b","ref_m","k"}], "median", "spread" (max/min - 1)}.
    Constant scale gives a small spread."""
    names = [n for n in order_names(p) if n in ref]
    rows = []
    for s0 in range(0, max(0, len(names) - 1), chunk):
        a, b = names[s0], names[min(s0 + chunk, len(names) - 1)]
        dr = float(np.linalg.norm(np.asarray(ref[b], float) - np.asarray(ref[a], float)))
        de = float(np.linalg.norm(p[b][1] - p[a][1]))
        if dr >= min_ref_m and de > 1e-9:
            rows.append({"a": a, "b": b, "ref_m": round(dr, 3), "k": round(dr / de, 4)})
    ks = np.array([r["k"] for r in rows], float)
    return {"chunk": chunk, "ratios": rows, "median": round(float(np.median(ks)), 4) if len(ks) else None,
            "spread": round(float(ks.max() / ks.min() - 1.0), 4) if len(ks) >= 2 else None}
