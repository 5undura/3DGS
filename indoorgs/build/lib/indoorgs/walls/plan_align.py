"""Floor plan walls as the scale/level reference: refit the similarity transform fitted planes (model coords) -> plan
planes (plan coords).

Registration puts the model in plan coords by matching the hand-drawn path (priors), so the path's scale error remains
(e2e_v4: 4.8% too small -> side walls 5-7 cm, ceiling 11 cm inward). Tape-measured plan dimensions are more accurate
than the path, so when opposing plane pairs are fitted, refit the model -> plan similarity (scale s, rotation R,
translation t) from plane positions. Floor/ceiling/wall normals also fix the level (tilt).

  x_plan = s R (x - c) + c + t       c = pivot (mean camera center, else mean of fitted plane centers)

1) Rotation: fitted plane normals n_f to plan normals n_p (weighted Kabsch/Wahba). Only planes whose tilt was actually
  fitted
   (offset_only/clamped planes have no or clipped normal info, so excluded). No rotation if it exceeds MAX_ROT_DEG.
2) Scale/translation: per plane n_p·(s R(p_f - c) + c + t) = d_p  (p_f = fitted plane center). Weighted least squares
  for the 4 unknowns (s, t),
   a weak prior (s = 1, t = 0) keeps directions with no planes unchanged. Planes whose leave-one-out prediction
   residual exceeds OUTLIER_M + REL_TOL x (distance from pivot to plane) are dropped one at a time, largest first
   (while a pair remains).
3) Apply condition (apply): at least one opposing fitted plane pair remains (scale is measurable), |s - 1| ≤
  MAX_SCALE_DEV,
   |t| ≤ MAX_SHIFT_M. Otherwise only recorded.

Planes used: sources ("fit", "fit_scaled"). "infer" planes already carry plan dimensions, so they have no scale info
and are not used. "plan" planes are ones that could not be fitted.

The transform is only recorded in walls/planes.json "plan_align"; training/snap/repair stay in model coords (fitted
planes are in model coords too, so they agree). merge multiplies by this matrix when placing a plan-coords section PLY
in building coords (when walls.plan_align is on). Original PLYs and models are untouched.
"""
from __future__ import annotations

import math

import numpy as np

from .planes import Plane, WALL

__all__ = ["fit_plan_align", "apply_to_plane", "MAX_ROT_DEG", "MAX_SCALE_DEV", "MAX_SHIFT_M", "OUTLIER_M"]

SOURCES = ("fit", "fit_scaled")
MAX_ROT_DEG = 3.0          # larger rotations are not fitted (same size as refine max_tilt_deg; gimbal already levels)
MAX_SCALE_DEV = 0.15       # do not apply if |s - 1| exceeds this (same as refine.MAX_SCALE_DEV)
# do not apply if the translation exceeds this (plan-coords registration is already within 1 m)
MAX_SHIFT_M = 1.0
# drop and refit if the leave-one-out residual exceeds this + REL_TOL x distance (misdetected plane)
OUTLIER_M = 0.15
# tolerance proportional to distance (pivot -> plane) (plan tape error/scale diff, same as refine.SCALE_WARN)
REL_TOL = 0.02
PRIOR_W = 1e-3             # prior weight (relative to total plane weight)


def _center(p: Plane) -> np.ndarray:
    if p.polygon is not None and len(p.polygon) >= 3:
        xy = np.asarray(p.polygon, float)
        c = np.array([xy[:, 0].mean(), xy[:, 1].mean(), 0.0])
        c[2] = (p.d - p.n[0] * c[0] - p.n[1] * c[1]) / p.n[2] if abs(p.n[2]) > 1e-6 else p.origin[2]
        return c
    return p.point(p.size[0] / 2, p.size[1] / 2)


def _weight(p: Plane, info: dict) -> float:
    cov = info.get("coverage")
    cov = float(cov) if isinstance(cov, (int, float)) and cov > 0 else 0.5
    return math.sqrt(max(p.area(), 1e-3)) * cov


def _kabsch(A: np.ndarray, B: np.ndarray, w: np.ndarray) -> np.ndarray:
    """R mapping A[i] -> B[i] (unit vectors) by weighted least squares."""
    H = (A * w[:, None]).T @ B
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])
    return Vt.T @ D @ U.T


def _rot_deg(R: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def _opposite_pairs(ids: list[str], planes: dict[str, Plane]) -> list[tuple[str, str]]:
    out = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            pa, pb = planes[a], planes[b]
            if pa.room == pb.room and float(pa.n @ pb.n) < -0.996:   # opposite by more than 175 deg
                out.append((a, b))
    return out


def _solve_st(rows, R, c, w):
    """rows: [(n_p, p_f, d_p)]. Returns s, t."""
    A, y = [], []
    for n_p, p_f, d_p in rows:
        q = R @ (p_f - c)
        A.append([float(n_p @ q), *n_p])
        y.append(float(d_p - n_p @ c))
    A, y = np.asarray(A), np.asarray(y)
    lam = PRIOR_W * float(w.sum())
    # prior: s = 1, t = 0
    Ap = np.vstack([A * np.sqrt(w)[:, None], math.sqrt(lam) * np.eye(4)])
    yp = np.concatenate([y * np.sqrt(w), math.sqrt(lam) * np.array([1.0, 0, 0, 0])])
    sol, *_ = np.linalg.lstsq(Ap, yp, rcond=None)
    return float(sol[0]), sol[1:].astype(float)


def matrix(s: float, R: np.ndarray, t: np.ndarray, c: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = c + t - s * R @ c
    return M


def apply_to_plane(M: np.ndarray, p: Plane) -> Plane:
    """Apply similarity transform M to a plane (normal, origin, axes, size, holes, polygon)."""
    A = M[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    R = A / s
    n = R @ p.n
    o = A @ p.origin + M[:3, 3]
    U, V = R @ p.U, R @ p.V
    poly = None
    if p.polygon is not None:
        poly = [tuple((A @ np.array([x, y, p.origin[2]]) + M[:3, 3])[:2]) for x, y in p.polygon]
    return Plane(p.id, p.kind, p.room, n, float(n @ o), o, U, V, (p.size[0] * s, p.size[1] * s),
                 [tuple(v * s for v in h) for h in p.holes], poly)


def _residuals(ids, plan_by, fit_by, M):
    out = {}
    for pid in ids:
        q = apply_to_plane(M, fit_by[pid]) if M is not None else fit_by[pid]
        pp = plan_by[pid]
        out[pid] = float(pp.signed_dist(_center(q)))   # + = farther into the room than the plan plane
    return out


def fit_plan_align(plan_planes: list[Plane], fitted: list[Plane], infos: list[dict], *,
                   centers: np.ndarray | None = None, sources=SOURCES, max_rot_deg: float = MAX_ROT_DEG,
                   max_scale_dev: float = MAX_SCALE_DEV, max_shift_m: float = MAX_SHIFT_M,
                   outlier_m: float = OUTLIER_M, rel_tol: float = REL_TOL, skip_kinds=()) -> dict:
    """Returns {"apply", "matrix_4x4", "scale", "rot_deg", "tilt_before_deg", "tilt_after_deg", "shift_m", "pivot",
    "planes_used", "dropped", "pairs", "resid_before_m", "resid_after_m", "rms_before_m", "rms_after_m", "message"}.
    resid = signed distance from fitted plane center to plan plane (before/after transform, plan coords).
    skip_kinds: plane kinds to skip (if plan size is estimated, ("ceiling",): ceiling height is a guessed m,
    inconsistent with plan scale)."""
    src = {i["id"]: i for i in infos}
    plan_by = {p.id: p for p in plan_planes}
    fit_by = {q.id: q for q in fitted}
    ids = [q.id for q in fitted if (src.get(q.id) or {}).get("source") in sources and q.id in plan_by
           and q.kind not in skip_kinds]
    out = {"apply": False, "matrix_4x4": np.eye(4).tolist(), "scale": 1.0, "rot_deg": 0.0, "shift_m": 0.0,
           "planes_used": [], "dropped": [], "pairs": [], "sources": list(sources), "message": ""}
    out["resid_before_m"] = {k: round(v, 4) for k, v in _residuals(ids, plan_by, fit_by, None).items()}
    if not ids:
        out["message"] = "plan transform skipped: no fitted planes"
        return out
    w_all = {pid: _weight(fit_by[pid], src[pid]) for pid in ids}
    c = (np.asarray(centers, float).mean(0) if centers is not None and len(centers)
         else np.mean([_center(fit_by[i]) for i in ids], 0))
    c = np.asarray(c, float)
    # 1) rotation (only planes whose tilt was actually fitted)
    rid = [i for i in ids if not src[i].get("offset_only") and not src[i].get("clamped")]
    R = np.eye(3)
    rot_note = ""
    if len(rid) >= 2:
        A = np.array([fit_by[i].n for i in rid])
        B = np.array([plan_by[i].n for i in rid])
        # at least 2 non-parallel normals
        if np.linalg.norm(np.cross(A[:, None, :], A[None, :, :]), axis=-1).max() > 0.1:
            R = _kabsch(A, B, np.array([w_all[i] for i in rid]))
        if _rot_deg(R) > max_rot_deg:
            rot_note = f"rotation {_rot_deg(R):.1f} deg > {max_rot_deg:g} deg, rotation skipped"
            R = np.eye(3)
    # 2) scale/translation (+ drop misdetected planes one at a time: among planes whose leave-one-out prediction
    #   residual
    #    exceeds outlier_m + rel_tol x (distance from pivot to plane), the largest. Distance term = plan tape error
    #    growing over long spans)
    def solve(sub):
        rows = [(plan_by[i].n, _center(fit_by[i]), plan_by[i].d) for i in sub]
        s_, t_ = _solve_st(rows, R, c, np.array([w_all[i] for i in sub]))
        return s_, t_, matrix(s_, R, t_, c)

    use = list(ids)
    dropped = []
    while len(use) > 3:
        worst, worst_x = None, 0.0
        for i in use:
            rest = [k for k in use if k != i]
            if not _opposite_pairs(rest, plan_by):
                continue
            pred = _residuals([i], plan_by, fit_by, solve(rest)[2])[i]
            lim = outlier_m + rel_tol * abs(float(plan_by[i].signed_dist(c)))
            if abs(pred) > lim and abs(pred) - lim > worst_x:
                worst, worst_x = i, abs(pred) - lim
                worst_pred = pred
        if worst is None:
            break
        dropped.append({"id": worst, "pred_resid_m": round(float(worst_pred), 4)})
        use = [k for k in use if k != worst]
    s, t, M = solve(use)
    pairs = _opposite_pairs(use, plan_by)
    # tilt: angle of the floor normal away from +z (before/after transform)
    fl = [i for i in use if fit_by[i].kind != WALL and i in rid]

    def tilt(Rm):
        if not fl:
            return None
        ang = []
        for i in fl:
            n = Rm @ fit_by[i].n
            ang.append(math.degrees(math.acos(min(1.0, abs(float(n @ plan_by[i].n))))))
        return round(float(np.mean(ang)), 3)

    shift = float(np.linalg.norm(t))
    res_after = _residuals(ids, plan_by, fit_by, M)
    rb = np.array([out["resid_before_m"][i] for i in use])
    ra = np.array([res_after[i] for i in use])
    out.update(matrix_4x4=[[round(float(v), 8) for v in row] for row in M], scale=round(s, 5),
               rot_deg=round(_rot_deg(R), 3), shift_m=round(shift, 4), pivot=[round(float(v), 4) for v in c],
               tilt_before_deg=tilt(np.eye(3)), tilt_after_deg=tilt(R), planes_used=use, dropped=dropped,
               pairs=[list(p) for p in pairs], resid_after_m={k: round(v, 4) for k, v in res_after.items()},
               rms_before_m=round(float(np.sqrt(np.mean(rb ** 2))), 4),
               rms_after_m=round(float(np.sqrt(np.mean(ra ** 2))), 4))
    why = []
    if not pairs:
        why.append("no opposing fitted plane pair (scale not measurable)")
    if abs(s - 1) > max_scale_dev:
        why.append(f"scale {s:.3f} deviates from 1 by more than {max_scale_dev * 100:.0f}% (misfitted plane?)")
    if shift > max_shift_m:
        why.append(f"translation {shift:.2f} m > {max_shift_m:g} m")
    out["apply"] = not why
    head = (f"plan-based transform: scale {s:.4f}, rot {out['rot_deg']:.2f} deg, shift {shift * 100:.1f} cm, "
            f"plane residual RMS {out['rms_before_m'] * 100:.1f} -> {out['rms_after_m'] * 100:.1f} cm")
    out["message"] = (head + ("" if not why else " / not applied: " + "; ".join(why))
                      + (f" / {rot_note}" if rot_note else ""))
    return out
