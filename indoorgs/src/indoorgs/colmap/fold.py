"""Judge from prior-fit statistics whether pass-2 registration folded (part of the model placed in the wrong
spot/direction) + where the problem is.

After register's pass 2, judge on the model after leveling and prior fit (pair_verify.align_model_to_priors):
- far_frac: fraction of images more than far_m from their prior position
- resid_median_m: median prior-fit residual
- teleports: number of speed jumps along capture order (same test as diagnose.find_teleports)
- rot_frac: fraction of images whose camera rotation differs from the pass-1 reference pose (pass1, floor-plan coords)
  by more than rot_tol_deg. Catches mirrored, left-right flipped, or reversed sections where position is close but
  orientation is wrong

Thresholds scaled to route uncertainty (12-01, false alarms on real corridors 1, 2: docs/RESULT_5070_CORRIDOR12.md 3-2,
3-3): With a roughly drawn route (0.5~1 m error), even a correct model has 30% of images > 1 m from priors and median
residual 0.80 m (corridor 2: 0.62 m), so the old fixed thresholds (1 m, 20%) flagged a fold, and retries gave the same
numbers (2~3 hours each).
- route error s = max(path.json sigma_xy, median residual / 1.177, 75th pct residual / 1.665) (2-D normal error
  magnitude = Rayleigh median / 75th percentile). Rough routes have sections with concentrated error (stops, knot
  times), so the tail is long; the 75th pct is used too. Measured values are capped at SIGMA_CAP_M (so far_m stays
  <= 3 m even if a badly folded model inflates residuals)
- far_m = max(1 m, far_sigma x s): sigma 0.5, residual 0.28 (synthetic v4 correct) -> 1.5 m, residual 0.80 (corridor
  1) -> 2.04 m
- median residual threshold = max(fold_resid_m, 2.5 x sigma_xy) (path.json value only, not measured)
- rotation: subtract the median yaw difference per pass-1 piece (model) first. If pass 1 has several pieces, short
  pieces can be tens of degrees off in yaw when fit to a rough route (then all their images count as "rotation
  differs"). Only sections rotated within a piece (folds) count. Per-piece yaw diff is logged only
Teleports do not depend on the route, so unchanged.
Where the problem is: runs of "far images" or "rotation-differs images" along capture order (image number range, median
residual) = segments, median residual per 50 images = blocks. Written to register.json pass2_attempts[].fold and the
log.
"""
from __future__ import annotations

import math

import numpy as np

from . import model as cmodel

ROT_TOL_DEG = 30.0
RAYLEIGH_MEDIAN = 1.1774     # median of 2-D normal error magnitude / sigma
RAYLEIGH_Q75 = 1.6651        # 75th percentile / sigma
SIGMA_CAP_M = 1.0            # upper bound of the measured route error estimate (m)
FAR_MIN_M = 1.0
RESID_SIGMA = 2.5            # median residual threshold = max(fold_resid_m, RESID_SIGMA x sigma_xy)
SEG_GAP = 5                  # gaps of at most this many images between bad images stay one section
SEG_MIN = 5                  # sections shorter than this are not reported
BLOCK = 50


def rot_diff_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (float(np.trace(Ra.T @ Rb)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def route_sigma(priors: dict | None, default: float = 0.5) -> float:
    """Median horizontal sigma in priors.json (= path.json sigma_xy). default if missing."""
    s = [float(f["sigma"][0]) for f in (priors or {}).get("frames", []) if f.get("sigma")]
    return float(np.median(s)) if s else default


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _seq(name: str) -> int | None:
    a = name.split("_")
    try:
        return int(a[1])
    except (IndexError, ValueError):
        return None


def _segments(names: list[str], bad: np.ndarray, d: np.ndarray, rot: np.ndarray, top: int = 8) -> list[dict]:
    """Runs of bad along capture order (name order). Gaps <= SEG_GAP images are joined, runs < SEG_MIN images dropped.
    Largest first."""
    o = np.argsort(names)
    nm = [names[i] for i in o]
    b, dd, rr = bad[o], d[o], rot[o]
    idx = np.where(b)[0]
    segs, cur = [], []
    for k in idx:
        if cur and k - cur[-1] > SEG_GAP + 1:
            segs.append(cur)
            cur = []
        cur.append(k)
    if cur:
        segs.append(cur)
    out = []
    for s in segs:
        if len(s) < SEG_MIN:
            continue
        a, z = s[0], s[-1]
        dv = dd[a:z + 1][~np.isnan(dd[a:z + 1])]
        rv = rr[a:z + 1][~np.isnan(rr[a:z + 1])]
        sa, sz = _seq(nm[a]), _seq(nm[z])
        out.append({"from": nm[a], "to": nm[z], "range": f"#{sa}~#{sz}" if sa is not None else f"{nm[a]}~{nm[z]}",
                    "images": int(z - a + 1), "bad": len(s),
                    "resid_median_m": round(float(np.median(dv)), 3) if len(dv) else None,
                    "rot_median_deg": round(float(np.median(rv)), 1) if len(rv) else None})
    out.sort(key=lambda q: -q["bad"])
    return out[:top]


def _blocks(names: list[str], d: np.ndarray, bad: np.ndarray) -> list[list]:
    """Per BLOCK images [start #, end #, median residual m, bad fraction]."""
    g: dict[int, list] = {}
    for n, x, b in zip(names, d, bad):
        q = _seq(n)
        if q is None:
            continue
        g.setdefault(q // BLOCK, []).append((x, b))
    out = []
    for k in sorted(g):
        xs = np.array([x for x, _ in g[k]], float)
        xs = xs[~np.isnan(xs)]
        out.append([k * BLOCK, k * BLOCK + BLOCK - 1, round(float(np.median(xs)), 2) if len(xs) else None,
                    round(float(np.mean([b for _, b in g[k]])), 2)])
    return out


def fold_metrics(model: cmodel.Model, align: dict, ref_poses: dict | None = None,
                 rot_tol_deg: float = ROT_TOL_DEG, priors: dict | None = None, sigma_xy: float | None = None,
                 far_sigma: float = 3.0, ref_group: dict | None = None) -> dict:
    """model: model fit to priors (floor-plan coords). align: align_model_to_priors stats. ref_poses: {name:
    (R_world_from_cam, center)}. If priors is given, measure each image's distance to its prior and use
    route-error-scaled thresholds (far_m) and sections (else old: align far_1m). ref_group: {name: pass-1 model index}
    subtracts per-piece yaw difference before comparing rotation."""
    from ..stages.diagnose import find_teleports          # single teleport test shared with diagnose
    ims = list(model.images.values())
    names = [im.name for im in ims]
    n_pri = int(align.get("n_priors") or 0)
    far = int(align.get("far_1m") or 0)
    out = {"images": len(ims), "n_priors": n_pri, "far_1m": far,
           "far_frac": round(far / n_pri, 4) if n_pri else None,
           "resid_median_m": round(float(align.get("resid_median_m", float("nan"))), 4)}
    C = np.array([im.center for im in ims]) if ims else np.zeros((0, 3))
    tele = find_teleports(names, C) if ims else []
    out["teleports"] = len(tele)
    if tele:
        out["teleport_at"] = [f"{t['from']}~{t['to']}" for t in tele[:5]]
    d = np.full(len(ims), np.nan)
    if priors and ims:
        pri = {f["image"]: np.asarray(f["xyz"], float) for f in priors.get("frames", [])}
        for k, (nm, c) in enumerate(zip(names, C)):
            if nm in pri:
                d[k] = float(np.linalg.norm(c - pri[nm]))
        ok = ~np.isnan(d)
        if ok.sum():
            s0 = float(sigma_xy) if sigma_xy else route_sigma(priors)
            med = float(np.median(d[ok]))
            q75 = float(np.percentile(d[ok], 75))
            s_meas = max(med / RAYLEIGH_MEDIAN, q75 / RAYLEIGH_Q75)
            s_eff = max(s0, min(s_meas, max(s0, SIGMA_CAP_M)))
            far_m = max(FAR_MIN_M, far_sigma * s_eff)
            nf = int((d[ok] > far_m).sum())
            out.update({"sigma_xy": round(s0, 3), "sigma_eff": round(s_eff, 3), "far_m": round(far_m, 3),
                        "far_n": nf, "far_frac": round(nf / int(ok.sum()), 4), "n_priors": int(ok.sum()),
                        "far_1m": int((d[ok] > 1.0).sum()), "resid_median_m": round(med, 4)})
    rot = np.full(len(ims), np.nan)
    if ref_poses:
        sel = [k for k, nm in enumerate(names) if nm in ref_poses]
        raw = np.array([rot_diff_deg(ref_poses[names[k]][0], ims[k].R.T) for k in sel])
        rot[sel] = raw
        if ref_group:
            # subtract the per-piece median yaw difference (new R ≈ Rz(a) ref R) and re-measure
            yaw: dict[int, list] = {}
            for k in sel:
                M = ims[k].R.T @ ref_poses[names[k]][0].T
                yaw.setdefault(ref_group.get(names[k], -1), []).append(math.atan2(M[1, 0], M[0, 0]))
            off = {}
            for g, v in yaw.items():
                v = np.array(v)
                m0 = math.atan2(np.sin(v).mean(), np.cos(v).mean())
                off[g] = m0 + float(np.median(np.angle(np.exp(1j * (v - m0)))))
            for k in sel:
                rot[k] = rot_diff_deg(_rz(off[ref_group.get(names[k], -1)]) @ ref_poses[names[k]][0], ims[k].R.T)
            out["group_yaw_deg"] = {str(g): round(math.degrees(a), 1) for g, a in sorted(off.items())}
            out["rot_bad_raw"] = int((raw > rot_tol_deg).sum())
        bad = int((rot[sel] > rot_tol_deg).sum())
        out.update({"rot_checked": len(sel), "rot_bad": bad, "rot_frac": round(bad / len(sel), 4) if sel else None})
    if ims and (priors or ref_poses):
        badv = (np.nan_to_num(d, nan=0.0) > out.get("far_m", np.inf)) | (np.nan_to_num(rot, nan=0.0) > rot_tol_deg)
        out["segments"] = _segments(names, badv, d, rot)
        if priors:
            out["blocks"] = _blocks(names, d, badv)
    return out


def judge(m: dict, far_frac: float, resid_m: float, teleports: int, rot_frac: float) -> list[str]:
    """List of fold reasons (empty = not folded). resid_m becomes max(resid_m, 2.5 sigma_xy) if fold_metrics has
    sigma_xy."""
    why = []
    fm = m.get("far_m", 1.0)
    if m.get("far_frac") is not None and m["far_frac"] > far_frac:
        why.append(f"{m['far_frac']:.0%} of images > {fm:.2g} m from prior (limit {far_frac:.0%})")
    r = m.get("resid_median_m")
    lim = max(resid_m, RESID_SIGMA * m["sigma_xy"]) if m.get("sigma_xy") else resid_m
    if r is not None and not math.isnan(r) and r > lim:
        why.append(f"median prior-fit residual {r:.2f} m > {lim:g} m")
    if teleports > 0 and m.get("teleports", 0) >= teleports:
        why.append(f"{m['teleports']} teleports >= {teleports}")
    if m.get("rot_frac") is not None and m["rot_frac"] > rot_frac:
        why.append(f"{m['rot_frac']:.0%} of images rotated > {ROT_TOL_DEG:g}° from pass-1 ref (limit {rot_frac:.0%})")
    return why


def where(m: dict, top: int = 3) -> str:
    """One-line problem-section summary (for the log). Empty string if none."""
    segs = (m or {}).get("segments") or []
    parts = []
    for s in segs[:top]:
        t = f"{s['range']} ({s['bad']}/{s['images']} images"
        if s.get("resid_median_m") is not None:
            t += f", {s['resid_median_m']:.2f} m to prior"
        if s.get("rot_median_deg") is not None:
            t += f", rot diff {s['rot_median_deg']:.0f}°"
        parts.append(t + ")")
    if (m or {}).get("teleport_at"):
        parts.append("teleport " + ", ".join(m["teleport_at"][:3]))
    return "; ".join(parts)


def score(att: dict) -> tuple:
    """Pick an attempt: not folded > smaller fit residual > more registered images. Attempts that failed to fit go
    last."""
    m = att.get("fold") or {}
    r = m.get("resid_median_m")
    r = float("inf") if r is None or (isinstance(r, float) and math.isnan(r)) else r
    return (0 if att.get("aligned") else 1, 1 if att.get("folded") else 0, r, -int(m.get("images", 0)))


def same_result(a: dict | None, b: dict | None) -> bool:
    """Whether two attempts' fold numbers are effectively the same (corridor 2: retries are identical -> stop retrying).
    Median residual within 10%, far-image fraction within 3 pp, teleport count within 2."""
    if not a or not b:
        return False
    try:
        ra, rb = float(a["resid_median_m"]), float(b["resid_median_m"])
        fa, fb = float(a.get("far_frac") or 0), float(b.get("far_frac") or 0)
    except (KeyError, TypeError, ValueError):
        return False
    return (abs(ra - rb) <= 0.1 * max(ra, rb, 1e-9) and abs(fa - fb) <= 0.03
            and abs(int(a.get("teleports", 0)) - int(b.get("teleports", 0))) <= 2)
