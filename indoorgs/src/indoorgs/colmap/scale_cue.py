"""Real-size cue from video: camera height (how many m above the floor it was shot). Corrects final size when floor-plan
scale is unknown (estimated).

Why: single-camera SfM does not know real size. Registration fits to the floor-plan route (priors), so floor-plan scale
error k (floor-plan coords = k x real) stays in model xy. All route points have the same height (camera_height, default
1.4), so the z constraint does not fight xy scale and only shifts height: after direct fit (pair_verify.fit_to_priors)
mean camera z = 1.4, and the floor sits at 1.4 - k x h_real. So "camera height above floor measured in model / assumed
camera height" = k.

measure_floor(): histogram (2 cm bins) of height difference dz of registered points (track >= 3) relative to the nearest
camera (horizontal)
  -> lowest distinct peak below the camera (at least half the largest peak) = floor; median of points within ±6 cm of
  it. Wall points spread evenly in height as background; the floor (terrazzo, tile joints) is a sharp peak. Higher peaks
  like desk tops are avoided by picking the 'lowest'. Ceiling measured the same way (highest peak above) (log only:
  basement ceilings are pipes/white surfaces, less reliable). Cameras split into CHUNKS groups by capture order, floor
  height per group -> spread = measurement uncertainty.
combine(): inverse-variance weighting of log k between the floor-plan estimate (prior: mean 0, rel_sigma
= plan.source.scale.rel_sigma) and camera-height cues
  (rel_sigma = sqrt((camera_height_sigma / h)^2 + spread^2)). If the cues disagree with the prior by more than 2.5σ,
  the floor-plan estimate is treated as badly wrong and only video cues are used (logged prior_dropped).
"""
from __future__ import annotations

import math

import numpy as np

BIN = 0.02
MIN_TRACK = 3
MAX_R = 8.0              # only points within this horizontal distance of a camera (floor-plan units)
CHUNKS = 6
PEAK_FRAC = 0.5
PROMINENCE = 3.0         # peak / local background
OUTLIER_SIGMA = 2.5
# outside this, treated as a bad measurement and unused (real evacuation-map estimates were off by up to 0.5x)
K_MIN, K_MAX = 0.25, 4.0


def _nearest_cam(xy_pts: np.ndarray, xy_cam: np.ndarray, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    try:
        from scipy.spatial import cKDTree
        d, i = cKDTree(xy_cam).query(xy_pts)
        return np.asarray(i), np.asarray(d)
    except ImportError:
        idx, dist = np.empty(len(xy_pts), int), np.empty(len(xy_pts))
        for a in range(0, len(xy_pts), chunk):
            D = np.linalg.norm(xy_pts[a:a + chunk, None, :] - xy_cam[None], axis=2)
            idx[a:a + chunk] = D.argmin(1)
            dist[a:a + chunk] = D.min(1)
        return idx, dist


def _peak(dz: np.ndarray, lo: float, hi: float, lowest: bool) -> float | None:
    """Among histogram (2 cm) peaks in [lo, hi] more than PROMINENCE times the local background (median over ±30 cm
    excluding center ±8 cm) and at least PEAK_FRAC of the most prominent, the lowest/highest -> median of points within
    ±3 bins. None if none."""
    sel = dz[(dz >= lo) & (dz <= hi)]
    if len(sel) < 20:
        return None
    edges = np.arange(lo, hi + BIN, BIN)
    h, _ = np.histogram(sel, edges)
    k = np.array([1, 2, 3, 2, 1], float)
    hs = np.convolve(h, k / k.sum(), mode="same")
    pad = np.pad(hs, 15, mode="edge")
    cand = []
    for i in range(1, len(hs) - 1):
        if not (hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] > 0):
            continue
        win = np.r_[pad[i:i + 11], pad[i + 20:i + 31]]       # i-15..i-5, i+5..i+15
        bg = float(np.median(win))
        if hs[i] >= PROMINENCE * bg + 4:
            cand.append((i, hs[i] - bg))
    if not cand:
        return None
    top = max(v for _, v in cand)
    good = [i for i, v in cand if v >= PEAK_FRAC * top]
    i = min(good) if lowest else max(good)
    c = (edges[i] + edges[i + 1]) / 2
    near = sel[np.abs(sel - c) <= 3 * BIN]
    return float(np.median(near)) if len(near) else float(c)


def measure_floor(C: np.ndarray, X: np.ndarray, track_len: np.ndarray | None = None,
                  h_guess: float = 1.4) -> dict:
    """C: camera centers (capture order, N,3), X: 3D points (M,3). z up (leveled model).
    Returns {"ok", "floor_z", "ceiling_z", "cam_height", "cam_height_chunks", "spread_rel", "n_floor", "n_points",
    "reason"}."""
    C, X = np.asarray(C, float), np.asarray(X, float)
    out: dict = {"ok": False, "n_points": int(len(X))}
    if len(C) < 5 or len(X) < 50:
        out["reason"] = "too few cameras/points"
        return out
    if track_len is not None:
        X = X[np.asarray(track_len) >= MIN_TRACK]
    idx, dist = _nearest_cam(X[:, :2], C[:, :2])
    keep = dist < MAX_R
    X, idx = X[keep], idx[keep]
    dz = X[:, 2] - C[idx, 2]
    span = 4.0 * max(h_guess, 0.5)
    f = _peak(dz, -span, -0.3 * h_guess, lowest=True)
    if f is None:
        out["reason"] = "no floor point peak below cameras (floor not visible or textureless)"
        return out
    n_floor = int((np.abs(dz - f) <= 3 * BIN).sum())
    chunks = []
    order = np.arange(len(C))
    for part in np.array_split(order, min(CHUNKS, max(1, len(C) // 10))):
        m = np.isin(idx, part)
        g = _peak(dz[m], f - 0.25 * h_guess, f + 0.25 * h_guess, lowest=True) if m.sum() >= 40 else None
        if g is not None:
            chunks.append(-g)
    ch = np.array(chunks, float)
    n_parts = min(CHUNKS, max(1, len(C) // 10))
    if n_parts >= 3 and len(ch) < 2:
        out["reason"] = f"floor peak seen in only {len(ch)} of {n_parts} capture chunks (unreliable)"
        return out
    h = -f
    spread = float(1.4826 * np.median(np.abs(ch - np.median(ch))) / h) if len(ch) >= 3 else 0.1
    c = _peak(dz, 0.2 * h_guess, span, lowest=False)
    floor_z = float(np.median(X[np.abs(dz - f) <= 3 * BIN, 2]))
    out.update({"ok": True, "floor_z": floor_z, "cam_height": h, "cam_height_chunks": [round(v, 4) for v in chunks],
                "spread_rel": spread, "n_floor": n_floor,
                "ceiling_z": (floor_z + h + c) if c is not None else None,
                "room_height": (h + c) if c is not None else None})
    return out


STEP_GUESS = 0.08       # m between consecutive kept frames (slow walk at the extract defaults), for unit_free


ROOM_GUESS = 2.8        # m, vertical extent of the points (floor to ceiling) for the second unit guess
CONSISTENT = math.log(1.6)   # measured camera height within 1.6x of the assumed one = the unit guess was right


def _scaled(C, X, track_len, h_guess, s0):
    out = measure_floor(C * s0, X * s0, track_len, h_guess)
    for k in ("floor_z", "cam_height", "ceiling_z", "room_height"):
        if out.get(k) is not None:
            out[k] = out[k] / s0
    if out.get("cam_height_chunks"):
        out["cam_height_chunks"] = [round(v / s0, 6) for v in out["cam_height_chunks"]]
    out["unit_guess"] = s0
    return out


def _miss(out, s0, h_guess):
    """How far the camera height measured at unit guess s0 is from the assumed one (log ratio; inf = no floor)."""
    if not out.get("ok") or not out.get("cam_height") or out["cam_height"] <= 0:
        return math.inf
    return abs(math.log(out["cam_height"] * s0 / h_guess))


def measure_floor_any_unit(C: np.ndarray, X: np.ndarray, track_len: np.ndarray | None = None,
                           h_guess: float = 1.4) -> dict:
    """measure_floor for models in arbitrary units (no floor plan fit): the search works in metres (2 cm bins, 8 m
    radius, floor 0.3-4x the assumed camera height below), so measure on a copy scaled by a unit guess and scale the
    lengths back. First guess: median camera step = STEP_GUESS m. That is off when frames are sparse (photo folders,
    every 15th frame) or the camera mostly turns on the spot (small rooms); then the floor falls outside the search
    window or a wrong peak is taken. So if the camera height measured at the first guess is not within 1.6x of the
    assumed one, also try: vertical extent of the points = ROOM_GUESS m, and the step guess x 1/4 and x 4, and keep the
    most consistent. The kept guess is refined once (re-measured at the scale its own floor implies) so bins and windows
    are in metres. Adds "unit_guess" (the factor used) and "unit_guess_from"."""
    C, X = np.asarray(C, float), np.asarray(X, float)
    step = np.linalg.norm(np.diff(C, axis=0), axis=1) if len(C) > 1 else np.zeros(0)
    step = step[step > 0]
    s_step = STEP_GUESS / float(np.median(step)) if len(step) else 1.0
    out = _scaled(C, X, track_len, h_guess, s_step)
    out["unit_guess_from"] = "camera step"
    if _miss(out, s_step, h_guess) <= CONSISTENT or len(X) < 50:
        return out
    guesses = [("camera step", s_step)]
    Z = X[np.asarray(track_len) >= MIN_TRACK, 2] if track_len is not None and len(track_len) == len(X) else X[:, 2]
    if len(Z) >= 50:
        ext = float(np.subtract(*np.percentile(Z, [98, 2])))
        if ext > 0:
            guesses.append(("point height extent", ROOM_GUESS / ext))
    guesses += [("camera step x1/4", s_step / 4), ("camera step x4", s_step * 4)]
    best, best_miss = out, _miss(out, s_step, h_guess)
    for name, s0 in guesses[1:]:
        o = _scaled(C, X, track_len, h_guess, s0)
        o["unit_guess_from"] = name
        mi = _miss(o, s0, h_guess)
        if mi < best_miss:
            best, best_miss = o, mi
    if not math.isfinite(best_miss):
        return out
    s1 = h_guess / best["cam_height"]                        # the scale this floor implies
    o = _scaled(C, X, track_len, h_guess, s1)
    if _miss(o, s1, h_guess) <= best_miss:
        o["unit_guess_from"] = best["unit_guess_from"] + ", refined"
        best = o
    best["unit_guess_tried"] = [[n, round(s, 6)] for n, s in guesses]
    return best


def measure_model(model, h_guess: float = 1.4) -> dict:
    """cmodel.Model -> measure_floor (cameras in name order = capture order)."""
    ims = sorted(model.images.values(), key=lambda im: im.name)
    C = np.array([im.center for im in ims]) if ims else np.zeros((0, 3))
    pts = list(model.points.values())
    X = np.array([p.xyz for p in pts]) if pts else np.zeros((0, 3))
    tl = np.array([len(p.track) for p in pts]) if pts else None
    return measure_floor(C, X, tl, h_guess)


def camera_cue(meas: dict, h_assumed: float, cam_sigma_m: float) -> dict | None:
    """Floor measurement -> scale cue {"k", "rel_sigma", "h_model", "h_assumed"}. k = floor-plan coords / real."""
    if not meas.get("ok") or h_assumed <= 0:
        return None
    k = meas["cam_height"] / h_assumed
    rs = math.sqrt((cam_sigma_m / h_assumed) ** 2 + meas.get("spread_rel", 0.1) ** 2)
    return {"k": k, "rel_sigma": rs, "h_model": meas["cam_height"], "h_assumed": h_assumed}


def combine(prior_rel_sigma: float, cues: list[dict], outlier_sigma: float = OUTLIER_SIGMA) -> dict:
    """Floor-plan scale prior (log k ~ N(0, σp)) + cues (log k_i ~ N(log k, σ_i)) -> {"k", "rel_sigma", "factor",
    "prior_dropped", "used", "message"}. factor = 1/k = multiplier for final size."""
    cues = [c for c in cues if c and K_MIN <= c["k"] <= K_MAX]
    if not cues:
        return {"k": 1.0, "rel_sigma": prior_rel_sigma, "factor": 1.0, "prior_dropped": False, "used": 0,
                "message": "no scale cue found in video; keeping floor-plan estimated scale"}
    w = np.array([1 / c["rel_sigma"] ** 2 for c in cues])
    lk = np.array([math.log(c["k"]) for c in cues])
    lc, sc = float((w * lk).sum() / w.sum()), 1 / math.sqrt(w.sum())
    dropped = abs(lc) > outlier_sigma * math.sqrt(sc ** 2 + prior_rel_sigma ** 2)
    if dropped:
        lk_post, s_post = lc, sc
    else:
        wp = 1 / prior_rel_sigma ** 2
        lk_post = (w * lk).sum() / (w.sum() + wp)
        s_post = 1 / math.sqrt(w.sum() + wp)
    k = math.exp(lk_post)
    msg = (f"scale from video: camera height gives floor plan = {k:.3f}x real, x{1 / k:.3f} (±{s_post * 100:.0f}%)"
           + ("; far from floor-plan estimate, video value only" if dropped else ""))
    return {"k": k, "rel_sigma": s_post, "factor": 1 / k, "prior_dropped": bool(dropped), "used": len(cues),
            "k_cues": math.exp(lc), "message": msg}


def plan_for_section(plan, colmap_dir):
    """If register moved the floor for a section by floor-plan scale estimate (register.json scale_cue.applied), convert
    plan heights (ceiling, door, guessed real m) to floor-plan coords: height above floor x k (k = camera-height cue).
    xy unchanged. Returns (plan, k or None). Original plan.json is not modified. Used by walls, snap, cleanup, fill (to
    put the ceiling plane near the real model ceiling; otherwise with k=1.3 the ceiling sits 0.8 m low)."""
    import copy
    from pathlib import Path

    from .. import schemas
    f = Path(colmap_dir) / "register.json"
    try:
        sc = (schemas.read_json(f).get("scale_cue") or {}) if f.exists() else {}
    except Exception:  # noqa: BLE001
        return plan, None
    cue = sc.get("cue") or {}
    if not sc.get("applied") or not cue.get("k"):
        return plan, None
    k = float(cue["k"])
    p2 = copy.deepcopy(plan)
    for r in p2.rooms:
        if r.ceiling_z is not None:
            r.ceiling_z = r.floor_z + (r.ceiling_z - r.floor_z) * k
    for d in p2.doors:
        d.height = d.height * k
    return p2, k
