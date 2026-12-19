"""Section placement helpers (12-05, used by merge). Places sections registered without a walking route
(old registration import, LingBot without path) in floor plan coordinates.

1) layout_v4 input conversion (an older per-section layout file format)
   - matrix = COLMAP model coordinates -> old building coordinates.
     "_convention": "Brush/3DGS y-down: floor y=0, up=-y, 1 unit=1 m".
   - IndoorGS floor plan coordinates are z-up (x right, y up on the plan, floor z = 0).
     Fixed y-down -> z-up rotation AX = [x=X, y=Z, z=-Y] (the only one with determinant +1: z = -Y, x = X gives y = Z).
     merge.layout_axes (auto = only when a floor plan exists).
   - The horizontal origin/orientation of old building coordinates differs from the floor plan (plan.json) ->
     give G (building z-up -> plan) as top-level "to_plan_4x4" or "to_plan": {"yaw_deg", "shift": [x, y(, z)], "scale"},
     or with merge.layout_to_plan auto, for each layout section with captured rooms (scope.json, project.yaml rooms),
     pair mean camera center -> room floor center and fit yaw + shift (2D Umeyama, 2+ rooms; 1 room = shift only;
     scale fixed at 1. With 3+, drop the one with the largest residual and refit).
   - Final start placement M = G AX M_v4. Merge's seam image alignment then refines it by attaching to neighbors
     (corridor etc.) (if within 3 m / 20° of the start placement).
2) Room hint placement (room_hint): rough placement of an unplaced section from its chosen captured room.
   Gimbal level (pair_verify.level_rotation) -> scale from camera height (scale_cue.measure_floor, h = camera_height)
   -> 4 orientations (90° apart) aligning the dominant horizontal direction of wall-band points (floor + 0.4..1.9 m)
      to the room polygon's longest edge
   -> per orientation, start with mean camera center = room center and refine translation only by
      point -> room wall segment distance (a few iterations)
   -> score = fraction of points within 0.15 m of wall segments - fraction of cameras outside the room
      + bonus for start/end near a door (videos usually start and end at a door).
   Rectangular rooms score similarly at 180° (recorded as ambiguous); fix with seam image alignment or
   "manual position adjust".
"""
from __future__ import annotations

import math
import re

import numpy as np

AX_Y_DOWN = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, -1.0, 0, 0], [0, 0, 0, 1.0]])   # (X,Y,Z) y-down -> (X, Z, -Y)
AX_Y_UP = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]])     # (X,Y,Z) y-up  -> (X, -Z, Y)


# ---------------------------------------------------------------- layout_v4 conversion

def room_aspect(room) -> float:
    """Long / short side of a plan room's floor (principal axes): a corridor is long and narrow whatever it is called
    (P14-8)."""
    P = np.asarray(room.floor, float)
    if len(P) < 3:
        return 1.0
    Q = P - P.mean(0)
    _, _, Vt = np.linalg.svd(Q, full_matrices=False)
    ext = np.ptp(Q @ Vt.T, axis=0)
    return float(ext.max() / max(ext.min(), 1e-6))

def up_axis(d: dict) -> str | None:
    """Up axis of the input layout: "-y" | "y" | "z" | None (unknown). Top-level "up_axis" first,
    else from the "_convention" text."""
    u = d.get("up_axis")
    if u in ("-y", "y", "z"):
        return u
    txt = str(d.get("_convention", "")).lower()
    if re.search(r"y[\s_-]*down|up\s*=\s*-y", txt):
        return "-y"
    if re.search(r"y[\s_-]*up|up\s*=\s*\+?y\b", txt):
        return "y"
    if re.search(r"z[\s_-]*up", txt):
        return "z"
    return None


def axes_matrix(up: str | None) -> np.ndarray:
    return {"-y": AX_Y_DOWN, "y": AX_Y_UP}.get(up, np.eye(4)).copy()


def rot_z(yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    return M


def to_plan_given(d: dict) -> tuple[np.ndarray | None, dict]:
    """Building -> plan transform given in the input. (None, {}) if absent."""
    if d.get("to_plan_4x4") is not None:
        M = np.asarray(d["to_plan_4x4"], float)
        if M.shape != (4, 4):
            raise ValueError("to_plan_4x4 must be 4x4")
        return M, {"how": "given", "key": "to_plan_4x4"}
    tp = d.get("to_plan")
    if isinstance(tp, dict):
        sh = [float(v) for v in (tp.get("shift") or [0.0, 0.0])]
        sh = (sh + [0.0, 0.0, 0.0])[:3]
        s = float(tp.get("scale", 1.0))
        M = rot_z(float(tp.get("yaw_deg", 0.0)))
        M[:3, :3] *= s
        M[:3, 3] = sh
        return M, {"how": "given", "key": "to_plan", **{k: tp.get(k) for k in ("yaw_deg", "shift", "scale")}}
    return None, {}


def polygon_centroid(poly) -> tuple[np.ndarray, float]:
    """Area centroid (2,) and area of a floor polygon."""
    P = np.asarray(poly, float)[:, :2]
    x, y = P[:, 0], P[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y2 - x2 * y
    a = cr.sum() / 2.0
    if abs(a) < 1e-12:
        return P.mean(0), 0.0
    return np.array([((x + x2) * cr).sum(), ((y + y2) * cr).sum()]) / (6.0 * a), abs(a)


def rooms_centroid(plan, ids) -> tuple[np.ndarray, float] | None:
    """For several rooms, area-weighted mean (2,) and mean floor_z."""
    rs = [r for r in plan.rooms if r.id in set(ids)]
    if not rs:
        return None
    cs = [polygon_centroid(r.floor) for r in rs]
    w = np.array([max(a, 1e-6) for _, a in cs])
    c = (np.array([c for c, _ in cs]) * w[:, None]).sum(0) / w.sum()
    return c, float(np.mean([r.floor_z for r in rs]))


def fit_2d(src: np.ndarray, dst: np.ndarray, allow_scale: bool = False) -> tuple[float, float, np.ndarray]:
    """dst ~= s R(yaw) src + t (2D). Returns (yaw_deg, s, t (2,)). With 1 point, translation only."""
    src, dst = np.asarray(src, float).reshape(-1, 2), np.asarray(dst, float).reshape(-1, 2)
    if len(src) == 1:
        return 0.0, 1.0, dst[0] - src[0]
    ms, md = src.mean(0), dst.mean(0)
    a = (src[:, 0] - ms[0]) + 1j * (src[:, 1] - ms[1])
    b = (dst[:, 0] - md[0]) + 1j * (dst[:, 1] - md[1])
    z = (np.conj(a) * b).sum()
    yaw = math.atan2(z.imag, z.real)
    s = float(abs(z) / max((np.abs(a) ** 2).sum(), 1e-12)) if allow_scale else 1.0
    c, sn = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -sn], [sn, c]])
    t = md - s * R @ ms
    return math.degrees(yaw), s, t


def fit_to_plan_rooms(pairs: list[tuple[str, np.ndarray, np.ndarray, float]], allow_scale: bool = False,
                      drop_k: float = 2.5, drop_min_m: float = 1.0) -> tuple[np.ndarray | None, dict]:
    """pairs = [(section, mean building z-up camera center (3,), room center (2,), room floor_z)]
    -> G 4x4 (building -> plan), record.
    With 3+, drop the single largest one whose residual exceeds both median x drop_k and drop_min_m, and refit."""
    if not pairs:
        return None, {"how": "none", "reason": "no layout section with a captured room"}
    names = [p[0] for p in pairs]
    S = np.array([p[1][:2] for p in pairs], float)
    D = np.array([p[2] for p in pairs], float)
    use = np.ones(len(pairs), bool)
    dropped = []
    for _ in range(2):
        yaw, s, t = fit_2d(S[use], D[use], allow_scale and use.sum() >= 3)
        c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        R = np.array([[c, -sn], [sn, c]])
        res = np.linalg.norm(S @ R.T * s + t - D, axis=1)
        if use.sum() >= 3:
            i = int(np.argmax(np.where(use, res, -1)))
            med = float(np.median(res[use]))
            if res[i] > max(drop_k * med, drop_min_m):
                use[i] = False
                dropped.append(names[i])
                continue
        break
    G = rot_z(yaw)
    G[:3, :3] *= s
    G[:2, 3] = t
    # height: old building floor = 0 (y-down floor y=0) -> mean room floor_z
    G[2, 3] = float(np.mean([p[3] for p, u in zip(pairs, use) if u]))
    rec = {"how": "rooms" if use.sum() >= 2 else "rooms_shift_only", "n": int(use.sum()), "yaw_deg": round(yaw, 3),
           "scale": round(s, 5), "shift": [round(float(v), 4) for v in G[:3, 3]],
           "resid_m": {n: round(float(r), 3) for n, r in zip(names, res)}, "dropped": dropped,
           "rms_m": round(float(np.sqrt(np.mean(res[use] ** 2))), 3)}
    if use.sum() < 2:
        rec["note"] = "one room only: shift only, orientation unknown. Pick a second room to fix orientation"
    return G, rec


def convert_layout(d: dict, mats: dict[str, np.ndarray], *, has_plan: bool, axes_mode: str = "auto",
                   to_plan_mode: str = "auto", plan=None, rooms_of=None, cameras_of=None,
                   log=lambda m: None) -> tuple[dict[str, np.ndarray], dict]:
    """layout_v4 matrices {section: M_v4} -> {section: G AX M_v4}. rooms_of(section) -> captured room ids (manual only),
    cameras_of(section) -> camera centers in model coordinates (N,3) or None. Record dict (layout.json "layout_input")."""
    up = up_axis(d)
    conv = axes_mode == "z_up" or (axes_mode == "auto" and has_plan)
    rec: dict = {"format": "layout_v4", "up_axis": up, "axes_mode": axes_mode}
    if conv and up in ("-y", "y"):
        AX = axes_matrix(up)
        rec["axes_applied"] = f"{up} -> z (x=X, y={'Z' if up == '-y' else '-Z'}, z={'-Y' if up == '-y' else 'Y'})"
    else:
        AX = np.eye(4)
        rec["axes_applied"] = None
        if conv and up is None:
            rec["axes_note"] = "up axis unknown (no _convention/up_axis), unchanged"
    out = {n: AX @ M for n, M in mats.items()}
    if not conv:
        return out, rec
    G, grec = to_plan_given(d)
    if G is None and to_plan_mode == "auto" and plan is not None and rooms_of is not None and cameras_of is not None:
        pairs = []
        for n, M in out.items():
            ids = rooms_of(n) or []
            rc = rooms_centroid(plan, ids) if ids else None
            C = cameras_of(n)
            if rc is None or C is None or not len(C):
                continue
            Cb = np.asarray(C, float) @ M[:3, :3].T + M[:3, 3]
            pairs.append((n, Cb.mean(0), rc[0], rc[1]))
        G, grec = fit_to_plan_rooms(pairs)
        if G is not None:
            log(f"old layout to plan: {grec['n']} captured rooms, yaw {grec['yaw_deg']} deg, shift {grec['shift'][:2]} "
                f"(room center RMS {grec['rms_m']} m)" + (f", dropped {grec['dropped']}" if grec['dropped'] else ""))
    if G is None:
        grec = {**grec, "how": grec.get("how", "none"), "applied": False}
        if not grec.get("reason"):
            grec["reason"] = "no to_plan" + (" (merge.layout_to_plan off)" if to_plan_mode == "off" else "")
        rec["to_plan"] = grec
        return out, rec
    rec["to_plan"] = {**grec, "applied": True, "matrix_4x4": [[round(float(v), 8) for v in r] for r in G]}
    return {n: G @ M for n, M in out.items()}, rec


# ---------------------------------------------------------------- room hint placement
def _seg_dist(P: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Points (N,2) -> nearest distance (N,) to segments (K,2,2)."""
    A, B = segs[:, 0], segs[:, 1]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    best = np.full(len(P), np.inf)
    for k in range(len(segs)):
        t = np.clip(((P - A[k]) @ AB[k]) / L2[k], 0, 1)
        d = np.linalg.norm(P - (A[k] + t[:, None] * AB[k]), axis=1)
        best = np.minimum(best, d)
    return best


def _seg_nearest(P: np.ndarray, segs: np.ndarray) -> np.ndarray:
    A, B = segs[:, 0], segs[:, 1]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    best, Q = np.full(len(P), np.inf), np.zeros_like(P)
    for k in range(len(segs)):
        t = np.clip(((P - A[k]) @ AB[k]) / L2[k], 0, 1)
        q = A[k] + t[:, None] * AB[k]
        d = np.linalg.norm(P - q, axis=1)
        m = d < best
        best[m], Q[m] = d[m], q[m]
    return Q


def manhattan_angle(xy: np.ndarray, cell: float = 0.05) -> float:
    """Dominant direction (0..90 deg) of horizontal points: the angle where the rotated x/y histograms are sharpest."""
    xy = np.asarray(xy, float)
    if len(xy) < 10:
        return 0.0
    # a few stray far points would make the histograms as long as their distance (review 12-19: one point 1e7 away
    # took 140 s and 4 GB): keep the central 98 %
    lo, hi = np.percentile(xy, [1, 99], axis=0)
    xy = xy[np.all((xy >= lo) & (xy <= hi), axis=1)]
    if len(xy) < 10:
        return 0.0
    xy = xy - xy.mean(0)
    best, ba = -1.0, 0.0
    for a in np.arange(0.0, 90.0, 1.0):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        u, v = xy[:, 0] * c + xy[:, 1] * s, -xy[:, 0] * s + xy[:, 1] * c
        sc = 0.0
        for w in (u, v):
            h = np.bincount(np.floor((w - w.min()) / cell).astype(int))
            sc += float((h.astype(float) ** 2).sum())
        if sc > best:
            best, ba = sc, a
    # refine within a 1-degree bin
    for a in np.arange(ba - 1.0, ba + 1.0, 0.1):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        u, v = xy[:, 0] * c + xy[:, 1] * s, -xy[:, 0] * s + xy[:, 1] * c
        sc = 0.0
        for w in (u, v):
            h = np.bincount(np.floor((w - w.min()) / cell).astype(int))
            sc += float((h.astype(float) ** 2).sum())
        if sc > best:
            best, ba = sc, a
    return float(ba % 90.0)


def room_segments(plan, ids) -> np.ndarray:
    segs = []
    for r in plan.rooms:
        if r.id in set(ids):
            F = np.asarray(r.floor, float)[:, :2]
            segs += [(F[i], F[(i + 1) % len(F)]) for i in range(len(F))]
    return np.array(segs, float).reshape(-1, 2, 2)


def room_hint(C: np.ndarray, R_wc: np.ndarray, X: np.ndarray, plan, ids: list[str], *, h_cam: float = 1.4,
              track_len: np.ndarray | None = None, level: bool = True, scale: float | None = None,
              band=(0.4, 1.9), tol: float = 0.15, door_bonus: float = 0.15,
              corridor_bonus: float = 0.3, corridor_ids: list[str] | None = None) -> tuple[np.ndarray | None, dict]:
    """Model-coordinate camera centers C (N,3, capture order), R_wc (N,3,3), points X (M,3)
    -> plan-coordinate 4x4 (similarity) and record.
    If scale is given, it is not measured from camera height (e.g. LingBot scale already known).
    If the room's doors are not in the floor plan (12-07 final_v2: all 4 rooms tied with their 180° candidates),
    candidates whose first/last 5% of cameras fall in a corridor (corridor_ids, else rooms whose name contains '복도'
    (Korean for "corridor") or whose id starts with 'corr') get corridor_bonus x (fraction of ends inside)
    (room videos enter from and exit to the corridor)."""
    from .colmap import pair_verify, scale_cue
    rc = rooms_centroid(plan, ids)
    segs = room_segments(plan, ids)
    if rc is None or not len(segs):
        return None, {"applied": False, "reason": f"captured rooms {ids} not in the floor plan"}
    C, X = np.asarray(C, float), np.asarray(X, float)
    if len(C) < 5:
        return None, {"applied": False, "reason": f"{len(C)} cameras"}
    Q = pair_verify.level_rotation(np.asarray(R_wc, float), C) if level else np.eye(3)
    Cl, Xl = C @ Q.T, X @ Q.T
    rec: dict = {"rooms": list(ids), "level": bool(level)}
    if scale is None:
        meas = scale_cue.measure_floor_any_unit(Cl, Xl, track_len, h_cam)
        if meas.get("ok") and meas.get("cam_height", 0) > 0:
            s = h_cam / float(meas["cam_height"])
            floor = float(meas["floor_z"])
            rec["scale_from"] = f"camera height {meas['cam_height']:.3f} (model units) = {h_cam} m"
        else:
            s, floor = 1.0, float(np.median(Cl[:, 2])) - h_cam
            rec["scale_from"] = f"camera height not measured ({meas.get('reason', '')}), assuming 1 unit = 1 m"
    else:
        s, floor = float(scale), float(np.median(Cl[:, 2])) - h_cam / float(scale)
        rec["scale_from"] = "given"
    rec["scale"] = round(s, 5)
    fz = rc[1]
    Cm = (Cl - [0, 0, floor]) * s
    Xm = (Xl - [0, 0, floor]) * s
    wall = Xm[(Xm[:, 2] > band[0]) & (Xm[:, 2] < band[1])][:, :2]
    if len(wall) > 20000:
        wall = wall[np.random.default_rng(0).choice(len(wall), 20000, replace=False)]
    if len(wall) < 30:
        return None, {**rec, "applied": False, "reason": f"{len(wall)} wall-band points, orientation undetermined"}
    th = manhattan_angle(wall)
    edges = segs[:, 1] - segs[:, 0]
    k = int(np.argmax(np.linalg.norm(edges, axis=1)))
    phi = math.degrees(math.atan2(edges[k, 1], edges[k, 0])) % 90.0
    doors = [np.asarray(d.center[:2], float) for d in plan.doors if set(d.rooms) & set(ids)]
    from .walls.planes import in_polygon
    rooms = [r for r in plan.rooms if r.id in set(ids)]
    if corridor_ids is None:
        corridor_ids = [r.id for r in plan.rooms if r.id not in set(ids)
                        and ("복도" in (r.name or "") or "corridor" in (r.name or "").lower()
                             or r.id.lower().startswith("corr") or room_aspect(r) >= 2.5)]  # "복도" = corridor (Korean plan data)
    corrs = [r for r in plan.rooms if r.id in set(corridor_ids) and r.id not in set(ids)]
    cands = []
    for q in range(4):
        yaw = (phi - th) + 90.0 * q
        c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        R2 = np.array([[c, -sn], [sn, c]])
        W = wall @ R2.T
        Cx = Cm[:, :2] @ R2.T
        t = rc[0] - Cx.mean(0)
        for _ in range(15):                        # refine translation only: to nearest wall segments (trimmed mean)
            P = W + t
            d = _seg_dist(P, segs)
            m = d < max(0.5, float(np.percentile(d, 60)))
            if m.sum() < 10:
                break
            dt = (_seg_nearest(P[m], segs) - P[m]).mean(0)
            t = t + dt
            if np.linalg.norm(dt) < 1e-3:
                break
        d = _seg_dist(W + t, segs)
        fit = float((d < tol).mean())
        Cp = Cx + t
        inside = np.zeros(len(Cp), bool)
        for r in rooms:
            inside |= in_polygon(Cp[:, 0], Cp[:, 1], r.floor, 0.1)
        out_frac = float(1 - inside.mean())
        bonus = 0.0
        if doors:
            ends = np.array([Cp[: max(1, len(Cp) // 20)].mean(0), Cp[-max(1, len(Cp) // 20):].mean(0)])
            dd = min(float(np.linalg.norm(e - dc)) for e in ends for dc in doors)
            bonus = door_bonus * math.exp(-dd / 1.0)
        cbonus, ends_in = 0.0, []
        if not doors and corrs:
            k5 = max(1, len(Cp) // 20)
            for e in (Cp[:k5].mean(0), Cp[-k5:].mean(0)):
                ends_in.append(any(in_polygon(np.array([e[0]]), np.array([e[1]]), r.floor, 0.3)[0] for r in corrs))
            cbonus = corridor_bonus * float(np.mean(ends_in))
        cands.append({"yaw_deg": round(yaw % 360.0, 2), "fit": round(fit, 4), "cameras_outside": round(out_frac, 4),
                      "door_bonus": round(bonus, 4), "corridor_ends": ends_in, "corridor_bonus": round(cbonus, 4),
                      "score": round(fit - out_frac + bonus + cbonus, 4),
                      "shift": [round(float(v), 4) for v in t], "_R2": R2, "_t": t})
    cands.sort(key=lambda x: -x["score"])
    b = cands[0]
    M = np.eye(4)
    R3 = np.eye(3)
    R3[:2, :2] = b["_R2"]
    M[:3, :3] = s * R3 @ Q
    M[:3, 3] = np.r_[b["_t"], 0.0] + R3 @ np.array([0, 0, -floor * s]) + [0, 0, fz]
    second = cands[1]
    rec.update(applied=True, wall_points=int(len(wall)), model_wall_deg=round(th, 2), room_edge_deg=round(phi, 2),
               yaw_deg=b["yaw_deg"], fit=b["fit"], cameras_outside=b["cameras_outside"],
               ambiguous=bool(second["score"] >= b["score"] - 0.05),
               candidates=[{k: v for k, v in c.items() if not k.startswith("_")} for c in cands])
    return M, rec


def room_hint_model(model, plan, ids, h_cam: float = 1.4, level: bool = True, scale: float | None = None):
    """room_hint from a cmodel.Model."""
    ims = sorted(model.images.values(), key=lambda im: im.name)
    C = np.array([im.center for im in ims]).reshape(-1, 3)
    R = np.array([im.R.T for im in ims]).reshape(-1, 3, 3)
    pts = list(model.points.values())
    X = np.array([p.xyz for p in pts]).reshape(-1, 3)
    tl = np.array([len(p.track) for p in pts]) if pts else None
    return room_hint(C, R, X, plan, ids, h_cam=h_cam, track_len=tl, level=level, scale=scale)
