"""VR-view see-through (12-04 N1, docs/REVIEW_LINGBOT_FABLE.md 2-2). Whether planes (walls, floor, ceiling) look
see-through to a standing VR user looking around.

Fixes two problems of the old metric (repair.novel_seethrough):
1. Coverage window: summing opacity from 6 cm in front to 50 cm behind the plane counts a wall drawn as fog 30 cm
   behind (floor: mirror image below) as 'covered'. VR has two eyes and motion, so fog at the wrong depth looks
   see-through. -> Only opacity within ±band (default 4 cm) counts as 'blocked (on plane)'. What lies behind the plane
   outside band (band ~ behind) is counted separately as 'hidden by fog behind' (floor: 'mirror below floor').
2. Viewpoints: training cameras only jittered slightly, never looking straight at walls or straight down at the floor.
   -> From eye heights (1.6/1.2 m) on a grid around the path: walls head-on (level, slightly down), floor straight
   down/oblique, ceiling up, 8 horizontal directions.

Public API
  vr_views(planes, cams, rotations=None, ...)  -> view dict (same shape as repair.novel_views + "kind", "eye_h", "point")
  vr_seethrough(ply, planes, views, ...)       -> per-plane/per-kind 'see-through %' (coverage < 0.5 / < 0.9),
                                                  fog-behind %, old window %, worst plane
  band_mask(ply, planes, band)                 -> splats within ±band of planes (figure 'on plane only')

Decisions
- Eye spots: grid(1 m) over the horizontal extent of camera centers, points within near_path(1.5 m) horizontally of
  the nearest camera. Eye = floor at that spot + eye_h x up. Floor = fitted floor plane covering the point (else
  nearest floor plane; if no floor plane at all, median camera height - cam_height(1.4)). Up = repair._up_vector
  (floor normal). Dropped: within wall_margin(0.3 m) of a plane (excluding door holes), nearest camera -> eye segment
  crosses a plane (outside room/behind wall), above ceiling. Above max_points, thinned uniformly at random (CPU time).
- Directions (per eye): wall head-on = -n horizontal for each wall within horizontal max_wall_dist(6 m) whose foot
  (eye projected on plane) is inside, pitch 0/-25 deg. Floor: 1 straight down + 4 directions at -50 deg pitch. Ceiling
  (if a fitted ceiling plane exists): 1 straight up. Ring: 8 directions at -15 deg pitch.
- Field of view: hfov x vfov = 90 x 90 deg (close to VR headsets).
- Cells measured: same as repair.novel_seethrough_cells (cell 20 cm, up to max_cells random cells per plane, per cell
  rays_per_cell random views among those seeing it). Cells within edge(10 cm) of plane borders/door holes are excluded
  (corners hidden by neighbouring-plane splats always showed as 'see-through' in the old metric; most of B's 0.86% in
  RESULTS.md).
- Plane fit error (synthetic B: per-plane median -5..+1 cm, splat spread ±5..10 cm): move the band center to the
  opacity-weighted median of splats within plane ±1.5 recenter (0.2 m inside the edges) (up to ±recenter(10 cm),
  per-plane offset_m recorded). A wall drawn as fog 30 cm behind is outside this range and is not moved.
- One ray = coverage over three windows (repair._ray_cov_rays windows): on plane (center ±band(5 cm)), behind (band ~
  behind), old (6 cm front ~ 50 cm behind). Coverage c = 1 - Π(1 - α). Per threshold thr (0.5, 0.9): see-through =
  c_on < thr. Of those, 'hidden by fog behind' if 1-(1-c_on)(1-c_behind) >= thr. Per cell, ray fraction -> plane =
  mean over cells, per kind = weighted by seen area. Worst plane = highest % among planes with >= min_rays_worst(30)
  rays.
"""
from __future__ import annotations

import time

import numpy as np

from ..plyio import GaussianPly
from .planes import Plane
from .repair import _blocked, _Grid, _ray_cov_rays, _rng, _seen, _up_vector

EYE_HEIGHTS = (1.6, 1.2)
VR_GRID = 1.0
VR_NEAR_PATH = 1.5
VR_WALL_MARGIN = 0.3
VR_MAX_POINTS = 40
VR_HFOV = 90.0
VR_VFOV = 90.0
VR_BAND = 0.05
# plane position fit error: move band center to opacity-weighted median of splats within plane ± this distance (up to
# this much)
VR_RECENTER = 0.10
VR_BEHIND = 0.5
OLD_FRONT = 0.06            # old window (repair.novel_seethrough default) for comparison
OLD_BEHIND = 0.5
VR_EDGE = 0.10
THRESHOLDS = (0.5, 0.9)
CAM_HEIGHT = 1.4            # assumed camera height when there is no floor plane (same as path.json default)

FOG_LABEL = {"wall": "hidden by fog behind", "ceiling": "hidden by fog behind", "floor": "hidden by mirror below floor"}


def _horizontal_basis(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = a - (a @ up) * up
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(up, e1)


def _floor_at(points: np.ndarray, floors: list[Plane], up: np.ndarray, fallback: float) -> np.ndarray:
    """Floor height along up (up·x) for each of points (N,3). Covering floor plane > nearest floor plane > fallback."""
    h = np.full(len(points), np.nan)
    best = np.full(len(points), np.inf)
    for f in floors:
        den = float(f.n @ up)
        if abs(den) < 0.5:
            continue
        t = (f.d - points @ f.n) / den                       # points + t up lies on the plane
        X = points + t[:, None] * up
        inside = f.contains_uv(f.uv(X), 0.0)
        uv = f.uv(X)
        du = np.maximum(0, np.maximum(-uv[:, 0], uv[:, 0] - f.size[0]))
        dv = np.maximum(0, np.maximum(-uv[:, 1], uv[:, 1] - f.size[1]))
        dist = np.where(inside, 0.0, np.hypot(du, dv) + 1e-3)
        m = dist < best
        h[m] = (X @ up)[m]
        best[m] = dist[m]
    h[np.isnan(h)] = fallback
    return h


def _dir(head: np.ndarray, pitch_deg: float, up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaze tilted by pitch down/up from horizontal heading head -> (fwd, right, up). right is defined even at
    vertical (±90 deg)."""
    p = np.radians(pitch_deg)
    fwd = np.cos(p) * head + np.sin(p) * up
    right = np.cross(head, up)
    right /= np.linalg.norm(right)
    return fwd / np.linalg.norm(fwd), right, np.cross(right, fwd)


def vr_views(planes: list[Plane], cams, rotations=None, *, heights=EYE_HEIGHTS, grid: float = VR_GRID,
             near_path: float = VR_NEAR_PATH, wall_margin: float = VR_WALL_MARGIN, max_points: int | None = VR_MAX_POINTS,
             max_wall_dist: float = 6.0, ring: int = 8, cam_height: float = CAM_HEIGHT, rng=0) -> dict:
    """VR user eye views. cams (M,3) training camera centers (path), rotations (M,3,3) COLMAP R (sets up when there is
    no floor plane). Returns {"pos", "fwd", "right", "up" (K,3), "kind" (K,) 'wall'|'floor'|'ceiling'|'ring', "eye_h"
    (K,), "point" (K,) eye spot index,
            "points" (P,3) eye spots, "n_grid" grid count before culling, "culled" {reason: count}}."""
    rng = _rng(rng)
    planes = list(planes)
    C = np.asarray(cams, float).reshape(-1, 3)
    out = {k: np.zeros((0, 3)) for k in ("pos", "fwd", "right", "up")}
    out.update(kind=np.zeros(0, "<U7"), eye_h=np.zeros(0), point=np.zeros(0, np.int64), points=np.zeros((0, 3)),
               n_grid=0, culled={})
    if len(C) == 0:
        return out
    up = _up_vector(planes, None if rotations is None else np.asarray(rotations, float).reshape(-1, 3, 3))
    e1, e2 = _horizontal_basis(up)
    a, b = C @ e1, C @ e2
    ga = np.arange(a.min() - near_path, a.max() + near_path + 1e-9, grid)
    gb = np.arange(b.min() - near_path, b.max() + near_path + 1e-9, grid)
    A, B = [m.ravel() for m in np.meshgrid(ga, gb)]
    from scipy.spatial import cKDTree
    dist, near = cKDTree(np.stack([a, b], 1)).query(np.stack([A, B], 1))
    keep = dist < near_path
    out["n_grid"] = int(keep.sum())
    A, B, near = A[keep], B[keep], near[keep]
    hc = float(np.median(C @ up))
    base = A[:, None] * e1 + B[:, None] * e2
    floors = [p for p in planes if p.kind == "floor"]
    ceilings = [p for p in planes if p.kind == "ceiling"]
    fz = _floor_at(base + hc * up, floors, up, hc - cam_height)
    culled = {"near plane": 0, "behind wall / outside room": 0}
    P_all, H_all = [], []
    for h in heights:
        E = base + (fz + h)[:, None] * up
        ok = np.ones(len(E), bool)
        if planes:
            near_face = np.zeros(len(E), bool)
            for p in planes:
                sd = p.signed_dist(E)
                m = np.abs(sd) < wall_margin
                if m.any():
                    idx = np.flatnonzero(m)
                    near_face[idx[p.contains_uv(p.uv(E[idx]))]] = True
            crossed = _blocked(planes, C[near], E, 0.0) & ~near_face
            culled["near plane"] += int(near_face.sum())
            culled["behind wall / outside room"] += int(crossed.sum())
            ok = ~near_face & ~crossed
        P_all.append(E[ok])
        H_all.append(np.full(int(ok.sum()), float(h)))
    P = np.concatenate(P_all) if P_all else np.zeros((0, 3))
    H = np.concatenate(H_all) if H_all else np.zeros(0)
    if max_points is not None and len(P) > max_points:
        sel = np.sort(rng.choice(len(P), max_points, replace=False))
        culled["thinned"] = int(len(P) - max_points)
        P, H = P[sel], H[sel]
    out["culled"] = culled
    out["points"] = P
    rows = []                                                # (point index, kind, head, pitch)
    walls = [p for p in planes if p.kind == "wall"]
    for i, E in enumerate(P):
        for w in walls:
            sd = float(w.signed_dist(E[None])[0])
            nh = w.n - (w.n @ up) * up
            if not (wall_margin * 0.5 < sd < max_wall_dist) or np.linalg.norm(nh) < 0.5:
                continue
            foot = E - sd * w.n
            if not w.contains_uv(w.uv(foot[None]), 0.0)[0]:
                continue
            if _blocked([q for q in planes if q is not w], E[None], foot[None] + 0.05 * w.n, 0.0)[0]:
                continue
            head = -nh / np.linalg.norm(nh)
            rows += [(i, "wall", head, 0.0), (i, "wall", head, -25.0)]
        rows.append((i, "floor", e1, -90.0))
        for k in range(4):
            t = 2 * np.pi * k / 4
            rows.append((i, "floor", np.cos(t) * e1 + np.sin(t) * e2, -50.0))
        if ceilings:
            rows.append((i, "ceiling", e1, 90.0))
        for k in range(ring):
            t = 2 * np.pi * (k + 0.5) / ring
            rows.append((i, "ring", np.cos(t) * e1 + np.sin(t) * e2, -15.0))
    if not rows:
        return out
    F, R, U = zip(*[_dir(hd, pt, up) for _, _, hd, pt in rows])
    idx = np.array([r[0] for r in rows], np.int64)
    out.update(pos=P[idx], fwd=np.array(F), right=np.array(R), up=np.array(U),
               kind=np.array([r[1] for r in rows]), eye_h=H[idx], point=idx)
    return out


def _in_fov_chunked(views: dict, k: np.ndarray, T: np.ndarray, hfov: float, vfov: float, chunk: int = 512) -> np.ndarray:
    out = np.zeros((len(T), len(k)), bool)
    th, tv = np.tan(np.radians(hfov / 2)), np.tan(np.radians(vfov / 2))
    pos, fw, rt, uv = views["pos"][k], views["fwd"][k], views["right"][k], views["up"][k]
    for s in range(0, len(T), chunk):
        D = T[s:s + chunk, None, :] - pos[None]
        z = np.einsum("nkc,kc->nk", D, fw)
        x = np.einsum("nkc,kc->nk", D, rt)
        y = np.einsum("nkc,kc->nk", D, uv)
        out[s:s + chunk] = (z > 0.05) & (np.abs(x) < th * z) & (np.abs(y) < tv * z)
    return out


def _edge_ok(pl: Plane, u: np.ndarray, v: np.ndarray, edge: float) -> np.ndarray:
    """Whether the cell center is more than edge inside plane borders/door holes."""
    if edge <= 0:
        return np.ones(len(u), bool)
    ok = pl.contains_uv(np.stack([u, v], 1), 0.0)
    for du, dv in ((edge, 0), (-edge, 0), (0, edge), (0, -edge)):
        ok &= pl.contains_uv(np.stack([u + du, v + dv], 1), 0.0)
    return ok


def vr_seethrough_cells(ply: GaussianPly, planes: list[Plane], j: int, views: dict, *, cell: float = 0.2,
                        max_cells: int | None = 600, rays_per_cell: int = 3, band: float = VR_BAND,
                        behind: float = VR_BEHIND, max_view_dist: float = 8.0, max_view_deg: float = 80.0,
                        hfov: float = VR_HFOV, vfov: float = VR_VFOV, edge: float = VR_EDGE,
                        recenter: float = VR_RECENTER, rng=0, cell_mask: dict | None = None) -> dict:
    """Per-cell ray coverage (cells in cell_mask[id] only, if given: repair.support_masks) of plane planes[j] (on plane / behind / old window).
    Returns {"n_seen", "iv", "iu", "cov" (measured cells, rays, 3) [on plane, behind, old] (nan = no ray), "view"
    (measured cells, rays) view index,
            "offset" distance the band center was moved (m, + = into the room)}."""
    rng = _rng(rng)
    pl = planes[j]
    gr = _Grid(pl, cell)
    res = {"n_seen": 0, "offset": 0.0, "iv": np.zeros(0, np.int64), "iu": np.zeros(0, np.int64),
           "cov": np.zeros((0, rays_per_cell, 3)), "view": np.zeros((0, rays_per_cell), np.int64)}
    pos = np.asarray(views.get("pos", np.zeros((0, 3))), float).reshape(-1, 3)
    inside = gr.inside if cell_mask is None else gr.inside & cell_mask.get(pl.id, np.zeros_like(gr.inside))
    if not inside.any() or len(pos) == 0:
        return res
    cv_, cu_ = np.nonzero(inside)
    uc, vc = (cu_ + 0.5) * cell, (cv_ + 0.5) * cell
    m_edge = _edge_ok(pl, uc, vc, edge)
    cv_, cu_, uc, vc = cv_[m_edge], cu_[m_edge], uc[m_edge], vc[m_edge]
    if len(cv_) == 0:
        return res
    T = pl.point(uc, vc)
    front = np.flatnonzero(pos @ pl.n - pl.d > 0.05)
    if len(front) == 0:
        return res
    _, vmat, vcams = _seen(pl, j, planes, T, pos, max_dist=max_view_dist, max_deg=max_view_deg, cell=cell,
                           max_cams=len(pos) + 1, return_matrix=True)
    vmat &= _in_fov_chunked(views, front, T, hfov, vfov)
    vis = vmat.any(1)
    res["n_seen"] = int(vis.sum())
    sel = np.flatnonzero(vis)
    if max_cells is not None and len(sel) > max_cells:
        sel = np.sort(rng.choice(sel, max_cells, replace=False))
    if len(sel) == 0:
        return res
    vm = vmat[sel]
    pick = np.zeros_like(vm)
    for i in range(len(sel)):
        ks = np.flatnonzero(vm[i])
        if len(ks) > rays_per_cell:
            ks = rng.choice(ks, rays_per_cell, replace=False)
        pick[i, ks] = True
    xyz = ply.xyz
    reach = max(behind, OLD_BEHIND)
    sd_all = xyz @ pl.n - pl.d
    g = np.flatnonzero((sd_all > -(reach + 0.3)) & (sd_all < OLD_FRONT + 0.3)
                       & pl.contains_uv(pl.uv(xyz), 3.0 * reach))
    off = 0.0
    # only splats inside the plane (0.2 m from edges): neighbouring-plane (corner) splats must not pull the center
    if recenter > 0 and len(g):
        uvg = pl.uv(xyz[g])
        inner = _edge_ok(pl, uvg[:, 0], uvg[:, 1], 0.2)
        off = _offset(sd_all[g][inner], ply.opacity()[g][inner], recenter)
    res["offset"] = round(off, 4)
    # old window stays at the fitted plane (same as old metric); on-plane/behind use the moved center. In signed
    # distance sd, front = + forward, behind = + backward
    wins = [(band + off, band - off), (-(band - off), behind - off), (OLD_FRONT, OLD_BEHIND)]
    rt, rc, cov = _ray_cov_rays(ply.data, g, pl, T[sel], pick, vcams, behind=reach + abs(off), front=OLD_FRONT + abs(off),
                                n_cams=rays_per_cell, windows=wins)
    Cv = np.full((len(sel), rays_per_cell, 3), np.nan)
    Wv = np.full((len(sel), rays_per_cell), -1, np.int64)
    if len(rt):
        order = np.argsort(rt, kind="stable")
        rts = rt[order]
        first = np.searchsorted(rts, rts, side="left")
        slot = np.arange(len(rts)) - first
        Cv[rts, slot] = cov[order]
        Wv[rts, slot] = front[rc[order]]
    res.update(iv=cv_[sel], iu=cu_[sel], cov=Cv, view=Wv)
    return res


def _offset(sd: np.ndarray, op: np.ndarray, lim: float) -> float:
    """Opacity-weighted median of splats within plane ±1.5 lim (plane fit error), clipped to ±lim. 0 if too few
    splats."""
    m = np.abs(sd) < 1.5 * lim
    if m.sum() < 50:
        return 0.0
    s, w = sd[m], op[m]
    o = np.argsort(s)
    cw = np.cumsum(w[o])
    med = float(s[o][np.searchsorted(cw, 0.5 * cw[-1])])
    return float(np.clip(med, -lim, lim))


def _key(thr: float) -> str:
    return f"{thr:g}".replace("0.", "")          # 0.5 -> "5", 0.9 -> "9"


def vr_seethrough(ply: GaussianPly, planes: list[Plane], views: dict, *, cell: float = 0.2,
                  max_cells: int | None = 600, rays_per_cell: int = 3, band: float = VR_BAND, behind: float = VR_BEHIND,
                  thresholds=THRESHOLDS, max_view_dist: float = 8.0, max_view_deg: float = 80.0, hfov: float = VR_HFOV,
                  vfov: float = VR_VFOV, edge: float = VR_EDGE, recenter: float = VR_RECENTER, min_rays_worst: int = 30,
                  rng=0, per_view: bool = False, cell_mask: dict | None = None) -> dict:
    """'VR-view see-through %'. Per plane {"kind", "seen_m2", "rays", "pct_<t>" (% with on-plane coverage < t),
    "fog_<t>" (% of those hidden behind so total coverage >= t), "old_<t>" (% for the same rays measured with the old
    window)}, t = 5 (0.5), 9 (0.9). Per kind "walls_pct_5" ... "all_pct_9", "walls_fog_5" ..., "walls_old_5" ...
    (weighted by seen area), "worst": {kind: {"id", "pct_5", "pct_9"}} (plane with highest pct_9 among those with >=
    min_rays_worst rays). per_view=True adds "per_view": {"rays", "bad_5", "bad_9"} (per-view ray count, count with
    on-plane coverage < t; for picking figures)."""
    t0 = time.time()
    rng = _rng(rng)
    ths = tuple(float(t) for t in thresholds)
    K = int(len(views.get("pos", [])))
    v_rays = np.zeros(K, np.int64)
    v_bad = {t: np.zeros(K, np.int64) for t in ths}
    faces: dict = {}
    a = cell * cell
    for j, pl in enumerate(planes):
        r = vr_seethrough_cells(ply, planes, j, views, cell=cell, max_cells=max_cells, rays_per_cell=rays_per_cell,
                                band=band, behind=behind, max_view_dist=max_view_dist, max_view_deg=max_view_deg,
                                hfov=hfov, vfov=vfov, edge=edge, recenter=recenter, rng=rng, cell_mask=cell_mask)
        cov = r["cov"]
        ok = np.isfinite(cov[..., 0])
        f = {"kind": pl.kind, "seen_m2": round(r["n_seen"] * a, 3), "rays": int(ok.sum()), "offset_m": r["offset"]}
        if K and ok.any():
            np.add.at(v_rays, r["view"][ok], 1)
        m = ok.sum(1) > 0
        for t in ths:
            k = _key(t)
            f[f"pct_{k}"] = f[f"fog_{k}"] = f[f"old_{k}"] = None
            if not m.any():
                continue
            cb, ck, co = cov[..., 0], cov[..., 1], cov[..., 2]
            comb = 1 - (1 - cb) * (1 - ck)
            see = ok & (cb < t)
            fog = see & (comb >= t)
            old = ok & (co < t)
            if K:
                np.add.at(v_bad[t], r["view"][see], 1)
            n = ok.sum(1)[m]
            f[f"pct_{k}"] = round(100.0 * float((see.sum(1)[m] / n).mean()), 2)
            f[f"fog_{k}"] = round(100.0 * float((fog.sum(1)[m] / n).mean()), 2)
            f[f"old_{k}"] = round(100.0 * float((old.sum(1)[m] / n).mean()), 2)
        faces[pl.id] = f

    def wavg(kind, key):
        fs = [f for f in faces.values() if (kind is None or f["kind"] == kind) and f.get(key) is not None]
        sm = sum(f["seen_m2"] for f in fs)
        return round(sum(f["seen_m2"] * f[key] for f in fs) / sm, 2) if sm > 0 else None
    out = {"faces": faces, "views": K, "cell": cell, "band": band, "behind": behind, "edge": edge, "recenter": recenter,
           "thresholds": list(ths), "rays_per_cell": rays_per_cell, "max_cells": max_cells,
           "old_window": [OLD_FRONT, OLD_BEHIND]}
    hi = _key(max(ths))
    for name, kind in (("walls", "wall"), ("floor", "floor"), ("ceiling", "ceiling"), ("all", None)):
        for t in ths:
            k = _key(t)
            for part in ("pct", "fog", "old"):
                out[f"{name}_{part}_{k}"] = wavg(kind, f"{part}_{k}")
    worst = {}
    for kind in ("wall", "floor", "ceiling"):
        fs = [(pid, f) for pid, f in faces.items() if f["kind"] == kind and f["rays"] >= min_rays_worst
              and f.get(f"pct_{hi}") is not None]
        if fs:
            pid, f = max(fs, key=lambda x: (x[1][f"pct_{hi}"], x[1][f"pct_{_key(min(ths))}"] or 0))
            worst[kind] = {"id": pid, **{f"pct_{_key(t)}": f[f"pct_{_key(t)}"] for t in ths}, "rays": f["rays"]}
    out["worst"] = worst
    if per_view:
        out["per_view"] = {"rays": v_rays.tolist(), **{f"bad_{_key(t)}": v_bad[t].tolist() for t in ths}}
    out["seconds"] = round(time.time() - t0, 2)
    return out


def band_mask(ply: GaussianPly, planes: list[Plane], band: float = VR_BAND, margin: float = 0.1) -> np.ndarray:
    """Splats within ±band of a plane and inside the plane extent (+margin) (figure 'on plane only': pink =
    insufficient on-plane coverage)."""
    P = ply.xyz
    keep = np.zeros(len(P), bool)
    for p in planes:
        m = np.abs(p.signed_dist(P)) < band
        if m.any():
            idx = np.flatnonzero(m)
            keep[idx[p.contains_uv(p.uv(P[idx]), margin)]] = True
    return keep


def summary_text(vr: dict) -> list[str]:
    """A few lines for measure.py and logs."""
    f = lambda v: "-" if v is None else f"{v:.1f}%"  # noqa: E731
    ks = [_key(t) for t in vr["thresholds"]]
    lines = []
    for name, label in (("walls", "walls"), ("floor", "floor"), ("ceiling", "ceiling"), ("all", "all")):
        if vr.get(f"{name}_pct_{ks[0]}") is None:
            continue
        fl = FOG_LABEL["floor" if name == "floor" else "wall"]
        parts = [f"coverage<{t:g} {f(vr[f'{name}_pct_{k}'])} (of which {fl} {f(vr[f'{name}_fog_{k}'])}, "
                 f"old window {f(vr[f'{name}_old_{k}'])})" for t, k in zip(vr["thresholds"], ks)]
        lines.append(f"  {label}: " + " · ".join(parts))
    for kind, w in (vr.get("worst") or {}).items():
        lines.append(f"  worst {kind}: {w['id']} " + " / ".join(f"<{t:g} {f(w[f'pct_{k}'])}"
                                                               for t, k in zip(vr["thresholds"], ks)))
    return lines
