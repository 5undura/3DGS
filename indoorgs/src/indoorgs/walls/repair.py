"""Fill see-through/empty spots on planes (walls, floor, ceiling) after training by copying nearby splats (after snap,
on splat_walls.ply).

# ---------------------------------------------------------------------------
# Attribution (Apache License 2.0): parts of this file are adapted from splat-repair
#   splat-repair, Copyright 2026 Nicolas Drum, https://github.com/NicolasDrum/splat-repair
#   core/splatcore/repair.py ("Fast Fill" = rim donor strategy),
#   commit cef0d2c7ed9c44402bb59ec22b980117fa4c4162 (2026-11-26).
#   Notice in indoorgs/NOTICE, license text in indoorgs/licenses/Apache-2.0.txt.
# Ported and changed (all modified):
#   _pick_rim_donors   <- repair._donors_from_rim : stochastic pick among k=10 inverse-distance-weighted neighbours
#   (unchanged).
#                         Color correction used to pull toward the IDW mean; now it shifts by the plane's
#                         low-frequency color field difference F(target)-F(donor) (keeps the donor's high-frequency
#                         texture).
#   _rim_density       <- per_cell in repair._repair_chart_body (median count of rim cells). Trimmed mean instead of
#                         median (with small per-cell counts the integer median underestimates density).
#   _deficit_fraction  <- the 'add by optical depth' idea of repair._scale_opacity: subtract remaining coverage per cell
#                         and add only the missing optical depth (repair lowered opacity; here the count is lowered).
#   _cells             <- repair._cells (cell index math) unchanged.
#   whole-copy rule      <- repair module docstring: a new Gaussian takes one donor's scale/rotation/SH/opacity whole
#                         and changes only position (and DC color). Averaging covariances of several neighbours makes
#                         'cotton balls'.
#   Not ported: repair._turn_copies (same plane means same normal everywhere, no rotation needed; no copying across
#   planes),
#               fit_height_field (planes are flat, h = 0), _cell_outliers/patch strategy (rim suffices for white walls),
#               cleanup.py (floaters behind walls are removed by snap.remove_behind_walls).
# New in IndoorGS: coverage map, camera visibility, plane border and door hole handling.
# ---------------------------------------------------------------------------

Input planes are walls/planes.py Plane (n·x = d, n into the room). Coordinates are plan coords (m).

Public API
  coverage_map(ply, plane, cell=.., band=..)      -> (coverage 0..1 (nv,nu), in-plane cell bool (nv,nu))
  wall_seethrough(ply, planes, cameras, ...)      -> 'wall see-through %' (area fraction of visible plane cells with
    coverage < min_cover, ray-checked)
  seethrough_cells(ply, planes, j, cameras, ...)  -> per-cell see-through/seen cells of one plane (used by fill wall
    backdrop)
  novel_views(centers, rotations, planes, ...)    -> novel views: training cameras moved ±0.5 m sideways, ±0.3 m
    up/down, turned ±30 deg and down
  novel_seethrough(ply, planes, views, ...)       -> 'novel-view see-through %' (fraction of novel-view rays with
    coverage < min_cover, per plane kind)
  novel_bad_cells(ply, planes, j, views, ...)     -> novel-view see-through cells of one plane (fill backdrop test,
    fill.wall_judge = novel)
  repair_faces(ply, planes, *, cell=0.05, min_cover=0.5, max_hole_m2=4.0, cameras=None, rng=0, texture=None, ...)
                                                   -> (new GaussianPly, info)
  repair_file(in_ply, out_ply, planes, **opts)    -> info   (refuses in == out)

Decisions
- Coverage map: plane (u, v) on a cell-size grid. For each Gaussian with |signed distance| < band inside the plane
  extent (snap.assign on that single plane = counted even if overlapping other planes, so corner cells don't lose
  Gaussians to neighbours and look like holes), in-plane 2D covariance Σ2 = B R S² Rᵀ Bᵀ (B = [U; V], projected along
  the normal = shape seen head-on). Cell mean alpha ≈ sigmoid(opacity) · sqrt(det Σ2 / det Σ2') · exp(-½ dᵀ Σ2'⁻¹ d),
  Σ2' = Σ2 + cell²/12 · I (box average approximated by a Gaussian: Gaussians smaller than a cell count by area). Alpha
  clipped to 0.99 (same as 3DGS rasterizers). Cell coverage = 1 - Π(1 - ā) = 1 - exp(-τ), τ = Σ -log(1 - ā).
- Holes: in-plane cells (contains_uv, door holes excluded) with coverage < min_cover. One 8-connected component = one
  hole. But cells whose coverage re-measured with Gaussians within ±hole_search (0.3 m) along the normal reaches
  min_cover are not holes (11-28 review: a plane tilted 1.5-2 deg from the real wall or a few cm off lies outside band
  6 cm, looks empty, and builds a second wall in front of the real one). Which planes are passed (fitted only) is
  decided by stages/snap.py Repair. With cameras (ray_check, default on, 11-28 wall_ab bug 5), for each remaining hole
  cell cast rays from up to ray_cams training cameras seeing it to the cell center; if coverage summing Gaussian
  opacity from ray_front (6 cm) in front to ray_behind (0.5 m) behind the plane (per-view median, _ray_coverage)
  reaches min_cover, it is not a hole (info covered_by_rays_m2). Trained 3DGS also draws white walls with Gaussians
  tens of cm behind the plane or elongated along the normal, so coverage measured perpendicular to the plane saw walls
  opaque in training views as holes and stacked a second layer on them (wall_ab A: -2.1 dB). Too large a ray_behind
  counts the next room's content past a real hole as coverage. With cameras (plan-coords camera centers (M,3)), cells
  no camera saw are not filled (inside the room, within max_view_dist, incidence < max_view_deg, not occluded by other
  planes). Holes larger than max_hole_m2 are not filled (with or without cameras; None = no limit). Prevents filling
  large gaps where photos don't say 'there is a wall' (glass, open space, misfitted planes).
- Donors: Gaussians on the same plane (assigned to the nearest of all planes) with sigmoid(opacity) >= 0.2, longer
  in-plane std <= max_donor_sigma, center in a 'well covered' cell within rim_m of the hole. If short, widen the rim.
- Count: trimmed mean of donor counts in rim cells × (missing optical depth / median rim optical depth). Stochastic
  rounding. After placing, recompute coverage and redo only still-short cells (up to passes times).
- New Gaussians: donor row copied whole (property order kept, normals nx.. too). Only position = random point in the
  target cell (on plane, signed distance 0), DC color += color_smooth · (F(target cell) - F(donor cell)). F is the
  plane's low-frequency color field: opacity-weighted mean DC of well covered cells (clipped to median ± 3 MAD),
  spread by normalized Gaussian convolution (tone_sigma), gaps take the nearest value. Same plane = same normal, so
  rotation/SH stay the donor's.
- texture (optional, {plane id: walls.facetex.FaceTexture}): if given, a new Gaussian's DC color is the texture color
  at its (u, v) (bilinear, pixels with source > 0 only): f_dc = (rgb/255 - 0.5) / SH_C0. Donors provide only
  scale/rotation/opacity/higher-order SH. Where there is no texture (source 0, plane id not in the dict), the donor
  color + color field difference above is used. texture_rest="keep" (default): higher-order SH from the donor (same
  view-dependent brightness as neighbours - the texture is a multi-view median, consistent with zero-mean SH). "zero":
  set f_rest to 0 for texture-colored Gaussians (texture color from every direction). Synthetic data can't measure the
  patch difference (donor f_rest mean 0), so default is keep; decide after comparing on real scenes.
- Original Gaussians stay bit-identical; new ones are appended. Comments are kept too.
"""
from __future__ import annotations

import inspect
import time
from pathlib import Path

import numpy as np

from .. import plyio
from ..plyio import GaussianPly
from .planes import Plane
from .snap import assign

ALPHA_MAX = 0.99            # alpha cap of 3DGS rasterizers
DONOR_MIN_ALPHA = 0.2       # alpha > 0.2 in repair._rim_band
KNN = 10                    # k in repair._donors_from_rim
MAX_R_CELLS = 24            # cap on the radius (cells) a Gaussian reaches in the coverage map
RASTER_BATCH = 1 << 22      # (Gaussian x cell) pairs per raster batch


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def _rng(rng):
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


# ---------------- grid ----------------
class _Grid:
    def __init__(self, pl: Plane, cell: float):
        self.cell = cell
        self.nu = max(1, int(np.ceil(pl.size[0] / cell - 1e-9)))
        self.nv = max(1, int(np.ceil(pl.size[1] / cell - 1e-9)))
        uc = (np.arange(self.nu) + 0.5) * cell
        vc = (np.arange(self.nv) + 0.5) * cell
        UU, VV = np.meshgrid(uc, vc)
        self.centers = np.stack([UU.ravel(), VV.ravel()], 1)
        self.inside = pl.contains_uv(self.centers).reshape(self.nv, self.nu)


def _cells(u, v, cell, nu, nv):
    """repair._cells: (u, v) -> cell index, in-range flag."""
    iu = np.floor(u / cell).astype(np.int64)
    iv = np.floor(v / cell).astype(np.int64)
    ok = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
    return iu, iv, ok


# ---------------- Gaussian -> in-plane shape ----------------
def _inplane(d: np.ndarray, g: np.ndarray, pl: Plane):
    """(u, v), in-plane 2D covariance (a, b, c) = (Σuu, Σuv, Σvv), alpha, and validity of Gaussians g."""
    P = np.stack([d["x"][g], d["y"][g], d["z"][g]], 1).astype(np.float64)
    uv = pl.uv(P)
    q = np.stack([d[f"rot_{i}"][g] for i in range(4)], 1).astype(np.float64)
    qn = np.linalg.norm(q, axis=1)
    good = np.isfinite(qn) & (qn > 1e-12)
    q[~good] = (1.0, 0.0, 0.0, 0.0)
    R = plyio.quat_to_mat(q)
    S2 = np.exp(2.0 * np.stack([d[f"scale_{i}"][g] for i in range(3)], 1).astype(np.float64))
    MU = np.einsum("j,njk->nk", pl.U, R)       # U in Gaussian axis coords
    MV = np.einsum("j,njk->nk", pl.V, R)
    a = np.einsum("nk,nk->n", MU * MU, S2)
    b = np.einsum("nk,nk->n", MU * MV, S2)
    c = np.einsum("nk,nk->n", MV * MV, S2)
    alpha = _sigmoid(d["opacity"][g])
    good &= np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(alpha) & np.isfinite(uv).all(1)
    return uv, a, b, c, alpha, good


def _raster_tau(uv, a, b, c, alpha, cell, nu, nv) -> np.ndarray:
    """Per-cell optical depth τ = Σ -log(1 - ā) (nv, nu). Box-average approximation from the module docstring."""
    tau = np.zeros(nv * nu)
    if len(uv) == 0:
        return tau.reshape(nv, nu)
    s2 = cell * cell / 12.0
    A, C, B = a + s2, c + s2, b
    det = np.maximum(A * C - B * B, 1e-30)
    det0 = np.maximum(a * c - b * b, 0.0)
    amp = np.minimum(alpha * np.sqrt(det0 / det), ALPHA_MAX)
    iA, iB, iC = C / det, -B / det, A / det
    lam = 0.5 * (A + C) + np.sqrt(0.25 * (A - C) ** 2 + B * B)
    r = np.clip(np.ceil(3.0 * np.sqrt(lam) / cell), 0, MAX_R_CELLS).astype(np.int64)
    iu0 = np.floor(uv[:, 0] / cell).astype(np.int64)
    iv0 = np.floor(uv[:, 1] / cell).astype(np.int64)
    use = amp > 1e-4
    for rr in np.unique(r[use]):
        gi = np.nonzero(use & (r == rr))[0]
        o = np.arange(-rr, rr + 1)
        ox, oy = [m.ravel() for m in np.meshgrid(o, o)]
        K = len(ox)
        step = max(1, RASTER_BATCH // K)
        for s in range(0, len(gi), step):
            h = gi[s:s + step]
            iu = iu0[h, None] + ox[None]
            iv = iv0[h, None] + oy[None]
            ok = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
            du = (iu + 0.5) * cell - uv[h, 0, None]
            dv = (iv + 0.5) * cell - uv[h, 1, None]
            q = iA[h, None] * du * du + 2.0 * iB[h, None] * du * dv + iC[h, None] * dv * dv
            al = amp[h, None] * np.exp(-0.5 * q)
            ok &= al > 1e-4
            tau += np.bincount((iv * nu + iu)[ok], weights=-np.log1p(-al[ok]), minlength=nv * nu)
    return tau.reshape(nv, nu)


def _face_members(xyz, pl: Plane, band: float, uv_margin: float) -> np.ndarray:
    idx, _ = assign(xyz, [pl], band, uv_margin)
    return np.nonzero(idx == 0)[0]


def coverage_map(ply: GaussianPly, plane: Plane, cell: float = 0.05, band: float = 0.06,
                 uv_margin: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Coverage map (nv, nu) 0..1 of one plane and in-plane cell mask. Rows = v, columns = u, center of cell (i, j) =
    ((j+.5)cell, (i+.5)cell)."""
    gr = _Grid(plane, cell)
    g = _face_members(ply.xyz, plane, band, uv_margin)
    uv, a, b, c, al, good = _inplane(ply.data, g, plane)
    tau = _raster_tau(uv[good], a[good], b[good], c[good], al[good], cell, gr.nu, gr.nv)
    return 1.0 - np.exp(-tau), gr.inside


def seethrough_cells(ply: GaussianPly, planes: list[Plane], j: int, cameras=None, *, cell: float = 0.10,
                     min_cover: float = 0.5, band: float = 0.06, uv_margin: float = 0.05,
                     hole_search: float | None = 0.30, max_view_dist: float = 12.0, max_view_deg: float = 80.0,
                     max_cams: int = 256, ray_behind: float = 0.5, ray_front: float = 0.06, ray_cams: int = 5) -> dict:
    """Per-cell test for one plane planes[j] (shared by wall_seethrough and the fill wall backdrop).
    Returns {"bad": see-through cells (nv,nu) (not ANDed with seen), "seen": in-plane cells seen by cameras, "inside":
    in-plane cells, "nu", "nv", "cell"}. Without cameras, seen = inside and no ray check."""
    cams = None if cameras is None else np.asarray(cameras, np.float64).reshape(-1, 3)
    pl = planes[j]
    d = ply.data
    xyz = ply.xyz
    tau_thr = -np.log1p(-min_cover)
    gr = _Grid(pl, cell)
    nu, nv, inside = gr.nu, gr.nv, gr.inside
    g = _face_members(xyz, pl, band, uv_margin)
    uv, a, b, c, al, good = _inplane(d, g, pl)
    bad = inside & (_raster_tau(uv[good], a[good], b[good], c[good], al[good], cell, nu, nv) < tau_thr)
    if hole_search is not None and hole_search > band and bad.any():
        gw = _face_members(xyz, pl, hole_search, uv_margin)
        wuv, wa, wb, wc, wal, wgood = _inplane(d, gw, pl)
        bad &= ~(_raster_tau(wuv[wgood], wa[wgood], wb[wgood], wc[wgood], wal[wgood], cell, nu, nv) >= tau_thr)
    seen = inside.copy()
    if cams is not None and inside.any():
        cv_, cu_ = np.nonzero(inside)
        T = pl.point((cu_ + 0.5) * cell, (cv_ + 0.5) * cell)
        vis, vmat, vcams = _seen(pl, j, planes, T, cams, max_dist=max_view_dist, max_deg=max_view_deg, cell=cell,
                                 max_cams=max_cams, return_matrix=True)
        seen[cv_[~vis], cu_[~vis]] = False
        sel = vis & bad[cv_, cu_]
        if sel.any():
            sd_all = xyz @ pl.n - pl.d
            gr_ = np.flatnonzero((sd_all > -(ray_behind + 0.3)) & (sd_all < ray_front + 0.3)
                                 & pl.contains_uv(pl.uv(xyz), 3.0 * ray_behind))
            rc = _ray_coverage(d, gr_, pl, T[sel], vmat[sel], vcams, behind=ray_behind, front=ray_front,
                               n_cams=ray_cams)
            hit = np.isfinite(rc) & (rc >= min_cover)
            bad[cv_[sel][hit], cu_[sel][hit]] = False
    return {"bad": bad, "seen": seen, "inside": inside, "nu": nu, "nv": nv, "cell": cell}


def wall_seethrough(ply: GaussianPly, planes: list[Plane], cameras=None, *, cell: float = 0.10, min_cover: float = 0.5,
                    band: float = 0.06, uv_margin: float = 0.05, hole_search: float | None = 0.30,
                    max_view_dist: float = 12.0, max_view_deg: float = 80.0, max_cams: int = 256,
                    ray_behind: float = 0.5, ray_front: float = 0.06, ray_cams: int = 5) -> dict:
    """'Wall see-through %': per plane, area fraction of in-plane cells visible to training cameras with coverage <
    min_cover (no filling). Hole test same as repair_faces: plane band raster coverage -> coverage within ±hole_search
    -> training camera ray coverage (_ray_coverage, up to ray_behind behind the plane); see-through only if all three
    fall short. Unlike the count of opacity < 0.5 (translucent_ratio), this measures the area where you actually see
    past the wall. Without cameras (M,3), all in-plane cells count as seen and no ray check is done. Cell test is
    seethrough_cells. Returns {"faces": {id: {"kind", "seen_m2", "seethrough_m2", "pct"}}, "walls_pct", "all_pct",
    "cell", "min_cover", ...}."""
    t0 = time.time()
    cams = None if cameras is None else np.asarray(cameras, np.float64).reshape(-1, 3)
    cell_a = cell * cell
    faces: dict = {}
    for j, pl in enumerate(planes):
        r = seethrough_cells(ply, planes, j, cams, cell=cell, min_cover=min_cover, band=band, uv_margin=uv_margin,
                             hole_search=hole_search, max_view_dist=max_view_dist, max_view_deg=max_view_deg,
                             max_cams=max_cams, ray_behind=ray_behind, ray_front=ray_front, ray_cams=ray_cams)
        n_seen = int(r["seen"].sum())
        n_bad = int((r["bad"] & r["seen"]).sum())
        faces[pl.id] = {"kind": pl.kind, "seen_m2": round(n_seen * cell_a, 3), "seethrough_m2": round(n_bad * cell_a, 3),
                        "pct": round(100.0 * n_bad / n_seen, 2) if n_seen else None}

    def pct(fs):
        sm = sum(f["seen_m2"] for f in fs)
        return round(100.0 * sum(f["seethrough_m2"] for f in fs) / sm, 2) if sm > 0 else None
    walls = [f for f in faces.values() if f["kind"] == "wall"]
    return {"faces": faces, "walls_pct": pct(walls), "all_pct": pct(list(faces.values())), "cell": cell,
            "min_cover": min_cover, "cameras": None if cams is None else int(len(cams)),
            "seconds": round(time.time() - t0, 2)}


# ---------------- novel-view see-through (12-04) ----------------
# Measured only with training camera rays (wall_seethrough), stacked semi-transparent splats look opaque from training
# views and give '0%' (corridors 1/2 LichtFeld default, 46-50% semi-transparent: report 0.0% but walls/floor
# see-through in the viewer). VR views from off the path -> measure the same ray coverage (_ray_cov_rays) from 'novel
# views': training cameras moved sideways/up/down and turned.
NOVEL_LATERAL = 0.5          # max sideways (m)
NOVEL_HEIGHT = 0.3           # max up/down (m)
NOVEL_YAW = 30.0             # max left/right turn (deg)
NOVEL_PITCH = (-35.0, 15.0)  # down(-) to up(+) (deg). Looks more at floor and lower walls
NOVEL_HFOV = 80.0            # novel-view field of view (deg, horizontal)
NOVEL_VFOV = 50.0
STRICT_COVER = 0.9           # 'nearly opaque' threshold (0.5 passes even if half the background shows through)


def _up_vector(planes: list[Plane], rotations) -> np.ndarray:
    """Up: floor normal (into room = up) > negated ceiling normal > negated mean camera down axis > +z."""
    for p in planes:
        if p.kind == "floor":
            return np.asarray(p.n, float)
    for p in planes:
        if p.kind == "ceiling":
            return -np.asarray(p.n, float)
    if rotations is not None and len(rotations):
        u = -np.asarray(rotations, float)[:, 1, :].mean(0)       # COLMAP camera y axis = down
        if np.linalg.norm(u) > 1e-6:
            return u / np.linalg.norm(u)
    return np.array([0.0, 0.0, 1.0])


def _blocked(planes: list[Plane], A: np.ndarray, B: np.ndarray, margin: float) -> np.ndarray:
    """True if segment A -> B crosses a plane (excluding door holes) or B is within margin of a plane."""
    bad = np.zeros(len(B), bool)
    for p in planes:
        sa, sb = p.signed_dist(A), p.signed_dist(B)
        cross = (sa * sb < 0)
        if cross.any():
            t = sa[cross] / (sa[cross] - sb[cross])
            X = A[cross] + t[:, None] * (B[cross] - A[cross])
            hit = np.zeros(len(B), bool)
            hit[np.flatnonzero(cross)] = p.contains_uv(p.uv(X))
            bad |= hit
        near = np.abs(sb) < margin
        if near.any():
            hit = np.zeros(len(B), bool)
            hit[np.flatnonzero(near)] = p.contains_uv(p.uv(B[near]))
            bad |= hit
    return bad


def novel_views(centers, rotations=None, planes: list[Plane] = (), *, n_base: int = 48, per_cam: int = 4,
                lateral: float = NOVEL_LATERAL, height: float = NOVEL_HEIGHT, yaw_deg: float = NOVEL_YAW,
                pitch_deg: tuple[float, float] = NOVEL_PITCH, margin: float = 0.15, rng=0) -> dict:
    """Novel views moved from training cameras. centers (M,3), rotations (M,3,3) COLMAP R (cam_from_world; if None,
    path direction is forward). per_cam views for each of n_base training cameras (evenly spaced): sideways
    ±(0.4-1)·lateral, up/down ±height, yaw ±yaw_deg, pitch pitch_deg (uniform random). If the move crosses a plane
    (excluding door holes) or ends within margin of a plane, halve it and retry twice; if still blocked, drop. Returns
    {"pos" (K,3), "fwd", "right", "up" (K,3) unit, "base" (K,) training camera index}."""
    rng = _rng(rng)
    C = np.asarray(centers, float).reshape(-1, 3)
    M = len(C)
    out = {k: np.zeros((0, 3)) for k in ("pos", "fwd", "right", "up")}
    out["base"] = np.zeros(0, np.int64)
    if M == 0:
        return out
    Rs = None if rotations is None else np.asarray(rotations, float).reshape(-1, 3, 3)
    up = _up_vector(list(planes), Rs)
    if Rs is not None:
        F = Rs[:, 2, :].copy()                                    # COLMAP camera z axis = forward
    else:
        F = np.gradient(C, axis=0) if M > 1 else np.array([[1.0, 0.0, 0.0]])
    F = F - (F @ up)[:, None] * up                                # horizontal forward
    nf = np.linalg.norm(F, axis=1)
    alt = np.cross(up, [1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.cross(up, [0.0, 1.0, 0.0])
    F[nf < 1e-6] = alt / np.linalg.norm(alt)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    idx = np.unique(np.linspace(0, M - 1, min(n_base, M)).round().astype(int))
    b = np.repeat(idx, per_cam)
    K = len(b)
    f0 = F[b]
    r0 = np.cross(f0, up)
    side = rng.choice([-1.0, 1.0], K) * rng.uniform(0.4, 1.0, K) * lateral
    dz = rng.uniform(-1.0, 1.0, K) * height
    yaw = np.radians(rng.uniform(-yaw_deg, yaw_deg, K))
    pit = np.radians(rng.uniform(pitch_deg[0], pitch_deg[1], K))
    off = side[:, None] * r0 + dz[:, None] * up
    pos = C[b] + off
    keep = np.ones(K, bool)
    if len(planes):
        bad = _blocked(list(planes), C[b], pos, margin)
        for _ in range(2):
            if not bad.any():
                break
            off[bad] *= 0.5
            pos[bad] = C[b][bad] + off[bad]
            bad[bad] = _blocked(list(planes), C[b][bad], pos[bad], margin)
        keep = ~bad
    fh = np.cos(yaw)[:, None] * f0 + np.sin(yaw)[:, None] * r0 * -1.0   # CCW seen from above = left (yaw +)
    fwd = np.cos(pit)[:, None] * fh + np.sin(pit)[:, None] * up
    right = np.cross(fwd, up)
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
    upv = np.cross(right, fwd)
    return {"pos": pos[keep], "fwd": fwd[keep], "right": right[keep], "up": upv[keep], "base": b[keep]}


def _in_fov(views: dict, k: np.ndarray, T: np.ndarray, hfov: float, vfov: float) -> np.ndarray:
    """Whether each point T (N,3) is on screen for each view k (K',) (N, K')."""
    D = T[:, None, :] - views["pos"][k][None]
    z = np.einsum("nkc,kc->nk", D, views["fwd"][k])
    x = np.einsum("nkc,kc->nk", D, views["right"][k])
    y = np.einsum("nkc,kc->nk", D, views["up"][k])
    th, tv = np.tan(np.radians(hfov / 2)), np.tan(np.radians(vfov / 2))
    return (z > 0.05) & (np.abs(x) < th * z) & (np.abs(y) < tv * z)


def support_masks(planes: list[Plane], pts: np.ndarray, cell: float, band: float = 0.06,
                  min_pts: int = 5) -> dict:
    """{plane id: (nv, nu) bool}: cells of each plane with >= min_pts of pts (SfM points with a track, same coords as
    the planes) within +-band of it. For see-through % on cells the scan supports: a plan plane over empty space
    (open side, doorway) otherwise counts as 'see-through' for every run without seeds there (P13-2)."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    out = {}
    for pl in planes:
        gr = _Grid(pl, cell)
        cnt = np.zeros((gr.nv, gr.nu), np.int64)
        if len(pts):
            m = np.abs(pts @ pl.n - pl.d) < band
            uv = pl.uv(pts[m])
            iu, iv, ok = _cells(uv[:, 0], uv[:, 1], cell, gr.nu, gr.nv)
            np.add.at(cnt, (iv[ok], iu[ok]), 1)
        out[pl.id] = cnt >= min_pts
    return out


def novel_seethrough_cells(ply: GaussianPly, planes: list[Plane], j: int, views: dict, *, cell: float = 0.2,
                           max_cells: int | None = 600, rays_per_cell: int = 3, max_view_dist: float = 8.0,
                           max_view_deg: float = 80.0, ray_behind: float = 0.5, ray_front: float = 0.06,
                           hfov: float = NOVEL_HFOV, vfov: float = NOVEL_VFOV, rng=0,
                           cell_mask: dict | None = None) -> dict:
    """Split plane planes[j] into cell cells (only those in cell_mask[id], from support_masks, if given); for each cell novel views (views) see on screen without occlusion, ray
    coverage toward the cell center from up to rays_per_cell views (_ray_cov_rays: Gaussians from ray_front in front
    to ray_behind behind, same as the training-view test). If seen cells exceed max_cells, a random subset is measured
    (None = all). Returns {"seen" (nv,nu) seen cells, "iv", "iu" measured cell indices, "cov" (measured cells,
    rays_per_cell) coverage (nan = no more views saw it),
            "view" (same shape) view index of each ray (-1 = none), "nu", "nv", "cell", "n_seen"}."""
    rng = _rng(rng)
    pl = planes[j]
    gr = _Grid(pl, cell)
    nu, nv, inside = gr.nu, gr.nv, gr.inside
    if cell_mask is not None:
        inside = inside & cell_mask.get(pl.id, np.zeros_like(inside))
    res = {"seen": np.zeros((nv, nu), bool), "iv": np.zeros(0, np.int64), "iu": np.zeros(0, np.int64),
           "cov": np.zeros((0, rays_per_cell)), "view": np.zeros((0, rays_per_cell), np.int64),
           "nu": nu, "nv": nv, "cell": cell, "n_seen": 0}
    pos = np.asarray(views.get("pos", np.zeros((0, 3))), float).reshape(-1, 3)
    if not inside.any() or len(pos) == 0:
        return res
    cv_, cu_ = np.nonzero(inside)
    T = pl.point((cu_ + 0.5) * cell, (cv_ + 0.5) * cell)
    front = np.flatnonzero(pos @ pl.n - pl.d > 0.05)              # same order as the views _seen picks
    if len(front) == 0:
        return res
    vis, vmat, vcams = _seen(pl, j, planes, T, pos, max_dist=max_view_dist, max_deg=max_view_deg, cell=cell,
                             max_cams=len(pos) + 1, return_matrix=True)
    vmat &= _in_fov(views, front, T, hfov, vfov)
    vis = vmat.any(1)
    res["seen"][cv_[vis], cu_[vis]] = True
    res["n_seen"] = int(vis.sum())
    sel = np.flatnonzero(vis)
    if max_cells is not None and len(sel) > max_cells:
        sel = np.sort(rng.choice(sel, max_cells, replace=False))
    if len(sel) == 0:
        return res
    # per cell, rays_per_cell random views among those seeing it (evenly shuffled)
    vm = vmat[sel]
    pick = np.zeros_like(vm)
    for i in range(len(sel)):
        ks = np.flatnonzero(vm[i])
        if len(ks) > rays_per_cell:
            ks = rng.choice(ks, rays_per_cell, replace=False)
        pick[i, ks] = True
    xyz = ply.xyz
    sd_all = xyz @ pl.n - pl.d
    g = np.flatnonzero((sd_all > -(ray_behind + 0.3)) & (sd_all < ray_front + 0.3)
                       & pl.contains_uv(pl.uv(xyz), 3.0 * ray_behind))
    rt, rc, cov = _ray_cov_rays(ply.data, g, pl, T[sel], pick, vcams, behind=ray_behind, front=ray_front,
                                n_cams=rays_per_cell)
    C = np.full((len(sel), rays_per_cell), np.nan)
    W = np.full((len(sel), rays_per_cell), -1, np.int64)
    if len(rt):
        order = np.argsort(rt, kind="stable")
        rts = rt[order]
        first = np.searchsorted(rts, rts, side="left")
        slot = np.arange(len(rts)) - first
        C[rts, slot] = cov[order]
        W[rts, slot] = front[rc[order]]
    res.update(iv=cv_[sel], iu=cu_[sel], cov=C, view=W)
    return res


def novel_seethrough(ply: GaussianPly, planes: list[Plane], views: dict, *, cell: float = 0.2,
                     min_cover: float = 0.5, strict_cover: float = STRICT_COVER, max_cells: int | None = 600,
                     rays_per_cell: int = 3, max_view_dist: float = 8.0, max_view_deg: float = 80.0,
                     ray_behind: float = 0.5, ray_front: float = 0.06, hfov: float = NOVEL_HFOV,
                     vfov: float = NOVEL_VFOV, rng=0, per_view: bool = False, cell_mask: dict | None = None) -> dict:
    """'Novel-view see-through %': per plane, fraction of rays cast at cells seen by novel views with coverage <
    min_cover (weighted by cell area = view-averaged see-through area among visible area). pct_strict uses coverage <
    strict_cover (0.9: over 10% shows through). Returns {"faces": {id: {"kind", "seen_m2", "seethrough_m2", "pct",
    "pct_strict", "rays"}}, "walls_pct", "floor_pct",
            "ceiling_pct", "all_pct", "walls_pct_strict", ..., "views", "cell", "min_cover", "strict_cover", "seconds"}.
    per_view=True adds "per_view": {"rays": [rays per view], "bad": [rays with coverage < min_cover]} (for picking the
    worst views)."""
    t0 = time.time()
    rng = _rng(rng)
    faces: dict = {}
    K = int(len(views.get("pos", [])))
    v_rays, v_bad = np.zeros(K, np.int64), np.zeros(K, np.int64)
    a = cell * cell
    for j, pl in enumerate(planes):
        r = novel_seethrough_cells(ply, planes, j, views, cell=cell, max_cells=max_cells, rays_per_cell=rays_per_cell,
                                   max_view_dist=max_view_dist, max_view_deg=max_view_deg, ray_behind=ray_behind,
                                   ray_front=ray_front, hfov=hfov, vfov=vfov, rng=rng, cell_mask=cell_mask)
        cov = r["cov"]
        ok = np.isfinite(cov)
        if K and ok.any():
            np.add.at(v_rays, r["view"][ok], 1)
            np.add.at(v_bad, r["view"][ok & (np.nan_to_num(cov, nan=1.0) < min_cover)], 1)
        n_meas = int((ok.sum(1) > 0).sum())
        seen_m2 = r["n_seen"] * a
        f = {"kind": pl.kind, "seen_m2": round(seen_m2, 3), "seethrough_m2": 0.0, "pct": None, "pct_strict": None,
             "rays": int(ok.sum())}
        if n_meas:
            m = ok.sum(1) > 0
            fr = np.nansum(cov < min_cover, 1)[m] / ok.sum(1)[m]       # see-through ray fraction per cell
            fs = np.nansum(cov < strict_cover, 1)[m] / ok.sum(1)[m]
            f["pct"] = round(100.0 * float(fr.mean()), 2)
            f["pct_strict"] = round(100.0 * float(fs.mean()), 2)
            f["seethrough_m2"] = round(seen_m2 * float(fr.mean()), 3)
        faces[pl.id] = f

    def pct(kind, key):
        fs = [f for f in faces.values() if (kind is None or f["kind"] == kind) and f[key] is not None]
        sm = sum(f["seen_m2"] for f in fs)
        return round(sum(f["seen_m2"] * f[key] for f in fs) / sm, 2) if sm > 0 else None
    out = {"faces": faces, "views": int(len(views.get("pos", []))), "cell": cell, "min_cover": min_cover,
           "strict_cover": strict_cover, "rays_per_cell": rays_per_cell, "max_cells": max_cells}
    for name, kind in (("walls", "wall"), ("floor", "floor"), ("ceiling", "ceiling"), ("all", None)):
        out[f"{name}_pct"] = pct(kind, "pct")
        out[f"{name}_pct_strict"] = pct(kind, "pct_strict")
    if per_view:
        out["per_view"] = {"rays": v_rays.tolist(), "bad": v_bad.tolist()}
    out["seconds"] = round(time.time() - t0, 2)
    return out


def novel_bad_cells(ply: GaussianPly, planes: list[Plane], j: int, views: dict, *, cell: float, min_cover: float,
                    frac: float = 1 / 3, **kw) -> tuple[np.ndarray, np.ndarray]:
    """For the backdrop test: cells of plane planes[j] (all measured) where >= frac of novel-view rays have coverage <
    min_cover, and cells novel views saw. Returns (bad (nv,nu), seen (nv,nu))."""
    r = novel_seethrough_cells(ply, planes, j, views, cell=cell, max_cells=None, **kw)
    bad = np.zeros((r["nv"], r["nu"]), bool)
    cov = r["cov"]
    if len(cov):
        ok = np.isfinite(cov)
        n = ok.sum(1)
        b = (n > 0) & (np.nansum(cov < min_cover, 1) >= np.ceil(frac * np.maximum(n, 1) - 1e-9))
        bad[r["iv"][b], r["iu"][b]] = True
    return bad, r["seen"]


# ---------------- camera visibility ----------------
def _seen(pl: Plane, j: int, planes: list[Plane], targets: np.ndarray, cams: np.ndarray, *, max_dist: float,
          max_deg: float, cell: float, max_cams: int, return_matrix: bool = False):
    """Whether each target (3D point on a plane) is visible unoccluded from any camera.
    return_matrix=True returns (seen, visibility matrix (targets, cameras used) bool, centers of cameras used (K,3))."""
    seen = np.zeros(len(targets), bool)
    sdc = cams @ pl.n - pl.d
    cams = cams[sdc > 0.05]
    if len(cams) == 0 or len(targets) == 0:
        return (seen, np.zeros((len(targets), len(cams)), bool), cams) if return_matrix else seen
    if len(cams) > max_cams:
        cams = cams[np.linspace(0, len(cams) - 1, max_cams).round().astype(int)]
    sdc = cams @ pl.n - pl.d
    min_cos = np.cos(np.radians(max_deg))
    others = [(o, k) for k, o in enumerate(planes) if k != j]
    step = max(1, 200_000 // len(cams))
    mat = np.zeros((len(targets), len(cams)), bool) if return_matrix else None
    for s in range(0, len(targets), step):
        T = targets[s:s + step]
        D = T[:, None, :] - cams[None]                    # camera -> target
        dist = np.linalg.norm(D, axis=2)
        ok = (dist < max_dist) & (sdc[None] / np.maximum(dist, 1e-9) > min_cos)
        for o, _ in others:
            if not ok.any():
                break
            den = D @ o.n
            num = o.d - cams @ o.n
            with np.errstate(divide="ignore", invalid="ignore"):
                t = num[None] / den
            hit = ok & (t > 0) & (t < 1) & ((1 - t) * dist > 2 * cell)
            if not hit.any():
                continue
            ii, kk = np.nonzero(hit)
            X = cams[kk] + t[ii, kk, None] * D[ii, kk]
            blk = o.contains_uv(o.uv(X), 0.0)
            ok[ii[blk], kk[blk]] = False
        seen[s:s + step] = ok.any(1)
        if mat is not None:
            mat[s:s + step] = ok
    return (seen, mat, cams) if return_matrix else seen


def _ray_coverage(d: np.ndarray, g: np.ndarray, pl: Plane, targets: np.ndarray, vis: np.ndarray, cams: np.ndarray,
                  *, behind: float, front: float, n_cams: int, max_search: float = 0.3) -> np.ndarray:
    """Per-point median of per-ray coverage (_ray_cov_rays). nan for points no camera sees."""
    out = np.full(len(targets), np.nan)
    rt, _, cov = _ray_cov_rays(d, g, pl, targets, vis, cams, behind=behind, front=front, n_cams=n_cams,
                               max_search=max_search)
    if len(rt) == 0:
        return out
    order = np.argsort(rt, kind="stable")
    ks_, starts = np.unique(rt[order], return_index=True)
    ends = np.append(starts[1:], len(order))
    for m, a0, b0 in zip(ks_, starts, ends):
        out[m] = float(np.median(cov[order[a0:b0]]))
    return out


def _ray_cov_rays(d: np.ndarray, g: np.ndarray, pl: Plane, targets: np.ndarray, vis: np.ndarray, cams: np.ndarray,
                  *, behind: float, front: float, n_cams: int, max_search: float = 0.3,
                  windows: list[tuple[float, float]] | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coverage seen along training camera rays (11-28 wall_ab bug 5). For each target (M,3) on a plane, rays from up
    to n_cams (evenly spaced) of the cameras seeing it (vis matrix) sum the opacity of Gaussians they pass between
    front in front of and behind behind the plane (signed distance along the normal): α_i = min(0.99, o_i · max_t
    exp(-½ (x(t)-μ)ᵀ Σ⁻¹ (x(t)-μ))) (max along the ray, t clipped to the window), coverage = 1 - Π(1 - α_i). Coverage
    per view, then the median. Trained 3DGS draws textureless white walls with Gaussians tens of cm behind the plane
    or elongated along the normal, and coverage measured perpendicular to the plane (coverage_map) saw cells actually
    opaque from oblique training views as holes (wall_ab A: even measured at ±30 cm, median render alpha of 'hole'
    cells was 1.0). g: candidate Gaussian indices (pre-filtered near the plane). Returns (ray point index, camera
    index, coverage), each (R,). Coverage 0 (empty) if there are no candidate Gaussians. windows (12-04 N1,
    walls/vrview): given [(front_i, behind_i), ...], coverage per window instead of front/behind -> coverage (R, W).
    Negative front_i starts -front_i behind the plane (e.g. (-0.04, 0.5) = 4-50 cm behind the plane, 'fog behind').
    Candidates gathered once with the widest window."""
    from scipy.spatial import cKDTree

    M = len(targets)
    wins = None if windows is None else [(float(a), float(b)) for a, b in windows]
    W = 1 if wins is None else len(wins)
    empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0) if wins is None else np.zeros((0, W)))
    if M == 0 or len(cams) == 0:
        return empty
    if wins is not None:                                        # gather candidates with the widest window
        front = max(a for a, _ in wins)
        behind = max(b for _, b in wins)
    mu = np.stack([d["x"][g], d["y"][g], d["z"][g]], 1).astype(np.float64)
    q = np.stack([d[f"rot_{i}"][g] for i in range(4)], 1).astype(np.float64)
    qn = np.linalg.norm(q, axis=1)
    q[~(np.isfinite(qn) & (qn > 1e-12))] = (1.0, 0.0, 0.0, 0.0)
    R = plyio.quat_to_mat(q)
    inv_s2 = np.exp(-2.0 * np.stack([d[f"scale_{i}"][g] for i in range(3)], 1).astype(np.float64))
    Sinv = np.einsum("nij,nj,nkj->nik", R, inv_s2, R)          # Σ⁻¹ = R S⁻² Rᵀ
    op = _sigmoid(d["opacity"][g])
    smax = np.exp(np.stack([d[f"scale_{i}"][g] for i in range(3)], 1).astype(np.float64)).max(1)
    small = 3.0 * smax <= max_search
    tree = cKDTree(mu[small]) if small.any() else None
    small_i = np.flatnonzero(small)
    # large Gaussians are candidates for every ray (capped count)
    big_i = np.flatnonzero(~small)[:4000]
    rays_t, rays_c, rays_k = [], [], []
    for m in range(M):
        ks = np.flatnonzero(vis[m])
        if len(ks) == 0:
            continue
        if len(ks) > n_cams:
            ks = ks[np.linspace(0, len(ks) - 1, n_cams).round().astype(int)]
        rays_t.extend([m] * len(ks))
        rays_c.extend(ks.tolist())
    if not rays_t:
        return empty
    rt = np.array(rays_t)
    rcam = np.array(rays_c)
    if len(g) == 0:
        return rt, rcam, np.zeros(len(rt)) if wins is None else np.zeros((len(rt), W))
    C = cams[rcam]
    T = targets[rt]
    D = T - C
    L = np.linalg.norm(D, axis=1)
    D /= L[:, None]
    cos_in = np.maximum(-(D @ pl.n), 1e-3)                     # ray enters from the inner side (n points into the room)
    t0 = L - front / cos_in                                     # point front in front of the plane
    t1 = L + behind / cos_in                                    # point behind behind the plane
    tau = np.zeros((len(rt), W))
    if wins is None:
        lims = [(t0, t1)]
    else:
        lims = [(L - a / cos_in, L + b / cos_in) for a, b in wins]
    pairs_r, pairs_g = [], []
    if tree is not None:
        step = max_search
        for r in range(len(rt)):
            n_s = int(np.ceil((t1[r] - t0[r]) / step)) + 1
            ts = np.linspace(t0[r], t1[r], n_s)
            pts = C[r] + ts[:, None] * D[r]
            hits = tree.query_ball_point(pts, max_search)
            cand = np.unique(np.concatenate([np.asarray(h, np.int64) for h in hits])) if len(hits) else np.zeros(0, np.int64)
            if len(cand):
                pairs_r.append(np.full(len(cand), r))
                pairs_g.append(small_i[cand])
    if len(big_i):
        pairs_r.append(np.repeat(np.arange(len(rt)), len(big_i)))
        pairs_g.append(np.tile(big_i, len(rt)))
    if pairs_r:
        pr = np.concatenate(pairs_r)
        pg = np.concatenate(pairs_g)
        B = 1 << 20
        for s0 in range(0, len(pr), B):
            r_, g_ = pr[s0:s0 + B], pg[s0:s0 + B]
            o = C[r_]
            dd = D[r_]
            dm = mu[g_] - o
            Si = Sinv[g_]
            Sd = np.einsum("nij,nj->ni", Si, dd)
            a = np.einsum("ni,ni->n", dd, Sd)
            b = np.einsum("ni,ni->n", dm, Sd)
            tstar = b / np.maximum(a, 1e-30)
            for w, (ta, tb) in enumerate(lims):
                t = np.clip(tstar, ta[r_], tb[r_])
                x = o + t[:, None] * dd - mu[g_]
                qf = np.einsum("ni,nij,nj->n", x, Si, x)
                al = np.minimum(op[g_] * np.exp(-0.5 * qf), ALPHA_MAX)
                keep = al > 1e-4
                tau[:, w] += np.bincount(r_[keep], weights=-np.log1p(-al[keep]), minlength=len(rt))
    cov = 1.0 - np.exp(-tau)
    return rt, rcam, cov[:, 0] if wins is None else cov


# ---------------- fill helpers (adapted from splat-repair) ----------------
def _rim_density(cnt: np.ndarray, rim: np.ndarray) -> float:
    """per_cell from repair._repair_chart_body (median donor count of rim cells) changed to a 10-90 percentile trimmed
    mean: with small counts like 2-3 per cell, the integer median underestimates density by up to 30%."""
    v = cnt[rim]
    if not v.size:
        return 1.0
    lo, hi = np.percentile(v, [10, 90])
    m = v[(v >= lo) & (v <= hi)]
    return float(np.clip(m.mean() if m.size else np.mean(v), 0.05, 64.0))


def _deficit_fraction(tau_have: np.ndarray, tau_rim: float) -> np.ndarray:
    """Missing optical depth fraction (optical depth addition of repair._scale_opacity). 0 = already at rim level, 1 =
    empty."""
    return np.clip((tau_rim - tau_have) / max(tau_rim, 1e-9), 0.0, 1.0)


def _pick_rim_donors(tree, pool_uv_n: int, targets_uv: np.ndarray, rng) -> np.ndarray:
    """repair._donors_from_rim: stochastic pick among k neighbours by inverse distance weight. Returns indices into
    pool."""
    k = int(min(KNN, pool_uv_n))
    dd, jj = tree.query(targets_uv, k=k)
    if k == 1:
        dd, jj = dd[:, None], jj[:, None]
    w = 1.0 / np.maximum(dd, 1e-9)
    w /= w.sum(1, keepdims=True)
    cum = np.cumsum(w, axis=1)
    pick = (cum < rng.random((len(targets_uv), 1))).sum(1).clip(0, k - 1)
    return jj[np.arange(len(targets_uv)), pick]


def _tone_field(dc_sum: np.ndarray, w_sum: np.ndarray, known: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Low-frequency DC color field of the plane (nv, nu, 3). Weighted mean of well covered cells clipped to median ±
    3 MAD, normalized convolution, gaps take the nearest value."""
    from scipy import ndimage

    nv, nu = known.shape
    F = np.zeros((nv, nu, 3))
    have = known & (w_sum > 1e-9)
    if not have.any():
        return F
    mean = np.where(have[..., None], dc_sum / np.maximum(w_sum, 1e-9)[..., None], 0.0)
    vals = mean[have]
    med = np.median(vals, 0)
    mad = np.median(np.abs(vals - med), 0) * 1.4826 + 1e-6
    mean = np.clip(mean, med - 3 * mad, med + 3 * mad)
    m = have.astype(np.float64)
    den = ndimage.gaussian_filter(m, sigma_cells, mode="nearest")
    for ch in range(3):
        F[..., ch] = ndimage.gaussian_filter(mean[..., ch] * m, sigma_cells, mode="nearest") / np.maximum(den, 1e-12)
    ok = den > 1e-3
    if not ok.all():
        ind = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        F = F[tuple(ind)]
    return F


# ---------------- main ----------------
def repair_faces(ply: GaussianPly, planes: list[Plane], *, cell: float = 0.05, min_cover: float = 0.5,
                 max_hole_m2: float | None = 4.0, cameras=None, rng=0, band: float = 0.06,
                 uv_margin: float = 0.05, rim_m: float = 0.25, max_donor_sigma: float = 0.25,
                 min_donors: int = 8, color_smooth: float = 1.0, tone_sigma: float = 0.3, passes: int = 6,
                 max_view_dist: float = 12.0, max_view_deg: float = 80.0, max_cams: int = 256,
                 texture: dict | None = None, texture_rest: str = "keep", hole_search: float | None = 0.30,
                 ray_check: bool = True, ray_behind: float = 0.5, ray_front: float = 0.06, ray_cams: int = 5
                 ) -> tuple[GaussianPly, dict]:
    """New PLY with cells of coverage < min_cover per plane (excluding door holes) filled by whole copies of rim
    donors on the same plane. Rules in module docstring.

    info: n_added, n_before, n_after, seconds, params, faces[id] = {hole_m2_before, hole_m2_after, cover_before,
    cover_after (fraction of in-plane cells with coverage >= min_cover), n_added, n_holes, n_holes_filled,
    skipped_large_m2, unseen_m2, no_donor_m2, n_textured (when texture is given)}."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    t0 = time.time()
    plyio.check_required(ply.names)
    if not 0 < min_cover < 1:
        raise ValueError("min_cover must be in 0..1")
    if texture_rest not in ("keep", "zero"):
        raise ValueError("texture_rest must be keep | zero")
    rest_names = [k for k in ply.names if k.startswith("f_rest_")]
    rng = _rng(rng)
    d = ply.data
    N = len(d)
    cams = None if cameras is None else np.asarray(cameras, np.float64).reshape(-1, 3)
    tau_thr = -np.log1p(-min_cover)
    xyz = ply.xyz
    own, _ = assign(xyz, planes, band, uv_margin)        # donors: only on their single nearest plane
    info: dict = {"n_before": int(N), "n_added": 0, "faces": {},
                  "params": {"cell": cell, "min_cover": min_cover, "max_hole_m2": max_hole_m2,
                             "cameras": None if cams is None else int(len(cams)), "band": band,
                             "rim_m": rim_m, "max_donor_sigma": max_donor_sigma, "color_smooth": color_smooth,
                             "tone_sigma": tone_sigma, "passes": passes,
                             "texture": None if not texture else sorted(texture), "texture_rest": texture_rest,
                             "hole_search": hole_search, "ray_check": bool(ray_check and cams is not None),
                             "ray_behind": ray_behind, "ray_front": ray_front, "ray_cams": ray_cams}}
    new_parts: list[np.ndarray] = []
    cell_a = cell * cell
    for j, pl in enumerate(planes):
        gr = _Grid(pl, cell)
        nu, nv, inside = gr.nu, gr.nv, gr.inside
        fi = {"hole_m2_before": 0.0, "hole_m2_after": 0.0, "cover_before": None, "cover_after": None,
              "n_added": 0, "n_holes": 0, "n_holes_filled": 0, "skipped_large_m2": 0.0, "unseen_m2": 0.0,
              "no_donor_m2": 0.0}
        info["faces"][pl.id] = fi
        tex = texture.get(pl.id) if texture else None
        if tex is not None:
            fi["n_textured"] = 0
        n_in = int(inside.sum())
        if n_in == 0:
            continue
        g = _face_members(xyz, pl, band, uv_margin)
        uv, a, b, c, al, good = _inplane(d, g, pl)
        tau = _raster_tau(uv[good], a[good], b[good], c[good], al[good], cell, nu, nv)
        bad = inside & (tau < tau_thr)
        wide_cov = np.zeros_like(bad)
        if hole_search is not None and hole_search > band and bad.any():
            # real wall slightly tilted or a few cm off the plane: looks empty within band but not a hole if covered
            # within ±hole_search
            gw = _face_members(xyz, pl, hole_search, uv_margin)
            wuv, wa, wb, wc, wal, wgood = _inplane(d, gw, pl)
            tau_w = _raster_tau(wuv[wgood], wa[wgood], wb[wgood], wc[wgood], wal[wgood], cell, nu, nv)
            wide_cov = inside & (tau_w >= tau_thr)
            fi["covered_off_plane_m2"] = float((bad & wide_cov).sum() * cell_a)
            bad &= ~wide_cov
        ray_cov = np.zeros_like(bad)
        if cams is not None and ray_check and bad.any():
            # re-measure with training camera rays: not a hole if Gaussians within ray_behind behind the plane already
            # render opaque from oblique views
            cv_, cu_ = np.nonzero(bad)
            T = pl.point((cu_ + 0.5) * cell, (cv_ + 0.5) * cell)
            _, vmat, vcams = _seen(pl, j, planes, T, cams, max_dist=max_view_dist, max_deg=max_view_deg, cell=cell,
                                   max_cams=max_cams, return_matrix=True)
            sd_all = xyz @ pl.n - pl.d
            gr_ = np.flatnonzero((sd_all > -(ray_behind + 0.3)) & (sd_all < ray_front + 0.3)
                                 & pl.contains_uv(pl.uv(xyz), 3.0 * ray_behind))
            rc = _ray_coverage(d, gr_, pl, T, vmat, vcams, behind=ray_behind, front=ray_front, n_cams=ray_cams)
            hit = np.isfinite(rc) & (rc >= min_cover)
            ray_cov[cv_[hit], cu_[hit]] = True
            fi["covered_by_rays_m2"] = float(hit.sum() * cell_a)
            bad &= ~ray_cov
        fi["hole_m2_before"] = float(bad.sum() * cell_a)
        fi["cover_before"] = float(1.0 - bad.sum() / n_in)
        if not bad.any():
            fi["cover_after"] = fi["cover_before"]
            continue

        # donor candidates (assigned to this plane) and per-cell counts/color sums
        mine = own[g] == j
        big = np.sqrt(np.maximum(0.5 * (a + c) + np.sqrt(0.25 * (a - c) ** 2 + b * b), 0))
        don = mine & good & (al >= DONOR_MIN_ALPHA) & (big <= max_donor_sigma)
        iu, iv, okc = _cells(uv[:, 0], uv[:, 1], cell, nu, nv)
        don &= okc
        cnt = np.bincount((iv * nu + iu)[don], minlength=nv * nu).reshape(nv, nu).astype(np.float64)
        well = inside & (tau >= tau_thr)
        tm = mine & good & okc
        lin_t = (iv * nu + iu)[tm]
        w_t = al[tm]
        dc_t = np.stack([d[f"f_dc_{k}"][g[tm]] for k in range(3)], 1).astype(np.float64)
        w_sum = np.bincount(lin_t, w_t, nv * nu).reshape(nv, nu)
        dc_sum = np.stack([np.bincount(lin_t, w_t * dc_t[:, k], nv * nu) for k in range(3)], 1).reshape(nv, nu, 3)
        F = _tone_field(dc_sum, w_sum, well, tone_sigma / cell)
        don_i = np.nonzero(don)[0]
        don_cell = (iv * nu + iu)[don_i]

        # hole components
        fill = bad.copy()
        if cams is not None:
            cv_, cu_ = np.nonzero(bad)
            T = pl.point((cu_ + 0.5) * cell, (cv_ + 0.5) * cell)
            vis = _seen(pl, j, planes, T, cams, max_dist=max_view_dist, max_deg=max_view_deg, cell=cell,
                        max_cams=max_cams)
            fill[cv_[~vis], cu_[~vis]] = False
            fi["unseen_m2"] = float((~vis).sum() * cell_a)
        lab, nlab = ndimage.label(fill, structure=np.ones((3, 3)))
        fi["n_holes"] = int(nlab)
        objs = ndimage.find_objects(lab)
        added_face: list[np.ndarray] = []
        for li, sl in enumerate(objs, start=1):
            if sl is None:
                continue
            area = float((lab[sl] == li).sum() * cell_a)
            if max_hole_m2 is not None and area > max_hole_m2:
                fi["skipped_large_m2"] += area
                continue
            # rim: well covered cells in the component grown by rim_m. Widen if donors are short
            pool = None
            for grow in (1, 2, 4, 8):
                rc = int(np.ceil(grow * rim_m / cell))
                y0, y1 = max(sl[0].start - rc, 0), min(sl[0].stop + rc, nv)
                x0, x1 = max(sl[1].start - rc, 0), min(sl[1].stop + rc, nu)
                comp = lab[y0:y1, x0:x1] == li
                ring = ndimage.binary_dilation(comp, np.ones((3, 3), bool), iterations=rc) & well[y0:y1, x0:x1]
                if not ring.any():
                    continue
                rim = np.zeros((nv, nu), bool)
                rim[y0:y1, x0:x1] = ring
                sel = rim.ravel()[don_cell]
                if sel.sum() >= min_donors:
                    pool = don_i[sel]
                    break
            if pool is None:
                fi["no_donor_m2"] += area
                continue
            fi["n_holes_filled"] += 1
            per_cell = _rim_density(cnt, rim)
            tau_rim = float(np.median(tau[rim]))
            puv = uv[pool]
            tree = cKDTree(puv)
            pcell_u = np.clip(np.floor(puv[:, 0] / cell).astype(np.int64), 0, nu - 1)
            pcell_v = np.clip(np.floor(puv[:, 1] / cell).astype(np.int64), 0, nv - 1)
            cy, cx = np.nonzero(comp)
            cy, cx = cy + y0, cx + x0
            todo = np.ones(len(cy), bool)
            for ps in range(passes):
                if not todo.any():
                    break
                ty, tx = cy[todo], cx[todo]
                f = _deficit_fraction(tau[ty, tx], tau_rim)
                if ps > 0:
                    f = np.maximum(f, 0.25)               # still below threshold at rim level: add a bit more
                want = per_cell * f
                k = np.floor(want).astype(np.int64)
                k += rng.random(len(want)) < (want - k)
                if ps > 0:
                    k = np.maximum(k, 1)
                if k.sum() == 0:
                    k[:] = 1
                ty, tx = np.repeat(ty, k), np.repeat(tx, k)
                M = len(ty)
                tu = (tx + rng.random(M)) * cell
                tv = (ty + rng.random(M)) * cell
                # if the cell straddles a plane edge/door hole, use the cell center
                out = ~pl.contains_uv(np.stack([tu, tv], 1))
                tu[out] = (tx[out] + 0.5) * cell
                tv[out] = (ty[out] + 0.5) * cell
                loc = _pick_rim_donors(tree, len(pool), np.stack([tu, tv], 1), rng)
                pick = pool[loc]
                rows = d[g[pick]].copy()
                X = pl.point(tu, tv)
                for ci, cn in enumerate("xyz"):
                    rows[cn] = X[:, ci]
                use_tex = np.zeros(M, bool)
                if tex is not None:
                    trgb, tsrc = tex.sample(np.stack([tu, tv], 1))
                    use_tex = tsrc > 0
                    tdc = (trgb / 255.0 - 0.5) / plyio.SH_C0
                    for ci in range(3):
                        rows[f"f_dc_{ci}"][use_tex] = tdc[use_tex, ci]
                    if texture_rest == "zero":
                        for k in rest_names:
                            rows[k][use_tex] = 0
                    fi["n_textured"] += int(use_tex.sum())
                if color_smooth:
                    shift = color_smooth * (F[ty, tx] - F[pcell_v[loc], pcell_u[loc]])
                    shift[use_tex] = 0
                    for ci in range(3):
                        rows[f"f_dc_{ci}"] = rows[f"f_dc_{ci}"].astype(np.float64) + shift[:, ci]
                added_face.append(rows)
                fi["n_added"] += int(M)
                nuv, na, nb_, nc, nal, ngood = _inplane(rows, np.arange(M), pl)
                tau += _raster_tau(nuv[ngood], na[ngood], nb_[ngood], nc[ngood], nal[ngood], cell, nu, nv)
                todo = tau[cy, cx] < tau_thr
        new_parts.extend(added_face)
        after = inside & (tau < tau_thr) & ~wide_cov & ~ray_cov
        fi["hole_m2_after"] = float(after.sum() * cell_a)
        fi["cover_after"] = float(1.0 - after.sum() / n_in)
    if new_parts:
        out = np.concatenate([d] + new_parts)
    else:
        out = d.copy()
    info["n_added"] = int(len(out) - N)
    info["n_after"] = int(len(out))
    info["hole_m2_before"] = float(sum(f["hole_m2_before"] for f in info["faces"].values()))
    info["hole_m2_after"] = float(sum(f["hole_m2_after"] for f in info["faces"].values()))
    info["seconds"] = round(time.time() - t0, 2)
    return GaussianPly(out, list(ply.comments)), info


_REPAIR_KEYS = {k for k, p in inspect.signature(repair_faces).parameters.items() if p.kind is p.KEYWORD_ONLY}


def repair_file(in_ply, out_ply, planes: list[Plane], **opts) -> dict:
    """Read -> repair_faces -> write a new file. Refuses in_ply == out_ply (never overwrite the original)."""
    bad = set(opts) - _REPAIR_KEYS
    if bad:
        raise TypeError(f"unknown options {sorted(bad)}")
    in_ply, out_ply = Path(in_ply), Path(out_ply)
    if in_ply.resolve() == out_ply.resolve():
        raise ValueError("out_ply is the same as in_ply; refusing to overwrite the original")
    ply = plyio.read(in_ply)
    out, info = repair_faces(ply, planes, **opts)
    info = {"in": str(in_ply), "out": str(out_ply), "stats_before": plyio.stats(ply), **info,
            "stats_after": plyio.stats(out)}
    plyio.write(out_ply, out)
    return info
