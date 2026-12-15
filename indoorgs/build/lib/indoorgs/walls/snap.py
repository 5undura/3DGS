"""Snap trained splats onto plan planes (walls, floor, ceiling) (last step of wall flattening).

Input planes are the Plane list refine.py fitted to real wall positions (planes.py). Coordinates are plan coords (m, z
up).

Public API
  assign(xyz, planes, band, uv_margin=0.05)          -> (plane index int32, -1 = none), signed distance
  snap_to_planes(ply, planes, band=.., thickness=..) -> (new GaussianPly, info)   centers onto plane + flatten
  remove_behind_walls(ply, planes, plan, margin=..)  -> (new GaussianPly, info)   remove floaters behind walls/below
    floor/above ceiling
  verify_planes(ply, planes)                         -> {plane id: ok, peak_m}    check floor/ceiling against splat
    density peak
  fraction_in_rooms(ply, plan)                       -> 0..1                     fraction of opaque splats inside plan
    rooms
  splat_flatness(ply, planes, band=.., min_opacity=..) -> dict                   "wall flatness" metric
  snap_file(in_ply, out_ply, planes, plan, **opts)   -> info                     read -> remove -> snap -> write

Decisions (and why)
- Assignment: a Gaussian **center** belongs to a plane if |signed distance| < band and it is inside the plane extent
  (contains_uv, edges widened by uv_margin, door holes excluded). With several planes, the smallest |signed distance|
  wins (corners go to the nearer one). Walls shared by two rooms (back-to-back planes) are split by side
  (planes.better_face).
- Color check (11-28, team feedback): default band 3 cm, and no snapping if the color differs by more than 0.12 (max
  channel) from the local wall color (area-weighted median per 1 m plane cell, or the median photo pixel of that cell
  if a plane texture exists) -> objects on walls such as frames and boards keep their depth.
- Gaussians straddling the wall: if the center is within band, flatten regardless of thickness along the normal. The
  hazy layer in front of walls (Gaussians elongated along the normal) is exactly the "lidar mesh-like" bumpiness to
  remove. Even if the normal axis is long, only that axis shrinks to thickness; the two in-plane axes (carrying
  color/pattern) stay.
- Large background blobs: if the longer in-plane std (exp(scale)) > max_inplane, **leave untouched**
  (neither moved nor flattened). These are background fill spanning several planes, not wall texture; moving them
  breaks other areas. "In-plane axes" = the two axes least aligned with the normal (the same two remain after
  flattening).
- Rotation: apply to all three axes the **minimal rotation** Q (Rodrigues) taking the axis a most aligned with the
  normal to ±n (sign of a). The other two axes then lie in the plane, orthonormal and right-handed (same result as
  "project onto plane, then re-orthogonalize", with the smallest rotation). Quaternions are normalized (w >= 0). Axis
  indices don't change, so scale_k stays with its axis.
- Needles (11-28 review): if the axis most aligned with the normal is the longest (over 2x the mid axis) and tilted
  more than 30 deg from it (up to ~55 deg possible), shrinking it to 4 mm turns a 20 cm needle into a dot. Such
  Gaussians are only moved, not flattened -> needle splitting after snap (walls/cleanup.py) handles them.
- Color (f_dc, f_rest), opacity and normals (nx..) are untouched (SH is in world coords, independent of the Gaussian's
  own axis rotation). Unassigned Gaussians stay bit-identical. Property order and format follow the input.
- Behind-wall removal: removed if it projects inside a wall extent (door holes **excluded**), signed distance <
  -margin, and it is **not inside any plan room**. So content of other rooms past doors (rooms in the plan) is kept,
  and off-plan space seen through door holes too (projecting into a door hole doesn't count as behind the wall).
  "Inside a room" uses rooms grown by margin: otherwise points a few cm outside this room's wall (training put the
  wall slightly behind) get caught behind **another room's far wall** and removed. Points inside walls thinner than
  2*margin stay since they are within margin of either room (same as the promise to remove only beyond margin behind
  walls). Below floor/above ceiling: same rule inside that room polygon with signed distance < -margin. With plan, the
  in-room test is 3D (polygon + floor_z..ceiling_z). With polygons only it is 2D, and the room exception is not used
  for below-floor/above-ceiling (2D can't tell upper/lower floor rooms, so anything inside that room polygon is
  removed).
- Removal safeguards (11-28 review: plan ceiling 2.6 m / real 2.8 m deleted 100% of the real ceiling):
  ① a plane that removes over 20% of opaque splats in its neighbourhood (±0.5 m, inside extent) is not used for removal,
  ② if over 2% of all opaque splats are removed, drop planes starting with the one removing most. Dropped planes go to
    info["skipped_faces"] with a warning.
  ③ snap_file first checks floor/ceiling: the normal-direction density peak of actual splats must be within ±5 cm of
    the plane (verify_planes),
     else the plane is used for neither removal nor snapping. Unfitted planes (planes.json fit source "plan") are
     never passed by stages/snap.py.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .. import plyio
from ..plyio import GaussianPly
from .planes import CEILING, FLOOR, WALL, Plane, _in_polygon, better_face

CHUNK = 1 << 20          # Gaussians per chunk (memory cap)
KINDS = (WALL, FLOOR, CEILING)
# normal-side axis = longest axis and tilted more than this from the normal -> not flattened (needle)
NEEDLE_MIN_DEG = 30.0
NEEDLE_COS = float(np.cos(np.radians(NEEDLE_MIN_DEG)))
# longest / mid axis must exceed this to count as a needle (near-round blobs are flattened as usual)
NEEDLE_RATIO = 2.0
# if behind-wall removal exceeds this fraction of opaque splats, drop planes starting with the one removing most
MAX_REMOVE_FRAC = 0.02
# a plane removing more than this fraction of opaque splats in its neighbourhood (±NBHD_M) is not used for removal
MAX_FACE_FRAC = 0.20
NBHD_M = 0.5
# if fewer opaque splats than this are inside plan rooms (grown 0.3 m), treat as not plan coords and skip
MIN_IN_ROOMS = 0.5


# ---------------- assignment ----------------
def assign(xyz: np.ndarray, planes: list[Plane], band: float, uv_margin: float = 0.05,
           chunk: int = CHUNK) -> tuple[np.ndarray, np.ndarray]:
    """Nearest plane per point (|signed distance| < band and inside the extent). Returns (idx int32 (-1 none), signed
    distance float64 (nan for unassigned points))."""
    xyz = np.asarray(xyz)
    N = len(xyz)
    idx = np.full(N, -1, np.int32)
    sdist = np.full(N, np.nan)
    if N == 0 or not planes:
        return idx, sdist
    normals = np.array([p.n for p in planes], np.float64).reshape(-1, 3)
    for s in range(0, N, chunk):
        P = np.asarray(xyz[s:s + chunk], np.float64)
        bi = np.full(len(P), -1, np.int32)
        bsd = np.full(len(P), np.nan)
        for j, pl in enumerate(planes):
            sd = P @ pl.n - pl.d
            cand = np.nonzero(np.abs(sd) < band)[0]
            if len(cand) == 0:
                continue
            cur = bi[cand]
            win = better_face(sd[cand], pl.n, bsd[cand], normals[np.maximum(cur, 0)], cur >= 0)
            cand = cand[win]
            if len(cand) == 0:
                continue
            ok = pl.contains_uv(pl.uv(P[cand]), uv_margin)
            c = cand[ok]
            bi[c] = j
            bsd[c] = sd[c]
        idx[s:s + chunk] = bi
        sdist[s:s + chunk] = bsd
    return idx, sdist


# ---------------- rotation helpers ----------------
def _quats(d: np.ndarray, sel: np.ndarray) -> np.ndarray:
    return np.stack([d[f"rot_{i}"][sel] for i in range(4)], 1).astype(np.float64)


def _scales(d: np.ndarray, sel: np.ndarray) -> np.ndarray:
    return np.stack([d[f"scale_{i}"][sel] for i in range(3)], 1).astype(np.float64)


def _normal_axis(R: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dot products of columns of R (M,3,3) (Gaussian axes) with n (M,3) -> (most aligned axis index, that dot product
    (signed))."""
    dots = np.einsum("mik,mi->mk", R, n)
    k = np.argmax(np.abs(dots), 1)
    return k, dots[np.arange(len(k)), k]


def _min_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation (M,3,3) taking unit vector a to b. Assumes a·b >= 0 (here >= 1/sqrt(3))."""
    v = np.cross(a, b)
    c = np.einsum("mi,mi->m", a, b)
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -v[:, 2], v[:, 1]
    K[:, 1, 0], K[:, 1, 2] = v[:, 2], -v[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -v[:, 1], v[:, 0]
    return np.eye(3)[None] + K + (K @ K) / (1.0 + c)[:, None, None]


# ---------------- snapping ----------------
def _dc_rgb(d: np.ndarray, g: np.ndarray) -> np.ndarray:
    """SH DC -> 0..1 color (3DGS: rgb = 0.5 + C0 * f_dc)."""
    return 0.5 + plyio.SH_C0 * np.stack([d[f"f_dc_{i}"][g] for i in range(3)], 1).astype(np.float64)


def _footprint(d: np.ndarray, g: np.ndarray, pl: Plane) -> np.ndarray:
    """Area of the 1σ ellipse of Gaussians g projected onto the plane, π·sqrt(det Σ2) (m²). 0 for broken rotations."""
    q = _quats(d, g)
    qn = np.linalg.norm(q, axis=1)
    good = np.isfinite(qn) & (qn > 1e-12)
    q[~good] = (1.0, 0.0, 0.0, 0.0)
    R = plyio.quat_to_mat(q)
    S2 = np.exp(2.0 * _scales(d, g))
    MU = np.einsum("j,njk->nk", pl.U, R)
    MV = np.einsum("j,njk->nk", pl.V, R)
    a = np.einsum("nk,nk->n", MU * MU, S2)
    b = np.einsum("nk,nk->n", MU * MV, S2)
    c = np.einsum("nk,nk->n", MV * MV, S2)
    area = np.pi * np.sqrt(np.maximum(a * c - b * b, 0.0))
    area[~good | ~np.isfinite(area)] = 0.0
    return area


def _wmedian(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Per-channel weighted median. x (n, 3), w (n,) >= 0. Plain median if the weights sum to 0."""
    if w.sum() <= 0:
        return np.median(x, 0)
    out = np.empty(x.shape[1])
    for ch in range(x.shape[1]):
        o = np.argsort(x[:, ch], kind="stable")
        cw = np.cumsum(w[o])
        out[ch] = x[o[np.searchsorted(cw, 0.5 * cw[-1])], ch]
    return out


def _texture_grid(tex, pl: Plane, cell: float, nu: int, nv: int, min_frac: float = 0.25):
    """Plane texture (walls.facetex.FaceTexture) -> per-cell median photo pixel color (nu, nv, 3) 0..1 and usable
    cells (nu, nv). Texture pixels have equal area on the plane, so cell median = area median. Unused if colored
    pixels (source > 0) are under min_frac of the cell."""
    H, W = tex.image.shape[:2]
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    u = (jj + 0.5) * tex.res
    v = (ii + 0.5) * tex.res
    iu = np.clip((u / cell).astype(int), 0, nu - 1)
    iv = np.clip((v / cell).astype(int), 0, nv - 1)
    grid = np.zeros((nu, nv, 3))
    ok = np.zeros((nu, nv), bool)
    have = (tex.source > 0) & tex.inside
    img = tex.image.astype(np.float64) / 255.0
    for a in range(nu):
        for b in range(nv):
            cellm = (iu == a) & (iv == b) & tex.inside
            m = cellm & have
            if m.sum() >= max(4, min_frac * max(1, cellm.sum())):
                grid[a, b] = np.median(img[m], 0)
                ok[a, b] = True
    return grid, ok


def wall_colors(ply: GaussianPly, planes: list[Plane], band: float, uv_margin: float = 0.05, cell: float = 1.0,
                min_opacity: float = 0.5, chunk: int = CHUNK, texture: dict | None = None,
                weighting: str = "area") -> dict:
    """Per-plane "local wall color": split the plane into cell (m) cells, one reference color per cell (follows
    gradual lighting changes).
    - weighting="area" (default, fix for 11-28 wall_ab bug 1): **area-weighted** median of opaque Gaussian DC colors.
      Weight = 1σ ellipse area projected on the plane (clipped to cell area) × opacity. Textured objects (posters,
      frames) have far more Gaussians per m² than white walls, so with a count median a poster covering 48% of a cell
      held 85% of the Gaussians, the 'wall color' became the poster color and the color check worked backwards (poster
      snapped, white wall skipped). By area, whatever covers over half the cell is the reference.
    - weighting="count": old method (median by Gaussian count, for comparison).
    - texture ({plane id: walls.facetex.FaceTexture}, optional): if given, that plane prefers the per-cell pixel
      median of the photo projection texture (same meaning as area-based, raw photo color); only cells short of
      colored pixels fall back to Gaussians.
    Cells with few Gaussians (<8) use the whole-plane value. Returns {plane index: (cell colors (nu, nv, 3),
    whole-plane color (3,))}"""
    if weighting not in ("area", "count"):
        raise ValueError("weighting must be area | count")
    d = ply.data
    N = len(d)
    acc: dict[int, list] = {}
    cell_area = cell * cell
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        P = np.stack([d["x"][s:e], d["y"][s:e], d["z"][s:e]], 1).astype(np.float64)
        idx, _ = assign(P, planes, band, uv_margin, chunk=chunk)
        sel = np.nonzero(idx >= 0)[0]
        if len(sel) == 0:
            continue
        g = s + sel
        op = 1.0 / (1.0 + np.exp(-d["opacity"][g].astype(np.float64)))
        m = op >= min_opacity
        sel, g, op = sel[m], g[m], op[m]
        rgb = _dc_rgb(d, g)
        for j in np.unique(idx[sel]):
            mm = idx[sel] == j
            uv = planes[j].uv(P[sel[mm]])
            if weighting == "area":
                w = np.minimum(_footprint(d, g[mm], planes[j]), cell_area) * op[mm]
            else:
                w = np.ones(int(mm.sum()))
            acc.setdefault(int(j), []).append((uv, rgb[mm], w))
    out = {}
    for j, pl in enumerate(planes):
        tex = texture.get(pl.id) if texture else None
        if j not in acc and tex is None:
            continue
        nu = max(1, int(np.ceil(pl.size[0] / cell)))
        nv = max(1, int(np.ceil(pl.size[1] / cell)))
        if j in acc:
            parts = acc[j]
            uv = np.concatenate([a for a, _, _ in parts])
            rgb = np.concatenate([b for _, b, _ in parts])
            w = np.concatenate([c for _, _, c in parts])
            glob = _wmedian(rgb, w)
        else:
            uv, rgb, w = np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0)
            glob = None
        tgrid, tok = _texture_grid(tex, pl, cell, nu, nv) if tex is not None else (None, np.zeros((nu, nv), bool))
        if glob is None:
            if not tok.any():
                continue
            glob = np.median(tgrid[tok], 0)
        grid = np.tile(glob, (nu, nv, 1))
        if len(uv):
            iu = np.clip((uv[:, 0] / cell).astype(int), 0, nu - 1)
            iv = np.clip((uv[:, 1] / cell).astype(int), 0, nv - 1)
            key = iu * nv + iv
            order = np.argsort(key, kind="stable")
            ks, starts = np.unique(key[order], return_index=True)
            ends = np.append(starts[1:], len(order))
            for k_, a, b in zip(ks, starts, ends):
                if b - a >= 8:
                    o = order[a:b]
                    grid[k_ // nv, k_ % nv] = _wmedian(rgb[o], w[o])
        if tex is not None:
            grid[tok] = tgrid[tok]
        out[j] = (grid, glob)
    return out


def snap_to_planes(ply: GaussianPly, planes: list[Plane], *, band: float = 0.03, thickness: float = 0.004,
                   max_inplane: float = 0.6, min_opacity: float = 0.0, uv_margin: float = 0.05,
                   flatten: bool = True, move: bool = True, color_tol: float | None = 0.12, color_cell: float = 1.0,
                   color_texture: dict | None = None, color_weighting: str = "area",
                   chunk: int = CHUNK) -> tuple[GaussianPly, dict]:
    """Move Gaussians near planes onto them (move) and flatten along the normal (flatten). Rules in the module
    docstring. max_inplane: cap on the longer in-plane std (m); above it, untouched. min_opacity: more transparent
    ones untouched (0..1). color_tol (team feedback, 11-28): even within ±band (default 3 cm) of a wall, untouched if
    the color differs from the local wall color (wall_colors) by more than color_tol (0..1, max channel) -> keeps
    depth of objects on walls (frames, boards, switches). None disables the color check. color_texture /
    color_weighting: texture / weighting for wall_colors (default area-weighted)."""
    plyio.check_required(ply.names)
    d = ply.data.copy()
    wcol = (wall_colors(ply, planes, band, uv_margin, color_cell, chunk=chunk, texture=color_texture,
                        weighting=color_weighting) if color_tol is not None else {})
    N = len(d)
    logt = np.log(thickness)
    normals = np.array([p.n for p in planes], np.float64).reshape(-1, 3)
    offs = np.array([p.d for p in planes], np.float64)
    info = {"n_total": int(N), "n_assigned": {k: 0 for k in KINDS}, "n_assigned_plane": {},
            "n_skipped_big": 0, "n_skipped_transparent": 0, "n_skipped_color": 0, "n_skipped_needle": 0,
            "n_moved": 0, "n_flattened": 0,
            "mean_abs_shift": 0.0, "max_abs_shift": 0.0,
            "params": {"band": band, "thickness": thickness, "max_inplane": max_inplane,
                       "min_opacity": min_opacity, "uv_margin": uv_margin, "flatten": flatten, "move": move,
                       "color_tol": color_tol, "color_cell": color_cell, "color_weighting": color_weighting,
                       "color_texture": sorted(color_texture) if color_texture else None}}
    shift_sum = 0.0
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        P = np.stack([d["x"][s:e], d["y"][s:e], d["z"][s:e]], 1).astype(np.float64)
        idx, _ = assign(P, planes, band, uv_margin, chunk=chunk)
        sel = np.nonzero(idx >= 0)[0]
        if len(sel) == 0:
            continue
        pi = idx[sel]
        for j in np.unique(pi):
            cnt = int(np.sum(pi == j))
            info["n_assigned"][planes[j].kind] += cnt
            info["n_assigned_plane"][planes[j].id] = info["n_assigned_plane"].get(planes[j].id, 0) + cnt
        g = s + sel                                        # index into the full array
        if min_opacity > 0:
            op = 1.0 / (1.0 + np.exp(-d["opacity"][g].astype(np.float64)))
            keep = op >= min_opacity
            info["n_skipped_transparent"] += int(np.sum(~keep))
            sel, pi, g = sel[keep], pi[keep], g[keep]
        if color_tol is not None and len(g):
            rgb = _dc_rgb(d, g)
            ref = np.empty_like(rgb)
            for j in np.unique(pi):
                mm = pi == j
                if int(j) not in wcol:
                    ref[mm] = rgb[mm]
                    continue
                grid, _ = wcol[int(j)]
                uv = planes[j].uv(P[sel[mm]])
                nu, nv = grid.shape[:2]
                iu = np.clip((uv[:, 0] / color_cell).astype(int), 0, nu - 1)
                iv = np.clip((uv[:, 1] / color_cell).astype(int), 0, nv - 1)
                ref[mm] = grid[iu, iv]
            keep = np.abs(rgb - ref).max(1) <= color_tol
            info["n_skipped_color"] += int(np.sum(~keep))
            sel, pi, g = sel[keep], pi[keep], g[keep]
        qq = _quats(d, g)
        qn = np.linalg.norm(qq, axis=1)
        good = np.isfinite(qn) & (qn > 1e-12)              # leave Gaussians with broken rotations untouched
        sel, pi, g, qq = sel[good], pi[good], g[good], qq[good]
        n = normals[pi]
        R = plyio.quat_to_mat(qq)
        k, dot = _normal_axis(R, n)
        sc = _scales(d, g)
        inpl = sc.copy()
        inpl[np.arange(len(k)), k] = -np.inf
        big = np.exp(inpl.max(1)) > max_inplane
        info["n_skipped_big"] += int(big.sum())
        ok = ~big
        sel, pi, g, n, R, k, dot, sc = sel[ok], pi[ok], g[ok], n[ok], R[ok], k[ok], dot[ok], sc[ok]
        if len(g) == 0:
            continue
        if move:
            sd = np.einsum("mi,mi->m", P[sel], n) - offs[pi]
            Q = P[sel] - sd[:, None] * n
            for i, c in enumerate("xyz"):
                d[c][g] = Q[:, i]
            info["n_moved"] += int(len(g))
            a = np.abs(sd)
            shift_sum += float(a.sum())
            info["max_abs_shift"] = max(info["max_abs_shift"], float(a.max()))
        if flatten:
            # needle: if the normal-side axis is the longest (over NEEDLE_RATIO x the mid axis) and tilted more than
            # NEEDLE_MIN_DEG from the normal, shrinking it to thickness makes a dot -> don't flatten (move only),
            # leave it to needle splitting (cleanup) after snap
            ss = np.sort(sc, 1)
            needle = ((k == np.argmax(sc, 1)) & (np.abs(dot) < NEEDLE_COS)
                      & (ss[:, 2] - ss[:, 1] > np.log(NEEDLE_RATIO)))
            info["n_skipped_needle"] += int(needle.sum())
            fl = ~needle
            g, k, dot, n, R, sc = g[fl], k[fl], dot[fl], n[fl], R[fl], sc[fl]
            ar = np.arange(len(k))
            axis = R[ar, :, k]                             # (M,3) normal-side axis
            target = np.where(dot[:, None] < 0, -n, n)
            Rn = _min_rotation(axis, target) @ R
            q = plyio.mat_to_quat(Rn)
            for i in range(4):
                d[f"rot_{i}"][g] = q[:, i]
            newk = np.minimum(sc[ar, k], logt)
            for i in range(3):
                m = k == i
                if m.any():
                    d[f"scale_{i}"][g[m]] = newk[m]
            info["n_flattened"] += int(len(g))
    if info["n_moved"]:
        info["mean_abs_shift"] = shift_sum / info["n_moved"]
    return GaussianPly(d, list(ply.comments)), info


# ---------------- behind-wall removal ----------------
def _rooms_3d(plan_or_polys) -> list[tuple[list, float, float]]:
    """Plan / Room list / polygon list -> [(polygon, z_min, z_max)]. With polygons only, z is unbounded."""
    rooms = getattr(plan_or_polys, "rooms", plan_or_polys)
    out = []
    for r in rooms or []:
        if hasattr(r, "floor"):
            cz = r.ceiling_z if r.ceiling_z is not None else np.inf
            out.append(([tuple(map(float, p)) for p in r.floor], float(r.floor_z), float(cz)))
        else:
            out.append(([tuple(map(float, p)) for p in r], -np.inf, np.inf))
    return out


def _inside_any_room(P: np.ndarray, rooms, margin: float = 0.0) -> np.ndarray:
    """Whether inside rooms (polygon + height) grown by margin."""
    ins = np.zeros(len(P), bool)
    for poly, z0, z1 in rooms:
        zc = (P[:, 2] >= z0 - margin) & (P[:, 2] <= z1 + margin) & ~ins
        if zc.any():
            ii = np.nonzero(zc)[0]
            ins[ii] = _in_polygon(P[ii, 0], P[ii, 1], poly, margin)
    return ins


def behind_faces(xyz: np.ndarray, planes: list[Plane], plan_or_polys, margin: float = 0.15,
                 chunk: int = CHUNK) -> np.ndarray:
    """Per point, the plane index that removes it (-1 = kept; with several, the first in wall > floor > ceiling
    order)."""
    rooms = _rooms_3d(plan_or_polys)
    rooms3 = [r for r in rooms if np.isfinite(r[1]) or np.isfinite(r[2])]
    N = len(xyz)
    face = np.full(N, -1, np.int32)
    code = {WALL: 1, FLOOR: 2, CEILING: 3}
    order = sorted(range(len(planes)), key=lambda j: code[planes[j].kind])
    for s in range(0, N, chunk):
        P = np.asarray(xyz[s:s + chunk], np.float64)
        f = np.full(len(P), -1, np.int32)
        for j in order:
            pl = planes[j]
            cand = np.nonzero((f < 0) & ((P @ pl.n - pl.d) < -margin))[0]
            if len(cand) == 0:
                continue
            ok = pl.contains_uv(pl.uv(P[cand]), 0.0)      # False inside door holes
            f[cand[ok]] = j
        kind = np.array([code[p.kind] for p in planes] + [0], np.int8)[f]   # f = -1 -> 0
        hit = np.nonzero(kind == 1)[0]
        if len(hit) and rooms:
            f[hit[_inside_any_room(P[hit], rooms, margin)]] = -1
        # floor/ceiling: only rooms with known height (2D polygons can't decide)
        hit = np.nonzero(kind > 1)[0]
        if len(hit) and rooms3:
            f[hit[_inside_any_room(P[hit], rooms3, margin)]] = -1
        face[s:s + chunk] = f
    return face


def behind_mask(xyz: np.ndarray, planes: list[Plane], plan_or_polys, margin: float = 0.15,
                chunk: int = CHUNK) -> tuple[np.ndarray, np.ndarray]:
    """Removal mask and reason code (0 none, 1 wall, 2 floor, 3 ceiling; first one if several)."""
    face = behind_faces(xyz, planes, plan_or_polys, margin, chunk)
    code = {WALL: 1, FLOOR: 2, CEILING: 3}
    reason = np.array([code[p.kind] for p in planes] + [0], np.int8)[face]
    return reason > 0, reason


def remove_behind_walls(ply: GaussianPly, planes: list[Plane], plan_or_polys, *, margin: float = 0.15,
                        max_remove_frac: float | None = MAX_REMOVE_FRAC, max_face_frac: float | None = MAX_FACE_FRAC,
                        nbhd: float = NBHD_M, min_opacity: float = 0.5, min_nbhd: int = 20,
                        chunk: int = CHUNK) -> tuple[GaussianPly, dict]:
    """New PLY without Gaussians behind walls (excluding door holes), below the floor or above the ceiling that are in
    no plan room. Safeguards (module docstring): planes removing more than max_face_frac of their neighbourhood or
    more than max_remove_frac of all opaque splats are dropped and the result recomputed. None disables that check."""
    xyz = _XYZ(ply)
    op = 1.0 / (1.0 + np.exp(-ply.data["opacity"].astype(np.float64)))
    opq = op >= min_opacity
    n_opq = max(int(opq.sum()), 1)
    active = list(range(len(planes)))
    skipped: dict[str, str] = {}
    warnings: list[str] = []
    face = np.full(len(ply.data), -1, np.int32)
    for _ in range(len(planes) + 1):
        sub = [planes[j] for j in active]
        face = behind_faces(xyz, sub, plan_or_polys, margin, chunk)
        drop: dict[int, str] = {}
        rm_opq = {}
        for jj in np.unique(face[face >= 0]):
            j = active[int(jj)]
            pl = planes[j]
            mine = (face == jj) & opq
            rm_opq[j] = int(mine.sum())
            if max_face_frac is None or rm_opq[j] == 0:
                continue
            nb, nrm = 0, 0
            for s in range(0, len(xyz), chunk):
                P = xyz[s:s + chunk]
                sd = P @ pl.n - pl.d
                c = np.nonzero((np.abs(sd) < nbhd) & opq[s:s + chunk])[0]
                if len(c):
                    c = c[pl.contains_uv(pl.uv(P[c]), 0.0)]
                nb += len(c)
                nrm += int(mine[s:s + chunk][c].sum())
            if nb >= min_nbhd and nrm / nb > max_face_frac:
                drop[j] = f"removes {nrm / nb * 100:.0f}% of opaque splats near plane (> {max_face_frac * 100:.0f}%)"
        if not drop and max_remove_frac is not None and sum(rm_opq.values()) / n_opq > max_remove_frac:
            j = max(rm_opq, key=rm_opq.get)
            drop[j] = (f"removes {sum(rm_opq.values()) / n_opq * 100:.1f}% of all opaque splats "
                       f"(> {max_remove_frac * 100:.0f}%), most from this plane ({rm_opq[j]:,})")
        if not drop:
            break
        for j, why in drop.items():
            skipped[planes[j].id] = why
            warnings.append(f"warning: behind-wall removal skipped for {planes[j].id}: {why} (plan plane may be off)")
        active = [j for j in active if j not in drop]
    rm = face >= 0
    code = {WALL: 1, FLOOR: 2, CEILING: 3}
    sub = [planes[j] for j in active]
    reason = np.array([code[p.kind] for p in sub] + [0], np.int8)[face]
    info = {"n_total": int(ply.n), "n_removed": int(rm.sum()), "n_kept": int(ply.n - rm.sum()),
            "removed_by": {WALL: int(np.sum(reason == 1)), FLOOR: int(np.sum(reason == 2)),
                           CEILING: int(np.sum(reason == 3))},
            "removed_by_plane": {sub[int(j)].id: int(np.sum(face == j)) for j in np.unique(face[face >= 0])},
            "skipped_faces": skipped, "warnings": warnings,
            "margin": margin, "max_remove_frac": max_remove_frac, "max_face_frac": max_face_frac}
    return GaussianPly(ply.data[~rm].copy(), list(ply.comments)), info


def verify_planes(ply: GaussianPly, planes: list[Plane], kinds=(FLOOR, CEILING), *, search: float = 0.30,
                  tol: float = 0.05, bin_m: float = 0.02, min_count: int = 30, min_opacity: float = 0.5,
                  chunk: int = CHUNK) -> dict:
    """Whether the normal-direction density peak of actual opaque splats (inside extent, ±search, bin_m bins) is
    within tol of each kinds plane. Returns {plane id: {"ok", "peak_m", "n"}} (non-kinds planes absent). ok=False if
    fewer than min_count splats (cannot verify)."""
    out = {}
    js = [j for j, p in enumerate(planes) if p.kind in kinds]
    if not js:
        return out
    edges = np.arange(-search, search + 1e-9, bin_m)
    hist = {j: np.zeros(len(edges) - 1) for j in js}
    d = ply.data
    for s in range(0, len(d), chunk):
        e = min(len(d), s + chunk)
        op = 1.0 / (1.0 + np.exp(-d["opacity"][s:e].astype(np.float64)))
        P = np.stack([d["x"][s:e], d["y"][s:e], d["z"][s:e]], 1).astype(np.float64)[op >= min_opacity]
        for j in js:
            pl = planes[j]
            sd = P @ pl.n - pl.d
            c = np.nonzero(np.abs(sd) < search)[0]
            if len(c):
                c = c[pl.contains_uv(pl.uv(P[c]), 0.0)]
            hist[j] += np.histogram(sd[c], edges)[0]
    for j in js:
        h = hist[j]
        n = int(h.sum())
        if n < min_count:
            out[planes[j].id] = {"ok": False, "peak_m": None, "n": n, "reason": f"too few splats ({n} < {min_count})"}
            continue
        hs = np.convolve(h, np.ones(3) / 3, mode="same")              # peaks straddling bin edges
        k = int(np.argmax(hs))
        peak = float(0.5 * (edges[k] + edges[k + 1]))
        r = {"ok": abs(peak) <= tol, "peak_m": peak, "n": n}
        if not r["ok"]:
            r["reason"] = f"splat density peak {peak * 100:+.0f}cm from plane (tol ±{tol * 100:.0f}cm)"
        out[planes[j].id] = r
    return out


def fraction_in_rooms(ply: GaussianPly, plan_or_polys, margin: float = 0.3, min_opacity: float = 0.5,
                      chunk: int = CHUNK) -> float:
    """Fraction of opaque splats inside plan rooms (grown by margin, incl. height). Used to check a training PLY is in
    plan coords."""
    rooms = _rooms_3d(plan_or_polys)
    d = ply.data
    n_in = n = 0
    for s in range(0, len(d), chunk):
        e = min(len(d), s + chunk)
        op = 1.0 / (1.0 + np.exp(-d["opacity"][s:e].astype(np.float64)))
        P = np.stack([d["x"][s:e], d["y"][s:e], d["z"][s:e]], 1).astype(np.float64)[op >= min_opacity]
        n += len(P)
        n_in += int(_inside_any_room(P, rooms, margin).sum()) if rooms else 0
    return n_in / n if n else 1.0


class _XYZ:
    """Thin view yielding xyz of a large PLY in chunks as float64 (avoids a 3x8 byte x N copy)."""

    def __init__(self, ply: GaussianPly):
        self.d = ply.data

    def __len__(self):
        return len(self.d)

    def __getitem__(self, sl):
        return np.stack([self.d["x"][sl], self.d["y"][sl], self.d["z"][sl]], 1).astype(np.float64)


# ---------------- flatness ----------------
def splat_flatness(ply: GaussianPly, planes: list[Plane], band: float = 0.05, min_opacity: float = 0.5,
                   uv_margin: float = 0.05, chunk: int = CHUNK) -> dict:
    """"Wall flatness". Only opaque (sigmoid(opacity) >= min_opacity) Gaussians within band of a plane.
    - rms_dist: opacity-weighted RMS |signed distance| (how scattered centers are around the plane), m
    - rms_thick: opacity-weighted RMS sqrt(signed dist^2 + normal std^2) (hazy if thick even with centers on the
      plane), m
    - within_1cm: fraction of those with |signed distance| <= 1 cm
    Overall (all) and per kind (wall/floor/ceiling). count = number of such Gaussians."""
    d = ply.data
    acc = {k: np.zeros(5) for k in ("all",) + KINDS}       # sum w, sum w sd^2, sum w t^2, count, n<=1cm
    kinds = [p.kind for p in planes]
    normals = np.array([p.n for p in planes], np.float64).reshape(-1, 3)
    for s in range(0, len(d), chunk):
        e = min(len(d), s + chunk)
        op = 1.0 / (1.0 + np.exp(-d["opacity"][s:e].astype(np.float64)))
        cand = np.nonzero(op >= min_opacity)[0]
        if len(cand) == 0:
            continue
        P = np.stack([d["x"][s:e][cand], d["y"][s:e][cand], d["z"][s:e][cand]], 1).astype(np.float64)
        idx, sd = assign(P, planes, band, uv_margin, chunk=chunk)
        m = idx >= 0
        if not m.any():
            continue
        g = s + cand[m]
        pi, sd, w = idx[m], sd[m], op[cand[m]]
        R = plyio.quat_to_mat(_quats(d, g))
        S = np.exp(_scales(d, g))
        # normal-direction variance = sum_k (a_k·n)^2 s_k^2
        var_n = np.einsum("mk,mk->m", np.einsum("mik,mi->mk", R, normals[pi]) ** 2, S ** 2)
        for key in ("all",) + KINDS:
            mk = np.ones(len(pi), bool) if key == "all" else np.array([kinds[j] == key for j in pi], bool)
            if not mk.any():
                continue
            ww = w[mk]
            acc[key] += [ww.sum(), (ww * sd[mk] ** 2).sum(), (ww * (sd[mk] ** 2 + var_n[mk])).sum(),
                         mk.sum(), np.sum(np.abs(sd[mk]) <= 0.01)]
    out = {"band": band, "min_opacity": min_opacity}
    for key, (sw, s2, t2, cnt, n1) in acc.items():
        out[key] = {"count": int(cnt),
                    "rms_dist": float(np.sqrt(s2 / sw)) if sw > 0 else None,
                    "rms_thick": float(np.sqrt(t2 / sw)) if sw > 0 else None,
                    "within_1cm": float(n1 / cnt) if cnt else None}
    a = out["all"]                                          # summary (for stages/snap.py message, nan if missing)
    out["rms_m"] = a["rms_dist"] if a["rms_dist"] is not None else float("nan")
    out["thick_m"] = a["rms_thick"] if a["rms_thick"] is not None else float("nan")
    out["within_1cm"] = a["within_1cm"] if a["within_1cm"] is not None else float("nan")
    return out


# ---------------- file level ----------------
_SNAP_KEYS = {"band", "thickness", "max_inplane", "min_opacity", "uv_margin", "flatten", "move", "color_tol",
              "color_cell", "color_texture", "color_weighting"}


def snap_file(in_ply, out_ply, planes: list[Plane], plan, *, remove_behind: bool = True, margin: float = 0.15,
              flat_band: float = 0.05, verify: bool = True, min_in_rooms: float | None = MIN_IN_ROOMS,
              max_remove_frac: float | None = MAX_REMOVE_FRAC, max_face_frac: float | None = MAX_FACE_FRAC,
              **opts) -> dict:
    """Read -> (checks) -> remove_behind_walls (remove_behind planes) -> snap_to_planes -> write a new file. Input
    file unchanged. opts are snap_to_planes arguments. plan is a Plan (or a room list accepted by remove_behind_walls).
    Pass only trusted planes (fitted to registration points) (stages/snap.py). Further filtering here:
    - min_in_rooms: if fewer opaque splats than this fraction are inside plan rooms (grown 0.3 m), the PLY is treated
      as not in plan coords and nothing is written (info["skipped"] = reason, no file).
    - verify: floor/ceiling are checked against the splat density peak (verify_planes); failed planes are used for
      neither removal nor snapping.
    Summary keys: n_removed, n_moved, n_flattened, flatness_before/after["rms_m"], planes_used, warnings."""
    bad = set(opts) - _SNAP_KEYS
    if bad:
        raise TypeError(f"unknown options {sorted(bad)}")
    in_ply, out_ply = Path(in_ply), Path(out_ply)
    if in_ply.resolve() == out_ply.resolve():
        raise ValueError("out_ply is the same as in_ply; refusing to overwrite the original")
    ply = plyio.read(in_ply)
    info: dict = {"in": str(in_ply), "out": str(out_ply), "warnings": []}
    if min_in_rooms is not None and plan is not None:
        frac = fraction_in_rooms(ply, plan)
        info["in_rooms_frac"] = frac
        if frac < min_in_rooms:
            info["skipped"] = (f"{frac * 100:.0f}% of opaque splats inside plan rooms (< {min_in_rooms * 100:.0f}%): "
                               "training PLY not in plan coords? wall snap skipped")
            info["warnings"].append("warning: " + info["skipped"])
            return info
    if verify:
        info["verify"] = verify_planes(ply, planes)
        bad_ids = {k for k, v in info["verify"].items() if not v["ok"]}
        for k in sorted(bad_ids):
            info["warnings"].append(f"warning: {k} not used: {info['verify'][k].get('reason')}")
        planes = [p for p in planes if p.id not in bad_ids]
    info["planes_used"] = [p.id for p in planes]
    info["stats_before"] = plyio.stats(ply)
    info["flatness_before"] = splat_flatness(ply, planes, band=flat_band)
    info["n_removed"] = 0
    if remove_behind and plan is not None:
        ply, info["remove"] = remove_behind_walls(ply, planes, plan, margin=margin, max_remove_frac=max_remove_frac,
                                                  max_face_frac=max_face_frac)
        info["n_removed"] = info["remove"]["n_removed"]
        info["warnings"] += info["remove"]["warnings"]
    ply, info["snap"] = snap_to_planes(ply, planes, **opts)
    info["n_moved"], info["n_flattened"] = info["snap"]["n_moved"], info["snap"]["n_flattened"]
    info["flatness_after"] = splat_flatness(ply, planes, band=flat_band)
    info["stats_after"] = plyio.stats(ply)
    plyio.write(out_ply, ply)
    return info
