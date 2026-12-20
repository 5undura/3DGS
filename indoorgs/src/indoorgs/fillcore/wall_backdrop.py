"""Lay the wall backdrop layer on fitted wall planes (walls/planes.json) (fill.walls = "fitted").

The old wall backdrop (WALL in backdrop.samples_from_plan/points) sat on plan polygon edges / point-estimated planes,
so in corridor 1 80% was more than 5 cm off the real walls, and its color (median of 6 photos at 1/4 size) was blurry,
smearing through semi-transparent wall splats (hence holes_only). Here
- Planes: planes the walls stage fitted to registration points (fit source on the same basis as seed,
  stages/walls.seed_sources). Model coords as is (the walls stage built them via scale_cue.plan_for_section, so the
  plan size estimate factor is already included).
- Where: split planes into cell cells; with repair.seethrough_cells, cells 'seen by training cameras' but 'not covered
  by training splats' (plane band raster -> ±0.3 m -> training camera rays, same test as wall_seethrough). If judge =
  "novel" (default since 12-04), also add judge_cell cells where >= novel_frac of rays from repair.novel_bad_cells
  'novel views' (training cameras moved ±0.5 m sideways, ±0.3 m up/down, turned ±30 deg left/right and down;
  repair.novel_views) have coverage < min_cover (incl. cells only novel views see). With training views alone,
  overlapping semi-transparent splats look opaque, giving only 10-20k discs in corridors 1/2. Cells see-through only
  in novel views are dropped within novel_edge (15 cm) of plane edges/door holes (corners are hidden by
  neighbouring-plane splats but fall outside the coverage window (6 cm in front), so they show as see-through). Grow
  by dilate cells (only within seen cells).
- Plane kinds: kinds (default walls only). With fill.wall_floor_ceiling, the same discs go on fitted floor/ceiling
  planes too (decided by stages/fill.py). Nothing is placed in door holes (Plane.holes) or within spacing/2 of their
  edges, or outside the plane extent.
- Position: behind outward from the plane (outside the room, -n), so it never stands in front of real wall splats.
- Color: walls.facetex photo projection texture (exposure gain correction + median of top views, texel = spacing,
  pyramid against aliasing). Samples the texture did not see take the nearest photo texel color on the same plane;
  planes with no photo texels get nothing.
- Shape: flat discs on the plane (axes U, V, n), opacity 0.99, radial σ = 0.6 x spacing, thickness σ 0.2 mm, f_rest 0.

Public API
  wall_backdrop(train, planes, use_ids, model, image_dir, *, cameras=None, judge="novel", views=None, kinds=("wall",), ...)
      -> (GaussianPly, info)
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .. import plyio
from ..walls.planes import WALL, Plane

BEHIND = 0.015       # behind the plane (m)
SPACING = 0.025      # disc spacing (m)
CELL = 0.05          # coverage test cell (m)
MIN_COVER = 0.5      # cells with coverage below this (same as wall_seethrough)
DILATE = 1           # number of cells to grow around hole cells
JUDGES = ("novel", "train")
NOVEL_FRAC = 1 / 3   # backdrop if at least this fraction of novel-view rays have coverage < min_cover
JUDGE_CELL = 0.10    # novel-view test cell (m). Rays = cells x 3, so larger than cell
# NOVEL_EDGE: cells see-through only in novel views are skipped within this distance of plane edges/door holes
# (corners: hidden by neighbouring-plane splats but outside 6 cm in front so not counted -> in normal scene B, 61% of
# new discs within 10 cm of corners, test -0.27 dB)
NOVEL_EDGE = 0.15


def _to_grid(a: np.ndarray, nv: int, nu: int, cell: float, judge_cell: float) -> np.ndarray:
    """judge_cell grid bool (nv', nu') -> cell grid (nv, nu): value of the large cell containing each cell center."""
    iv = np.clip(((np.arange(nv) + 0.5) * cell / judge_cell).astype(int), 0, a.shape[0] - 1)
    iu = np.clip(((np.arange(nu) + 0.5) * cell / judge_cell).astype(int), 0, a.shape[1] - 1)
    return a[np.ix_(iv, iu)]


def _sub_samples(bad: np.ndarray, cell: float, spacing: float) -> np.ndarray:
    """Disc positions uv (n,2) inside hole cells (nv,nu): k x k per cell, k = round(cell / spacing)."""
    k = max(1, int(round(cell / spacing)))
    iv, iu = np.nonzero(bad)
    if len(iu) == 0:
        return np.zeros((0, 2))
    o = (np.arange(k) + 0.5) * (cell / k)
    ou, ov = [m.ravel() for m in np.meshgrid(o, o)]
    u = (iu[:, None] * cell + ou[None]).ravel()
    v = (iv[:, None] * cell + ov[None]).ravel()
    return np.stack([u, v], 1)


def _away_from_holes(pl: Plane, uv: np.ndarray, margin: float) -> np.ndarray:
    ok = pl.contains_uv(uv)
    for (u0, u1, v0, v1) in pl.holes:
        ok &= ~((uv[:, 0] > u0 - margin) & (uv[:, 0] < u1 + margin) & (uv[:, 1] > v0 - margin) & (uv[:, 1] < v1 + margin))
    return ok


def _dilate(bad: np.ndarray, allowed: np.ndarray, n: int) -> np.ndarray:
    if n <= 0 or not bad.any():
        return bad & allowed
    from scipy import ndimage as ndi
    return ndi.binary_dilation(bad, np.ones((3, 3), bool), iterations=n) & allowed


def _colors(tex, uv: np.ndarray) -> np.ndarray | None:
    """Texture colors (n,3) 0..1. Unseen samples take the nearest photo texel. None if there are no photo texels."""
    from scipy.spatial import cKDTree
    from ..walls.facetex import SRC_NONE

    known = tex.inside & (tex.source != SRC_NONE)
    if not known.any():
        return None
    rgb, src = tex.sample(uv)
    miss = src == SRC_NONE
    if miss.any():
        ki, kj = np.nonzero(known)
        kuv = np.stack([(kj + 0.5) * tex.res, (ki + 0.5) * tex.res], 1)
        nn = cKDTree(kuv).query(uv[miss])[1]
        rgb[miss] = tex.image[ki[nn], kj[nn]].astype(np.float64)
    return np.clip(rgb / 255.0, 0, 1)


def to_disc_splats(P: np.ndarray, planes_n: np.ndarray, U: np.ndarray, V: np.ndarray, rgb: np.ndarray,
                   spacing: float, names: list[str]) -> plyio.GaussianPly:
    """Opaque discs on the plane (property order = names)."""
    Rm = np.stack([U, V, planes_n], 2)
    q = plyio.mat_to_quat(Rm)
    ply = plyio.make(len(P), names, ["comment IndoorGS wall backdrop (fitted planes)"])
    d = ply.data
    for i in range(3):
        d[f"f_dc_{i}"] = (rgb[:, i] - 0.5) / plyio.SH_C0
    d["opacity"] = np.log(0.99 / 0.01)
    for i in range(4):
        d[f"rot_{i}"] = q[:, i]
    d["scale_0"] = np.log(0.6 * spacing)
    d["scale_1"] = np.log(0.6 * spacing)
    d["scale_2"] = np.log(2e-4)
    for i, k in enumerate("xyz"):
        d[k] = P[:, i]
    return ply


def wall_backdrop(train: plyio.GaussianPly, planes: list[Plane], use_ids, model, image_dir, *, cameras=None,
                  behind: float = BEHIND, spacing: float = SPACING, cell: float = CELL, min_cover: float = MIN_COVER,
                  dilate: int = DILATE, max_view_dist: float = 12.0, tex_max_cameras: int = 300,
                  names: list[str] | None = None, textures: dict | None = None, judge: str = "novel",
                  views: dict | None = None, novel_frac: float = NOVEL_FRAC, judge_cell: float = JUDGE_CELL,
                  novel_edge: float = NOVEL_EDGE, kinds=(WALL,), log: Callable = lambda m: None,
                  exclude_names: set[str] | None = None) -> tuple[plyio.GaussianPly, dict]:
    """planes: all planes (for occlusion tests, model coords). use_ids: ids of planes to put backdrop on (fitted
    planes, kinds only). model: colmap.model.Model. cameras: camera centers (M,3); None uses model photo centers.
    textures: passing {id: FaceTexture} skips photo projection (for tests). judge: "novel" (training + novel views) |
    "train" (training views only, up to 12-03). views: repair.novel_views output; if None, built from model photos
    (centers/directions; if cameras is given, those centers + path direction). Returns (backdrop PLY (names order),
    info). exclude_names: photos left out of the textures (held-out eval images); visibility still uses them."""
    from ..walls import facetex, repair

    if judge not in JUDGES:
        raise ValueError(f"judge must be one of {JUDGES}")
    names = names or train.names
    rots = None
    if cameras is None:
        ims = list(model.images.values()) if model.images else []
        cameras = np.array([im.center for im in ims]) if ims else np.zeros((0, 3))
        rots = np.array([im.R for im in ims]) if ims else None
    cams = np.asarray(cameras, float).reshape(-1, 3)
    use = set(use_ids)
    todo = [(j, p) for j, p in enumerate(planes) if p.kind in kinds and p.id in use]
    if judge == "novel" and views is None and len(cams):
        views = repair.novel_views(cams, rots, planes)
    info: dict = {"mode": "fitted", "behind_m": behind, "spacing_m": spacing, "cell_m": cell, "min_cover": min_cover,
                  "dilate": dilate, "judge": judge, "planes_used": [p.id for _, p in todo], "faces": {}}
    if judge == "novel":
        info.update(novel_frac=round(novel_frac, 3), judge_cell_m=judge_cell, novel_edge_m=novel_edge,
                    novel_views=int(len((views or {}).get("pos", []))))
    per: list[tuple[Plane, np.ndarray]] = []
    for j, pl in todo:
        r = repair.seethrough_cells(train, planes, j, cams if len(cams) else None, cell=cell, min_cover=min_cover,
                                    max_view_dist=max_view_dist)
        bad = r["bad"] & r["seen"]
        seen = r["seen"]
        n_train = int(bad.sum())
        if judge == "novel" and views is not None and len(views.get("pos", [])):
            nb, ns = repair.novel_bad_cells(train, planes, j, views, cell=judge_cell, min_cover=min_cover,
                                            frac=novel_frac, max_view_dist=min(max_view_dist, 8.0))
            k = int(np.ceil(novel_edge / judge_cell - 1e-9))
            if k > 0 and nb.any():
                from scipy import ndimage as ndi
                core = ndi.binary_erosion(repair._Grid(pl, judge_cell).inside, np.ones((3, 3), bool), iterations=k,
                                          border_value=0)
                nb = nb & core
            ns_f = _to_grid(ns, r["nv"], r["nu"], cell, judge_cell) & r["inside"]
            nb_f = _to_grid(nb, r["nv"], r["nu"], cell, judge_cell) & ns_f
            seen = seen | ns_f
            bad = bad | nb_f
        grown = _dilate(bad, seen, dilate)
        uv = _sub_samples(grown, cell, spacing)
        if len(uv):
            uv = uv[_away_from_holes(pl, uv, 0.5 * spacing)]
        a = cell * cell
        info["faces"][pl.id] = {"kind": pl.kind, "seen_m2": round(float(seen.sum()) * a, 3),
                                "seethrough_m2": round(float(bad.sum()) * a, 3),
                                "seethrough_train_m2": round(n_train * a, 3),
                                "backdrop_m2": round(float(grown.sum()) * a, 3), "samples": int(len(uv))}
        if len(uv):
            per.append((pl, uv))
    if per and textures is None:
        tex_model = model
        if exclude_names:
            from dataclasses import replace
            kept = {k: im for k, im in model.images.items() if im.name not in exclude_names}
            tex_model = replace(model, images=kept) if kept else model
        textures = facetex.build_face_textures(planes, tex_model, image_dir, res=spacing, inpaint=False,
                                               faces=[p.id for p, _ in per], max_cameras=tex_max_cameras)
    Ps, Ns, Us, Vs, Cs = [], [], [], [], []
    for pl, uv in per:
        tex = (textures or {}).get(pl.id)
        rgb = _colors(tex, uv) if tex is not None else None
        if rgb is None:
            info["faces"][pl.id]["skipped"] = "no photo texels"
            info["faces"][pl.id]["samples"] = 0
            continue
        X = pl.point(uv[:, 0], uv[:, 1])
        X = X - (pl.signed_dist(X) + behind)[:, None] * pl.n          # project onto the plane, then behind outward
        Ps.append(X)
        Ns.append(np.tile(pl.n, (len(X), 1)))
        Us.append(np.tile(pl.U, (len(X), 1)))
        Vs.append(np.tile(np.cross(pl.n, pl.U), (len(X), 1)))
        Cs.append(rgb)
    if Ps:
        out = to_disc_splats(np.concatenate(Ps), np.concatenate(Ns), np.concatenate(Us), np.concatenate(Vs),
                             np.concatenate(Cs), spacing, names)
    else:
        out = plyio.make(0, names, ["comment IndoorGS wall backdrop (fitted planes)"])
    info["added"] = int(out.n)
    info["seethrough_m2"] = round(sum(f["seethrough_m2"] for f in info["faces"].values()), 3)
    info["seethrough_train_m2"] = round(sum(f["seethrough_train_m2"] for f in info["faces"].values()), 3)
    info["seen_m2"] = round(sum(f["seen_m2"] for f in info["faces"].values()), 3)
    jt = (f" (train views only: {info['seethrough_train_m2']:.2f} m², +{info.get('novel_views', 0)} novel views)"
          if judge == "novel" else " (training-view test)")
    log(f"backdrop discs ({len(todo)} fitted planes): seen {info['seen_m2']:.2f} m², "
        f"see-through {info['seethrough_m2']:.2f} m²{jt}"
        f"; {info['added']:,} discs ({behind * 100:.1f} cm behind plane, spacing {spacing * 100:.1f} cm)")
    return out, info
