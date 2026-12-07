"""Closed noise-infill mesh for LichtFeld --noise-infill-mesh (noise guided splatting).

LichtFeld fills the inside of this mesh with opaque noise during training, so see-through walls show noise and
get pushed to opaque. The mesh here is a slab shell around the trained space (corridor), not the rooms:

  free  = selected plan rooms grown by --margin (xy) and floor/ceiling from SfM point heights +- --margin-z
  solid = free grown by --thick, minus free, minus space carved by camera->point rays (anything a camera saw
          through is not wall: real walls further out than the plan, doors into rooms)
  mesh  = exposed faces of solid voxels (closed by construction), written as OBJ (LichtFeld reads obj/fbx/gltf/glb/stl).

All lengths in model units (the joint model is in floor-plan coordinates).

  python make_infill_mesh.py --plan plan.json --model <data_eval>/sparse/0 --rooms corr1_1,corr1_2,corr1_3 \
      --out infill.obj [--check-ply building_or_train.ply]
--check-ply: top-view PNG and the share of small opaque splats that would sit inside the noise (should be ~0:
those are visible surfaces the noise would cover).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from indoorgs import plyio, schemas  # noqa: E402
from indoorgs.colmap import model as cm  # noqa: E402
from indoorgs.walls.planes import in_polygon  # noqa: E402


def build_grid(polys, zf, zc, margin, margin_z, thick, vox):
    allp = np.concatenate([np.asarray(p, float) for p in polys])
    pad = margin + thick + 2 * vox
    lo = np.r_[allp.min(0) - pad, zf - margin_z - thick - 2 * vox]
    hi = np.r_[allp.max(0) + pad, zc + margin_z + thick + 2 * vox]
    n = np.ceil((hi - lo) / vox).astype(int)
    xs = lo[0] + (np.arange(n[0]) + 0.5) * vox
    ys = lo[1] + (np.arange(n[1]) + 0.5) * vox
    zs = lo[2] + (np.arange(n[2]) + 0.5) * vox
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    fin = np.zeros(X.shape, bool)
    out = np.zeros(X.shape, bool)
    for p in polys:
        fin |= in_polygon(X.ravel(), Y.ravel(), p, margin).reshape(X.shape)
        out |= in_polygon(X.ravel(), Y.ravel(), p, margin + thick).reshape(X.shape)
    zin = (zs > zf - margin_z) & (zs < zc + margin_z)
    zout = (zs > zf - margin_z - thick) & (zs < zc + margin_z + thick)
    free = fin[:, :, None] & zin[None, None, :]
    outer = out[:, :, None] & zout[None, None, :]
    return lo, n, outer & ~free, free


def carve(solid, lo, vox, C, P, stop=0.15, step=None, chunk=20000, min_hits=2):
    """Clear solid voxels crossed by >= min_hits segments camera C[i] -> point P[i] (stopping `stop` before
    the point; one stray SfM point must not punch a hole)."""
    step = step or vox   # ~one sample per voxel per ray, so a hit count ~ number of rays
    n = np.array(solid.shape)
    hits = np.zeros(solid.shape, np.uint16)
    for s in range(0, len(C), chunk):
        c, p = C[s:s + chunk], P[s:s + chunk]
        d = p - c
        L = np.linalg.norm(d, axis=1)
        keep = L > stop + step
        c, d, L = c[keep], d[keep] / L[keep, None], L[keep] - stop
        m = int(np.ceil(L.max() / step)) if len(L) else 0
        for k in range(m):
            t = k * step
            on = t < L
            if not on.any():
                break
            q = c[on] + d[on] * t
            ijk = np.floor((q - lo) / vox).astype(int)
            ok = np.all((ijk >= 0) & (ijk < n), axis=1)
            ijk = ijk[ok]
            hit = solid[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
            if hit.any():
                h = ijk[hit]
                np.add.at(hits, (h[:, 0], h[:, 1], h[:, 2]), 1)
    gone = solid & (hits >= min_hits)
    solid &= ~gone
    return int(gone.sum())


def small_opaque(path, op_min=0.5, size_max=0.05):
    """xyz of small opaque splats (visible surface) of a trained PLY."""
    d = plyio.read(path).data
    X = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    op = 1 / (1 + np.exp(-np.asarray(d["opacity"], float)))
    ms = np.exp(np.max(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1), 1))
    return X[(op > op_min) & (ms < size_max)]


def clear_near(solid, lo, vox, X, radius, min_count=3):
    """Clear solid voxels within `radius` of voxels holding >= min_count visible splats (a surface the noise must
    not cover: openings the carving missed, real walls further out than the plan)."""
    n = np.array(solid.shape)
    ijk = np.floor((X - lo) / vox).astype(int)
    ijk = ijk[np.all((ijk >= 0) & (ijk < n), axis=1)]
    cnt = np.zeros(solid.shape, np.int32)
    np.add.at(cnt, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1)
    seed = cnt >= min_count
    r = int(np.ceil(radius / vox))
    near = np.zeros_like(solid)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            for dz in range(-r, r + 1):
                if dx * dx + dy * dy + dz * dz > r * r:
                    continue
                src = seed[max(0, -dx):n[0] - max(0, dx), max(0, -dy):n[1] - max(0, dy), max(0, -dz):n[2] - max(0, dz)]
                near[max(0, dx):n[0] - max(0, -dx), max(0, dy):n[1] - max(0, -dy), max(0, dz):n[2] - max(0, -dz)] |= src
    gone = solid & near
    solid &= ~near
    return int(gone.sum())


def draw_top(path, solid, lo, vox, zf, zc, Xv, inside, polys, px=4):
    """Top view (PIL): pink = noise in the wall-height band, black = small opaque splats, magenta = those inside
    the noise, blue = plan rooms. px pixels per voxel."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    n = solid.shape
    zs = (np.arange(n[2]) + 0.5) * vox + lo[2]
    band = (zs > zf + 0.3) & (zs < zc - 0.3)
    top = solid[:, :, band].any(2)
    img = np.full((n[1], n[0], 3), 255, np.uint8)
    img[top.T] = (255, 175, 175)
    sel = (Xv[:, 2] > zf + 0.3) & (Xv[:, 2] < zc - 0.3)
    for X, col in ((Xv[sel & ~inside], (0, 0, 0)), (Xv[sel & inside], (255, 0, 255))):
        ij = np.floor((X[:, :2] - lo[:2]) / vox).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < n[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < n[1])
        cnt = np.zeros(n[:2], np.int32)
        np.add.at(cnt, (ij[ok, 0], ij[ok, 1]), 1)
        img[(cnt >= 3).T] = col
    im = Image.fromarray(img[::-1]).resize((n[0] * px, n[1] * px), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for p in polys:
        q = [((x - lo[0]) / vox * px, (n[1] - (y - lo[1]) / vox) * px) for x, y in list(p) + [p[0]]]
        dr.line(q, fill=(0, 0, 255), width=2)
    dr.text((5, 5), "pink noise / black visible splats / magenta visible inside noise / blue plan", fill=(0, 0, 0))
    im.save(path)


def _grow6(m):
    g = m.copy()
    g[1:] |= m[:-1]; g[:-1] |= m[1:]
    g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
    g[:, :, 1:] |= m[:, :, :-1]; g[:, :, :-1] |= m[:, :, 1:]
    return g


def predict_lichtfeld(solid, vox, target=200000, erosion=2):
    """What LichtFeld's noise infill (src/training/noise_infill.cpp) would fill, approximately: cell edge set so
    about `target` cells are inside; cells the surface passes through are surface; free cells joined to the grid
    border are outside; the rest is inside; noise = inside cells more than `erosion` cells from the surface.
    enclosed_free = inside cells not in our solid (small pockets, e.g. dead-end carved tunnels, get eroded away);
    noise_outside_solid = noise there, i.e. trained space the noise would really fill (must be 0)."""
    cell = float((solid.sum() * vox ** 3 / target) ** (1 / 3))
    n = solid.shape
    idx = [np.minimum(((np.arange(int(np.ceil(n[k] * vox / cell))) + 0.5) * cell / vox).astype(int), n[k] - 1)
           for k in range(3)]
    S = np.pad(solid[np.ix_(*idx)], 1)
    surf = (S & _grow6(~S)) | (~S & _grow6(S))
    free = ~surf
    out = np.zeros_like(S)
    out[0], out[-1], out[:, 0], out[:, -1], out[:, :, 0], out[:, :, -1] = True, True, True, True, True, True
    out &= free
    while True:
        nxt = _grow6(out) & free
        if nxt.sum() == out.sum():
            break
        out = nxt
    inside = free & ~out
    near = surf.copy()
    for _ in range(erosion):
        near = _grow6(near)
    noise = inside & ~near
    return {"cell": round(cell, 4), "noise_cells": int(noise.sum()), "inside_cells": int(inside.sum()),
            "enclosed_free_m3": round(float((inside & ~S).sum()) * cell ** 3, 2),
            "noise_outside_solid_cells": int((noise & ~S).sum())}


def faces(solid, lo, vox):
    """Exposed voxel faces -> (verts, quads) with outward winding."""
    V, F = [], []
    S = np.pad(solid, 1)
    off = lo - vox
    corner = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    # face corner index sets (outward CCW) for -x,+x,-y,+y,-z,+z
    quads = {(-1, 0, 0): [0, 4, 7, 3], (1, 0, 0): [1, 2, 6, 5], (0, -1, 0): [0, 1, 5, 4],
             (0, 1, 0): [3, 7, 6, 2], (0, 0, -1): [0, 3, 2, 1], (0, 0, 1): [4, 5, 6, 7]}
    nv = 0
    for (dx, dy, dz), q in quads.items():
        nb = np.roll(S, (-dx, -dy, -dz), axis=(0, 1, 2))
        idx = np.argwhere(S & ~nb)
        if not len(idx):
            continue
        pts = (idx[:, None, :] + corner[q][None]) * vox + off
        V.append(pts.reshape(-1, 3))
        F.append(nv + np.arange(len(idx) * 4).reshape(-1, 4))
        nv += len(idx) * 4
    V = np.concatenate(V)
    F = np.concatenate(F)
    # weld duplicate vertices so the surface is connected
    key = np.round((V - off) / vox).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    return uniq * vox + off, inv.reshape(-1)[F]


def write_ply(path, V, Q):
    """Binary PLY, or Wavefront OBJ when path ends in .obj (in case the trainer only reads one of them)."""
    T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    if str(path).lower().endswith(".obj"):
        with open(path, "w", encoding="ascii") as f:
            np.savetxt(f, V, fmt="v %.5f %.5f %.5f")
            np.savetxt(f, T + 1, fmt="f %d %d %d")
        return len(T)
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\n"
                 f"property float y\nproperty float z\nelement face {len(T)}\nproperty list uchar int vertex_indices\n"
                 "end_header\n").encode())
        f.write(V.astype("<f4").tobytes())
        rec = np.zeros(len(T), dtype=[("n", "u1"), ("i", "<i4", 3)])
        rec["n"] = 3
        rec["i"] = T
        f.write(rec.tobytes())
    return len(T)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path, help="COLMAP model the trainer uses (plan coordinates)")
    ap.add_argument("--rooms", required=True, help="plan room ids of the trained space, comma separated")
    ap.add_argument("--margin", type=float, default=0.8, help="xy gap between plan walls and the noise")
    ap.add_argument("--margin-z", type=float, default=0.15, help="gap below floor / above ceiling")
    ap.add_argument("--thick", type=float, default=1.5,
                    help="slab thickness; LichtFeld keeps only cells 2+ cells clear of the surface, so 0.4 gave no noise")
    ap.add_argument("--vent", default="auto",
                    help="x,y of a 1 m hole through the ceiling slab so the trained space stays joined to the outside "
                         "(LichtFeld fills every enclosed space); auto = centre of the first room, none = no hole")
    ap.add_argument("--voxel", type=float, default=0.1)
    ap.add_argument("--min-hits", type=int, default=2, help="rays needed to carve a voxel")
    ap.add_argument("--per-point", type=int, default=4, help="cameras per SfM point used for carving")
    ap.add_argument("--rays", type=int, default=300000, help="max SfM points (outside the free space) used for carving")
    ap.add_argument("--clear-ply", type=Path, default=None,
                    help="trained splats: clear noise near their small opaque splats (keeps visible surfaces uncovered)")
    ap.add_argument("--clear-radius", type=float, default=0.3)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--check-ply", type=Path, default=None)
    a = ap.parse_args(argv)
    plan = schemas.load_plan(a.plan)
    ids = a.rooms.split(",")
    polys = [r.floor for r in plan.rooms if r.id in ids]
    if len(polys) != len(ids):
        raise SystemExit(f"rooms not in plan: {sorted(set(ids) - {r.id for r in plan.rooms})}")
    mdir, _ = cm.find_model(a.model)
    m = cm.read_model(mdir)
    cams = {i: im.center for i, im in m.images.items()}
    pts = list(m.points.values())
    P = np.array([p.xyz for p in pts])
    inside = np.zeros(len(P), bool)
    for p in polys:
        inside |= in_polygon(P[:, 0], P[:, 1], p, a.margin)
    zf, zc = np.percentile(P[inside, 2], [1, 99])
    print(f"points {len(P):,}, inside {inside.sum():,}, floor z {zf:.3f}, ceiling z {zc:.3f}")
    lo, n, solid, free = build_grid(polys, zf, zc, a.margin, a.margin_z, a.thick, a.voxel)
    n0 = int(solid.sum())
    # rays: camera -> each point outside the free space (those are the only ones whose ray can cross the slab)
    rng = np.random.default_rng(0)
    C, Q = [], []
    for k in rng.permutation(np.flatnonzero(~inside))[: a.rays]:
        tr = pts[k].track
        if len(tr):
            for iid in tr[rng.choice(len(tr), min(a.per_point, len(tr)), replace=False), 0]:
                C.append(cams[int(iid)])
                Q.append(pts[k].xyz)
    cleared = carve(solid, lo, a.voxel, np.array(C).reshape(-1, 3), np.array(Q).reshape(-1, 3),
                    min_hits=a.min_hits) if C else 0
    if a.vent != "none":
        vx, vy = (np.mean(np.asarray(polys[0], float), 0) if a.vent == "auto" else [float(v) for v in a.vent.split(",")])
        xs = lo[0] + (np.arange(n[0]) + 0.5) * a.voxel
        ys = lo[1] + (np.arange(n[1]) + 0.5) * a.voxel
        zs = lo[2] + (np.arange(n[2]) + 0.5) * a.voxel
        hole = ((np.abs(xs - vx) < 0.5)[:, None, None] & (np.abs(ys - vy) < 0.5)[None, :, None]
                & (zs > zc)[None, None, :])
        solid &= ~hole
        print(f"vent at {vx:.2f},{vy:.2f}")
    cleared_near = 0
    if a.clear_ply:
        cleared_near = clear_near(solid, lo, a.voxel, small_opaque(a.clear_ply), a.clear_radius)
        print(f"cleared {cleared_near:,} voxels within {a.clear_radius} of visible splats in {a.clear_ply.name}")
    pred = predict_lichtfeld(solid, a.voxel)
    print(f"LichtFeld estimate: cell {pred['cell']}, noise cells {pred['noise_cells']:,}, "
          f"enclosed free {pred['enclosed_free_m3']} m3, noise outside the slab {pred['noise_outside_solid_cells']} cells")
    V, Fq = faces(solid, lo, a.voxel)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    nt = write_ply(a.out, V, Fq)
    rec = {"rooms": ids, "margin": a.margin, "margin_z": a.margin_z, "thick": a.thick, "voxel": a.voxel,
           "floor_z": round(float(zf), 4), "ceiling_z": round(float(zc), 4), "solid_voxels": n0,
           "carved_voxels": cleared, "cleared_near_splats": cleared_near,
           "clear_ply": str(a.clear_ply) if a.clear_ply else None, "rays": len(C), "triangles": nt, "vertices": len(V),
           "vent": a.vent, "lichtfeld_estimate": pred}
    print(f"solid {n0:,} voxels, carved {cleared:,} by {len(C):,} rays -> {nt:,} triangles -> {a.out}")
    if a.check_ply:
        ply = plyio.read(a.check_ply)
        d = ply.data
        X = np.stack([d["x"], d["y"], d["z"]], 1)
        op = 1 / (1 + np.exp(-np.asarray(d["opacity"], float)))
        ms = np.exp(np.max(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1), 1))
        vis = (op > 0.5) & (ms < 0.05)
        ijk = np.floor((X - lo) / a.voxel).astype(int)
        ok = np.all((ijk >= 0) & (ijk < n), axis=1)
        inn = np.zeros(len(X), bool)
        inn[ok] = solid[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        rec["check"] = {"ply": str(a.check_ply), "small_opaque": int(vis.sum()),
                        "small_opaque_inside_noise": int((vis & inn).sum()),
                        "share_pct": round(100 * float((vis & inn).sum()) / max(1, int(vis.sum())), 3)}
        print(f"check: small opaque splats inside noise {rec['check']['small_opaque_inside_noise']:,} "
              f"of {rec['check']['small_opaque']:,} ({rec['check']['share_pct']}%)")
        draw_top(a.out.with_suffix(".png"), solid, lo, a.voxel, zf, zc, X[vis], inn[vis], polys)
    a.out.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    if pred["noise_outside_solid_cells"] > 0:
        print("ERROR: the mesh encloses trained space; LichtFeld would fill it with noise. Use --vent.")
        return 2
    if pred["noise_cells"] < 1000:
        print("ERROR: almost no noise would be made (slab too thin for 2-cell erosion). Raise --thick.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
