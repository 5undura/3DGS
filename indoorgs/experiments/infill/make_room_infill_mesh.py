"""Noise-infill mesh for a section that is NOT in plan coordinates (rooms 3-6), from the data only.

No plan: the space a camera saw in front of the first visible surface is free; everything else within --thick of that
free space is solid (noise). Training views can then only see noise through see-through surfaces, which is the point.

  1. level the model (gimbal cameras), camera height h (model units) from the floor under the cameras
  2. visible splats = small opaque splats of the trained PLY (the room's surfaces)
  3. per camera (subsampled), a low-res depth map from those splats (z-buffer); every pixel's ray is free up to
     depth - --stop (x h)
  4. solid = non-free cells within --thick (x h) of free space, minus cells within --clear (x h) of visible splats,
     minus a vent column above the cameras (so the free space stays joined to the outside: LichtFeld fills every
     enclosed space), checked with make_infill_mesh.predict_lichtfeld
  5. closed voxel-face mesh, rotated back to model coordinates (the dataset's coordinates) -> OBJ

Lengths are in camera heights (h ~ 1.4 m), so the model's arbitrary scale does not matter.

  python make_room_infill_mesh.py --model <data_eval>/sparse/0 --ply <train>/splat.ply --out room3_infill.obj
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))
import make_infill_mesh as mim  # noqa: E402
from indoorgs.colmap import model as cm, pair_verify, scale_cue  # noqa: E402


def intrinsics(cam):
    p = np.asarray(cam.params, float)
    if cam.model in (0, 2, 3):                    # SIMPLE_PINHOLE, SIMPLE_RADIAL, RADIAL: f, cx, cy, ...
        return p[0], p[0], p[1], p[2]
    return p[0], p[1], p[2], p[3]                 # PINHOLE, OPENCV, ...: fx, fy, cx, cy, ...


def depth_free(solid_shape, lo, vox, cams, X, stop, res=(96, 54), step=None, chunk=400000):
    """Free-space counts: per camera, z-buffer X into a res-sized depth map, march each pixel's ray to depth - stop.
    cams: list of (R (cam_from_world, leveled frame), t, fx, fy, cx, cy, W, H)."""
    n = np.array(solid_shape)
    free = np.zeros(solid_shape, np.uint16)
    step = step or vox * 0.7
    for R, t, fx, fy, cx, cy, W, H in cams:
        Xc = X @ R.T + t
        z = Xc[:, 2]
        ok = z > 2 * vox
        u = (fx * Xc[ok, 0] / z[ok] + cx) * res[0] / W
        v = (fy * Xc[ok, 1] / z[ok] + cy) * res[1] / H
        zz = z[ok]
        iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
        m = (iu >= 0) & (iu < res[0]) & (iv >= 0) & (iv < res[1])
        D = np.full(res[1] * res[0], np.inf)
        np.minimum.at(D, iv[m] * res[0] + iu[m], zz[m])
        pix = np.flatnonzero(np.isfinite(D))
        if not len(pix):
            continue
        d = D[pix] - stop
        keep = d > step
        pix, d = pix[keep], d[keep]
        pu, pv = (pix % res[0] + 0.5) * W / res[0], (pix // res[0] + 0.5) * H / res[1]
        ray = np.stack([(pu - cx) / fx, (pv - cy) / fy, np.ones(len(pix))], 1)   # camera frame, z = 1
        C = -R.T @ t
        dirw = ray @ R                                                        # world, length = 1/z-unit
        for k in range(int(np.ceil(d.max() / step))):
            on = d > k * step
            if not on.any():
                break
            q = C + dirw[on] * (k * step)
            ijk = np.floor((q - lo) / vox).astype(int)
            g = np.all((ijk >= 0) & (ijk < n), axis=1)
            ijk = ijk[g]
            free[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = np.minimum(free[ijk[:, 0], ijk[:, 1], ijk[:, 2]] + 1, 60000)
    return free


def cam_path_free(free, lo, vox, C, radius, max_gap):
    """Mark cells within radius of every camera, and of the straight path between consecutive frames (gap below
    max_gap), as free. Cameras seen by few depth maps (door, corridor end) would otherwise end up in the slab."""
    n = np.array(free.shape)
    pts = [C]
    for a, b in zip(C[:-1], C[1:]):
        d = float(np.linalg.norm(b - a))
        if 0 < d < max_gap:
            k = int(np.ceil(d / (0.5 * vox)))
            pts.append(a + (b - a) * (np.arange(1, k)[:, None] / k))
    P = np.concatenate(pts)
    r = int(np.ceil(radius / vox))
    off = np.argwhere(np.ones((2 * r + 1,) * 3, bool)) - r
    off = off[np.linalg.norm(off, axis=1) * vox <= radius + 1e-9]
    base = np.unique(np.floor((P - lo) / vox).astype(int), axis=0)
    before = int(free.sum())
    for s in range(0, len(base), 2000):
        ijk = (base[s:s + 2000, None, :] + off[None]).reshape(-1, 3)
        ijk = ijk[np.all((ijk >= 0) & (ijk < n), axis=1)]
        free[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    return int(free.sum()) - before


def outer_only(solid):
    """Keep the solid connected to its outermost cells (the shell); drop pockets inside the room that no camera
    happened to see (they would put noise in trained space)."""
    idx = np.argwhere(solid)
    if not len(idx):
        return solid, 0
    seed = np.zeros_like(solid)
    for ax in range(3):
        for v in (idx[:, ax].min(), idx[:, ax].max()):
            sl = [slice(None)] * 3
            sl[ax] = v
            seed[tuple(sl)] = solid[tuple(sl)]
    reach = seed
    while True:
        nxt = mim._grow6(reach) & solid
        if nxt.sum() == reach.sum():
            break
        reach = nxt
    return reach, int(solid.sum() - reach.sum())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="COLMAP model the trainer uses (dataset coordinates)")
    ap.add_argument("--ply", required=True, type=Path, help="trained splats of this section (visible surfaces)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--voxel", type=float, default=0.07, help="x camera height")
    ap.add_argument("--thick", type=float, default=1.0, help="noise slab behind surfaces, x camera height")
    ap.add_argument("--clear", type=float, default=0.2, help="no noise this close to visible splats, x h")
    ap.add_argument("--stop", type=float, default=0.12, help="free space ends this far before a surface, x h")
    ap.add_argument("--min-free", type=int, default=2, help="rays needed to call a cell free")
    ap.add_argument("--cams", type=int, default=400, help="max cameras used for depth maps")
    ap.add_argument("--cam-radius", type=float, default=0.3,
                    help="space around every camera and along the camera path is free, x h (0 = off)")
    ap.add_argument("--vent", type=float, default=0.7, help="vent column width above the cameras, x h (0 = none)")
    a = ap.parse_args(argv)

    m = cm.read_model(a.model)
    ims = sorted(m.images.values(), key=lambda im: im.name)
    C0 = np.array([im.center for im in ims])
    Rwc = np.array([im.R.T for im in ims])
    Q = pair_verify.level_rotation(Rwc, C0)                  # leveled = Q @ model
    pts = list(m.points.values())
    P = np.array([p.xyz for p in pts]) @ Q.T
    C = C0 @ Q.T
    meas = scale_cue.measure_floor(C, P, np.array([len(p.track) for p in pts]), 1.0)
    if not (meas.get("ok") and meas.get("cam_height", 0) > 0):
        print(f"ERROR: camera height not measured ({meas.get('reason')})")
        return 4
    h = float(meas["cam_height"])
    floor_z = float(meas["floor_z"])
    vox = a.voxel * h
    X = mim.small_opaque(a.ply, size_max=0.04 * h) @ Q.T           # visible surfaces: kept clear of noise
    Xd = mim.small_opaque(a.ply, op_min=0.15, size_max=0.04 * h) @ Q.T   # depth maps also stop at see-through ones
    lo_p, hi_p = np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0)
    pad = (a.thick + a.clear) * h + 3 * vox
    lo = np.minimum(lo_p, C.min(0)) - pad
    hi = np.maximum(hi_p, C.max(0)) + pad
    n = np.ceil((hi - lo) / vox).astype(int)
    print(f"cameras {len(C)}, camera height {h:.4f} model units, voxel {vox:.4f}, grid {n.tolist()}, "
          f"visible splats {len(X):,}")
    sel = np.linspace(0, len(ims) - 1, min(a.cams, len(ims))).astype(int)
    rng = np.random.default_rng(0)
    Xs = Xd[rng.choice(len(Xd), min(len(Xd), 1500000), replace=False)]
    cams = []
    for i in sel:
        im = ims[i]
        fx, fy, cx, cy = intrinsics(m.cameras[im.camera_id])
        R = im.R @ Q.T                                        # cam_from_leveled
        cams.append((R, np.asarray(im.t, float), fx, fy, cx, cy, m.cameras[im.camera_id].width,
                     m.cameras[im.camera_id].height))
    cnt = depth_free(tuple(n), lo, vox, cams, Xs, a.stop * h)
    free = cnt >= a.min_free
    if a.cam_radius > 0:                                      # where a camera was is free, also between frames
        added = cam_path_free(free, lo, vox, C, a.cam_radius * h, max_gap=0.5 * h)
        print(f"camera path free cells added {added:,} (radius {a.cam_radius:g} h)")
    print(f"free cells {int(free.sum()):,} ({float(free.sum()) * vox ** 3 / h ** 3:.1f} h^3)")
    near = free.copy()
    for _ in range(int(round(a.thick * h / vox))):
        near = mim._grow6(near)
    solid = near & ~free
    cleared = mim.clear_near(solid, lo, vox, X, a.clear * h)
    if a.vent > 0:
        cxy = np.median(C[:, :2], 0)
        xs = lo[0] + (np.arange(n[0]) + 0.5) * vox
        ys = lo[1] + (np.arange(n[1]) + 0.5) * vox
        zs = lo[2] + (np.arange(n[2]) + 0.5) * vox
        hole = ((np.abs(xs - cxy[0]) < a.vent * h / 2)[:, None, None]
                & (np.abs(ys - cxy[1]) < a.vent * h / 2)[None, :, None] & (zs > floor_z + h)[None, None, :])
        solid &= ~hole
    solid, pockets = outer_only(solid)
    if pockets:
        print(f"dropped {pockets:,} solid cells in pockets not joined to the outer shell")
    pred = mim.predict_lichtfeld(solid, vox)
    inside_cam = np.floor((C - lo) / vox).astype(int)
    cams_in_solid = int(solid[inside_cam[:, 0], inside_cam[:, 1], inside_cam[:, 2]].sum())
    ijk = np.floor((X - lo) / vox).astype(int)
    ok = np.all((ijk >= 0) & (ijk < n), axis=1)
    vis_in = int(solid[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]].sum())
    print(f"solid {int(solid.sum()):,} cells (cleared near splats {cleared:,}), cameras inside solid {cams_in_solid}, "
          f"visible splats inside solid {vis_in:,} ({100 * vis_in / max(1, len(X)):.3f}%)")
    print(f"LichtFeld estimate: cell {pred['cell']}, noise cells {pred['noise_cells']:,}, "
          f"noise outside the slab {pred['noise_outside_solid_cells']} cells")
    V, F = mim.faces(solid, lo, vox)
    V = V @ Q                                                 # back to model coordinates
    a.out.parent.mkdir(parents=True, exist_ok=True)
    nt = mim.write_ply(a.out, V, F)
    rec = {"model": str(a.model), "ply": str(a.ply), "cam_height": round(h, 5), "voxel": round(vox, 5),
           "grid": n.tolist(), "cameras_used": len(cams), "cam_radius": a.cam_radius, "free_cells": int(free.sum()),
           "solid_cells": int(solid.sum()), "cleared_near_splats": cleared, "pocket_cells_dropped": pockets,
           "cameras_inside_solid": cams_in_solid,
           "visible_splats": int(len(X)), "visible_inside_solid": vis_in, "triangles": nt,
           "lichtfeld_estimate": pred, "params": vars(a) | {"model": str(a.model), "ply": str(a.ply),
                                                            "out": str(a.out)}}
    a.out.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    zs = lo[2] + (np.arange(n[2]) + 0.5) * vox
    mim.draw_top(a.out.with_suffix(".png"), solid, lo, vox, floor_z + 0.2 * h, floor_z + 1.6 * h, X,
                 np.zeros(len(X), bool), [])
    print(f"-> {nt:,} triangles -> {a.out}")
    if cams_in_solid > 0 or pred["noise_outside_solid_cells"] > 0:
        print("ERROR: noise would cover trained space (cameras inside the slab or enclosed free space)")
        return 2
    if pred["noise_cells"] < 1000:
        print("ERROR: almost no noise would be made. Raise --thick.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
