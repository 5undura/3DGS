"""How thick are trained walls really? Local measure, not one plane per 30 m wall.

The old measure (fill refit_from_splats) histograms splat depth against the plan wall over the whole wall. A wall that
is 50 cm off the plan, or turned by 0.3 deg (15 cm over 30 m), or has pipes and frames in front, looks "spread" there
even if it is thin. Here each plan wall is cut into patches (--patch m along the wall x --patch-z m in height); in each
patch the outermost dense layer of small opaque splats (the wall, seen from the room) gets its own plane, and splats
are counted against that plane:

  offset    local wall position from the plan wall (+ = outside the room)
  thick90   5-95 % spread of splat depth within +-10 cm of the local plane (cm) - a thin wall is a few cm
  in2/in5   share of the patch's splats within +-2 / +-5 cm of the local plane
  front     share more than 5 cm in front (room side): objects, pipes, frames, or haze
  behind    share more than 5 cm behind: haze/floaters behind the wall (see-through material)

  python measure_wall_thickness.py --ply splat.ply --plan plan.json --rooms corr1_1,corr1_2 --out wall_local.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from indoorgs import plyio, schemas  # noqa: E402


def visible_splats(path, op_min=0.5, size_max=0.05):
    d = plyio.read(path).data
    X = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    op = 1 / (1 + np.exp(-np.asarray(d["opacity"], float)))
    ms = np.exp(np.max(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1), 1))
    return X[(op > op_min) & (ms < size_max)]


def walls_of(plan, ids):
    """(id, a, b, outward normal) per edge of the chosen plan rooms."""
    out = []
    for r in plan.rooms:
        if r.id in ids:
            out += walls_of_poly(r.floor, r.id)
    return out


def walls_of_poly(floor, rid="r"):
    out = []
    P = np.asarray(floor, float)
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        t = b - a
        L = np.linalg.norm(t)
        if L < 0.5:
            continue
        nrm = np.array([t[1], -t[0]]) / L * (1 if area > 0 else -1)
        out.append((f"{rid}:w{i}", a, b, nrm))
    return out


def patch_plane(Q, band=1.0, bin_m=0.02, min_n=150):
    """Q: (k,3) local coords (u along, v up, d depth +outside). Outermost dense layer -> plane d = c0 + c1 u + c2 v."""
    h, e = np.histogram(Q[:, 2], bins=np.arange(-band, band + bin_m, bin_m))
    hs = np.convolve(h, np.ones(3) / 3, "same")
    dense = np.flatnonzero(hs >= max(0.35 * hs.max(), min_n * 0.02))
    if not len(dense):
        return None
    k = dense.max()                             # outermost dense bin: the wall behind everything in the room
    while k + 1 < len(hs) and hs[k + 1] >= hs[k]:
        k += 1
    while k > 0 and hs[k - 1] > hs[k]:          # climb to the local peak of that layer
        k -= 1
    d0 = 0.5 * (e[k] + e[k + 1])
    A = np.c_[np.ones(len(Q)), Q[:, 0], Q[:, 1]]
    c = np.array([d0, 0.0, 0.0])
    for tol in (0.08, 0.05, 0.03):
        r = Q[:, 2] - A @ c
        m = np.abs(r) < tol
        if m.sum() < 30:
            return None
        c = np.linalg.lstsq(A[m], Q[m, 2], rcond=None)[0]
    return c


def measure(X, walls, zlo, zhi, patch=1.0, patch_z=1.0, band=1.0, min_n=150):
    res = {}
    for wid, a, b, nrm in walls:
        t = (b - a) / np.linalg.norm(b - a)
        L = np.linalg.norm(b - a)
        rel = X[:, :2] - a
        u = rel @ t
        dd = rel @ nrm
        sel = (u > 0) & (u < L) & (np.abs(dd) < band) & (X[:, 2] > zlo) & (X[:, 2] < zhi)
        Q = np.c_[u[sel], X[sel, 2], dd[sel]]
        rows = []
        for u0 in np.arange(0, L - 0.5 * patch, patch):
            for v0 in np.arange(zlo, zhi - 0.5 * patch_z, patch_z):
                m = (Q[:, 0] >= u0) & (Q[:, 0] < u0 + patch) & (Q[:, 1] >= v0) & (Q[:, 1] < v0 + patch_z)
                q = Q[m]
                if len(q) < min_n:
                    continue
                c = patch_plane(q, band, min_n=min_n)
                if c is None:
                    continue
                r = q[:, 2] - (c[0] + c[1] * q[:, 0] + c[2] * q[:, 1])
                near = r[np.abs(r) < 0.10]
                p5, p95 = np.percentile(near, [5, 95])
                rows.append({"u": round(float(u0), 2), "z": round(float(v0), 2), "n": int(len(q)),
                             "offset_cm": round(100 * float(c[0] + c[1] * (u0 + patch / 2) + c[2] * (v0 + patch_z / 2)), 1),
                             "thick90_cm": round(100 * float(p95 - p5), 1),
                             "in2": round(float(np.mean(np.abs(r) < 0.02)), 3),
                             "in5": round(float(np.mean(np.abs(r) < 0.05)), 3),
                             "front": round(float(np.mean(r < -0.05)), 3),
                             "behind": round(float(np.mean(r > 0.05)), 3)})
        if rows:
            med = {k: round(float(np.median([p[k] for p in rows])), 3)
                   for k in ("offset_cm", "thick90_cm", "in2", "in5", "front", "behind")}
            res[wid] = {"length_m": round(float(L), 2), "splats_in_band": int(sel.sum()), "patches": len(rows),
                        "median": med, "patch_rows": rows}
        else:
            res[wid] = {"length_m": round(float(L), 2), "splats_in_band": int(sel.sum()), "patches": 0}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True, type=Path, action="append", help="trained splats (repeat to compare)")
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--rooms", required=True)
    ap.add_argument("--band", type=float, default=1.0, help="search +- this far from the plan wall (m)")
    ap.add_argument("--patch", type=float, default=1.0)
    ap.add_argument("--patch-z", type=float, default=1.0)
    ap.add_argument("--min-n", type=int, default=150)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    plan = schemas.load_plan(a.plan)
    ids = a.rooms.split(",")
    walls = walls_of(plan, ids)
    out = {"rooms": ids, "band": a.band, "patch": a.patch, "patch_z": a.patch_z, "plys": {}}
    for ply in a.ply:
        X = visible_splats(ply)
        zf, zc = np.percentile(X[:, 2], [2, 98])
        zlo, zhi = zf + 0.25, zc - 0.25            # skip floor/ceiling corners
        res = measure(X, walls, zlo, zhi, a.patch, a.patch_z, a.band, a.min_n)
        out["plys"][str(ply)] = {"z_range": [round(float(zlo), 3), round(float(zhi), 3)], "walls": res}
        print(f"== {ply}  (small opaque splats {len(X):,}, z {zlo:.2f}..{zhi:.2f})")
        print(f"{'wall':14s} {'patches':>7s} {'offset':>8s} {'thick90':>8s} {'in2':>6s} {'in5':>6s} {'front':>6s} {'behind':>6s}")
        for wid, r in res.items():
            if not r["patches"]:
                print(f"{wid:14s} {0:7d}  (splats in band {r['splats_in_band']:,})")
                continue
            m = r["median"]
            print(f"{wid:14s} {r['patches']:7d} {m['offset_cm']:7.1f}c {m['thick90_cm']:7.1f}c {m['in2']:6.2f} "
                  f"{m['in5']:6.2f} {m['front']:6.2f} {m['behind']:6.2f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
