"""cm-level room placement: ICP of the corridor part of each room model against the corridor model.
usage: fine_icp.py <layout.json> <room> [--scale] [--out json]
Points are opaque splat centers in building coords (layout matrix_4x4). Room points that lie over the corridor's
floor (dilated a little to catch the corridor walls) are the room video's own view of the corridor; they should
coincide with the corridor model. Point-to-plane ICP, 4 DOF (x, y, yaw, z) or +scale, trimmed."""
import sys, json, argparse
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))   # this repo's src
from indoorgs import plyio

ap = argparse.ArgumentParser()
ap.add_argument("layout"); ap.add_argument("room")
ap.add_argument("--scale", action="store_true")
ap.add_argument("--dilate", type=float, default=0.12)
ap.add_argument("--out")
ap.add_argument("--nodz", action="store_true", help="keep z shift 0 (floors leveled); scale acts about z=0")
ap.add_argument("--box", type=float, nargs=4, help="x0 x1 y0 y1: use only points in this building box (door area) instead of the corridor mask")
ap.add_argument("--start", help="previous fine_icp json to start from")
ap.add_argument("--near", type=float, default=0.0, help="only corridor-part points within this many m of the room floor")
ap.add_argument("--p2p", type=float, default=0.0, help="use point-to-point from this threshold down")
ap.add_argument("--zmin", type=float, default=-0.1); ap.add_argument("--zmax", type=float, default=2.3)
a = ap.parse_args()
L = json.load(open(a.layout))["sections"]


def load(name, vox=0.02):
    s = L[name]; M = np.array(s["matrix_4x4"])
    f = plyio.read_fields(s["ply"], ["x", "y", "z", "opacity"])
    P = np.stack([f["x"], f["y"], f["z"]], 1).astype(np.float64)
    op = 1 / (1 + np.exp(-f["opacity"]))
    P = P[op > 0.5] @ M[:3, :3].T + M[:3, 3]
    k = np.floor(P / vox).astype(np.int64)
    _, i = np.unique(k, axis=0, return_index=True)
    return P[i]


C = load("corridor12"); R0 = load(a.room)
print(f"corridor {len(C):,}  {a.room} {len(R0):,}")
# corridor floor mask
cell = 0.05
lo = C[:, :2].min(0) - 1; hi = C[:, :2].max(0) + 1
shape = tuple(np.ceil((hi - lo) / cell).astype(int) + 1)
F = C[np.abs(C[:, 2]) < 0.12, :2]
ij = np.floor((F - lo) / cell).astype(int)
D = np.zeros(shape); np.add.at(D, (ij[:, 0], ij[:, 1]), 1)
D = ndimage.uniform_filter(D, 3)
mask = ndimage.binary_dilation(D >= 1.0, iterations=max(1, int(round(a.dilate / cell))))
mask = ndimage.binary_fill_holes(mask)

tree = cKDTree(C)
# corridor normals by PCA of 12 neighbours
_, nb = tree.query(C, k=12)
Q = C[nb] - C[nb].mean(1, keepdims=True)
cov = np.einsum("nki,nkj->nij", Q, Q)
w, v = np.linalg.eigh(cov)
N = v[:, :, 0]
flat = w[:, 0] / (w.sum(1) + 1e-12) < 0.05  # planar points only

piv = R0[:, :2].mean(0)


def apply(P, x):
    th = x[2]; s = x[4] if len(x) > 4 else 1.0
    c, sn = np.cos(th), np.sin(th)
    q = P.copy(); d = (P[:, :2] - piv) * s
    q[:, 0] = piv[0] + c * d[:, 0] - sn * d[:, 1] + x[0]
    q[:, 1] = piv[1] + sn * d[:, 0] + c * d[:, 1] + x[1]
    q[:, 2] = P[:, 2] * s + x[3]
    return q


# room's own floor (outside the corridor mask), in the initial placement; distance to it in m
RF = R0[np.abs(R0[:, 2]) < 0.12, :2]
ij0 = np.floor((RF - lo) / cell).astype(int)
ok0 = (ij0 >= 0).all(1) & (ij0[:, 0] < shape[0]) & (ij0[:, 1] < shape[1])
DR = np.zeros(shape); np.add.at(DR, (ij0[ok0, 0], ij0[ok0, 1]), 1)
roomfloor = (ndimage.uniform_filter(DR, 3) >= 1.0) & ~mask
roomfloor = ndimage.binary_opening(roomfloor, iterations=2)
dist_room = ndimage.distance_transform_edt(~roomfloor) * cell


def select(P):
    if a.box:
        x0, x1, y0, y1 = a.box
        return (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > a.zmin) & (P[:, 2] < a.zmax)
    ij = np.floor((P[:, :2] - lo) / cell).astype(int)
    ok = (ij >= 0).all(1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    m = np.zeros(len(P), bool); m[ok] = mask[ij[ok, 0], ij[ok, 1]]
    if a.near > 0:
        nr = np.zeros(len(P), bool); nr[ok] = dist_room[ij[ok, 0], ij[ok, 1]] < a.near
        m &= nr
    return m & (P[:, 2] > a.zmin) & (P[:, 2] < a.zmax)


x = np.zeros(5 if a.scale else 4)
if a.scale:
    x[4] = 1.0
if a.start:
    _s = json.load(open(a.start)); piv = np.array(_s['pivot']); x[:4] = _s['x'][:4]
    if a.scale and len(_s['x']) > 4: x[4] = _s['x'][4]
hist = []
for thr in [0.30, 0.20, 0.12, 0.08, 0.05, 0.04, 0.03] + ([0.025, 0.02] if a.p2p else []):
    for it in range(8):
        P = apply(R0, x); sel = select(P)
        d, j = tree.query(P[sel], distance_upper_bound=thr)
        ok = np.isfinite(d)
        p2p = a.p2p > 0 and thr <= a.p2p
        if not p2p:
            ok[ok] &= flat[j[ok]]
        src = P[sel][ok]; dst = C[j[ok]]; n = N[j[ok]]
        if len(src) < 200:
            break
        if p2p:  # point-to-point: walls are neutral to sliding, objects (extinguishers, frames) pin the along-wall axis
            k = len(src); dxy = src[:, :2] - (piv + x[:2])
            r = (src - dst).reshape(-1)
            J = np.zeros((3 * k, len(x)))
            J[0::3, 0] = 1; J[1::3, 1] = 1; J[0::3, 2] = -dxy[:, 1]; J[1::3, 2] = dxy[:, 0]; J[2::3, 3] = 1
            if a.scale:
                J[0::3, 4] = dxy[:, 0]; J[1::3, 4] = dxy[:, 1]; J[2::3, 4] = src[:, 2] - x[3]
            dd = np.repeat(np.linalg.norm(src - dst, axis=1), 3)
            hub = np.minimum(1.0, (thr / 3) / (dd + 1e-9))
            Jw = J * hub[:, None]
            if a.nodz:
                J[:, 3] = 0; Jw[:, 3] = 0
            dx = np.linalg.lstsq(Jw.T @ J + 1e-6 * np.eye(len(x)), -(Jw.T @ r), rcond=None)[0]
            if a.scale:
                x[:4] += dx[:4]; x[4] = (x[4] if x[4] else 1.0) * (1 + dx[4])
            else:
                x += dx
            r = np.linalg.norm(src - dst, axis=1)
            if np.abs(dx[:2]).max() < 1e-4 and abs(dx[2]) < 1e-5:
                break
            continue
        r = np.einsum("ij,ij->i", src - dst, n)
        # jacobian of point-to-plane residual wrt (dx, dy, dyaw, dz [, ds]) at current pose (small-angle)
        dxy = src[:, :2] - (piv + x[:2])
        J = np.zeros((len(src), len(x)))
        J[:, 0] = n[:, 0]; J[:, 1] = n[:, 1]
        J[:, 2] = -dxy[:, 1] * n[:, 0] + dxy[:, 0] * n[:, 1]
        J[:, 3] = n[:, 2]
        if a.scale:
            s = x[4] if x[4] else 1.0
            J[:, 4] = (dxy[:, 0] * n[:, 0] + dxy[:, 1] * n[:, 1] + (src[:, 2] - x[3]) * n[:, 2])
        hub = np.minimum(1.0, (thr / 3) / (np.abs(r) + 1e-9))
        Jw = J * hub[:, None]
        if a.nodz:
            J[:, 3] = 0; Jw[:, 3] = 0
        dx = np.linalg.lstsq(Jw.T @ J + 1e-6 * np.eye(len(x)), -(Jw.T @ r), rcond=None)[0]
        if a.scale:
            dx[4] = dx[4]  # ds relative; apply multiplicatively below
            x[:4] += dx[:4]; x[4] = (x[4] if x[4] else 1.0) * (1 + dx[4])
        else:
            x += dx
        if np.abs(dx[:2]).max() < 1e-4 and abs(dx[2]) < 1e-5:
            break
    rms = float(np.sqrt(np.mean(r ** 2))) if len(src) else float("nan")
    hist.append(dict(thr=thr, pairs=int(len(src)), sel=int(sel.sum()), rms=rms, x=x.tolist()))
    print(f"thr {thr:.2f}: pairs {len(src):7,} / sel {sel.sum():7,}  rms {rms*100:5.2f} cm  "
          f"dx {x[0]*100:+6.2f} dy {x[1]*100:+6.2f} cm  yaw {np.degrees(x[2]):+6.3f} deg  dz {x[3]*100:+5.2f} cm"
          + (f"  s {x[4]:.4f}" if a.scale else ""))

# axis-wise constraint strength (how well each DOF is observed)
H = J.T @ J if not a.p2p else np.eye(len(x))
ev = np.sqrt(np.diag(np.linalg.inv(H + 1e-9 * np.eye(len(x))))) * rms
print("1-sigma: dx %.2f dy %.2f cm yaw %.3f deg dz %.2f cm" % (ev[0]*100, ev[1]*100, np.degrees(ev[2]), ev[3]*100))
res = dict(room=a.room, pivot=piv.tolist(), x=x.tolist(), yaw_deg=float(np.degrees(x[2])), hist=hist, sigma=ev.tolist())
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
