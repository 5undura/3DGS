"""Score runs against the final corridor model (floorplan-aligned, visually checked): C:/3DGS/joint_c12_src/data/sparse/0, names c1_<name>."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from p85_cmp import load, umeyama
from indoorgs.colmap import model as cm

m = cm.read_model(Path("C:/3DGS/joint_c12_src/data/sparse/0"))
Cr = {im.name[3:]: -im.R.T @ im.t for im in m.images.values() if im.name.startswith("c1_")}
src = sorted(x.name for x in Path("C:/3DGS/exp_map/c1_images").glob("*.jpg"))
ren = {f"f_{i+1:05d}_{i:06d}.jpg": n for i, n in enumerate(src)}
assert len(ren) == 1053
P = np.array(list(Cr.values())); print(f"reference: {len(Cr)} corridor-1 images, extent {np.ptp(P,0).round(2)} m")
for run in sys.argv[1:]:
    _, C0, _, _ = load(run); C = {ren[k]: v for k, v in C0.items()}
    n = sorted(set(C) & set(Cr)); A = np.array([C[k] for k in n]); B = np.array([Cr[k] for k in n])
    s, R, t = umeyama(A, B); d = np.linalg.norm((s*(R@A.T)).T + t - B, axis=1)
    h = len(n)//2; sc = []
    for lo, hi in [(0, h), (h, len(n))]:
        sc.append(umeyama(A[lo:hi], B[lo:hi])[0] / s)
    # local: consecutive-step length ratio spread (scale drift)
    print(f"{run:9s} {len(n)} common | median {np.median(d):.2f} m, p95 {np.percentile(d,95):.2f} m, max {d.max():.1f} m | half scales {sc[0]:.2f} / {sc[1]:.2f}")
    w = []
    for lo in range(0, len(n) - 50, 100):
        hi = min(lo + 100, len(n)); sw, Rw, tw = umeyama(A[lo:hi], B[lo:hi])
        r = np.linalg.norm((sw*(Rw@A[lo:hi].T)).T + tw - B[lo:hi], axis=1)
        w.append(f"{sw/s:.2f}/{np.median(r)*100:.0f}")
    print("     window scale/resid cm:", " ".join(w))
