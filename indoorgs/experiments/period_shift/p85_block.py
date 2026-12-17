"""Fit run to reference on images outside [a,b), report residual inside the block and its mean offset along corridor."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from p85_cmp import load, umeyama
from indoorgs.colmap import model as cm
m = cm.read_model(Path("C:/3DGS/joint_c12_src/data/sparse/0"))
Cr = {im.name[3:]: -im.R.T @ im.t for im in m.images.values() if im.name.startswith("c1_")}
src = sorted(x.name for x in Path("C:/3DGS/exp_map/c1_images").glob("*.jpg"))
ren = {f"f_{i+1:05d}_{i:06d}.jpg": nm for i, nm in enumerate(src)}
run, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
_, C0, _, _ = load(run)
keys = sorted(C0); K = [k for k in keys if ren[k] in Cr]
A = np.array([C0[k] for k in K]); B = np.array([Cr[ren[k]] for k in K])
pos = np.array([int(k[2:7]) for k in K])
out = (pos < a) | (pos >= b); inn = ~out
s, R, t = umeyama(A[out], B[out]); F = (s*(R@A.T)).T + t; d = F - B
ax = np.linalg.svd(B - B.mean(0), full_matrices=False)[2][0]
print(f"{run} block {a}-{b}: outside n={out.sum()} median {np.median(np.linalg.norm(d[out],axis=1)):.2f} m | "
      f"inside n={inn.sum()} median {np.median(np.linalg.norm(d[inn],axis=1)):.2f} m, along-axis offset median {np.median(d[inn]@ax):+.2f} m")
# reference-free fix: move the block by minus the average of the entry jump and the reversed exit jump
stp = np.linalg.norm(np.diff(A, axis=0), axis=1)
ia = int(np.searchsorted(pos, a)); ib = int(np.searchsorted(pos, b))
ia = ia - 3 + 1 + int(np.argmax(stp[ia-3:ia+3])); ib = ib - 3 + 1 + int(np.argmax(stp[ib-3:ib+3]))
print(f'   jumps at image {pos[ia-1]}->{pos[ia]} and {pos[ib-1]}->{pos[ib]}')
inn = (np.arange(len(A)) >= ia) & (np.arange(len(A)) < ib)
v = ((A[ia] - A[ia-1]) - (A[ib] - A[ib-1])) / 2
A2 = A.copy(); A2[inn] -= v
s2, R2, t2 = umeyama(A2, B); d2 = np.linalg.norm((s2*(R2@A2.T)).T + t2 - B, axis=1)
s0, R0, t0 = umeyama(A, B); d0 = np.linalg.norm((s0*(R0@A.T)).T + t0 - B, axis=1)
print(f"   shift block back by jump: all-image median {np.median(d0):.2f} -> {np.median(d2):.2f} m, p95 {np.percentile(d0,95):.2f} -> {np.percentile(d2,95):.2f} m, inside median {np.median(d2[inn]):.2f} m")
o = d[inn] @ ax
print(f"   inside along-axis offset p10/p50/p90 {np.percentile(o,10):+.2f}/{np.percentile(o,50):+.2f}/{np.percentile(o,90):+.2f} m; |v| in ref m {np.linalg.norm(s*v):.2f}")
# own rigid fit of block -> is block internally consistent with reference?
sb, Rb, tb = umeyama(A[inn], B[inn]); rb = np.linalg.norm((sb*(Rb@A[inn].T)).T + tb - B[inn], axis=1)
ang = np.degrees(np.arccos(np.clip((np.trace(Rb @ R.T) - 1) / 2, -1, 1)))
print(f"   block own fit: median {np.median(rb):.2f} m, scale ratio {sb/s:.2f}, rotation vs outside {ang:.1f} deg")
