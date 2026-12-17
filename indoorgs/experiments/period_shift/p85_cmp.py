"""P8-5: compare registration variants against a reference run (same 1,053 photos).
usage: python p85_cmp.py REF_RUN VAR_RUN [VAR_RUN ...]   (run folders under C:/3DGS/exp_map)"""
import sys
from pathlib import Path

import numpy as np
from indoorgs.colmap import model as cm

ROOT = Path("C:/3DGS/exp_map")


def load(run):
    m = cm.read_model(ROOT / run / "sections/c1_images/data/sparse/0")
    C = {im.name: -im.R.T @ im.t for im in m.images.values()}
    err = [p.error for p in m.points.values()] 
    tl = [len(p.track) for p in m.points.values()] 
    return m, C, err, tl


def umeyama(A, B):
    """s, R, t with B ~ s R A + t"""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


if __name__ == "__main__":
  ref, Cr, er, tr = load(sys.argv[1])
  ext = np.ptp(np.array(list(Cr.values())), axis=0)
  print(f"{sys.argv[1]}: {len(Cr)} images, {len(er):,} points, reproj {np.mean(er):.3f} px, track {np.mean(tr):.2f}, "
        f"extent {ext.round(1)}")
  for run in sys.argv[2:]:
      m, C, e, t = load(run)
      common = sorted(set(C) & set(Cr))
      A = np.array([C[n] for n in common]); B = np.array([Cr[n] for n in common])
      s, R, tt = umeyama(A, B)
      d = np.linalg.norm((s * (R @ A.T)).T + tt - B, axis=1)
      print(f"{run}: {len(C)} images, {len(e):,} points, reproj {np.mean(e):.3f} px, track {np.mean(t):.2f} | vs ref "
            f"{len(common)} common, scale {s:.4f}, position diff median {np.median(d):.1f} units, "
            f"p95 {np.percentile(d, 95):.1f} units, max {d.max():.0f} units")
