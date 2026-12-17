"""P8-5 follow-up (cloud, 12-18): reference-free repair with indoorgs.colmap.period_shift on the plain runs.
Each run's cameras in capture order -> find_shift (jumps of one period counted up/down like phase unwrapping, the
level most images share is kept, the others moved back). Compared with the final corridor model before and after.
usage (PC): python p85_fix.py base ratio13 base2 img2000 feat4096"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from p85_cmp import load, umeyama  # noqa: E402
from indoorgs.colmap import model as cm, period_shift as ps  # noqa: E402

m = cm.read_model(Path("C:/3DGS/joint_c12_src/data/sparse/0"))
Cr = {im.name[3:]: -im.R.T @ im.t for im in m.images.values() if im.name.startswith("c1_")}
src = sorted(x.name for x in Path("C:/3DGS/exp_map/c1_images").glob("*.jpg"))
ren = {f"f_{i+1:05d}_{i:06d}.jpg": nm for i, nm in enumerate(src)}


def err(A, B):
    s, R, t = umeyama(A, B)
    return np.linalg.norm((s * (R @ A.T)).T + t - B, axis=1), s


for run in sys.argv[1:]:
    mr, C0, _, _ = load(run)
    ims = sorted(mr.images.values(), key=lambda im: im.name)
    K = [im.name for im in ims]
    A = np.array([C0[k] for k in K])
    Rw = np.array([im.R for im in ims])                       # world->camera; continuity check needs any convention
    r = ps.find_shift(A, Rw)
    keep = [i for i, k in enumerate(K) if ren.get(k) in Cr]
    B = np.array([Cr[ren[K[i]]] for i in keep])
    d0, s = err(A[keep], B)
    d1, _ = err(r["fixed"][keep], B)
    print(f"{run}: {r['reason']}; shift {np.round(r['shift'], 3) if r['shift'] is not None else None} "
          f"(|v| {s * np.linalg.norm(r['shift']) if r['shift'] is not None else 0:.2f} m in reference)")
    print(f"   jumps {[(j['step'], j['sign']) for j in r['jumps']][:12]}{' ...' if len(r['jumps']) > 12 else ''}, "
          f"unexplained {r['unexplained'][:8]}, still jumps after {r['residual_jumps'][:8]}")
    print(f"   vs final model: median {np.median(d0):.2f} -> {np.median(d1):.2f} m, p95 {np.percentile(d0, 95):.2f} -> "
          f"{np.percentile(d1, 95):.2f} m, over 0.5 m {int((d0 > .5).sum())} -> {int((d1 > .5).sum())} of {len(keep)}")
