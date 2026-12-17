"""Find hinge images: fit 20-image windows to the reference; a window straddling a hinge has big residual."""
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
idx = {nm: i for i, nm in enumerate(src)}
for run in sys.argv[1:]:
    _, C0, _, _ = load(run); C = {ren[k]: v for k, v in C0.items()}
    n = sorted(set(C) & set(Cr), key=idx.get); A = np.array([C[k] for k in n]); B = np.array([Cr[k] for k in n])
    bad = []
    for lo in range(0, len(n) - 20):
        s, R, t = umeyama(A[lo:lo+20], B[lo:lo+20])
        r = np.linalg.norm((s*(R@A[lo:lo+20].T)).T + t - B[lo:lo+20], axis=1)
        if np.median(r) > 0.05: bad.append(lo)
    # group consecutive window starts -> hinge is near the window overlap
    groups = []
    for b in bad:
        if groups and b - groups[-1][-1] <= 1: groups[-1].append(b)
        else: groups.append([b])
    print(f"{run:9s} hinges near image index:", [f"{g[-1]+1}..{g[0]+19}" for g in groups])
