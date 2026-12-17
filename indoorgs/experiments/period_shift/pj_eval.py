import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from p85_cmp import load, umeyama
from indoorgs.stages.diagnose import find_paired_jumps
from indoorgs.colmap import model as cm
m = cm.read_model(Path("C:/3DGS/joint_c12_src/data/sparse/0"))
Cr = {im.name[3:]: -im.R.T @ im.t for im in m.images.values() if im.name.startswith("c1_")}
src = sorted(x.name for x in Path("C:/3DGS/exp_map/c1_images").glob("*.jpg"))
ren = {f"f_{i+1:05d}_{i:06d}.jpg": nm for i, nm in enumerate(src)}
def score(C):
    n = [k for k in C if ren.get(k, k) in Cr]; A = np.array([C[k] for k in n]); B = np.array([Cr[ren.get(k, k)] for k in n])
    s, R, t = umeyama(A, B); d = np.linalg.norm((s*(R@A.T)).T + t - B, axis=1); return np.median(d), np.percentile(d, 95)
for run in sys.argv[1:]:
    if run == "REF":
        C = {f"f_{i+1:05d}_{i:06d}.jpg": Cr[nm] for i, nm in enumerate(src)}
    else:
        _, C, _, _ = load(run)
    names = sorted(C); r = find_paired_jumps(names, np.array([C[n] for n in names]))
    b = score(C); a = score({k: v for k, v in r["corrected"].items() if k not in set(r["unsure"])}) if r.get("corrected") else b
    print((f"{run:9s} jumps {r['jumps']}, net {r['net']}, reject {r['reject']}, blocks {[(x['first'][2:7], x['last'][2:7], x['state']) for x in r['blocks']]} spikes %d | vs ref median/p95 {b[0]:.2f}/{b[1]:.2f} -> {a[0]:.2f}/{a[1]:.2f} m") % len(r["unsure"]))
