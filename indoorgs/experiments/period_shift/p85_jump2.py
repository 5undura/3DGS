import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from p85_cmp import load
for run in sys.argv[1:]:
    _, C, _, _ = load(run)
    n = sorted(C); P = np.array([C[k] for k in n]); st = np.diff(P, axis=0)
    c = P - P.mean(0); ax = np.linalg.svd(c, full_matrices=False)[2][0]   # corridor long axis
    L = np.ptp(c @ ax); L2 = np.linalg.norm(st, axis=1); med = np.median(L2)
    out = [f"{i+1}:{L2[i]:.2f}u ({abs(st[i]@ax)/L2[i]:.2f} along axis)" for i in np.where(L2 > 20*med)[0]]
    print(f"{run:9s} corridor length {L:.1f}u; jumps:", "; ".join(out))
