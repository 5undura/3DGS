"""P8-5: revisit consistency per run: pairs far apart in name order but matched in the DB. A drifted/folded model puts
the two visits apart ('lookalike') or with a large epipolar error."""
import sys
from pathlib import Path

import numpy as np
from indoorgs.colmap import model as cm, revisit
from indoorgs.stages.register import best_model

ROOT = Path("C:/3DGS/exp_map")
for run in sys.argv[1:]:
    col = ROOT / run / "sections/c1_images/colmap"
    d, n = best_model(col / "sparse")
    m = cm.read_model(d)
    pd = revisit.read_pairs(col / "db.db", next(iter(m.cameras.values())), min_gap=30, cameras=m.cameras)
    recs = revisit.assess(m, pd, 0.5)
    e = np.array([r["epi"] for r in recs if np.isfinite(r["epi"])])
    kinds = {}
    for r in recs:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"{run}: model {d.name} {n} imgs, revisit pairs {len(recs)} {kinds}, epipolar px median {np.median(e):.2f}, "
          f"p90 {np.percentile(e, 90):.2f}, >10px {np.mean(e > 10) * 100:.1f}%")
