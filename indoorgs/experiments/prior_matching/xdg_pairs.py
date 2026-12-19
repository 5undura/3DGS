"""P24-3: 합성 v4 db.db 의 먼 검증 짝(순번 차 > gap)을 정답으로 가짜/진짜 라벨 -> 각 150개 뽑아 pairs.txt.
  python xdg_pairs.py <scene> <db.db> <out_dir> [gap=10] [n=150]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pairlib as pl

scene, db, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
gap = int(sys.argv[4]) if len(sys.argv) > 4 else 10
n = int(sys.argv[5]) if len(sys.argv) > 5 else 150
g = json.loads((scene / "gt_poses.json").read_text())
K = np.array(g["K"])
gt = {f["image"]: (np.array(f["R_world_from_cam"]), np.array(f["center"])) for f in g["frames"]}
order = {f["image"]: i for i, f in enumerate(g["frames"])}
d = pl.read_db(db)
lab = pl.label_pairs(d, gt, K, 2.0)
far = {}
for pid, fake in lab.items():
    a, b = (d["images"][i] for i in pl.id_pair(pid))
    if abs(order[a] - order[b]) > gap:
        far[(a, b)] = (fake, len(d["pairs"][pid]))
fk = [k for k, v in far.items() if v[0]]
tr = [k for k, v in far.items() if not v[0]]
print(f"all verified {len(lab)} (fake {sum(lab.values())}); far {len(far)}: fake {len(fk)} true {len(tr)}")
rng = np.random.default_rng(0)
pick = lambda L: [L[i] for i in rng.choice(len(L), min(n, len(L)), replace=False)]
sel = [(k, True) for k in pick(fk)] + [(k, False) for k in pick(tr)]
out.mkdir(parents=True, exist_ok=True)
(out / "pairs.txt").write_text("".join(f"{a} {b}\n" for (a, b), _ in sel))
(out / "labels.json").write_text(json.dumps([{"a": a, "b": b, "fake": f, "inliers": far[(a, b)][1]} for (a, b), f in sel], indent=0))
print(f"picked fake {sum(f for _, f in sel)} true {sum(not f for _, f in sel)}")
