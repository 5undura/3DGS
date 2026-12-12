"""joint9h: joint9 data 에서 held-out (sfmjoint/eval_split.json) 만 뺀 학습 폴더 (공정 비교용 대조).
images 하드링크, sparse 는 뺀 이미지 + 트랙 정리, init.ply 하드링크 (joint9 와 같은 시작).
  python make_data.py C:/3DGS/final_v3/joint9/data C:/3DGS/final_v3/joint9h/data
"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from indoorgs.colmap import model as cm

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    raise SystemExit(f"{dst} exists")
S = json.loads((HERE.parents[1] / "sfmjoint/eval_split.json").read_text(encoding="utf-8"))["sections"]
held = {f"{s}__{n}" for s, ns in S.items() for n in ns}
J = cm.read_model(src / "sparse" / "0")
keep = {i for i, im in J.images.items() if im.name not in held}
(dst / "images").mkdir(parents=True)
for i in keep:
    n = J.images[i].name
    os.link(src / "images" / n, dst / "images" / n)
imgs = {i: J.images[i] for i in keep}
pts = {}
for pid, p in J.points.items():
    tr = np.asarray(p.track)
    tr = tr[np.isin(tr[:, 0], list(keep))] if len(tr) else tr
    if len(tr) >= 2:
        p.track = tr; pts[pid] = p
for im in imgs.values():
    pid = np.asarray(im.pid, np.int64)
    if len(pid):
        im.pid = np.array([x if x in pts else -1 for x in pid], np.int64)
cm.write_model(cm.Model(J.cameras, imgs, pts), dst / "sparse" / "0")
os.link(src / "init.ply", dst / "init.ply")
rep = {"images_all": len(J.images), "train_images": len(imgs), "held_out_removed": len(J.images) - len(imgs), "points": len(pts)}
(dst / "make_data.json").write_text(json.dumps(rep, indent=1), encoding="utf-8"); print(rep)
