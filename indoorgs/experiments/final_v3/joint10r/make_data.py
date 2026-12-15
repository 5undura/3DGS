"""joint10r: joint10 과 같은 설정 (처음부터, SfM 점 시작), 자세만 손 보정 배치 (merge16 = merged/layout.json) — 레이아웃 효과 분리용 대조.
images/cameras/images.bin = joint9h/data (merge16 자세, held-out 뺌), points3D = 구간 data_clean 의 SfM 점을 layout 행렬로 옮긴 합 (트랙 없음, Brush 시작점용).
  python make_data.py <project>/joint9h/data <project>/joint10r/data
"""
import os as _os, sys as _sys
PROJ = _os.environ.get("INDOORGS_PROJECT") or _sys.exit("set INDOORGS_PROJECT to the final_v3 project folder")   # was a lab-PC path
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from indoorgs.colmap import model as cm

P = Path(PROJ)
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    raise SystemExit(f"{dst} exists")
J = cm.read_model(src / "sparse" / "0")
L = json.load(open(P / "merged/layout.json", encoding="utf-8"))["sections"]
secs = sorted({im.name.split("__", 1)[0] for im in J.images.values()})
pts, k, per = {}, 1, {}
for s in secs:
    M = np.array(L[s]["matrix_4x4"]); S = cm.read_model(P / "sections" / s / "data_clean" / "sparse" / "0")
    for p in S.points.values():
        xyz = M[:3, :3] @ np.asarray(p.xyz, float) + M[:3, 3]
        pts[k] = cm.Point3D(k, xyz, p.rgb, p.error, np.zeros((0, 2), np.uint32)); k += 1
    per[s] = len(S.points)
(dst / "images").mkdir(parents=True)
for im in J.images.values():
    os.link(src / "images" / im.name, dst / "images" / im.name)
cm.write_model(cm.Model(J.cameras, J.images, pts), dst / "sparse" / "0")
rep = {"train_images": len(J.images), "points": len(pts), "per_section": per}
(dst / "make_data.json").write_text(json.dumps(rep, indent=1), encoding="utf-8"); print(rep)
