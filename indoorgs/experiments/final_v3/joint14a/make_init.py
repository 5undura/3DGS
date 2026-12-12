"""joint14a init: joint10 과 똑같은 SfM 점 시작에서 초기 불투명도만 올림.
Brush 에 초기 불투명도·크기 옵션이 없어서 (brush --help), Brush 자신이 SfM 점에서 만든 시작 스플랫을
1스텝 (모든 학습률 1e-12, 성장·정리 끔) 으로 내보낸 PLY (= Brush 기본 초기화 그대로) 를 받아 opacity 만 logit(0.5)=0 으로 바꿈.
위치·크기·색·회전은 Brush 기본값 그대로.
  python make_init.py <brush_step1_export.ply> C:/3DGS/final_v3/joint10/data C:/3DGS/final_v3/joint14a/data
"""
import json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from indoorgs import plyio

ex, src, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
TARGET = 0.0                                  # logit(0.5)
if dst.exists():
    raise SystemExit(f"{dst} exists")
H = plyio.read_header(ex)
with open(ex, "rb") as f:
    head = f.read(H.data_offset)
A = np.array(np.memmap(ex, dtype=H.dtype, mode="r", offset=H.data_offset, shape=(H.count,)))
op = A["opacity"].astype(np.float64)
sig = 1 / (1 + np.exp(-op))
sc = np.exp(np.stack([A[f"scale_{i}"] for i in range(3)], 1).astype(np.float64)).max(1)
rep = {"n": int(H.count), "brush_default_opacity_q10_50_90": np.round(np.quantile(sig, [.1, .5, .9]), 4).tolist(),
       "brush_default_maxscale_m_q10_50_90": np.round(np.quantile(sc, [.1, .5, .9]), 4).tolist(),
       "new_opacity_logit": TARGET}
A["opacity"] = np.float32(TARGET)
(dst / "images").mkdir(parents=True)
for f in (src / "images").iterdir():
    os.link(f, dst / "images" / f.name)
os.makedirs(dst / "sparse" / "0")
for f in (src / "sparse" / "0").iterdir():
    os.link(f, dst / "sparse" / "0" / f.name)
with open(dst / "init.ply", "wb") as f:
    f.write(head); A.tofile(f)
(HERE.parent / "make_init.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
print(json.dumps(rep))
