"""joint10b init: joint9 init.ply (merge34 스플랫, merge16 배치, Brush 머리, 구간 순서 corridor12/room3..6) 를
구간마다 D_s = M_sfm_s @ inv(M_ref_s) 로 옮겨 SfM 배치 (sfmjoint/step2 result.json M_final) 에 맞춤. 복도는 게이지라 D = I.
위치 sR x + t, 회전 q_R*q, 스케일 + ln s, opacity logit <= 15 (joint9 과 같음). SH 회전은 무시 (방 회전 차이 < 0.8°).
데이터: joint10/data 이미지·sparse 하드링크 + 이 init.ply.
  python make_init.py <project>/joint10/data <project>/joint10b/data
"""
import os as _os, sys as _sys
PROJ = _os.environ.get("INDOORGS_PROJECT") or _sys.exit("set INDOORGS_PROJECT to the final_v3 project folder")   # was a lab-PC path
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from indoorgs import plyio

P = Path(PROJ)
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    raise SystemExit(f"{dst} exists")
INIT = P / "joint9/data/init.ply"
H = plyio.read_header(INIT)
with open(INIT, "rb") as f:
    head = f.read(H.data_offset)
A = np.array(np.memmap(INIT, dtype=H.dtype, mode="r", offset=H.data_offset, shape=(H.count,)))
L = json.load(open(P / "merged/layout.json", encoding="utf-8"))["sections"]
R = json.load(open(P / "sfmjoint/step2/result.json"))["rooms"]
off, rep = 0, {}
for s in ["corridor12", "room3", "room4", "room5", "room6"]:
    n = plyio.read_header(P / "merged_m34_skip/parts" / f"{s}.ply").count
    blk = slice(off, off + n); off += n
    if s not in R:
        rep[s] = {"n": n, "D": "identity"}; continue
    D = np.array(R[s]["M_final"]) @ np.linalg.inv(np.array(L[s]["matrix_4x4"]))
    sc, Rm, t = plyio.similarity_parts(D)
    xyz = np.stack([A["x"][blk], A["y"][blk], A["z"][blk]], 1).astype(np.float64)
    xyz = sc * xyz @ Rm.T + t
    A["x"][blk], A["y"][blk], A["z"][blk] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    q = np.stack([A[f"rot_{i}"][blk] for i in range(4)], 1).astype(np.float64)
    qn = plyio.quat_mul(np.broadcast_to(plyio.mat_to_quat(Rm[None])[0], q.shape), q)
    for i in range(4):
        A[f"rot_{i}"][blk] = qn[:, i]
    for i in range(3):
        A[f"scale_{i}"][blk] += np.float32(np.log(sc))
    yaw = float(np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0])))
    rep[s] = {"n": n, "scale": round(float(sc), 5), "yaw_deg": round(yaw, 3), "t": np.round(t, 4).tolist()}
assert off == H.count
k = int((A["opacity"] > 15).sum()); A["opacity"] = np.minimum(A["opacity"], 15)
(dst / "images").mkdir(parents=True)
for f in (src / "images").iterdir():
    os.link(f, dst / "images" / f.name)
(dst / "sparse").mkdir()
os.makedirs(dst / "sparse" / "0")
for f in (src / "sparse" / "0").iterdir():
    os.link(f, dst / "sparse" / "0" / f.name)
with open(dst / "init.ply", "wb") as f:
    f.write(head); A.tofile(f)
rep["clamped_opacity"] = k
(dst / "make_init.json").write_text(json.dumps(rep, indent=1), encoding="utf-8"); print(json.dumps(rep))
