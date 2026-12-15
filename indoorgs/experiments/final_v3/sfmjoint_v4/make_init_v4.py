"""4차 joint10b 방식 시작점: 구간마다 Brush 단독 학습 PLY (드라이브 3_학습결과/4차_Brush/<s>_Brush_기본.ply, 구간 COLMAP 좌표)
를 SfM 연결 + BA 의 구간 행렬 (result.json M_final, 기준 구간은 시작 배치 = 게이지) 로 건물 좌표에 옮겨 이어붙임.
5차 joint10b 는 이미 합쳐 둔 merge34 (손 배치) 를 D_s 로 옮겼지만, 4차는 합친 스플랫이 없어서 구간 PLY 를 바로 M_final 로 옮김 (결과는 같은 것:
SfM 배치 위의 구간별 단단한 스플랫). 위치 sRx+t, 회전 q_R*q, 스케일 +ln s, SH 회전 (plyio.transform; 4차는 회전이 커서 SH 도 돌림).
opacity logit <= 15 (5차 joint9 과 같음). 데이터: <train>/images, sparse 는 sfm_export 결과에 init.ply 만 더함.
  python make_init_v4.py <v4 work>/sfmlink <v4 work>/joint10b_v4/data
대조 (손 배치, 5차 joint9h 에 해당): 세 번째 인자 hand -> layout_v4 손 보정 행렬로 옮김 + <data>/sparse/0 도 손 배치 자세로 만듦
(이미지 이름·목록은 SfM 학습 폴더 <sfm_train> 과 같음, 점 = 구간 SfM 점을 손 행렬로 옮긴 것, 트랙 없음).
  python make_init_v4.py <v4 work>/sfmlink <v4 work>/joint9h_v4/data hand <v4 work>/joint10b_v4/data
"""
import os as _os, sys as _sys
V4 = _os.environ.get("INDOORGS_V4_ROOT") or _sys.exit("set INDOORGS_V4_ROOT to the v4_up work folder")   # was a lab-PC path
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from indoorgs import plyio

work, data = Path(sys.argv[1]), Path(sys.argv[2])
HAND = len(sys.argv) > 3 and sys.argv[3] == "hand"
PLY = Path(V4 + "/ply")
R = json.load(open(work / "result.json", encoding="utf-8"))
LV = json.load(open(V4 + "/proj/merged/layout.json", encoding="utf-8"))["sections"]
out = data / "init.ply"
if out.exists():
    raise SystemExit(f"{out} exists")
parts, rep = [], {}
for s in ["1", "2", "3", "4", "5", "6"]:
    if HAND:
        M = np.array(LV[s]["matrix_4x4"])
    else:
        M = np.array(R["sections"][s]["M_final"]) if s in R["sections"] else np.array(LV[s]["start_4x4"])
    p = plyio.read(PLY / f"{s}_Brush_기본.ply")
    q = plyio.transform(p, M)
    k = int((q.data["opacity"] > 15).sum())
    q.data["opacity"] = np.minimum(q.data["opacity"], 15)
    sc, Rm, t = plyio.similarity_parts(M)
    rep[s] = {"n": int(len(q.data)), "scale": round(float(sc), 5), "clamped": k, "ref": s not in R["sections"]}
    parts.append(q)
allp = plyio.concat(parts)
allp.comments = ["Exported from Brush", "Vertical axis: y", "SH degree: 2"]
plyio.write(out, allp)
rep["total"] = int(len(allp.data))
if HAND:
    import os
    from indoorgs.colmap import model as cm
    T = cm.read_model(Path(sys.argv[4]) / "sparse" / "0")
    want = {im.name for im in T.images.values()}
    (data / "images").mkdir(parents=True, exist_ok=True)
    cams, imgs, pts, k = {}, {}, {}, 1
    for s in ["1", "2", "3", "4", "5", "6"]:
        S = cm.read_model(Path(V4 + "/src") / s / "sparse" / "0")
        sc, Rm, t = plyio.similarity_parts(np.array(LV[s]["matrix_4x4"]))
        cid = len(cams) + 1
        c = list(S.cameras.values())[0]
        cams[cid] = cm.Camera(cid, c.model, c.width, c.height, np.asarray(c.params, float))
        for im in S.images.values():
            nm = f"{s}__{im.name}"
            if nm not in want:
                continue
            Rc = im.R @ Rm.T
            imgs[len(imgs) + 1] = cm.Image(len(imgs) + 1, plyio.mat_to_quat(Rc[None])[0], sc * np.asarray(im.t, float) - Rc @ t, cid, nm)
            os.link(Path(sys.argv[4]) / "images" / nm, data / "images" / nm)
        for p in S.points.values():
            pts[k] = cm.Point3D(k, sc * Rm @ np.asarray(p.xyz, float) + t, p.rgb, p.error, np.zeros((0, 2), np.uint32)); k += 1
    cm.write_model(cm.Model(cams, imgs, pts), data / "sparse" / "0")
    rep["hand_images"] = len(imgs); rep["hand_points"] = len(pts)
(HERE.parent / ("make_init_v4_hand.json" if HAND else "make_init_v4.json")).write_text(json.dumps(rep, indent=1), encoding="utf-8")
print(json.dumps(rep))
