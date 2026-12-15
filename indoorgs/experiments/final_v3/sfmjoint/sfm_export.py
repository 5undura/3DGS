"""sfm_link 결과 (full/ba2) -> 건물 좌표 모델 + Brush 학습 폴더 (held-out 뺀 것).

게이지: 복도 이미지를 기준 배치(merged/layout.json) 복도 자세에 sim3 로 맞춰 모든 자세·점에 적용
(그래서 문·방 경계 등 건물 좌표 도구를 그대로 씀).
  <out_model>/sparse/0 : 모든 이미지 (held-out 포함) -> build_eval_data --poses 용
  <train>/images, <train>/sparse/0 : held-out (eval_split.json) 뺀 이미지, 점은 그대로 (트랙에서 뺀 이미지 제거)
이미지는 data_clean 에서 하드링크. 폴더가 있으면 거부.
  python sfm_export.py <project>/sfmjoint/step2 <project>/sfmjoint/step2/building <project>/joint10/data
"""
from __future__ import annotations
import os as _os, sys as _sys
PROJ = _os.environ.get("INDOORGS_PROJECT") or _sys.exit("set INDOORGS_PROJECT to the final_v3 project folder")   # was a lab-PC path

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
sys.path.insert(0, str(HERE.parent))
from indoorgs import plyio  # noqa: E402
from indoorgs.colmap import model as cm  # noqa: E402
from sfm_link import centers, fit_sim3  # noqa: E402

PROJECT = Path(PROJ)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path)
    ap.add_argument("out_model", type=Path)
    ap.add_argument("train", type=Path)
    ap.add_argument("--ref", default="corridor12")
    ap.add_argument("--split", type=Path, default=HERE.parent / "eval_split.json")
    ap.add_argument("--project", type=Path, default=PROJECT, help="sections/<s>/data_clean + merged/layout.json 가 있는 폴더 (4차: <v4 work>/proj)")
    a = ap.parse_args()
    P = a.project
    for p in (a.out_model, a.train):
        if p.exists():
            raise SystemExit(f"{p} exists")
    J = cm.read_model(a.work / "full" / "ba2")
    L = json.load(open(P / "merged/layout.json", encoding="utf-8"))["sections"]
    Cr = centers(cm.read_model(P / "sections" / a.ref / "data_clean" / "sparse" / "0"), np.array(L[a.ref]["matrix_4x4"]))
    Cj = {im.name: (im.R, -im.R.T @ np.asarray(im.t, float)) for im in J.images.values()}
    nm = [n for n in Cj if n.startswith(a.ref + "__")]
    G, g = fit_sim3(np.array([Cj[n][0] for n in nm]), np.array([Cj[n][1] for n in nm]),
                    np.array([Cr[n.split("__", 1)[1]][0] for n in nm]), np.array([Cr[n.split("__", 1)[1]][1] for n in nm]),
                    rot_tol=1.0, pos_tol=0.05)
    print("gauge", g)
    s, R, t = plyio.similarity_parts(G)
    for im in J.images.values():
        Rn = im.R @ R.T
        im.q = plyio.mat_to_quat(Rn[None])[0]
        im.t = s * np.asarray(im.t, float) - Rn @ t
    for p in J.points.values():
        p.xyz = s * R @ np.asarray(p.xyz, float) + t
    cm.write_model(J, a.out_model / "sparse" / "0")
    S = json.loads(a.split.read_text(encoding="utf-8"))["sections"]
    held = {f"{sec}__{n}" for sec, names in S.items() for n in names}
    keep = {i for i, im in J.images.items() if im.name not in held}
    (a.train / "images").mkdir(parents=True)
    imgs = {}
    for i in keep:
        im = J.images[i]
        sec, n = im.name.split("__", 1)
        os.link(P / "sections" / sec / "data_clean" / "images" / n, a.train / "images" / im.name)
        imgs[i] = im
    pts = {}
    for pid, p in J.points.items():
        tr = np.asarray(p.track)
        tr = tr[np.isin(tr[:, 0], list(keep))] if len(tr) else tr
        if len(tr) >= 2:
            p.track = tr
            pts[pid] = p
    for im in imgs.values():           # 지운 점을 가리키는 2D 점은 -1
        pid = np.asarray(im.pid, np.int64)
        if len(pid):
            im.pid = np.array([x if x in pts else -1 for x in pid], np.int64)
    cm.write_model(cm.Model(J.cameras, imgs, pts), a.train / "sparse" / "0")
    rep = {"gauge": g, "images_all": len(J.images), "train_images": len(imgs), "held_out": len(J.images) - len(imgs),
           "points": len(pts), "work": str(a.work)}
    (a.train / "sfm_export.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
