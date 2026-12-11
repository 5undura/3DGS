"""단계 0: held-out 평가용 Brush 데이터 폴더 (eval_split.json 의 사진만).

Brush 는 '--eval-split-every N' (이름순 i%N==0 -> eval) 밖에 없어서, 사진마다 두 줄을 만듦:
  <구간>__<k:05d>a_<원래이름>  (eval, i%2==0)   +   <구간>__<k:05d>b_<원래이름>  (같은 사진, 학습 1스텝용 채움)
-> run 은 --eval-split-every 2. 렌더 이름 = a 줄 (eval_psnr 가 '__' 앞을 구간으로 읽음).
자세:
  --poses ref                : 구간 data_clean 모델 + <root>/merged/layout.json (merge16 = merge41 기준 배치)
  --poses <sparse/0 폴더>    : 건물 좌표 합친 모델 (이미지 이름 '<구간>__<원래이름>'), 예: SfM 연결 + BA 결과
이미지는 data_clean 에서 하드링크. 결과 폴더가 있으면 거부.
  python build_eval_data.py C:/3DGS/final_v3 eval_split.json C:/3DGS/final_v3/sfmjoint/eval_ref --poses ref
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from indoorgs import plyio  # noqa: E402
from indoorgs.colmap.model import read_model, write_model, Model, Camera, Image  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("split", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--poses", default="ref")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    S = json.loads(a.split.read_text(encoding="utf-8"))["sections"]
    poses = {}            # (sec, name) -> (R, t, Camera)
    if a.poses == "ref":
        L = json.load(open(a.root / "merged/layout.json", encoding="utf-8"))["sections"]
        for sec in S:
            m = read_model(a.root / "sections" / sec / "data_clean" / "sparse" / "0")
            sc, R, t = plyio.similarity_parts(np.array(L[sec]["matrix_4x4"], float))
            for im in m.images.values():
                Rc = im.R @ R.T
                poses[(sec, im.name)] = (Rc, sc * im.t - Rc @ t, m.cameras[im.camera_id])
    else:
        m = read_model(Path(a.poses))
        for im in m.images.values():
            sec, name = im.name.split("__", 1)
            poses[(sec, name)] = (im.R, im.t, m.cameras[im.camera_id])
    (a.out / "images").mkdir(parents=True)
    cams, ims, cmap, k, miss = {}, {}, {}, 0, []
    for sec in sorted(S):
        for name in S[sec]:
            if (sec, name) not in poses:
                miss.append(f"{sec}/{name}")
                continue
            R, t, c = poses[(sec, name)]
            key = (c.model, c.width, c.height, tuple(np.round(c.params, 6)))
            if key not in cmap:
                cmap[key] = len(cmap) + 1
                cams[cmap[key]] = Camera(cmap[key], c.model, c.width, c.height, c.params)
            src = a.root / "sections" / sec / "data_clean" / "images" / name
            for tag in ("a", "b"):
                nm = f"{sec}__{k:05d}{tag}_{name}"
                os.link(src, a.out / "images" / nm)
                ims[len(ims) + 1] = Image(len(ims) + 1, plyio.mat_to_quat(R[None])[0], t, cmap[key], nm)
            k += 1
    write_model(Model(cams, ims, {}), a.out / "sparse" / "0")
    rep = {"split": str(a.split), "poses": a.poses, "eval_images": k, "missing": miss}
    (a.out / "eval_data.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{k} eval images ({len(ims)} rows), missing {len(miss)} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
