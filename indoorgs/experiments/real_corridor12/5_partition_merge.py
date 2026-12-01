"""최종 합치기: 학습 원본 splat.ply 두 개를 정리·채우기·방 밖 자르기 없이 합침.
배치는 3·4 에서 구한 변환을 쓰고, 각 스플랫은 '촬영하며 걸어 다닌 공간'이 더 가까운 구간 것만 남김
(같으면 복도 1). 원본은 읽기만.

  python 5_partition_merge.py

결과 (--out, 기본 <merge>/upload_raw2): corridor1.ply, corridor2.ply, building.ply, merge_raw.json

SPACE 는 위에서 본 벽 선에서 읽은 이 건물의 값 (건물 좌표 m, x0 x1 y0 y1). 이음부의 네모 구역은
복도 1 결과가 선명해 복도 1 에 넣음.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import paths
from indoorgs import plyio
from indoorgs.fillcore import align

SPACE = {"corridor1": [(4.0, 22.6, 13.87, 15.95),          # 긴 복도
                       (4.0, 7.4, 13.87, 17.3),            # 서쪽 끝
                       (22.6, 25.41, 13.87, 15.95)],       # 이음부 네모 구역
         "corridor2": [(22.75, 25.41, 15.95, 18.65),       # 북쪽 통로
                       (25.41, 35.3, 16.75, 18.65)]}       # 긴 복도
SRC = {"corridor1": paths.P_C1_NEW / "sections" / "corridor1" / "train" / "lichtfeld_default" / "splat.ply",
       "corridor2": paths.P_C2 / "sections" / "corridor2" / "train" / "lichtfeld_default" / "splat.ply"}
COMMENT = ["comment IndoorGS merged building (raw, partitioned 2)"]


def matrices(merge: Path) -> dict:
    """구간 모델 좌표 -> 건물 좌표 4x4."""
    layout = json.loads((merge / "merged" / "layout.json").read_text(encoding="utf-8"))
    c1 = json.loads((merge / "upload_final" / "align_c1.json").read_text(encoding="utf-8"))["model_to_building_4x4"]
    return {"corridor1": np.array(c1), "corridor2": np.array(layout["sections"]["corridor2"]["matrix_4x4"])}


def dist(X, boxes):
    """점에서 상자들(수평)까지의 가장 가까운 거리. 상자 안은 0."""
    d = np.full(len(X), np.inf)
    for x0, x1, y0, y1 in boxes:
        dx = np.maximum(np.maximum(x0 - X[:, 0], X[:, 0] - x1), 0)
        dy = np.maximum(np.maximum(y0 - X[:, 1], X[:, 1] - y1), 0)
        d = np.minimum(d, np.hypot(dx, dy))
    return d


def main(merge: Path, out: Path):
    if out.exists():
        raise SystemExit(f"{out} 가 이미 있음")
    mat = matrices(merge)
    out.mkdir(parents=True)
    rec = {"space_boxes": SPACE, "sections": {}}
    for n, other in (("corridor1", "corridor2"), ("corridor2", "corridor1")):
        X = align.apply(mat[n], plyio.read_xyz(SRC[n]))
        a, b = dist(X, SPACE[n]), dist(X, SPACE[other])
        keep = a <= b if n == "corridor1" else a < b
        plyio.merge_files(out / f"{n}.ply", [(SRC[n], mat[n])], comments=COMMENT, masks=[keep])
        rec["sections"][n] = {"source": str(SRC[n]), "matrix_4x4": mat[n].tolist(), "kept": int(keep.sum()),
                              "dropped": int((~keep).sum())}
        print(n, "남김", int(keep.sum()), "뺌", int((~keep).sum()))
    res = plyio.merge_files(out / "building.ply", [(out / "corridor1.ply", None), (out / "corridor2.ply", None)],
                            comments=COMMENT)
    rec["count"] = res["count"]
    (out / "merge_raw.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    for f in sorted(out.iterdir()):
        print(f.name, round(f.stat().st_size / 1e6), "MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merge", type=Path, default=paths.P_MERGE)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    main(a.merge, a.out or a.merge / "upload_raw2")
