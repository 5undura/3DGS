"""joint1/build_joint.py 의 일반판: 구간 영상 + COLMAP 자세를 건물 좌표로 옮긴 Brush 데이터 폴더를 만들되,
카메라를 고를 수 있음 (joint5 이후).

  --near-doors R   : 문 중심(merge 로그 doorways + merge_bounds.json)에서 수평 R m 안 카메라만 (joint5: 2.5)
  --door-rooms     : 위 문을 이 방들의 문으로만 (예: room3) - 교차 감독 실험용
  --sections       : 쓸 구간 (기본 layout 전부)
  --all-of         : 이 구간들은 문 거리와 상관없이 전부 넣음 (예: room3 + 문 근처 복도 프레임)
  --init           : init.ply 로 하드링크할 PLY (없으면 init.ply 안 만듦 = Brush 처음부터)

예 (joint5): python build_joint_subset.py C:/3DGS/final_v3 C:/3DGS/final_v3/joint5/data
      --init C:/3DGS/final_v3/merged_m34_skip/building.ply --near-doors 2.5
      --bounds C:/3DGS/final_v3/merge_bounds.json --log experiments/final_v3/merge34/merge34.log
이미지는 하드링크(<구간>__<이름>), 원본은 안 건드림. 결과 폴더가 이미 있으면 거부.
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
sys.path.insert(0, str(HERE.parents[2] / "merge_diag"))
from indoorgs import plyio  # noqa: E402
from indoorgs.colmap.model import read_model, write_model, Model, Camera, Image  # noqa: E402


def door_centers(bounds: Path, log: Path, rooms: set | None) -> np.ndarray:
    from door_floaters import read_doors
    from indoorgs.stages.merge import read_bounds
    rects = read_bounds(bounds)["rects"]
    out = []
    for d in read_doors(log):
        if rooms and d["room"] not in rooms:
            continue
        x0, x1, y0, y1 = rects[d["room"]]
        b = {"x0": x0, "x1": x1, "y0": y0, "y1": y1}[d["side"]]
        out.append((b, d["s"]) if d["side"] in ("x0", "x1") else (d["s"], b))
    return np.array(out, float).reshape(-1, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="final_v3 프로젝트 (merged/layout.json, sections/<s>/data_clean)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--layout", type=Path, default=None, help="기본 <root>/merged/layout.json")
    ap.add_argument("--sections", default="")
    ap.add_argument("--all-of", default="")
    ap.add_argument("--near-doors", type=float, default=0.0)
    ap.add_argument("--door-rooms", default="")
    ap.add_argument("--bounds", type=Path, default=None)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--init", type=Path, default=None)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists (new folder only)")
    L = json.load(open(a.layout or a.root / "merged/layout.json", encoding="utf-8"))["sections"]
    secs = [s for s in (a.sections.split(",") if a.sections else L) if s in L]
    allof = set(filter(None, a.all_of.split(",")))
    D = None
    if a.near_doors > 0:
        if a.bounds is None or a.log is None:
            raise SystemExit("--near-doors needs --bounds and --log")
        D = door_centers(a.bounds, a.log, set(filter(None, a.door_rooms.split(","))) or None)
        print(f"{len(D)} doors, radius {a.near_doors} m")
    (a.out / "images").mkdir(parents=True)
    cams, ims, cid, iid, rep = {}, {}, 0, 0, {}
    for n in secs:
        src = a.root / "sections" / n / "data_clean"
        m = read_model(src / "sparse" / "0")
        sc, R, t = plyio.similarity_parts(np.array(L[n]["matrix_4x4"]))
        cmap, kept = {}, 0
        for im in m.images.values():
            Rc = im.R @ R.T
            tc = sc * im.t - Rc @ t
            C = -Rc.T @ tc                                   # camera centre, building coords
            if D is not None and n not in allof and len(D):
                if np.min(np.hypot(D[:, 0] - C[0], D[:, 1] - C[1])) > a.near_doors:
                    continue
            c = m.cameras[im.camera_id]
            if c.id not in cmap:
                cid += 1
                cmap[c.id] = cid
                cams[cid] = Camera(cid, c.model, c.width, c.height, c.params)
            iid += 1
            name = f"{n}__{im.name}"
            os.link(src / "images" / im.name, a.out / "images" / name)
            ims[iid] = Image(iid, plyio.mat_to_quat(Rc[None])[0], tc, cmap[c.id], name)
            kept += 1
        rep[n] = {"images": len(m.images), "kept": kept, "scale": round(sc, 4)}
        print(n, kept, "/", len(m.images), "images, scale", round(sc, 4))
    write_model(Model(cams, ims, {}), a.out / "sparse" / "0")
    if a.init is not None:
        os.link(a.init, a.out / "init.ply")
    (a.out / "subset.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "sections": rep,
                                                   "total": len(ims)}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("total", len(ims), "images ->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
