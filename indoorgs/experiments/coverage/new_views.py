"""덮임 지도 + 추가 사진의 새 덮임 (N3, 12-05). 정합 없이 "사진을 더 넣을 가치" 판단, 학습 전 구멍 예상 자리.

  python experiments/coverage/new_views.py --project <프로젝트 사본> --section corridor1 --out <새 폴더> \
      [--extra-lingbot <2,499장 LingBot 출력 폴더>] [--planes walls|plan|depth] [--cell 0.25] [--k 3] [--base-stride 1]

- base 카메라: 구간 data_clean/sparse/0 (없으면 data/sparse/0, --model 로 지정 가능). --base-stride n 이면 n 장마다만 (적은 사진 흉내)
- 면: walls = walls/planes.json 의 맞춘 면 (기본, 없으면 plan), plan = plan.json 에서 카메라가 든 방 면,
  depth = colmap/depth_planes.json 바닥·천장 (벽 없음, register.lingbot_depth 결과)
- --extra-lingbot: LingBot 출력 (자세만 씀). 모델과 공통 사진으로 닮음 변환 -> 모델에 없는 사진 = extra.
  사진 이름이 base 와 같은 번호 체계여야 공통 사진이 생김 (같은 영상에서 뽑은 프레임: f_<순번>_<원본 번호>.
  2,499장 추출은 순번이 달라 이름이 다름 -> --match-by-source 로 원본 프레임 번호(_<6자리>)로 맞춤)
- 출력 (--out 새 폴더, 프로젝트는 안 바꿈): coverage.json, topdown.png, topdown_ceiling.png, elevation.png,
  holes_walls.png, holes_floor.png
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from indoorgs import coverage as cv  # noqa: E402
from indoorgs import schemas  # noqa: E402
from indoorgs.colmap import external_poses as xp  # noqa: E402
from indoorgs.colmap import model as cmodel  # noqa: E402
from indoorgs.walls import planes as wp  # noqa: E402


def source_no(name: str) -> str | None:
    m = re.match(r"^f_\d+_(\d+)\.", name)
    return m.group(1) if m else None


def load_planes(how: str, sec_root: Path, project: Path | None, cams_C: np.ndarray) -> tuple[list, str]:
    pj = sec_root / "walls" / "planes.json"
    if how == "walls" and pj.exists():
        d = schemas.read_json(pj)
        fit = {f["id"]: f.get("source") for f in d.get("fit", [])}
        pl = [wp.plane_from_json(q) for q in d["planes"]]
        return pl, f"walls/planes.json ({sum(1 for p in pl if fit.get(p.id) in ('fit', 'infer', 'fit_scaled'))} 맞춤 / {len(pl)})"
    if how == "depth":
        f = sec_root / "colmap" / "depth_planes.json"
        rec = schemas.read_json(f)
        return cv.planes_from_depth(rec, cams_C[:, :2]), str(f)
    if project is None or not (project / "floorplan" / "plan.json").exists():
        raise SystemExit("면이 없음: walls/planes.json·plan.json 둘 다 없음 (--planes depth 를 써 볼 것)")
    plan = schemas.load_plan(project / "floorplan" / "plan.json")
    rooms = wp.rooms_for_cameras(plan, cams_C)
    return wp.planes_from_plan(plan, rooms), f"plan.json 방 {rooms}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path)
    ap.add_argument("--section")
    ap.add_argument("--model", type=Path, help="COLMAP 모델 폴더 (없으면 구간 data_clean/sparse/0 또는 data/sparse/0)")
    ap.add_argument("--extra-lingbot", type=Path)
    ap.add_argument("--match-by-source", action="store_true", help="extra 사진 이름을 원본 프레임 번호로 base 와 맞춤")
    ap.add_argument("--planes", choices=("walls", "plan", "depth"), default="walls")
    ap.add_argument("--cell", type=float, default=0.25)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max-dist", type=float, default=8.0)
    ap.add_argument("--base-stride", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"--out 은 새 폴더로: {a.out}")
    sec_root = a.project / "sections" / a.section if a.project and a.section else None
    mdir = a.model
    if mdir is None:
        if sec_root is None:
            raise SystemExit("--model 또는 --project·--section 이 필요")
        for c in (sec_root / "data_clean" / "sparse" / "0", sec_root / "data" / "sparse" / "0"):
            if (c / "images.bin").exists() or (c / "images.txt").exists():
                mdir = c
                break
    if mdir is None:
        raise SystemExit("COLMAP 모델을 못 찾음")
    m = cmodel.read_model(mdir)
    base = cv.cameras_from_model(m)
    if a.base_stride > 1:
        base = base.subset(range(0, len(base), a.base_stride))
    planes, psrc = load_planes(a.planes, sec_root or mdir.parent, a.project, base.C)
    cfg = cv.CovCfg(cell=a.cell, k_holes=a.k, max_dist=a.max_dist)
    extra, ast = None, None
    if a.extra_lingbot:
        ep = xp.read_external(a.extra_lingbot, allow_incomplete=True)
        if a.match_by_source:                     # 이름을 base 이름으로 바꿈 (같은 원본 프레임)
            src = {source_no(n): n for n in (im.name for im in m.images.values())}
            ren = {}
            for n in list(ep.c2w):
                s = source_no(n)
                ren[n] = src.get(s, f"x_{n}")
            ep.c2w = {ren[n]: T for n, T in ep.c2w.items()}
            ep.names = [ren[n] for n in ep.names]
        have = set(base.names) if a.base_stride == 1 else {im.name for im in m.images.values()}
        ext_all, ast = cv.cameras_from_external(ep, m)
        keep = [i for i, n in enumerate(ext_all.names) if n not in have]
        extra = ext_all.subset(keep)
    res = cv.run(planes, base, extra, cfg, a.out, title=f"{a.section or mdir}")
    res.update({"model": str(mdir), "planes_source": psrc, "base_stride": a.base_stride, "align": ast})
    (a.out / "coverage.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    b = res["base"]
    print(f"base {len(base)}장: 본 면적 {b['seen'] * 100:.1f}%, 구멍 예상(< {a.k}장) {b['holes'] * 100:.1f}%, "
          f"칸당 시점 수 중앙 {b['views_median']:.0f}")
    if extra is not None:
        g = res["gain"]
        print(f"extra {len(extra)}장 더하면: 처음 보임 {g['new_seen'] * 100:.2f}%, 새 각도 {g['new_angle'] * 100:.2f}%, "
              f"구멍 메움 {g['holes_fixed'] * 100:.2f}% (면적 비율)")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
