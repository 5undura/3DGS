"""도면 벽 기준 닮음 변환(walls/plan_align.py) 평가: e2e_v4 작업 폴더(합성 v4)의 data_clean 모델로
지금 코드의 walls 맞추기 -> plan_align -> 정답(gt_planes.json, gt_poses.json)과 도면 좌표 오차를 변환 전·후로.

  python eval_plan_align.py <v4 장면 폴더(gt_*.json)> <작업 폴더> [<작업 폴더> ...]

정답 면 오차 = 맞춘 면 가운데의 정답 면까지 부호 거리 (+ = 방 안쪽, cm). 카메라 = 도면 좌표 카메라 중심 - 정답 (중앙값).
도면 자체가 줄자 오차를 흉내 내 틀려 있음 (e2e_v4 RESULTS: 옆 벽 5 cm·끝 벽 10/20 cm 바깥, 천장 10 cm 낮게).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from indoorgs import schemas  # noqa: E402
from indoorgs.colmap import model as cm  # noqa: E402
from indoorgs.walls import planes as wp, refine, plan_align as pa  # noqa: E402


def main(scene: Path, works: list[Path]):
    gtp = {p["name"]: (np.array(p["n"], float), float(p["d"])) for p in schemas.read_json(scene / "gt_planes.json")["planes"]}
    gt = {f["image"]: np.array(f["center"], float) for f in schemas.read_json(scene / "gt_poses.json")["frames"]}
    for work in works:
        sec = work / "sections" / "v4"
        src = sec / "data_clean" if (sec / "data_clean" / "sparse" / "0").exists() else sec / "data"
        m = cm.read_model(src / "sparse" / "0")
        ims = list(m.images.values())
        C = np.array([im.center for im in ims])
        xyz = np.array([p.xyz for p in m.points.values()])
        w = np.array([len(p.track) for p in m.points.values()], float)
        plan = schemas.load_plan(work / "floorplan" / "plan.json")
        planes = wp.planes_from_plan(plan, wp.rooms_for_cameras(plan, C))
        fitted, info = refine.refine_planes(planes, xyz, weights=w, centers=C, scale_search=True)   # stages/walls 기본
        r = pa.fit_plan_align(planes, fitted, info, centers=C)
        M = np.array(r["matrix_4x4"])
        print(f"\n## {work.name} ({src.name}, 사진 {len(ims)})\n")
        print(r["message"])
        print(f"apply={r['apply']}, 쓴 면 {r['planes_used']}, 뺀 면 {r['dropped']}, 쌍 {r['pairs']}, "
              f"바닥·천장 기울기 {r['tilt_before_deg']} -> {r['tilt_after_deg']} 도")
        print("\n| 면 | 정답 | source | 정답 오차 cm 전 | 후 | 기울기° 전 | 후 |")
        print("|---|---|---|---|---|---|---|")
        eb, ea = [], []
        for q, i in zip(fitted, info):
            q2 = pa.apply_to_plane(M, q)
            best = max(gtp, key=lambda k: float(gtp[k][0] @ q.n))
            n, d = gtp[best]
            c1, c2 = pa._center(q), pa._center(q2)
            e1, e2 = 100 * float(n @ c1 - d), 100 * float(n @ c2 - d)
            a1 = math.degrees(math.acos(min(1.0, float(n @ q.n))))
            a2 = math.degrees(math.acos(min(1.0, float(n @ q2.n))))
            if i.get("source") in pa.SOURCES:
                eb.append(e1)
                ea.append(e2)
            print(f"| {q.id} | {best} | {i.get('source')} | {e1:+.1f} | {e2:+.1f} | {a1:.2f} | {a2:.2f} |")
        eb, ea = np.abs(eb), np.abs(ea)
        print(f"\n맞춘 면 |정답 오차| 평균 {eb.mean():.1f} -> {ea.mean():.1f} cm, 최대 {eb.max():.1f} -> {ea.max():.1f} cm")
        Cg = np.array([gt[im.name] for im in ims])
        C2 = C @ M[:3, :3].T + M[:3, 3]
        d1, d2 = np.linalg.norm(C - Cg, axis=1), np.linalg.norm(C2 - Cg, axis=1)
        print(f"카메라 도면 오차 중앙 {np.median(d1):.3f} -> {np.median(d2):.3f} m, >0.5 m {int((d1 > .5).sum())} -> "
              f"{int((d2 > .5).sum())}, 축별 평균 (x,y,z) {np.round((C - Cg).mean(0), 3)} -> {np.round((C2 - Cg).mean(0), 3)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), [Path(a).resolve() for a in sys.argv[2:]])
