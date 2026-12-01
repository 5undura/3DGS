"""PC 확인용: 새 파이프라인 merge 결과(merged/layout.json, building.ply)를 팀원 손 보정 결과(upload_raw2)와 비교.
원본은 읽기만. experiments/real_corridor12 의 paths.py·4_align_corridor1.py(벽을 찾는 창) 를 씀.

  python experiments/real_fixes/compare_merge.py <새 merge 폴더> [팀원 merge 폴더, 기본 paths.P_MERGE]

새 merge 폴더 = experiments/real_corridor12/3_merge_two_projects.py --out <폴더> 로 지금 코드에서 다시 합친 것
(project.yaml 은 corridor_test 것을 복사하므로 cleanup: {enabled: auto} 인지 확인. true 면 정리한 PLY 를 씀).
출력: 구간별 (1) 팀원 배치와의 회전 차이(도)·이음부 위치 차이(m) (2) 남긴/뺀 개수 (3) 나누기 전 이음부 벽·바닥 위치 차이
(팀원 4_align 의 남쪽 벽·끝 벽·바닥 창, 팀원은 1 cm 안).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RC = HERE.parent / "real_corridor12"
sys.path.insert(0, str(RC))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import paths  # noqa: E402
from indoorgs import plyio, seams  # noqa: E402
from indoorgs.fillcore import align  # noqa: E402

spec = importlib.util.spec_from_file_location("a4", RC / "4_align_corridor1.py")
a4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a4)


def main(new: Path, old: Path):
    lay = json.loads((new / "merged" / "layout.json").read_text(encoding="utf-8"))
    ref = json.loads((old / "upload_raw2" / "merge_raw.json").read_text(encoding="utf-8"))
    print("새 notes:")
    for n in lay.get("notes", []):
        print("  ", n)
    piv = np.array([a4.PIVOT])
    for name, s in lay["sections"].items():
        r = ref["sections"].get(name)
        M = np.array(s["matrix_4x4"])
        print(f"\n{name}: source {s['source']}, 남김 {s['count']:,}", end="")
        if "split" in s:
            print(f" (뺌 {s['split'].get('dropped', 0):,})", end="")
        for k in ("level", "seam"):
            if k in s:
                print(f"\n  {k}: {json.dumps(s[k], ensure_ascii=False)}", end="")
        if r is None:
            print()
            continue
        R = np.array(r["matrix_4x4"])
        D = M @ np.linalg.inv(R)                       # 팀원 배치 -> 새 배치
        sc = float(np.cbrt(np.linalg.det(D[:3, :3])))
        yaw = float(np.degrees(np.arctan2(D[1, 0], D[0, 0])))
        tilt = float(np.degrees(np.arccos(np.clip(D[2, 2] / sc, -1, 1))))
        moved = float(np.linalg.norm(align.apply(D, piv) - piv))
        print(f"\n  팀원 대비: 수평 회전 {yaw:+.2f}도, 기울기 {tilt:.2f}도, 축척 {sc:.4f}, 이음부(PIVOT) 위치 {moved:.3f} m, "
              f"팀원 남김 {r['kept']:,} / 뺌 {r['dropped']:,}")
    # 이음부 벽 위치 (팀원 창): 나누기 전, 새 배치를 곱한 구간 PLY 의 불투명 스플랫 (팀원 4 와 같은 비교)
    parts = {name: align.apply(np.array(s["matrix_4x4"]), seams.read_cloud(s["ply"])) for name, s in lay["sections"].items()}
    if {"corridor1", "corridor2"} <= set(parts):
        c1, c2 = parts["corridor1"], parts["corridor2"]
        for lab, sp in (("남쪽 벽(y)", a4.SOUTH), ("끝 벽(x)", a4.END), ("바닥(z)", (2, 0, (22.5, 24.8), (-0.2, 0.2), (-0.2, 0.2)))):
            u, w = a4.peak(c1, *sp), a4.peak(c2, *sp)
            print(f"  {lab}: 복도1 {u[0]:.3f} ({u[1]}점)  복도2 {w[0]:.3f} ({w[1]}점)  차이 {abs(u[0] - w[0]):.3f} m")
        print("  (팀원 결과: 남쪽 벽·끝 벽·바닥 1 cm 안, 북쪽 모서리 약 10 cm)")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else paths.P_MERGE)
