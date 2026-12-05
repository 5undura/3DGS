"""복도 1·2 같이 학습용 묶음 만들기 (PLAN_FIX_ALL 1번 C1 -> J1).

예 (실습실 PC A, 원본은 읽기만, 결과는 새 폴더):
  python experiments/joint/build_joint.py ^
    --layout C:/3DGS/merge_v6/merged/layout.json ^
    --part c1:corridor1:C:/3DGS/merge_v3/sections/corridor1/data_clean ^
    --part c2:corridor2:C:/3DGS/merge_v3/sections/corridor2/data_clean ^
    --out C:/3DGS/joint_c12_src/data
--part 접두어:구간이름:data폴더 (images + sparse/0, PINHOLE). 구간 행렬은 layout.json sections[구간].matrix_4x4.
그 다음 새 프로젝트에 sections: [{name: corridor12, import_model: "C:/3DGS/joint_c12_src/data"}] 로 학습.
--dry-run 이면 사진 복사 없이 모델·joint.json 만 (디스크 확인용).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from indoorgs.colmap import joint  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", required=True, type=Path)
    ap.add_argument("--part", action="append", required=True, help="접두어:구간이름:data폴더")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    mats = joint.read_layout_matrices(a.layout)
    parts = []
    for spec in a.part:
        bits = spec.split(":", 2)
        if len(bits) != 3:
            ap.error(f"--part {spec!r}: 접두어:구간이름:data폴더")
        pre, sec, data = bits
        if sec not in mats:
            ap.error(f"layout.json 에 구간 {sec!r} 없음 (있는 것: {sorted(mats)})")
        parts.append((pre, Path(data), mats[sec]))
    if not a.dry_run:
        need = sum(f.stat().st_size for _, d, _ in parts for f in (d / "images").rglob("*") if f.is_file())
        free = shutil.disk_usage(a.out.parent if a.out.parent.exists() else Path(a.out.anchor or ".")).free
        print(f"사진 복사 약 {need / 1e9:.1f} GB, 남은 공간 {free / 1e9:.1f} GB")
        if need * 1.1 > free:
            print("공간 부족: 멈춤 (지우지 말고 사용자에게 물어볼 것)")
            return 2
    joint.join_models(parts, a.out, log=print, copy_images=not a.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
