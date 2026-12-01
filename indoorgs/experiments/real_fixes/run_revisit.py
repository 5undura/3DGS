"""재방문 합성 복도(scene_revisit.py)로 register(+diagnose)를 실제 단계 코드 그대로. COLMAP 대신 e2e_v4/colmap_shim.py.

  python run_revisit.py <장면> <작업> --venv <pycolmap venv> [--path path_rough.json] [--register '{"...": ...}']
                        [--hole 215 250] [--until diagnose]

--hole a b: 1차(pass1) 사진 목록에서 순번 #a~#b 를 뺌 = 1차가 그 구간을 못 놓은 상황 흉내
(복도 1: #300~349 50장 중 16장만 기준 자세). register.pass1_image_list 만 바꿈.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e2e_v4"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import run_e2e  # noqa: E402
from indoorgs.stages import register  # noqa: E402
from indoorgs.stages.base import run_all  # noqa: E402

# 재방문 장면 도면 (복도 그대로, 줄자 오차 흉내는 v4 와 같음)
PLAN = run_e2e.PLAN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("--venv", type=Path, required=True)
    ap.add_argument("--path", default="path_rough.json")
    ap.add_argument("--register", default="{}")
    ap.add_argument("--hole", type=int, nargs=2, default=None)
    ap.add_argument("--until", default="diagnose")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    reg = {"pass1_stride": 3, **json.loads(a.register)}
    pj = run_e2e.make(a.scene.resolve(), a.work.resolve(), a.venv.resolve(), True, a.seed, "sequential",
                      reg["pass1_stride"], "incremental", reg, a.path)
    if a.hole:
        lo, hi = a.hole
        orig = register.pass1_image_list

        def holed(names, stride):
            return [n for n in orig(names, stride) if not lo <= int(n.split("_")[1]) <= hi]
        register.pass1_image_list = holed
    t0 = time.time()
    ok = run_all(pj, until=a.until)
    print(f"run_all ok={ok} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
