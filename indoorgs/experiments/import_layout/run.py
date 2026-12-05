"""합성 확인: 예전 정합 가져오기 + layout_v4(y-down) 배치 + 찍은 방 힌트 + 이음부 사진 맞춤(가짜) -> 배치 오차.

python experiments/import_layout/run.py [작업 폴더]   (결과 표는 RESULTS.md 에 옮겨 적음)
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("synth", HERE / "synth.py")
synth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(synth)

from indoorgs import schemas  # noqa: E402
from indoorgs.colmap import seam_register  # noqa: E402
from indoorgs.project import Project  # noqa: E402
from indoorgs.stages.base import StageContext, run_all  # noqa: E402
from indoorgs.stages.merge import Merge  # noqa: E402

import numpy as np  # noqa: E402


def run_case(root: Path, seam: bool, seed: int) -> dict:
    models = synth.make_project(root, seed=seed, seam=seam)
    pr = Project(root)
    for rid in synth.ROOMS:                         # 복도는 이미 도면 좌표 data/ (영상 없음)
        assert run_all(pr, only_section=rid, until="register", echo=None), f"{rid} 가져오기 실패"
    orig = seam_register.align_pair
    seam_register.align_pair = synth.fake_align_pair(models)
    try:
        logs: list[str] = []
        res = Merge().run(StageContext(pr, None, None, logs.append))
    finally:
        seam_register.align_pair = orig
    assert res.ok, res.message
    lay = schemas.read_json(pr.layout_json)
    tp = lay.get("layout_input", {}).get("to_plan") or {}
    out = {"to_plan": {k: tp.get(k) for k in ("how", "n", "yaw_deg", "shift", "rms_m")}, "sections": {}}
    for rid in synth.ROOMS:
        e = lay["sections"][rid]
        out["sections"][rid] = {"source": e["source"],
                                **synth.placement_error(np.asarray(e["matrix_4x4"], float), rid, models)}
        if "room_hint" in e:
            out["sections"][rid]["room_hint"] = {k: e["room_hint"].get(k) for k in ("yaw_deg", "fit", "ambiguous", "scale")}
    return out


def main():
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="import_layout_"))
    rows = {}
    for clutter in (0.0, 0.3):
        synth.CLUTTER = clutter
        for seed in (0, 1, 2):
            for seam in (False, True):
                key = f"clutter{clutter}_seed{seed}_{'seam' if seam else 'coarse'}"
                rows[key] = run_case(base / key, seam, seed)
    # 표: 방마다 (시작 배치 오차 -> 이음부 뒤 오차)
    print("| 경우 | 방 | 배치 출처 | 시작 위치 오차 중앙(최대) m | 시작 회전 차 ° | 이음부 뒤 위치 m | 이음부 뒤 회전 ° |")
    print("|---|---|---|---|---|---|---|")
    for clutter in (0.0, 0.3):
        for seed in (0, 1, 2):
            a = rows[f"clutter{clutter}_seed{seed}_coarse"]
            b = rows[f"clutter{clutter}_seed{seed}_seam"]
            for rid in synth.ROOMS:
                x, y = a["sections"][rid], b["sections"][rid]
                print(f"| 물건 {clutter:.0%} seed {seed} | {rid} | {y['source']} | {x['pos_median_m']} ({x['pos_max_m']}) | "
                      f"{x['rot_deg']} | {y['pos_median_m']} | {y['rot_deg']} |")
    print(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
