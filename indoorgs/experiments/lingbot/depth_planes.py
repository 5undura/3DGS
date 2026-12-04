"""이미 정합한 구간에 LingBot 깊이로 바닥·천장 재기 (N2 를 register 다시 안 돌리고, PC 계획 B6). 12-05.

  python experiments/lingbot/depth_planes.py --project <프로젝트 사본> --section corridor1 \
      --lingbot <--no-depth 없이 돌린 LingBot 출력 폴더> --out <새 폴더> [--stride 4] [--write-project]

- 모델: register.json 의 model (colmap/<model>, undistort 전 모델 = 왜곡 계수 있음). --model 로 바꿀 수 있음
- 바깥 자세: --lingbot 폴더 (자세는 닮음 변환 축척 비교용, 깊이는 이 폴더 npz). 사진 이름이 모델과 같아야 함
- 출력 --out (새 폴더): depth_planes.json, depth_points.npz, summary.txt
- --write-project: 프로젝트 colmap/ 에 depth_planes.json·depth_points.npz 도 씀 (이미 있으면 거부. walls.depth_seed 가 읽음).
  register.json 은 안 바꿈 (register 를 lingbot_depth 로 다시 돌리면 거기 들어감)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from indoorgs import depth_cues as dc  # noqa: E402
from indoorgs import schemas  # noqa: E402
from indoorgs.colmap import external_poses as xp  # noqa: E402
from indoorgs.colmap import model as cmodel  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--section", required=True)
    ap.add_argument("--lingbot", type=Path, required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--conf-q", type=float, default=0.5)
    ap.add_argument("--px-step", type=int, default=4)
    ap.add_argument("--max-dist", type=float, default=8.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--write-project", action="store_true")
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"--out 은 새 폴더로: {a.out}")
    sec = a.project / "sections" / a.section
    col = sec / "colmap"
    info = schemas.read_json(col / "register.json") if (col / "register.json").exists() else {}
    mdir = a.model or (col / info["model"] if info.get("model") else None)
    if mdir is None or not mdir.exists():
        raise SystemExit(f"모델이 없음: {mdir} (--model 로 지정)")
    if a.write_project and any((col / f).exists() for f in (dc.DEPTH_PLANES, dc.DEPTH_POINTS)):
        raise SystemExit(f"{col} 에 이미 {dc.DEPTH_PLANES}/{dc.DEPTH_POINTS} 가 있음 (덮어쓰지 않음)")
    frames = sec / "frames"
    ep = xp.read_external(a.lingbot, frames_dir=frames if frames.is_dir() else None)
    ds = xp.read_lingbot_depth(a.lingbot, stride=a.stride, frames_dir=frames if frames.is_dir() else None)
    plan = None
    pj = a.project / "floorplan" / "plan.json"
    if pj.exists() and info.get("aligned"):
        plan = schemas.load_plan(pj)
    cfg = dc.DepthCfg(conf_q=a.conf_q, px_step=a.px_step, max_dist=a.max_dist)
    rec, dp = dc.section_depth_cues(cmodel.read_model(mdir), ds, ep=ep, frames_dir=frames if frames.is_dir() else None,
                                    cfg=cfg, plan=plan)
    rec["model"] = str(mdir)
    cmp_ = dc.scale_cue_compare(rec, info.get("scale_cue"))
    if cmp_:
        rec["vs_scale_cue"] = cmp_
    a.out.mkdir(parents=True, exist_ok=True)
    schemas.write_json(a.out / dc.DEPTH_PLANES, rec)
    dc.save_points(a.out / dc.DEPTH_POINTS, dp, {"model": str(mdir), "stride": a.stride})
    lines = [f"구간 {a.section}: 깊이 {rec['frames']}장, 점 {rec['points']:,}개 ({rec['seconds']} 초)",
             f"축척: {rec['scale'].get('message')}",
             f"바닥 z {rec.get('floor_z_model')}, 천장 z {rec.get('ceiling_z_model')}, 천장 높이 {rec.get('ceiling_height_model')}, "
             f"카메라 높이 {rec.get('camera_height_model')} (모델 단위)"]
    for rid, g in (rec.get("rooms") or {}).items():
        lines.append(f"  방 {rid}: 바닥 {g.get('floor_z')}, 천장 {g.get('ceiling_z')}, 높이 {g.get('ceiling_height')}, "
                     f"카메라 {g.get('camera_height')}")
    if cmp_:
        lines.append(f"SfM 바닥 봉우리(scale_cue)와: {json.dumps(cmp_, ensure_ascii=False)}")
    (a.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if a.write_project:
        shutil.copy2(a.out / dc.DEPTH_PLANES, col / dc.DEPTH_PLANES)
        shutil.copy2(a.out / dc.DEPTH_POINTS, col / dc.DEPTH_POINTS)
        print(f"-> {col} 에도 씀")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
