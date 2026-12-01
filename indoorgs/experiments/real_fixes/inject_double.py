"""맞게 정합된 프로젝트(run_revisit.py 결과) 사본에 이중상을 일부러 넣고 diagnose 재방문 검사 -> 재방문 보정(보정만) -> 다시 검사.

  python inject_double.py <run_revisit 작업 폴더> <새 작업 폴더> [--shift 0.10 0.06 0.12] [--from 208]

register.json model 의 카메라 중 순번 #from 이상(3번째 방문)을 shift (m) 만큼 옮긴 모델 colmap/sparse_shift/0 을 만들고
register.json model 을 그것으로 바꿈 (3D 점은 그대로 — 보정의 point_triangulator 가 clear_points 로 다시 만듦).
1) refine_revisits false 로 data 만들고 diagnose (이중상 경고가 떠야 함)  2) true 로 바꾸고 data 를 옆으로 -> register 는 보정만 -> diagnose.
복도 1 실제 이중상(15~20 cm)을 흉내. 정합 자체가 이중상을 만든 것이 아니라 넣은 것이라는 점에 주의.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from indoorgs import schemas  # noqa: E402
from indoorgs.colmap import model as cm  # noqa: E402
from indoorgs.project import Project  # noqa: E402
from indoorgs.stages.base import run_all  # noqa: E402


def set_refine(work: Path, on: bool):
    y = json.loads((work / "project.yaml").read_text())
    y["register"]["refine_revisits"] = on
    (work / "project.yaml").write_text(json.dumps(y, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("--shift", type=float, nargs=3, default=[0.10, 0.06, 0.12])
    ap.add_argument("--from", dest="start", type=int, default=208)
    a = ap.parse_args()
    shutil.copytree(a.src, a.work, symlinks=True)
    col = a.work / "sections" / "v4" / "colmap"
    for nm in ("refine.done", "db_refine.db"):
        (col / nm).unlink(missing_ok=True)
    for nm in ("refine", "sparse_refined"):
        if (col / nm).exists():
            shutil.rmtree(col / nm)
    info = schemas.read_json(col / "register.json")
    base = (info.get("refine") or {}).get("input") or info["model"]
    info.pop("refine", None)
    m = cm.read_model(col / base)
    sh = np.array(a.shift)
    ims = dict(m.images)
    n = 0
    for iid, im in ims.items():
        if int(im.name.split("_")[1]) >= a.start:
            ims[iid] = cm.Image(im.id, im.q, im.t - im.R @ sh, im.camera_id, im.name, im.xy, im.pid)
            n += 1
    frames = None
    if m.frames is not None:                       # frames.bin 자세도 같이 (COLMAP 4.x 는 이것을 씀)
        by_id = {im.id: im for im in ims.values()}
        frames = []
        for fr in m.frames:
            im = by_id.get(fr.data[0][2]) if fr.data else None
            if im is not None:
                fr = cm.Frame(fr.id, fr.rig_id, tuple(map(float, (*im.q, *im.t))), list(fr.data))
            frames.append(fr)
    cm.write_model(cm.Model(m.cameras, ims, m.points, frames, m.rigs_bytes), col / "sparse_shift" / "0")
    info["model"] = "sparse_shift/0"
    schemas.write_json(col / "register.json", info)
    print(f"#{a.start} 이상 {n}장을 {np.linalg.norm(sh):.3f} m 옮김", flush=True)
    for step, on in (("off", False), ("on", True)):
        set_refine(a.work, on)
        d = a.work / "sections" / "v4" / "data"
        if d.exists():
            d.rename(d.with_name(f"data_{step}_before"))
        t0 = time.time()
        ok = run_all(Project(a.work), until="diagnose", rerun="diagnose")
        dj = schemas.read_json(a.work / "sections" / "v4" / "diagnose.json")
        shutil.copy2(a.work / "sections" / "v4" / "diagnose.json", a.work / f"diagnose_{step}.json")
        rv = dj.get("revisit") or {}
        print(f"[{step}] ok={ok} {time.time() - t0:.0f}s revisit warn={rv.get('warn')} median={rv.get('median_px')} "
              f"blocks={rv.get('blocks')}", flush=True)


if __name__ == "__main__":
    main()
