"""실제 크기 자동 검증: 도면 축척이 k 배 틀린 합성 복도 v4 로 prior -> register -> diagnose -> walls 를 돌리고
merge 의 크기 고침(stages/merge.scale_correction)을 그대로 불러 최종 크기 오차를 잼. COLMAP 대신 e2e_v4/colmap_shim.py.

  python run.py <v4 장면 폴더> <출력 폴더> --venv <pycolmap venv> [--k 0.7 0.85 1.0 1.2 1.4] [--seed 0] [--eval-only]

도면(e2e_v4 의 줄자 오차 흉내 도면)과 동선(path_good.json)의 xy 를 원점 기준 k 배 (= 대피도 축척 추정이 k 배 틀림),
plan.json source.scale = {"source": "estimated", "rel_sigma": 0.4} (사진 도면 추정 흉내). camera_height 는 1.4 그대로
(장면 정답 카메라 높이 1.45 ± 0.07 흔들림 -> 가정과 3.5% 다름). 결과: <출력>/results.json, 표는 stdout.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "e2e_v4"))
from indoorgs import schemas  # noqa: E402
from indoorgs.colmap import model as cm, scale_cue  # noqa: E402
from indoorgs.stages.base import run_all  # noqa: E402
from indoorgs.stages.merge import plan_align_matrix, scale_correction  # noqa: E402
import run_e2e  # noqa: E402
import eval_e2e  # noqa: E402

PLAN_SIGMA = 0.4             # = space/plan_scale.MIN_SIGMA (사진 도면 추정 불확실 아래 한계)


def scaled_plan(k: float, source: str) -> dict:
    p = json.loads(json.dumps(run_e2e.PLAN))
    for r in p["rooms"]:
        b = r["box"]
        b["center"] = [v * k for v in b["center"]]
        b["size"] = [v * k for v in b["size"]]
    p["source"] = {"kind": "image", "scale": {"source": source, "rel_sigma": PLAN_SIGMA if source != "measured" else 0.02,
                                              "basis": "synthetic"}}
    return p


def scaled_path(path: dict, k: float) -> dict:
    q = json.loads(json.dumps(path))
    q["stroke"] = [[x * k, y * k] for x, y in q.get("stroke", [])]
    for a in q["anchors"]:
        if "point" in a:
            a["point"] = [v * k for v in a["point"]]
        if "s" in a:
            a["s"] = a["s"] * k
    return q


def make(scene: Path, work: Path, venv: Path, k: float, seed: int, source: str):
    pj = run_e2e.make(scene, work, venv, True, seed, "sequential", pass1_stride=3)
    schemas.write_json(work / "floorplan" / "plan.json", scaled_plan(k, source))
    path = json.loads((scene / "priors" / "path_good.json").read_text())
    schemas.write_json(work / "sections" / "v4" / "path.json", scaled_path(path, k))
    return pj


def evaluate(scene: Path, work: Path, k: float) -> dict:
    from indoorgs.project import Project
    pj = Project(work)
    (sec, paths), = pj.sections()
    g = schemas.read_json(scene / "gt_poses.json")
    gt = {f["image"]: (np.array(f["R_world_from_cam"]), np.array(f["center"])) for f in g["frames"]}
    pri = {f["image"]: np.array(f["xyz"]) for f in schemas.read_json(paths.priors)["frames"]}
    m = cm.read_model(paths.data_clean / "sparse" / "0")
    pm = eval_e2e.pose_metrics(m, gt, pri)
    reg = schemas.read_json(paths.colmap / "register.json")
    pl = schemas.read_json(pj.plan_json)              # 사전 불확실을 지금 PLAN_SIGMA 로 (처음 0.25 로 돌린 것도 같게 평가)
    if pl["source"].get("scale", {}).get("source") != "measured":
        pl["source"]["scale"]["rel_sigma"] = PLAN_SIGMA
        schemas.write_json(pj.plan_json, pl)
    M, why = plan_align_matrix(pj, paths)
    layout = {sec.name: {"matrix": M if M is not None else np.eye(4)}}
    rec = scale_correction(pj, [(sec, paths)], [sec.name], layout, print)
    sM = float(np.cbrt(np.linalg.det(layout[sec.name]["matrix"][:3, :3])))
    f = rec.get("factor", 1.0) if rec.get("applied") else 1.0
    s = pm["scale_vs_gt"]                    # 정답 = s x 모델
    before, after = sM / s, f * sM / s       # 최종 크기 / 실제 크기
    # 카메라 높이 가정 민감도 (정합은 z 와 무관: 같은 모델에서 h_assumed 만 바꿔 다시 계산)
    sens = {}
    cue = (reg.get("scale_cue") or {}).get("cue")
    if cue:
        for h in (1.3, 1.4, 1.5, 1.6):
            c = {"k": cue["h_model"] / h * sM, "rel_sigma": cue["rel_sigma"]}
            comb = scale_cue.combine(PLAN_SIGMA, [c])   # 정합은 z 에 안 묶임 -> 같은 모델로 계산
            sens[str(h)] = round(comb["factor"] * sM / s - 1, 4)
    floor_cue = reg.get("scale_cue") or {}
    return {"k": k, "registered": pm["registered"], "sim3_bad05": pm["sim3_bad05"], "sim3_bad1": pm["sim3_bad1"],
            "teleports": pm["teleports"], "plan_median_m": pm["plan_median_m"],
            "plan_align": {"used": M is not None, "why": why, "scale": sM},
            "cam_height_model": floor_cue.get("cam_height"), "room_height_model": floor_cue.get("room_height"),
            "z_shift_m": floor_cue.get("z_shift_m"),
            "factor": f, "prior_dropped": rec.get("prior_dropped"), "rel_sigma": rec.get("rel_sigma"),
            "size_err_before": round(before - 1, 4), "size_err_after": round(after - 1, 4),
            "h_assumed_sensitivity": sens, "diagnose_far": len(schemas.read_json(paths.diagnose).get("far_from_prior", [])),
            "message": rec.get("message")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--venv", type=Path, required=True)
    ap.add_argument("--k", type=float, nargs="+", default=[0.7, 0.85, 1.0, 1.2, 1.4])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", default="estimated")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--tag", default="", help="작업 폴더 이름 뒤에 붙임 (같은 k 를 새 코드로 다시)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res_f = a.out / "results.json"
    allres = json.loads(res_f.read_text()) if res_f.exists() else {}
    for k in a.k:
        tag = f"k{k:g}_{a.source}_s{a.seed}{a.tag}"
        work = a.out / tag
        if not a.eval_only:
            pj = make(a.scene.resolve(), work.resolve(), a.venv.resolve(), k, a.seed, a.source)
            t0 = time.time()
            ok = run_all(pj, until="walls")
            print(f"{tag}: run_all ok={ok} {time.time() - t0:.0f}s", flush=True)
        try:
            r = evaluate(a.scene.resolve(), work.resolve(), k)
        except Exception as e:  # noqa: BLE001
            r = {"k": k, "error": f"{type(e).__name__}: {e}"}
        allres[tag] = r
        res_f.write_text(json.dumps(allres, indent=1, ensure_ascii=False))
        print(tag, json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
