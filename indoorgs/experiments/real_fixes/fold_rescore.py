"""접힘 판정 다시 매기기 (COLMAP 안 돌림): 이미 있는 2차 결과 모델들을 good(손으로 그린) / rough(대충 그린) 동선에 맞춰
예전 판정(고정 1 m·회전 그대로)과 새 판정(동선 오차에 맞춘 far_m·조각 요 빼기)을 비교. 정답 = 정답 자세에 Sim3 로 맞춘 뒤
1 m 넘게 틀린 사진 수 (e2e_v4/eval_e2e.pose_metrics sim3_bad1).

  python fold_rescore.py <scratchpad> <out.json>

rough 동선에서의 1차 기준 자세는 실제로 rough 로 1차를 다시 돌린 것이 아니라, 있는 1차 모델(good 동선으로 정합)을
rough 제약에 다시 맞춘 것 (load_reference 가 조각마다 수평·제약 맞춤을 다시 함). 그래서 rough 의 회전 비교는 근사.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e2e_v4"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import eval_e2e as ev  # noqa: E402
from indoorgs import pathing, schemas  # noqa: E402
from indoorgs.colmap import fold, model as cm, pair_verify as pv  # noqa: E402
from indoorgs.stages.register import best_model  # noqa: E402

V4_STROKE = [[1.0, -0.1], [12.0, -0.5], [22.5, -0.1], [23.0, 0.2], [22.5, 0.5], [12.0, 0.2], [1.0, 0.5]]
V4_ANCH = [(0.0, 0), (11.0, 1), (26.0, 3), (52.0, 6)]          # (t, 선의 점 번호)


def v4_rough() -> dict:
    """v4 동선을 대충 그린 것: 선이 옆으로 0.35~0.45 m, x 축척 5%, 가운데 고정점 시간 ±1 초 (scene_revisit.rough_path 와 같은 방식)."""
    st = [[1.0 + (x - 1.0) * 1.05, y + (0.45 if k % 2 else -0.35)] for k, (x, y) in enumerate(V4_STROKE)]
    an = [{"t": t + (1.0 if k == 1 else -1.0 if k == 2 else 0.0), "point": st[i]} for k, (t, i) in enumerate(V4_ANCH)]
    return {"version": 1, "camera_height": 1.4, "sigma_xy": 0.5, "sigma_z": 0.3, "stroke": st, "anchors": an}


def runs(S: Path):
    """(이름, 모델 폴더, 프로젝트, 장면, pass1_stride)."""
    v4, dense = S / "prior_matching" / "v4", S / "dense" / "v4d"
    projects = {"e2e_speed/s1": 1, "e2e_speed/s3": 3, "e2e_speed/s5": 5}
    projects.update({f"dense/runs/{n}": 3 for n in ("n_def", "n_strata", "n_spatialF", "n_strataF", "d_spatial",
                                                    "d_strataF", "n_ppm")})
    out = []
    for rel, st in projects.items():
        w = S / rel
        col = w / "sections" / "v4" / "colmap"
        scene = dense if "/d_" in rel else v4
        for sp in sorted(col.glob("sparse*")):
            if sp.name.startswith("sparse_aligned") or sp.name == "sparse_pass1":
                continue
            out.append((f"{rel}:{sp.name}", sp, w, scene, st))
    for f in sorted(S.glob("**/sweep/*/res.json")):
        r = json.loads(f.read_text())
        w = Path(r["work"])
        rel = str(w.relative_to(S))
        st = projects.get(rel, 3)
        scene = dense if "/d_" in rel else v4
        out.append((str(f.parent.relative_to(S)), f.parent / "sparse", w, scene, st))
    return out


def main(S: Path, out: Path):
    res = []
    rough_cache = {}
    for name, sp, w, scene, stride in runs(S):
        b, n = best_model(sp)
        if b is None:
            continue
        col = w / "sections" / "v4" / "colmap"
        g = schemas.read_json(scene / "gt_poses.json")
        gt = {f["image"]: (np.array(f["R_world_from_cam"]), np.array(f["center"])) for f in g["frames"]}
        names = sorted(gt)
        if scene not in rough_cache:
            pri, _ = pathing.build_priors(schemas.parse_path(v4_rough()), names, 30.0)
            d = [np.linalg.norm(np.array(f["xyz"][:2]) - gt[f["image"]][1][:2]) for f in pri["frames"]]
            rough_cache[scene] = (pri, float(np.median(d)), float(np.percentile(d, 90)))
        good = schemas.read_json(col / "priors.json")
        model = cm.read_model(b)
        row = {"run": name, "images": n}
        for kind, pri in (("good", good), ("rough", rough_cache[scene][0])):
            new, ast = pv.align_model_to_priors(model, pri, level=True)
            if kind == "good":
                m = ev.pose_metrics(new, gt, {f["image"]: f["xyz"] for f in pri["frames"]})
                row["gt_bad1"] = m["sim3_bad1"]
            try:
                ref = pv.load_reference(col / "sparse_pass1", pri, max_far_m=1.5, level=True,
                                        **({"order": names, "interp_max_gap": 2 * stride} if stride > 1 else {}))
            except Exception:  # noqa: BLE001
                ref = None
            mo = fold.fold_metrics(new, ast, ref.poses if ref else None)
            why_o = fold.judge(mo, 0.2, 1.0, 5, 0.2)
            mn = fold.fold_metrics(new, ast, ref.poses if ref else None, priors=pri, ref_group=ref.group if ref else None)
            why_n = fold.judge(mn, 0.2, 1.0, 5, 0.2)
            row[kind] = {"old": {"folded": bool(why_o), "why": why_o, "far_1m_frac": mo.get("far_frac"),
                                 "rot_frac": mo.get("rot_frac"), "resid": mo.get("resid_median_m"),
                                 "teleports": mo.get("teleports")},
                         "new": {"folded": bool(why_n), "why": why_n, "far_m": mn.get("far_m"),
                                 "far_frac": mn.get("far_frac"), "rot_frac": mn.get("rot_frac"),
                                 "resid": mn.get("resid_median_m"), "where": fold.where(mn)}}
        res.append(row)
        print(name, row["gt_bad1"], {k: (row[k]["old"]["folded"], row[k]["new"]["folded"]) for k in ("good", "rough")},
              flush=True)
    schemas.write_json(out, {"rough_route_error_m": {str(k): v[1:] for k, v in rough_cache.items()}, "runs": res})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
