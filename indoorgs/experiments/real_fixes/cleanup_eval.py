"""12-01: LichtFeld 결과에 cleanup(floaters) 을 쓰면 벽이 번진 까닭을 합성으로 확인. RESULTS_merge.md 2절. 1분 안.

  python experiments/real_fixes/cleanup_eval.py

merge_fixes_eval.py 의 복도 A 스플랫 (벽 = 앞 반투명 0.55 + 뒤 0.45 두 겹, 뒤 겹은 벽 뒤로 |N(0, 12 cm)|).
흰 벽이라 COLMAP 점은 게시판·바닥에만 (벽 점은 2%). cleanup.remove_floaters 를 도면(plan) 면 보호로 돌림
(정합 모델 = 도면 좌표, planes.json 없음 = 도면 면 그대로. 이번 복도 1 처럼).
- 도면 = 실제 벽: 뒤 겹 중 면 보호(air_wall 25 cm) 밖 것만 'air' 로 지워짐
- 도면이 실제와 4.9도 돌아 있음 (실제 복도 1 이 합치기에서 4.9도 돌아 있었음 = 정합 모델과 도면이 그만큼 어긋남):
  도면 면에서 25 cm 넘게 떨어진 실제 벽 스플랫이 'air' 로 지워짐
구멍 = 정리 전 덮인(α ≥ 0.5) 벽 5 cm 칸 중 α < 0.5 가 된 비율 (merge_fixes_eval.alpha_maps).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import merge_fixes_eval as m  # noqa: E402

from indoorgs import plyio, schemas, seams  # noqa: E402
from indoorgs.colmap import model as cm  # noqa: E402
from indoorgs.fillcore import align  # noqa: E402
from indoorgs.walls import cleanup  # noqa: E402


def to_ply(X, op):
    p = plyio.make(len(X), plyio.brush_names(0))
    for i, k in enumerate("xyz"):
        p.data[k] = X[:, i]
    p.data["opacity"] = np.log(op / (1 - op))
    for i in range(3):
        p.data[f"scale_{i}"] = np.log(0.02)
    p.data["rot_0"] = 1
    return p


def main():
    rng = np.random.default_rng(7)
    P, N, K = m.surfaces()
    X, op, sig, T, d = m.section_splats("A", P, N, K, rng)
    keep_front = len(T)
    sparse = np.r_[P[K == 3], P[K == 1][rng.random(int((K == 1).sum())) < 0.05], P[K == 0][rng.random(int((K == 0).sum())) < 0.02]]
    sparse = sparse + rng.normal(0, 0.01, sparse.shape)
    model = cm.Model({}, {}, {i: cm.Point3D(i, x, np.zeros(3, np.uint8), 0.5, np.zeros((0, 2), np.uint32))
                             for i, x in enumerate(sparse)})
    base = m.alpha_maps(X, op, P, N, K)
    cov = [k for k, v in base.items() if v >= 0.5]
    out = {}
    plan_rot = schemas.parse_plan({"version": 1, "rooms": [
        {"id": r.id, "floor": [list(p) for p in align.apply(seams.rot_z(4.9, (21.0, 1.0, 0.0)),
                                                            np.c_[np.asarray(r.floor), np.zeros(len(r.floor))])[:, :2]],
         "floor_z": 0, "ceiling_z": m.H} for r in m.PLAN.rooms]})
    for name, plan in (("도면 = 실제", m.PLAN), ("도면 4.9도 어긋남", plan_rot)):
        ply, info = cleanup.remove_floaters(to_ply(X, op), plan=plan, model=model, return_removed=False)
        Y = ply.xyz
        al = m.alpha_maps(Y, 1 / (1 + np.exp(-ply.data["opacity"].astype(float))), P, N, K)
        holes = float(np.mean([al.get(k, 0.0) < 0.5 for k in cov]))
        out[name] = {"removed": info["n_removed"], "removed_by": {k: v for k, v in info["removed_by"].items() if v},
                     "of": len(X), "wall_hole_pct": round(100 * holes, 2)}
        print(name, out[name])
    out["front_layer"] = keep_front
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "cleanup_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
