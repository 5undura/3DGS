"""run_revisit.py 결과 평가: 두 방문 사이 어긋남(이중상 크기), 재방문 짝 에피폴라 오차, 정답 기준 틀린 사진, 접힘 판정.

  python eval_revisit.py <장면> <작업> [<작업> ...]  -> 표 + <작업>/eval_revisit.json

두 방문 어긋남: 정답에서 같은 자리(중심 0.5 m 안, 보는 방향 30° 안)인 1번째 방문(#1~#100)·3번째(#208~)짝마다
모델 전체를 정답에 Sim3 로 맞춘 뒤 |모델 (Cj - Ci) - 정답 (Cj - Ci)| (m). 이중상이면 이 값이 그 크기.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e2e_v4"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import eval_e2e as ev  # noqa: E402
from indoorgs import schemas  # noqa: E402
from indoorgs.colmap import model as cm, revisit  # noqa: E402


def visit_offset(m: cm.Model, gt: dict) -> dict:
    ims = {im.name: im for im in m.images.values() if im.name in gt}
    names = sorted(ims)
    C = np.array([ims[n].center for n in names])
    Cg = np.array([gt[n][1] for n in names])
    s, R, t = ev.robust_sim3(C, Cg)
    Ca = s * C @ R.T + t
    idx = {n: k for k, n in enumerate(names)}
    v1 = [n for n in names if int(n.split("_")[1]) <= 100]
    v3 = [n for n in names if int(n.split("_")[1]) >= 208]
    d = []
    for a in v1:
        for b in v3:
            ga, gb = gt[a], gt[b]
            if np.linalg.norm(ga[1] - gb[1]) > 0.5:
                continue
            fa, fb = ga[0][:, 2], gb[0][:, 2]
            if math.degrees(math.acos(np.clip(fa @ fb, -1, 1))) > 30:
                continue
            ia, ib = idx[a], idx[b]
            d.append(np.linalg.norm((Ca[ib] - Ca[ia]) - (gb[1] - ga[1])))
    d = np.array(d)
    return {"pairs": int(len(d)), "median_m": round(float(np.median(d)), 3) if len(d) else None,
            "p90_m": round(float(np.percentile(d, 90)), 3) if len(d) else None,
            "max_m": round(float(d.max()), 3) if len(d) else None}


def evaluate(scene: Path, work: Path) -> dict:
    g = schemas.read_json(scene / "gt_poses.json")
    gt = {f["image"]: (np.array(f["R_world_from_cam"]), np.array(f["center"])) for f in g["frames"]}
    col = work / "sections" / "v4" / "colmap"
    info = schemas.read_json(col / "register.json")
    pri = {f["image"]: f["xyz"] for f in schemas.read_json(col / "priors.json")["frames"]}
    rf = info.get("refine") or {}
    out = {"work": str(work), "pair_verify": {k: v for k, v in (info.get("pair_verify") or {}).items()
                                              if k != "settings"},
           "attempts": [{k: a.get(k) for k in ("seed", "folded", "why")} | {"fold": {k: (a.get("fold") or {}).get(k) for k in (
               "far_m", "far_frac", "far_1m", "n_priors", "resid_median_m", "teleports", "rot_frac", "rot_bad_raw",
               "segments")}} for a in info.get("pass2_attempts", [])],
           "refine": {k: rf.get(k) for k in ("applied", "pairs", "before", "after", "moved", "seconds", "rejected",
                                             "failed", "blocks_before", "blocks_after")} if rf else None}
    models = {"final": info["model"]}
    if rf.get("input") and rf.get("input") != info["model"]:
        models["before_refine"] = rf["input"]
    for k, rel in models.items():
        m = cm.read_model(col / rel)
        pm = ev.pose_metrics(m, gt, pri)
        pd = revisit.read_pairs(col / "db.db", next(iter(m.cameras.values())), min_gap=30)
        recs = revisit.assess(m, pd, 0.6)
        kinds = {}
        for r in recs:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        out[k] = {"model": rel, "registered": pm["registered"], "sim3_bad1": pm["sim3_bad1"],
                  "sim3_bad05": pm["sim3_bad05"], "teleports": pm["teleports"],
                  "visit_offset": visit_offset(m, gt), "revisit_epi": revisit.summarize(recs),
                  "revisit_blocks": revisit.blocks(recs, pd.names), "kinds": kinds}
    dj = work / "sections" / "v4" / "diagnose.json"
    if dj.exists():
        d = schemas.read_json(dj)
        out["diagnose"] = {"revisit": d.get("revisit"), "warnings": d.get("warnings"), "excluded": len(d.get("excluded", []))}
    schemas.write_json(work / "eval_revisit.json", out)
    return out


if __name__ == "__main__":
    scene = Path(sys.argv[1])
    for w in sys.argv[2:]:
        o = evaluate(scene, Path(w))
        print(json.dumps({k: o[k] for k in o if k not in ("attempts",)}, ensure_ascii=False, indent=1)[:6000])
        print("attempts:", json.dumps(o["attempts"], ensure_ascii=False)[:3000])
