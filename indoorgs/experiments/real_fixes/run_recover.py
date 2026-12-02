"""앞뒤 프레임 재정합 (register.recover_neighbors) + 진단 위치 경고만 (diagnose.exclude_by_position false) 확인.
run_revisit.py 로 정합을 끝낸 작업 폴더 사본에서 register 의 정합은 건너뛰고 (mapper.done) 재정합·undistort·diagnose 만 다시.

  python run_recover.py <장면> <정합 끝난 작업> <새 작업> [--old] [--inject SEED] [--route-shift a b m]
  (pycolmap 은 작업 폴더의 colmap 래퍼가 venv 로 부름. 이 스크립트는 시스템 python 으로)

--old          예전 동작: recover_neighbors false + exclude_by_position true (비교 기준). 아니면 새 기본 (재정합 켬, auto)
--inject SEED  맞는 모델에 망가짐을 넣음 (register.json model 을 sparse_inj/0 로): 정합 안 된 사진 (짧은 빈 구간 6곳 1~6장 +
               긴 빈 구간 1곳 15장), 순간이동 6장 (수평 1.5~3 m), 회전 튐 4장 (요 30°). 3D 점은 그대로
--route-shift a b m  정합 뒤 priors.json 의 순번 #a~#b 동선을 옆(y)으로 m 옮기고 diagnose 만 다시 = 대충 그린 동선이
               그 구간에서 크게 틀림 (사진은 맞음)
결과: <새 작업>/recover_eval.json + 한 줄 요약. 정답 = <장면>/gt_poses.json (모델 전체를 정답에 Sim3 로 맞춘 뒤 거리).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e2e_v4"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import eval_e2e as ev  # noqa: E402
from indoorgs import schemas  # noqa: E402
from indoorgs.colmap import model as cm, pair_verify  # noqa: E402
from indoorgs.project import Project  # noqa: E402
from indoorgs.stages.base import run_all  # noqa: E402

SEC = "v4"


def _rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def inject(m: cm.Model, seed: int) -> tuple[cm.Model, dict]:
    rng = np.random.default_rng(seed)
    ims = sorted(m.images.values(), key=lambda im: im.name)
    n = len(ims)
    used = np.zeros(n, bool)
    used[:5] = used[-5:] = True

    def take(k):
        for _ in range(1000):
            a = int(rng.integers(5, n - 5 - k))
            if not used[max(0, a - 3):a + k + 3].any():
                used[a:a + k] = True
                return list(range(a, a + k))
        raise RuntimeError("자리 없음")

    gaps = [take(15)] + [take(int(rng.integers(1, 7))) for _ in range(6)]
    tele = [take(1)[0] for _ in range(6)]
    rot = [take(1)[0] for _ in range(4)]
    drop = {ims[i].name for g in gaps for i in g}
    new = {}
    for k, im in enumerate(ims):          # 뺄 사진도 일단 넣고 remove_images 로 (3D 점 트랙에서도 빠지게)
        q, t = im.q, im.t
        if k in tele:
            d = rng.uniform(1.5, 3.0)
            a = rng.uniform(0, 2 * math.pi)
            t = t - im.R @ np.array([d * math.cos(a), d * math.sin(a), 0.0])
        if k in rot:
            R2 = im.R @ _rz(30.0).T            # world_from_cam 을 z 로 30° (요)
            q = pair_verify.rot2qvec(R2)
            t = -R2 @ im.center
        new[im.id] = cm.Image(im.id, q, t, im.camera_id, im.name, im.xy, im.pid.copy())
    by = {im.id: im for im in new.values()}
    frames = None
    if m.frames is not None:
        frames = []
        for fr in m.frames:
            im = by.get(fr.data[0][2]) if fr.data else None
            if im is None:
                frames.append(fr)
                continue
            frames.append(cm.Frame(fr.id, fr.rig_id, tuple(map(float, (*im.q, *im.t))), list(fr.data)))
    out, _ = cm.remove_images(cm.Model(m.cameras, new, m.points, frames, m.rigs_bytes), drop)
    return out, {"unregistered": sorted(drop), "gaps": [len(g) for g in gaps],
                 "teleported": [ims[i].name for i in tele], "rotated": [ims[i].name for i in rot]}


def gt_errors(m: cm.Model, gt: dict) -> dict[str, tuple[float, float]]:
    """정답에 Sim3 로 맞춘 뒤 사진별 (위치 오차 m, 회전 오차 도)."""
    ims = sorted((im for im in m.images.values() if im.name in gt), key=lambda im: im.name)
    C = np.array([im.center for im in ims])
    Cg = np.array([gt[im.name][1] for im in ims])
    s, R, t = ev.robust_sim3(C, Cg)
    out = {}
    Rm = [im.R.T for im in ims]
    D = ev.mean_rotation(np.einsum("nij,nkj->nik", np.array(Rm), np.array([gt[im.name][0] for im in ims])))
    for im, c, Rw in zip(ims, C, Rm):
        e = float(np.linalg.norm(s * R @ c + t - gt[im.name][1]))
        Rg = gt[im.name][0]
        r = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace((D @ Rg).T @ Rw) - 1) / 2))))
        out[im.name] = (e, r)
    return out


def summary(m: cm.Model, gt: dict, pri: dict) -> dict:
    pm = ev.pose_metrics(m, gt, pri)
    er = gt_errors(m, gt)
    return {"images": len(m.images), "bad05": sum(e > 0.5 for e, _ in er.values()),
            "bad1": sum(e > 1.0 for e, _ in er.values()), "rot_bad5": sum(r > 5 for _, r in er.values()),
            "teleports": pm["teleports"], "median_m": round(float(np.median([e for e, _ in er.values()])), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("src", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("--old", action="store_true")
    ap.add_argument("--inject", type=int, default=None)
    ap.add_argument("--route-shift", type=float, nargs=3, default=None)
    a = ap.parse_args()
    if a.work.exists():
        raise SystemExit(f"이미 있음: {a.work}")
    shutil.copytree(a.src, a.work, symlinks=True)
    sec = a.work / "sections" / SEC
    col = sec / "colmap"
    for nm in ("data", "data_clean", "diagnose.json"):
        if (sec / nm).exists():
            (sec / nm).rename(sec / f"{nm}_src")
    info = schemas.read_json(col / "register.json")
    inj = None
    if a.inject is not None:
        m = cm.read_model(col / info["model"])
        bad, inj = inject(m, a.inject)
        cm.write_model(bad, col / "sparse_inj" / "0")
        info["model"] = "sparse_inj/0"
        if info.get("refine"):                  # 보정 기록은 두되 (보정은 다시 안 함) 입력 모델만 바꿈
            info["refine"]["applied_model_replaced"] = True
        schemas.write_json(col / "register.json", info)
    y = json.loads((a.work / "project.yaml").read_text())
    y.setdefault("register", {})["recover_neighbors"] = not a.old
    y.setdefault("diagnose", {})["exclude_by_position"] = True if a.old else "auto"   # 새 기본 auto
    (a.work / "project.yaml").write_text(json.dumps(y, indent=1))
    g = schemas.read_json(a.scene / "gt_poses.json")
    gt = {f["image"]: (np.array(f["R_world_from_cam"]), np.array(f["center"])) for f in g["frames"]}
    pri = {f["image"]: f["xyz"] for f in schemas.read_json(col / "priors.json")["frames"]}
    before = summary(cm.read_model(col / info["model"]), gt, pri)
    t0 = time.time()
    ok = run_all(Project(a.work), until="diagnose", rerun="diagnose", echo=None)
    secs = time.time() - t0
    if a.route_shift:        # 정합이 끝난 뒤 동선만 틀리게 (register 는 다시 안 돎: data 있음) -> diagnose 만 다시
        lo, hi, dm = a.route_shift
        pj = schemas.read_json(col / "priors.json")
        for f in pj["frames"]:
            if lo <= int(f["image"].split("_")[1]) <= hi:
                f["xyz"][1] += dm
        schemas.write_json(col / "priors.json", pj)
        ok = run_all(Project(a.work), until="diagnose", rerun="diagnose", echo=None) and ok
    info2 = schemas.read_json(col / "register.json")
    final = cm.read_model(col / info2["model"])
    clean = cm.read_model(sec / "data_clean" / "sparse" / "0")
    dj = schemas.read_json(sec / "diagnose.json")
    rv = info2.get("recover") or {}
    er = gt_errors(final, gt)
    rec_names = set()
    if rv.get("applied"):
        base_names = {im.name for im in cm.read_model(col / rv["input"]).images.values()}
        rec_names = {n for n in (im.name for im in final.images.values()) if n not in base_names}
        if inj:
            rec_names |= set(inj["teleported"] + inj["rotated"]) & {im.name for im in final.images.values()}
    rec_err = sorted(er[n][0] for n in rec_names if n in er)
    out = {"work": str(a.work), "old": a.old, "inject": inj, "route_shift": a.route_shift, "ok": ok,
           "seconds_total": round(secs, 1), "frames": len(gt),
           "before": before, "after_register": summary(final, gt, pri), "used_for_training": summary(clean, gt, pri),
           "recover": {k: rv.get(k) for k in ("applied", "unregistered", "suspects", "bad_pose", "suspect_ok",
                                              "predicted", "recovered", "recovered_unregistered", "recovered_bad",
                                              "removed_bad", "rejected", "seconds", "moved_good", "rounds", "pairs",
                                              "recovered_where", "rejected_where", "skipped")} if rv else None,
           "recovered_gt_err_m": {"n": len(rec_err), "median": round(float(np.median(rec_err)), 4) if rec_err else None,
                                  "max": round(float(max(rec_err)), 4) if rec_err else None,
                                  "over_0_3": sum(e > 0.3 for e in rec_err)},
           "diagnose": {"registered": dj.get("registered"), "excluded": len(dj.get("excluded", [])),
                        "excluded_by": dj.get("excluded_by"), "position_warnings": dj.get("position_warnings"),
                        "far_from_prior": len(dj.get("far_from_prior") or []),
                        "outside_space": len(dj.get("outside_space") or []),
                        "excluded_truly_ok": sum(1 for n in dj.get("excluded", []) if n in er and er[n][0] < 0.3)}}
    (a.work / "recover_eval.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("before", "after_register", "used_for_training", "recovered_gt_err_m",
                                          "diagnose")}, ensure_ascii=False))
    print("recover:", json.dumps(out["recover"], ensure_ascii=False)[:1500])
    print(f"ok={ok} {secs:.0f}s", flush=True)


if __name__ == "__main__":
    main()
