"""바깥 자세 고치기 + 진단 '갔다 온 구간' 합성 확인 (RESULTS_fix.md). COLMAP 대신 e2e_v4/colmap_shim.py (pycolmap 4.2.1 venv).

  python run_fix.py base  <장면> <작업>   --venv V --priors-from A0   특징점 + sequential 만 (db.db, 다른 실행이 복사해 씀)
  python run_fix.py ext   <장면> <작업>   --venv V --base B [--inject] [--old] [--seed S]
        바깥 자세 = 정답을 닮음 변환 + 흔들림(위치 2 cm, 회전 0.5°) + 천천히 흐름 -> register.mode external 로 diagnose 까지.
        --inject: #101~#105 5장 1.4 m·요 40° (복도 1 #612~618 흉내) + 사진 10% (#181~) 를 그 구간 첫 사진 둘레로 요 90° (복도 2 흉내)
        --old: register.external_clean false (예전)
        --drift: 마무리(BA) 뒤 #141~#149 9장을 옆으로 0.39~1.3 m·요 10~35° 부드럽게 흐르게 (바깥 자세는 맞음 = 복도 1 #612 처럼
                 LingBot·정답은 맞는데 external 최종만 틀림. 걸음마다는 0.5 m·12° 아래라 튐·갔다 온 구간 검사로는 안 보임)
        --no-guard: register.external_guard false.  --long MODE: external_clean_long.  --clean-db: external_clean_db true (1차)
  python run_fix.py diag  <장면> <정합 끝난 작업> <새 작업> [--no-recover]
        맞는 모델에 5장 1.4 m·40° 구간을 넣고 (register 의 정합은 건너뜀) 재정합·diagnose 만 다시 = 구간이 정합을 빠져나갔을 때
  python run_fix.py fp    <작업들 ...> --gt <장면들 ...> [--out J]  '갔다 온 구간' 이 건 사진을 정답으로 판정 (맞는 사진을 걸면 잘못)
결과: <작업>/fix_eval.json + 한 줄 요약. 정답 = <장면>/gt_poses.json (모델 전체를 정답에 Sim3 로 맞춘 뒤 사진별 오차).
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
sys.path.insert(0, str(HERE.parents[0] / "e2e_v4"))
sys.path.insert(0, str(HERE.parents[0] / "real_fixes"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import run_e2e  # noqa: E402
from run_recover import gt_errors  # noqa: E402
from indoorgs import schemas  # noqa: E402
from indoorgs.colmap import excursion as xc, model as cm, pair_verify  # noqa: E402
from indoorgs.project import Project  # noqa: E402
from indoorgs.stages.base import run_all  # noqa: E402

SEC = "v4"
EXC = (101, 105, 1.4, 40.0)        # 순번 a~b, 옆으로 m, 요 도
DRIFT = (141, [0.3, 0.65, 1, 1, 1, 1, 1, 0.65, 0.3], 1.3, 35.0)   # 시작 순번, 비율, 옆으로 m, 요 도
BLOCK = (181, 0.10, 90.0)          # 시작 순번, 사진 비율, 요 도


def _rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def load_gt(scene: Path):
    g = schemas.read_json(scene / "gt_poses.json")
    fr = sorted(g["frames"], key=lambda f: f["image"])
    return g, {f["image"]: (np.array(f["R_world_from_cam"], float), np.array(f["center"], float)) for f in fr}


def seq(n: str) -> int:
    return int(n.split("_")[1])


def make_external(gt: dict, inject: bool, seed: int) -> tuple[dict, dict]:
    """정답 -> 바깥 자세 (LingBot 흉내: 다른 좌표·축척, 흔들림, 흐름). 돌려줌 ({이름: (R_wc, C)} 정답 좌표 기준 망가뜨린 것, 기록)."""
    rng = np.random.default_rng(seed)
    names = sorted(gt)
    out, info = {}, {"inject": inject}
    drift = np.cumsum(rng.normal(0, 0.004, (len(names), 3)), 0)
    drift[:, 2] *= 0.2
    for k, n in enumerate(names):
        R, C = gt[n]
        w = rng.normal(0, math.radians(0.5), 3)
        import cv2
        dR, _ = cv2.Rodrigues(w)
        out[n] = (dR @ R, C + rng.normal(0, 0.02, 3) + drift[k])
    if inject:
        a, b, dm, yaw = EXC
        exc = [n for n in names if a <= seq(n) <= b]
        for n in exc:
            R, C = out[n]
            out[n] = (_rz(yaw) @ R, C + np.array([dm / math.sqrt(2), dm / math.sqrt(2), 0.0]))
        s0, frac, yb = BLOCK
        blk = [n for n in names if seq(n) >= s0][:int(frac * len(names))]
        piv = out[blk[0]][1].copy()
        for n in blk:
            R, C = out[n]
            out[n] = (_rz(yb) @ R, piv + _rz(yb) @ (C - piv))
        info.update(excursion=exc, block=[blk[0], blk[-1], len(blk)])
    return out, info


def write_poses(E: dict, K: list, wh: list, path: Path, s=0.37, ang=0.8, t=(2.0, -1.0, 0.5)):
    """바깥 좌표로 (축척·회전·이동 제멋대로) poses.json."""
    A = _rz(math.degrees(ang)) @ np.array([[1, 0, 0], [0, math.cos(0.3), -math.sin(0.3)], [0, math.sin(0.3), math.cos(0.3)]])
    fr = []
    for n in sorted(E):
        R, C = E[n]
        T = np.eye(4)
        T[:3, :3] = A @ R
        T[:3, 3] = s * A @ C + np.asarray(t)
        fr.append({"image": n, "c2w": T.tolist(), "K": K})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "source": "synthetic", "frames": fr, "image_wh": wh}))


def summary(m: cm.Model, gt: dict, watch: dict[str, list[str]] | None = None) -> dict:
    er = gt_errors(m, gt)
    out = {"images": len(m.images), "bad05": sum(e > 0.5 for e, _ in er.values()),
           "rot_bad5": sum(r > 5 for _, r in er.values()),
           "median_m": round(float(np.median([e for e, _ in er.values()])), 4),
           "max_m": round(float(max(e for e, _ in er.values())), 3)}
    for key, names in (watch or {}).items():
        v = [er[n] for n in names if n in er]
        out[key] = {"registered": len(v), "of": len(names),
                    "pos_max_m": round(max(e for e, _ in v), 3) if v else None,
                    "rot_max_deg": round(max(r for _, r in v), 1) if v else None,
                    "bad": sum(e > 0.3 or r > 5 for e, r in v)}
    return out


def copy_priors(src_work: Path, work: Path):
    """동선 -> priors.json 은 정합 끝난 작업(예: rf/A0)에서 가져옴 (지금 prior 단계는 45° 꺾인 곳 시간이 없으면 실패)."""
    for nm in ("priors.json", "priors_warnings.json"):
        f = src_work / "sections" / SEC / "colmap" / nm
        if f.exists():
            (work / "sections" / SEC / "colmap").mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, work / "sections" / SEC / "colmap" / nm)


def cmd_base(a):
    run_e2e.make(a.scene.resolve(), a.work.resolve(), a.venv.resolve(), False, 0, "sequential", 1, "incremental",
                 {"mode": "external", "external_poses": "ext/poses.json"}, "path_rough.json")
    copy_priors(a.priors_from, a.work)
    g, gt = load_gt(a.scene)
    E, _ = make_external(gt, False, 0)
    write_poses(E, g["K"], g["size"], a.work / "ext" / "poses.json")
    from indoorgs.stages import register as reg
    orig = reg.Register._map_external
    reg.Register._map_external = lambda *x, **k: reg.StageResult(False, "base: 매칭까지만")
    run_all(Project(a.work), until="register", echo=None)
    reg.Register._map_external = orig
    print("base 끝:", (a.work / "sections" / SEC / "colmap" / "matching.done").exists())


def drift_model(m: cm.Model) -> tuple[cm.Model, list[str]]:
    """DRIFT: 걷는 방향의 옆으로 + 요 (월드 z 둘레). 3D 점은 그대로 (BA 가 약하게 묶인 조각을 흘려 보낸 결과 흉내)."""
    s0, prof, dm, yaw = DRIFT
    ims = sorted(m.images.values(), key=lambda i: i.name)
    idx = {seq(im.name): k for k, im in enumerate(ims)}
    new, names = dict(m.images), []
    for j, w in enumerate(prof):
        k = idx.get(s0 + j)
        if k is None:
            continue
        im = ims[k]
        d = ims[min(k + 3, len(ims) - 1)].center - ims[max(k - 3, 0)].center
        d[2] = 0
        lat = np.cross([0, 0, 1.0], d / max(np.linalg.norm(d), 1e-9))
        Rw = _rz(w * yaw) @ im.R.T
        C = im.center + w * dm * lat
        Rcw = Rw.T
        new[im.id] = cm.Image(im.id, pair_verify.rot2qvec(Rcw), -Rcw @ C, im.camera_id, im.name, im.xy, im.pid.copy())
        names.append(im.name)
    frames = None
    if m.frames is not None:
        frames = []
        for fr in m.frames:
            im = new.get(fr.data[0][2]) if fr.data else None
            frames.append(fr if im is None else cm.Frame(fr.id, fr.rig_id, tuple(map(float, (*im.q, *im.t))), list(fr.data)))
    return cm.Model(m.cameras, new, m.points, frames, m.rigs_bytes), names


def patch_drift():
    from indoorgs.stages import register as reg
    orig = reg.Register._tri_finish

    def wrapped(self, ctx, *x, **k):
        r = orig(self, ctx, *x, **k)
        if isinstance(r, dict):
            d = ctx.paths.sparse / "0"
            m, names = drift_model(cm.read_model(d))
            cm.write_model(m, d)
            ctx.log(f"[run_fix] 마무리 뒤 흐름 넣음: {names[0]} ~ {names[-1]} ({len(names)}장)")
        return r
    reg.Register._tri_finish = wrapped


def cmd_ext(a):
    if a.work.exists():
        raise SystemExit(f"이미 있음: {a.work}")
    regx = {"mode": "external", "external_poses": "ext/poses.json", "external_clean": not a.old,
            "external_guard": not a.no_guard}
    if a.long:
        regx["external_clean_long"] = a.long
    if a.clean_db:
        regx["external_clean_db"] = True
    if a.drift:
        patch_drift()
    pj = run_e2e.make(a.scene.resolve(), a.work.resolve(), a.venv.resolve(), False, 0, "sequential", 1, "incremental",
                      regx, "path_rough.json")
    col = a.work / "sections" / SEC / "colmap"
    col.mkdir(parents=True, exist_ok=True)
    bcol = a.base / "sections" / SEC / "colmap"
    shutil.copy2(bcol / "db.db", col / "db.db")
    shutil.copy2(bcol / "matching.done", col / "matching.done")
    copy_priors(a.base, a.work)
    g, gt = load_gt(a.scene)
    E, inj = make_external(gt, a.inject, a.seed)
    write_poses(E, g["K"], g["size"], a.work / "ext" / "poses.json")
    t0 = time.time()
    ok = run_all(pj, until="diagnose", echo=None)
    secs = time.time() - t0
    info = schemas.read_json(col / "register.json")
    watch = {}
    names = sorted(gt)
    if inj.get("excursion"):
        watch = {"excursion": inj["excursion"],
                 "block": [n for n in names if seq(inj["block"][0]) <= seq(n) <= seq(inj["block"][1])]}
    if a.drift:
        watch["drift"] = [n for n in names if DRIFT[0] <= seq(n) < DRIFT[0] + len(DRIFT[1])]
    st = info.get("external") or {}
    sec = a.work / "sections" / SEC
    out = {"work": str(a.work), "old": a.old, "inject": inj, "drift": a.drift, "guard": not a.no_guard,
           "ok": ok, "seconds": round(secs, 1),
           "cleaned": st.get("cleaned"), "uncertain": st.get("uncertain"), "db_check": st.get("db_check"),
           "guard_finish": st.get("guard_finish"),
           "init_external_err": summary_ext(E, gt, {k: v for k, v in watch.items() if k != "drift"}),
           "after_finish": summary(cm.read_model(col / "sparse" / "0"), gt, watch),
           "final_register": summary(cm.read_model(col / info["model"]), gt, watch),
           "recover": {k: (info.get("recover") or {}).get(k) for k in ("applied", "suspects", "bad_pose", "recovered",
                                                                       "recovered_unregistered", "recovered_bad",
                                                                       "removed_bad", "rejected", "recovered_where", "guard")}}
    if (sec / "data_clean" / "sparse" / "0").exists():
        dj = schemas.read_json(sec / "diagnose.json")
        out["used_for_training"] = summary(cm.read_model(sec / "data_clean" / "sparse" / "0"), gt, watch)
        out["diagnose"] = {"excluded_by": dj.get("excluded_by"), "excursions": dj.get("excursions"),
                           "teleports": len(dj.get("teleports") or [])}
    (a.work / "fix_eval.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("cleaned", "uncertain", "guard_finish", "after_finish", "final_register",
                                          "recover")}, ensure_ascii=False))
    print("diagnose:", json.dumps(out.get("diagnose"), ensure_ascii=False)[:600], f"ok={ok} {secs:.0f}s")


def summary_ext(E: dict, gt: dict, watch: dict) -> dict:
    """망가뜨린 바깥 자세 자체 오차 (정답 좌표라 맞춤 없이)."""
    out = {}
    for key, names in watch.items():
        e = [float(np.linalg.norm(E[n][1] - gt[n][1])) for n in names]
        r = [xc.rot_err_deg(E[n][0], gt[n][0]) for n in names]
        out[key] = {"pos_max_m": round(max(e), 3), "rot_max_deg": round(max(r), 1)}
    return out


def inject_model(m: cm.Model, names: list[str], dm: float, yaw: float) -> cm.Model:
    new = {}
    for im in m.images.values():
        if im.name in names:
            Rw = _rz(yaw) @ im.R.T
            C = im.center + np.array([dm / math.sqrt(2), dm / math.sqrt(2), 0.0])
            Rcw = Rw.T
            new[im.id] = cm.Image(im.id, pair_verify.rot2qvec(Rcw), -Rcw @ C, im.camera_id, im.name, im.xy, im.pid.copy())
        else:
            new[im.id] = im
    frames = None
    if m.frames is not None:
        frames = []
        for fr in m.frames:
            im = new.get(fr.data[0][2]) if fr.data else None
            frames.append(fr if im is None else cm.Frame(fr.id, fr.rig_id, tuple(map(float, (*im.q, *im.t))), list(fr.data)))
    return cm.Model(m.cameras, new, m.points, frames, m.rigs_bytes)


def cmd_diag(a):
    if a.work.exists():
        raise SystemExit(f"이미 있음: {a.work}")
    shutil.copytree(a.src, a.work, symlinks=True)
    sec = a.work / "sections" / SEC
    col = sec / "colmap"
    for nm in ("data", "data_clean", "diagnose.json"):
        if (sec / nm).exists():
            (sec / nm).rename(sec / f"{nm}_src")
    for nm in ("recover", "db_recover.db", "sparse_recovered", "recover.done"):
        if (col / nm).exists():
            (col / nm).rename(col / f"{nm}_src")
    info = schemas.read_json(col / "register.json")
    rv = info.pop("recover", None)
    if rv and rv.get("input"):
        info["model"] = rv["input"]
    m = cm.read_model(col / info["model"])
    _, gt = load_gt(a.scene)
    lo, hi, dm, yaw = EXC
    names = [im.name for im in m.images.values() if lo <= seq(im.name) <= hi]
    cm.write_model(inject_model(m, names, dm, yaw), col / "sparse_inj" / "0")
    info["model"] = "sparse_inj/0"
    schemas.write_json(col / "register.json", info)
    y = json.loads((a.work / "project.yaml").read_text())
    y.setdefault("register", {})["recover_neighbors"] = not a.no_recover
    (a.work / "project.yaml").write_text(json.dumps(y, indent=1))
    watch = {"excursion": sorted(names)}
    before = summary(cm.read_model(col / "sparse_inj" / "0"), gt, watch)
    ok = run_all(Project(a.work), until="diagnose", rerun="diagnose", echo=None)
    info2 = schemas.read_json(col / "register.json")
    dj = schemas.read_json(sec / "diagnose.json")
    out = {"work": str(a.work), "recover_on": not a.no_recover, "ok": ok, "before": before,
           "after_register": summary(cm.read_model(col / info2["model"]), gt, watch),
           "used_for_training": summary(cm.read_model(sec / "data_clean" / "sparse" / "0"), gt, watch),
           "recover": {k: (info2.get("recover") or {}).get(k) for k in ("applied", "suspects", "bad_pose", "recovered",
                                                                        "recovered_bad", "removed_bad", "rejected",
                                                                        "recovered_where")},
           "diagnose": {"excluded_by": dj.get("excluded_by"), "excursions": dj.get("excursions"),
                        "teleports": dj.get("teleports"), "rotation_jumps": dj.get("rotation_jumps")}}
    (a.work / "fix_eval.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("before", "after_register", "used_for_training", "recover")}, ensure_ascii=False))
    print("diagnose:", json.dumps(out["diagnose"]["excluded_by"], ensure_ascii=False), f"ok={ok}")


def cmd_fp(a):
    """정상·망가진 모델들에서 '갔다 온 구간' 이 건 사진을 정답으로 판정 (정답 = 이름이 다 있고 Sim3 맞춤 중앙 오차가 가장 작은 장면).
    맞는 사진(정답 오차 0.3 m·5° 안)을 걸면 잘못 걸림. 예전 진단(순간이동 + 회전 튐)과 같이."""
    from indoorgs.stages.diagnose import find_excursions, find_rotation_jumps, find_teleports
    gts = []
    for g in a.gt:
        _, gt = load_gt(Path(g))
        gts.append((g, gt))
    tot = {"models": 0, "new_flag": 0, "new_wrong": 0, "new_ok_flagged": 0, "old_flag": 0, "old_ok_flagged": 0,
           "models_new_fp": 0, "images": 0, "skipped_badfit": 0}
    rows = []
    for w in a.works:
        for d in sorted(set(p.parent for p in Path(w).glob("**/images.bin"))):
            if any(x in d.parts for x in ("sparse_pass1",)) or "_fold" in str(d):
                continue
            try:
                m = cm.read_model(d)
            except Exception:  # noqa: BLE001
                continue
            ims = list(m.images.values())
            if len(ims) < 100 or not ims[0].name.startswith("f_"):
                continue
            best = None
            for g, gt in gts:
                if not all(im.name in gt for im in ims):
                    continue
                er = gt_errors(m, gt)
                med = float(np.median([e for e, _ in er.values()]))
                if best is None or med < best[0]:
                    best = (med, g, er)
            if best is None:
                continue
            if best[0] > 0.1:
                tot["skipped_badfit"] += 1
                continue
            er = best[2]
            nm = [im.name for im in ims]
            C = np.array([im.center for im in ims])
            Rs = [im.R for im in ims]
            r = find_excursions(nm, Rs, C)
            new = set().union(*[set(s_["images"]) for s_ in r["short"]]) if r["short"] else set()
            old = set()
            for t in find_teleports(nm, C):
                old |= {t["from"], t["to"]}
            rj = find_rotation_jumps(nm, Rs)
            old |= {x["image"] for x in rj["spikes"]}
            for t in rj["jumps"]:
                old |= {t["from"], t["to"]}
            okn = {n for n in nm if er[n][0] <= 0.3 and er[n][1] <= 5}
            tot["models"] += 1
            tot["images"] += len(nm)
            tot["new_flag"] += len(new)
            tot["new_wrong"] += len(new - okn)
            tot["new_ok_flagged"] += len(new & okn)
            tot["old_flag"] += len(old)
            tot["old_ok_flagged"] += len(old & okn)
            tot["models_new_fp"] += bool(new & okn)
            wrong_all = len(set(nm) - okn)
            rows.append({"model": str(d), "images": len(nm), "wrong": wrong_all, "new": len(new), "new_ok": len(new & okn),
                         "old": len(old), "old_ok": len(old & okn), "long": len(r["long"])})
            if new & okn:
                print("잘못 걸림:", d, sorted(new & okn)[:6])
    out = {"total": tot, "rows": rows}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(tot, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("base"); b.add_argument("scene", type=Path); b.add_argument("work", type=Path)
    b.add_argument("--venv", type=Path, required=True)
    b.add_argument("--priors-from", type=Path, required=True, help="priors.json 을 가져올 정합 끝난 작업")
    e = sp.add_parser("ext"); e.add_argument("scene", type=Path); e.add_argument("work", type=Path)
    e.add_argument("--venv", type=Path, required=True); e.add_argument("--base", type=Path, required=True)
    e.add_argument("--inject", action="store_true"); e.add_argument("--old", action="store_true")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--drift", action="store_true"); e.add_argument("--no-guard", action="store_true")
    e.add_argument("--long", choices=["db", "warn", "always"]); e.add_argument("--clean-db", action="store_true")
    d = sp.add_parser("diag"); d.add_argument("scene", type=Path); d.add_argument("src", type=Path)
    d.add_argument("work", type=Path); d.add_argument("--no-recover", action="store_true")
    f = sp.add_parser("fp"); f.add_argument("works", nargs="+")
    f.add_argument("--gt", nargs="+", required=True, help="장면 폴더들 (gt_poses.json)"); f.add_argument("--out")
    a = ap.parse_args()
    {"base": cmd_base, "ext": cmd_ext, "diag": cmd_diag, "fp": cmd_fp}[a.cmd](a)


if __name__ == "__main__":
    main()
