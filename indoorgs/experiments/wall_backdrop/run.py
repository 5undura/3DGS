"""wall_backdrop: fill 벽 바탕층을 맞춘 벽 면 뒤에 깔면 (fill.walls = fitted) 화질·비침이 어떤가 (CPU mini3dgs).

wall_ab 2차 결과(<S> = wall_ab run 폴더: scene/, planes.json, A·B/point_cloud.ply, gt_256.npz)를 그대로 씀.
같은 학습 PLY 에 fill 만 바꿔 붙이고 wall_ab/run.py 의 evaluate_ply 로 잼 (학습 다시 안 함).

  python run.py make  --wab <S> --out <O> --variant B        변형 PLY 만들기 (+ 벽 비침 %)
  python run.py eval  --wab <S> --out <O> --variant B        평가 -> <O>/<v>/eval.json
  python run.py crops --wab <S> --out <O> --variant B        비침이 큰 새 시점 몇 장 잘라 비교 PNG
  python run.py table --out <O>

변형 (모두 같은 학습 PLY + fill 바닥·천장 바탕층(holes_only), 벽만 다름)
  raw       학습 PLY 그대로 (fill 없음)
  base      fill 기본 (바닥·천장 구멍만, 벽 없음) = 지금 기본값
  legacy    holes_only = False (예전 도면 경계 벽 바탕층, 1/4 크기 6장 중간값 색)
  fitted    맞춘 면 (planes.json fit) 뒤 원판 (새 기능, 기본 인자)
  true      실제 면 (refine 이 완벽했다면)
  in3/in5   실제 면을 방 안쪽으로 3/5 cm 옮긴 면 (면 오차: 바탕층이 실제 벽 앞 1.5/3.5 cm 에 섬)
  in10      같은, 10 cm 안쪽 (바탕층이 실제 벽 앞 8.5 cm)
  out3/out5/out10 실제 면을 방 밖으로 3/5/10 cm 옮긴 면 (바탕층이 실제 벽 뒤 4.5/6.5/11.5 cm)
  fitted_c09  fitted + wall_min_cover 0.9 (덮임 0.5~0.9 칸에도 깜)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
AB = HERE.parent / "wall_ab"
sys.path.insert(0, str(AB))
import scene  # noqa: E402  (src, mini3dgs 경로도 넣음)
import run as ab  # noqa: E402

# 일부러 낸 구멍·반투명 (학습 <v>d = <v> 학습 PLY 에 이것만): (면 id, u0, u1, v0, v1, 불투명도 배수 (0 = 지움))
DAMAGE = [("corr:w0", 1.3, 2.1, 1.0, 1.9, 0.0),      # 포스터 (무늬 있는 곳)
          ("corr:w0", 4.0, 4.7, 0.6, 1.4, 0.0),      # 흰 벽
          ("corr:w2", 4.0, 4.7, 1.0, 1.7, 0.0),      # 흰 벽 (문 옆)
          ("room:w3", 1.0, 2.1, 1.1, 1.85, 0.0),     # 액자
          ("room:w1", 1.0, 1.8, 0.8, 1.6, 0.35),     # 반투명
          ("corr:w3", 0.8, 1.6, 0.8, 1.6, 0.35)]     # 반투명


def damage(train):
    """실제 면 기준 DAMAGE 칸의 벽 가우시안 (면 앞 15 cm ~ 뒤 50 cm) 을 지우거나 불투명도를 낮춤."""
    from indoorgs import plyio
    tp = {p.id: p for p in scene.true_planes()}
    d = train.data.copy()
    keep = np.ones(len(d), bool)
    P = train.xyz
    info = []
    for pid, u0, u1, v0, v1, k in DAMAGE:
        pl = tp[pid]
        sd = pl.signed_dist(P)
        uv = pl.uv(P)
        m = (sd > -0.5) & (sd < 0.15) & (uv[:, 0] > u0) & (uv[:, 0] < u1) & (uv[:, 1] > v0) & (uv[:, 1] < v1)
        if k == 0:
            keep &= ~m
        else:
            a = 1 / (1 + np.exp(-d["opacity"][m].astype(np.float64))) * k
            d["opacity"][m] = np.log(a / (1 - a))
        info.append((pid, int(m.sum())))
    log("damage", info)
    return plyio.GaussianPly(d[keep], list(train.comments))


VARIANTS = ["raw", "base", "legacy", "fitted", "true", "in3", "in5", "in10", "out3", "out5", "out10", "fitted_c09"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def wall_setup(S: Path, v: str):
    """(가림 판정용 모든 면, 바탕층 깔 id, 추가 인자) 또는 None (벽 바탕층 없음)."""
    from indoorgs.walls import planes as wp
    d = json.loads((S / "planes.json").read_text(encoding="utf-8"))
    fitted = [wp.plane_from_json(q) for q in d["planes"]]
    fit_ids = [f["id"] for f in d["fit"] if f["source"] in ("fit", "infer")]
    true = scene.true_planes()
    if v in ("fitted", "fitted_c09"):
        return fitted, fit_ids, ({"min_cover": 0.9} if v == "fitted_c09" else {})
    if v == "true":
        return true, [p.id for p in true], {}
    if v[:2] in ("in", "ou"):
        cm_ = int(v[2:] if v.startswith("in") else v[3:]) / 100.0
        delta = cm_ if v.startswith("in") else -cm_             # n 은 방 안쪽
        moved = [p.shifted(delta) if p.kind == "wall" else p for p in true]
        return moved, [p.id for p in moved], {}
    return None


def make(S: Path, O: Path, v: str, only=None):
    from indoorgs import plyio, schemas
    from indoorgs.fillcore import colmap_io
    from indoorgs.stages.fill import make_fill
    from indoorgs.walls import planes as wp, repair
    train = plyio.read(S / v.rstrip("d") / "point_cloud.ply")
    if v.endswith("d"):
        train = damage(train)
    model = colmap_io.find_model(S / "scene")
    image_dir = S / "scene" / "images"
    plan = schemas.load_plan(S / "scene" / "plan.json")
    D = O / v
    D.mkdir(parents=True, exist_ok=True)
    d = json.loads((S / "planes.json").read_text(encoding="utf-8"))
    fitted = [wp.plane_from_json(q) for q in d["planes"]]
    from indoorgs.colmap import model as cm
    cams = np.array([im.center for im in cm.read_model(model).images.values()])
    info_all = {}
    for name in VARIANTS:
        if only and name not in only:
            continue
        t = time.time()
        if name == "raw":
            out, info = train, {}
        else:
            ws = wall_setup(S, name)
            kw = {}
            if ws is not None:
                kw = dict(wall_planes=ws[0], wall_ids=ws[1], wall_opts=ws[2])
            out, info = make_fill(train, model, image_dir, plan, holes_only=(name != "legacy"), log=log, **kw)
        plyio.write(D / f"{name}.ply", out)
        st = repair.wall_seethrough(out, fitted, cams)
        tr = repair.wall_seethrough(out, scene.true_planes(), cams)
        info_all[name] = {"count": int(out.n), "added": info.get("added", 0),
                          "wall_backdrop": {k: info.get("wall_backdrop", {}).get(k) for k in ("added", "seethrough_m2", "seen_m2")},
                          "seethrough_fitted": {"walls_pct": st["walls_pct"], "all_pct": st["all_pct"]},
                          "seethrough_true": {"walls_pct": tr["walls_pct"], "all_pct": tr["all_pct"]},
                          "seconds": round(time.time() - t, 1)}
        log(name, info_all[name])
    f = D / "make.json"
    old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    old.update(info_all)
    f.write_text(json.dumps(ab.jsonable(old), indent=1, ensure_ascii=False), encoding="utf-8")


def evaluate(S: Path, O: Path, v: str, res: int = 256, only=None):
    test, novel, gt = ab.eval_views(S, res)
    tp = scene.true_planes()
    D = O / v
    f = D / "eval.json"
    E = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for name in VARIANTS:
        if (only and name not in only) or not (D / f"{name}.ply").exists():
            continue
        t = time.time()
        e = ab.evaluate_ply(D / f"{name}.ply", test, novel, gt, tp, res, None)
        E[name] = e
        log(f"{v} {name:10s} test {e['test']['psnr']:.2f} novel {e['novel']['psnr']:.2f} graze {e['graze_views']['psnr']:.2f} "
            f"gpx {e['novel']['graze_px_psnr']:.2f} leak {e['novel']['leak'] * 100:.2f}% / test {e['test']['leak'] * 100:.2f}% "
            f"n {e['stats']['count']} {time.time() - t:.0f}s")
        f.write_text(json.dumps(ab.jsonable(E), indent=1, ensure_ascii=False), encoding="utf-8")


def crops(S: Path, O: Path, v: str, res: int = 256, show=("raw", "base", "fitted", "in3", "in5", "out5"), n=4):
    """raw 의 새 시점 중 비침(1 - alpha > 0.05)이 큰 n 장: 행 = 시점, 열 = 정답 | 각 변형 (분홍 = 비침)."""
    import torch
    from indoorgs import plyio
    import gs
    E = json.loads((O / v / "eval.json").read_text(encoding="utf-8"))
    rows = [(k, r["leak"]) for k, r in E["raw"]["views"].items() if r["kind"] != "test"]
    rows.sort(key=lambda x: -x[1])
    pick = [k for k, _ in rows[:n]]
    test, novel, gt = ab.eval_views(S, res)
    cams = {nm: c for nm, c, _ in novel}
    plys = {s: gs.ply_to_params(plyio.read(O / v / f"{s}.ply")) for s in show}
    out_rows = []
    for k in pick:
        tiles = [gt[k][0]]
        for s in show:
            p, deg = plys[s]
            with torch.no_grad():
                o, _ = gs.render_params(p, cams[k], deg, (0.0, 0.0, 0.0))
            img = o["image"].clamp(0, 1).numpy()
            a = o["alpha"].numpy()
            tiles.append(np.clip(img + (1 - a[..., None]) * np.array(ab.PINK), 0, 1))
        out_rows.append(np.concatenate(tiles, 1))
    grid = np.concatenate(out_rows, 0)
    od = HERE / "crops"
    od.mkdir(exist_ok=True)
    fn = od / f"{v}_leakiest.png"
    cv2.imwrite(str(fn), (grid[..., ::-1] * 255).round().astype(np.uint8))
    (od / f"{v}_leakiest.txt").write_text("열: 정답 | " + " | ".join(show) + "\n행: " + ", ".join(pick) + "\n", encoding="utf-8")
    log("crops", fn, pick)


def table(O: Path, variants=("B", "A", "Bd", "Ad")):
    lines = ["| 학습 | fill 변형 | 테스트 PSNR | 새 시점 PSNR | 스침 20장 | 입사각>70° px | 비침 렌더 (새 시점) | 비침 렌더 (테스트) | "
             "벽 비침 % (맞춘 면 / 실제 면) | 벽 원판 | 개수 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        if not (O / v / "eval.json").exists():
            continue
        E = json.loads((O / v / "eval.json").read_text(encoding="utf-8"))
        M = json.loads((O / v / "make.json").read_text(encoding="utf-8"))
        b = E.get("base")
        for name in VARIANTS:
            if name not in E:
                continue
            e, m = E[name], M[name]
            dt = f" ({e['test']['psnr'] - b['test']['psnr']:+.2f})" if b and name != "base" else ""
            lines.append(f"| {v} | {name} | {e['test']['psnr']:.2f}{dt} | {e['novel']['psnr']:.2f} | {e['graze_views']['psnr']:.2f} | "
                         f"{e['novel']['graze_px_psnr']:.2f} | {e['novel']['leak'] * 100:.2f}% | {e['test']['leak'] * 100:.2f}% | "
                         f"{m['seethrough_fitted']['walls_pct']} / {m['seethrough_true']['walls_pct']} | "
                         f"{(m['wall_backdrop'] or {}).get('added') or 0:,} | {e['stats']['count']:,} |")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "eval", "crops", "table"])
    ap.add_argument("--wab", help="wall_ab run 폴더")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="B")
    ap.add_argument("--only", default="", help="쉼표로 변형 일부만")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    O = Path(a.out)
    only = [x for x in a.only.split(",") if x] or None
    if a.cmd == "make":
        make(Path(a.wab), O, a.variant, only)
    elif a.cmd == "eval":
        evaluate(Path(a.wab), O, a.variant, only=only)
    elif a.cmd == "crops":
        crops(Path(a.wab), O, a.variant, **({"show": tuple(only)} if only else {}))
    else:
        table(O)


if __name__ == "__main__":
    main()
