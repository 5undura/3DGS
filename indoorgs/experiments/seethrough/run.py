"""seethrough: 바탕층 판정을 학습 시점 -> 새 시점으로 바꾸면 비침·화질이 어떤가 (CPU mini3dgs, wall_backdrop 하네스).

wall_ab 2차 학습 결과(<S> = wall_ab run 폴더)를 그대로, 같은 학습 PLY 에 fill 만 바꿔 붙여 잼 (재학습 없음).

  python run.py make  --wab <S> --out <O> --variant B      변형 PLY + 학습/새 시점 비침 %
  python run.py eval  --wab <S> --out <O> --variant B      테스트·새 시점 PSNR, 비침 렌더 (wall_ab evaluate_ply)
  python run.py crops --wab <S> --out <O> --variant Bd     새 시점 그림 (분홍 = 비침)
  python run.py table --out <O>

학습 (wall_backdrop 과 같음 + Bh)
  B, A    정상 학습 (B = seed, A = seed 없음)
  Bd, Ad  벽 6곳 지움/반투명 (wall_backdrop.DAMAGE)
  Bh      B 의 모든 면 근처(면 앞 15 cm ~ 뒤 50 cm) 가우시안 불투명도를 x0.5 (전체가 반투명한 실제 결과 흉내, 정답 영상은 그대로)
fill 변형 (바닥·천장 구멍 바탕층(holes_only)은 모두 같음)
  raw         학습 PLY 그대로
  base        fill 기본에서 벽 원판 없음 (walls off)
  train       fitted 원판, 학습 시점 판정, 벽만 (12-03 까지 기본)
  novel       fitted 원판, 학습 + 새 시점 판정, 벽만
  novel_fc    novel + 맞춘 바닥·천장에도 원판 (12-04 기본). 새 시점으로만 비치는 칸은 면 가장자리·문 15 cm 안 제외 (novel_edge)
  *_e0        가장자리 제외 없음 (novel_edge 0, 처음 돌린 것)
  novel_fc_2_e0  칸을 본 새 시점 광선 (최대 3개) 중 둘 이상이 비치면 (novel_frac 0.5; 기본 1/3 = 하나라도)
  novel_fc_c09   novel_fc + 덮임 기준 0.9 (fill.wall_min_cover 0.9: 뒤가 10% 넘게 비치는 칸에도)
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "wall_ab"))
import scene  # noqa: E402  (src, mini3dgs 경로도 넣음)


def _load(name, path):
    import importlib.util
    sp = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


ab = _load("run", HERE.parent / "wall_ab" / "run.py")                 # wall_ab/run.py (evaluate_ply, eval_views)
sys.modules["run"] = ab                                                 # wall_backdrop/run.py 의 'import run as ab' 용
wbd = _load("wbd_run", HERE.parent / "wall_backdrop" / "run.py")       # damage

VARIANTS = ["raw", "base", "train", "novel", "novel_fc_e0", "novel_fc_2_e0", "novel_fc", "novel_fc_c09_e0", "novel_fc_c09"]
TRAININGS = ["B", "A", "Bd", "Ad", "Bh"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def half_opacity(train, k=0.5):
    from indoorgs import plyio
    d = train.data.copy()
    P = train.xyz
    m = np.zeros(len(d), bool)
    for pl in scene.true_planes():
        sd = pl.signed_dist(P)
        mm = (sd > -0.5) & (sd < 0.15)
        idx = np.flatnonzero(mm)
        m[idx[pl.contains_uv(pl.uv(P[idx]), 0.1)]] = True
    a = 1 / (1 + np.exp(-d["opacity"][m].astype(np.float64))) * k
    d["opacity"][m] = np.log(a / (1 - a))
    log("half opacity", int(m.sum()))
    return plyio.GaussianPly(d, list(train.comments))


def load_train(S: Path, v: str):
    from indoorgs import plyio
    base = v.rstrip("dh")
    train = plyio.read(S / base / "point_cloud.ply")
    if v.endswith("d"):
        train = wbd.damage(train)
    if v.endswith("h"):
        train = half_opacity(train)
    return train


def ctx(S: Path):
    from indoorgs.colmap import model as cm
    from indoorgs.fillcore import colmap_io
    from indoorgs import schemas
    from indoorgs.walls import planes as wp, repair
    d = json.loads((S / "planes.json").read_text(encoding="utf-8"))
    fitted = [wp.plane_from_json(q) for q in d["planes"]]
    model = colmap_io.find_model(S / "scene")
    m = cm.read_model(model)
    ims = list(m.images.values())
    C = np.array([im.center for im in ims])
    Rs = np.array([im.R for im in ims])
    views = repair.novel_views(C, Rs, fitted, rng=0)
    views_eval = repair.novel_views(C, Rs, fitted, rng=12345)     # 판정과 다른 난수 시점으로 잼 (같은 시점이면 유리)
    return {"fitted": fitted, "fit_ids": [f["id"] for f in d["fit"] if f["source"] in ("fit", "infer")],
            "model": model, "image_dir": S / "scene" / "images", "plan": schemas.load_plan(S / "scene" / "plan.json"),
            "C": C, "Rs": Rs, "views": views, "views_eval": views_eval}


def make(S: Path, O: Path, v: str, only=None):
    from indoorgs import plyio
    from indoorgs.stages.fill import make_fill
    from indoorgs.walls import repair
    train = load_train(S, v)
    c = ctx(S)
    D = O / v
    D.mkdir(parents=True, exist_ok=True)
    f = D / "make.json"
    info_all = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    walls_ids = [i for i in c["fit_ids"] if i.split(":")[1].startswith("w")]
    for name in VARIANTS:
        if only and name not in only:
            continue
        t = time.time()
        if name == "raw":
            out, info = train, {}
        elif name == "base":
            out, info = make_fill(train, c["model"], c["image_dir"], c["plan"], holes_only=True, log=log)
        else:
            judge = "train" if name == "train" else "novel"
            fc = name.startswith("novel_fc")
            opts = {"judge": judge, "views": c["views"] if judge == "novel" else None,
                    "kinds": ("wall", "floor", "ceiling") if fc else ("wall",)}
            if "_2" in name:
                opts["novel_frac"] = 0.5
            if "_c09" in name:
                opts["min_cover"] = 0.9
            if name.endswith("_e0"):
                opts["novel_edge"] = 0.0
            out, info = make_fill(train, c["model"], c["image_dir"], c["plan"], holes_only=True, log=log,
                                  wall_planes=c["fitted"], wall_ids=c["fit_ids"] if fc else walls_ids, wall_opts=opts)
        plyio.write(D / f"{name}.ply", out)
        old = repair.wall_seethrough(out, c["fitted"], c["C"])
        nv = repair.novel_seethrough(out, c["fitted"], c["views_eval"], cell=0.1, max_cells=None)
        wb = info.get("wall_backdrop") or {}
        info_all[name] = {"count": int(out.n), "added": info.get("added", 0),
                          "discs": wb.get("added", 0),
                          "discs_by_kind": {k: sum(fi["samples"] for fi in wb.get("faces", {}).values() if fi.get("kind") == k)
                                            for k in ("wall", "floor", "ceiling")},
                          "train_view": {"walls_pct": old["walls_pct"], "all_pct": old["all_pct"]},
                          "novel_view": {k: nv[k] for k in nv if k.endswith("_pct") or k.endswith("_strict")},
                          "seconds": round(time.time() - t, 1)}
        log(v, name, info_all[name])
        f.write_text(json.dumps(ab.jsonable(info_all), indent=1, ensure_ascii=False), encoding="utf-8")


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
        e.pop("views", None) if name not in ("raw",) else None
        E[name] = e
        log(f"{v} {name:12s} test {e['test']['psnr']:.2f} novel {e['novel']['psnr']:.2f} leak {e['novel']['leak'] * 100:.2f}% "
            f"n {e['stats']['count']} {time.time() - t:.0f}s")
        f.write_text(json.dumps(ab.jsonable(E), indent=1, ensure_ascii=False), encoding="utf-8")


def crops(S: Path, O: Path, v: str, show=("raw", "train", "novel_fc"), n: int = 4, res: int = 256):
    """새 시점(make 의 views_eval) 중 raw 에서 비치는 광선이 많은 n 개: 행 = 시점, 열 = 정답 | 변형들 (전체) | 변형들 (면 층만).
    분홍 = 뒤가 비침."""
    import splat_render as sr
    from indoorgs import plyio
    from indoorgs.walls import repair
    sys.path.insert(0, str(HERE.parent / "seethrough"))
    import measure
    c = ctx(S)
    raw = plyio.read(O / v / "raw.ply")
    nv = repair.novel_seethrough(raw, c["fitted"], c["views_eval"], cell=0.1, max_cells=None, per_view=True)
    rays = np.asarray(nv["per_view"]["rays"], float)
    bad = np.asarray(nv["per_view"]["bad"], float)
    score = np.where(rays >= 20, bad / np.maximum(rays, 1), -1)
    pick = [int(k) for k in np.argsort(-score)[:n]]
    H = int(round(res * 0.625))
    plys = {s: plyio.read(O / v / f"{s}.ply") for s in show}
    layer = {s: measure.plane_layer_mask(p, c["fitted"]) for s, p in plys.items()}
    V = c["views_eval"]
    rows = []
    hfov = 80.0
    for k in pick:
        view = {key: V[key][k] for key in ("pos", "fwd", "right", "up")}
        # 정답: 장면 광선 추적 (scene.render_gt) 을 같은 시점으로
        Rwc = np.stack([view["right"], -view["up"], view["fwd"]], 1)
        fx = 0.5 * res / np.tan(np.radians(hfov) / 2)
        cam = scene.Camera.from_world(Rwc, view["pos"], fx=fx, fy=fx, cx=res / 2, cy=H / 2, width=res, height=H, name=f"v{k}")
        tiles = [np.clip(scene.render_gt_full(cam, 2)[0], 0, 1)]
        for s in show:
            tiles.append(sr.render(plys[s], view, res, H, hfov)[0])
        for s in show:
            tiles.append(sr.render(plys[s], view, res, H, hfov, keep=layer[s])[0])
        rows.append(np.concatenate(tiles, 1))
    grid = (np.concatenate(rows, 0)[..., ::-1] * 255).round().astype(np.uint8)
    od = HERE / "crops"
    od.mkdir(exist_ok=True)
    cv2.imwrite(str(od / f"{v}_novel.png"), grid)
    (od / f"{v}_novel.txt").write_text("열: 정답 | " + " | ".join(show) + " (전체) | " + " | ".join(show) +
                                       " (면 층만: 면 앞 6 cm ~ 뒤 50 cm)\n행: 새 시점 " + ", ".join(map(str, pick)) +
                                       f" (raw 비치는 광선 비율 {', '.join(f'{100 * score[k]:.0f}%' for k in pick)})\n",
                                       encoding="utf-8")
    log("crops", od / f"{v}_novel.png", pick)


def table(O: Path):
    f = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    lines = ["| 학습 | fill | 테스트 PSNR | 새 시점 PSNR (112장) | 비침 렌더 새 시점 | 학습 시점 비침 % 벽 | 새 시점 비침 % 벽 / 바닥 / 천장 "
             "(<0.5) | 새 시점 <0.9 벽 / 바닥 | 원판 벽 / 바닥 / 천장 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for v in TRAININGS:
        if not (O / v / "make.json").exists():
            continue
        M = json.loads((O / v / "make.json").read_text(encoding="utf-8"))
        E = json.loads((O / v / "eval.json").read_text(encoding="utf-8")) if (O / v / "eval.json").exists() else {}
        b = E.get("base")
        for name in VARIANTS:
            if name not in M:
                continue
            m, e = M[name], E.get(name)
            nvv = m["novel_view"]
            dk = m.get("discs_by_kind", {})
            if e:
                dt = f" ({e['test']['psnr'] - b['test']['psnr']:+.2f})" if b and name not in ("base",) else ""
                ps = f"{e['test']['psnr']:.2f}{dt} | {e['novel']['psnr']:.2f} | {e['novel']['leak'] * 100:.2f}%"
            else:
                ps = "- | - | -"
            lines.append(f"| {v} | {name} | {ps} | {f(m['train_view']['walls_pct'])} | {f(nvv['walls_pct'])} / "
                         f"{f(nvv['floor_pct'])} / {f(nvv['ceiling_pct'])} | {f(nvv['walls_pct_strict'])} / "
                         f"{f(nvv['floor_pct_strict'])} | {dk.get('wall', 0):,} / {dk.get('floor', 0):,} / {dk.get('ceiling', 0):,} |")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "eval", "crops", "table"])
    ap.add_argument("--wab")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="B")
    ap.add_argument("--only", default="")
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
