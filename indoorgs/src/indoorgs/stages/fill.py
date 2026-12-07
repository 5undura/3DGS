"""5. 보강 (담당 C). splat.ply + data_clean/ (+ plan.json) -> fill/holes_backdrop.ply

tools/fill/fill_section.py(바탕층) + merge_holes.py(바탕층 중 학습 스플랫이 안 덮은 곳만 합침) 이식.
- 면: 구간이 도면 좌표로 정합됐으면(plan.json + register.json mapper = pose_prior_mapper, diagnose.model_in_plan_coords) 카메라가 든 방의 floor_z·ceiling_z·바닥 다각형,
  아니면 예전처럼 점에서 추정.
- cfg.fill.enabled = True(기본): 끄면 이 단계를 건너뛰고 finetune·merge 도 holes_backdrop.ply 를 안 씀.
- 입력 = stages/snap.best_ply (cleanup 이 꺼지면 - LichtFeld 기본 - 학습 원본 splat.ply). fill.json "source" 가 지금 입력과
  다르거나 입력보다 오래되면 낡은 결과로 보고 다시 만듦 (fill_valid, 예전 것은 _prev_ 로).
- cfg.fill.holes_only = True(기본): 벽 바탕층은 빼고 바닥·천장 구멍만. False 면 벽도 구멍이면 넣음.
- cfg.fill.walls (off | fitted | legacy, 비면 holes_only 에 따름: True -> fitted (기본), False -> legacy): fitted 면 예전 벽 바탕층 대신 walls/planes.json 의
  맞춘 벽 면 뒤에 원판 바탕층 (fillcore/wall_backdrop.py). 도면 좌표 구간이고 planes.json 이 지금 모델에서 나왔을 때만,
  아니면 로그를 남기고 off 처럼. 판정 fill.wall_judge (novel 기본 = 학습 시점 + 새 시점 광선, 12-04 experiments/seethrough).
  fill.wall_floor_ceiling 이면 맞춘 바닥·천장 면에도 같은 원판 (바닥·천장 구멍 바탕층은 그대로).
- 결과 = 학습 스플랫 전부 + 고른 바탕층 (학습 PLY 의 속성 순서·주석 그대로).
- 시작점 보강 sparse(fill_section 6단계, 재학습용)는 이 단계에서 안 만듦.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import plyio, schemas
from ..fillcore import backdrop as bd
from ..fillcore import colmap_io
from .base import Stage, StageContext, StageResult

VIEW_STEP = 6          # 색 입힐 때 사진 간격 (fill_section 기본)
COVER_THR = 1.0        # 덮임 기준 (merge_holes 기본)
RADIUS_MUL = 3.0       # 반경 배수 (PROGRESS: L7_fill 에서 3 사용)


def train_ply(ctx: StageContext) -> Path:
    """최신 학습 (_2, _3 ...) 의 결과. repaired > clean > walls > splat.ply (stages/snap.best_ply)."""
    from .snap import train_ply as snapped
    return snapped(ctx)


def fill_valid(project, paths) -> bool:
    """fill/holes_backdrop.ply 를 써도 되나: 있고, fill.json "source" 가 지금 고른 학습 결과(best_ply: 정리를 끄면
    splat.ply)와 같은 파일(실행 폴더/이름)이고 그보다 새것. 12-01: LichtFeld 에서 cleanup 을 끄면 정리한 것으로
    만든 예전 fill 을 merge 가 계속 쓰던 문제."""
    import re
    from .snap import best_ply, chain_flags
    f = paths.fill_ply
    if not f.exists():
        return False
    t = project.cfg.train
    src = best_ply(paths.latest_train_run(t.trainer, t.preset), *chain_flags(project, paths))
    js = paths.fill / "fill.json"
    if js.exists():
        try:
            rec = schemas.read_json(js).get("source")
        except Exception:  # noqa: BLE001
            rec = None
        if rec and re.split(r"[\\/]", str(rec))[-2:] != [src.parent.name, src.name]:
            return False
    return not src.exists() or f.stat().st_mtime >= src.stat().st_mtime


def model_dirs(ctx: StageContext) -> tuple[Path | None, Path]:
    """(COLMAP 모델 폴더, 사진 폴더). data_clean 우선, 없으면 data."""
    p = ctx.paths
    for root in (p.data_clean, p.data):
        m = colmap_io.find_model(root)
        if m is not None:
            return m, root / "images"
    return None, p.data_clean / "images"


def in_plan_coords(ctx: StageContext) -> bool:
    from .diagnose import model_in_plan_coords
    return ctx.project.has_space and model_in_plan_coords(ctx)


def make_fill(train: plyio.GaussianPly, model: Path, image_dir: Path, plan: schemas.Plan | None,
              holes_only: bool = True, log=lambda m: None, step: int = VIEW_STEP,
              thr: float = COVER_THR, rmul: float = RADIUS_MUL, wall_planes: list | None = None,
              wall_ids=None, wall_opts: dict | None = None) -> tuple[plyio.GaussianPly, dict]:
    """학습 PLY + COLMAP 모델 (+ 도면) -> (합친 PLY, 정보).
    wall_planes 를 주면 (fill.walls = fitted) 예전 벽 바탕층은 빼고 (holes_only 무시) 그 면 중 wall_ids 벽 뒤에
    wall_backdrop.wall_backdrop 원판을 더함. wall_planes = 가림 판정용 모든 면 (모델 좌표)."""
    cams = colmap_io.read_cameras(model / "cameras.bin")
    ims = colmap_io.read_images(model / "images.bin")
    pts = colmap_io.read_points3D(model / "points3D.bin")
    if not ims:
        raise ValueError("정합된 사진이 없음")
    C = np.array([-im["R"].T @ im["t"] for im in ims])
    log(f"사진 {len(ims)}, 점 {len(pts['xyz'])}")
    if plan is not None:
        rooms = bd.rooms_of_cameras(plan.rooms, C)
        sm = bd.samples_from_plan(rooms, C, pts["xyz"], log)
    else:
        down = np.array([im["R"].T @ [0, 1, 0] for im in ims])
        sm = bd.samples_from_points(C, down, pts["xyz"], pts["err"], log=log)
    log(f"바탕층 샘플 {len(sm.P):,} (방식 {sm.info['mode']})")
    col = bd.colorize(sm, ims, cams[ims[0]["cam"]], image_dir, step, log)
    back = bd.to_splats(sm, col, train.names)
    fitted = wall_planes is not None
    hole = bd.hole_mask(train, back.xyz, sm.kind, thr, rmul, keep_walls=not (holes_only or fitted), log=log)
    parts = [train.data, back.data[hole]]
    info = dict(sm.info, samples=int(len(sm.P)), added=int(hole.sum()), train=int(train.n), holes_only=holes_only,
                walls="fitted" if fitted else ("off" if holes_only else "legacy"))
    if fitted:
        from ..colmap import model as cmodel
        from ..fillcore import wall_backdrop as wb
        m = cmodel.read_model(model)
        opts = dict(wall_opts or {})
        ids = wall_ids if wall_ids is not None else [p.id for p in wall_planes if p.kind in opts.get("kinds", ("wall",))]
        wback, winfo = wb.wall_backdrop(train, wall_planes, ids, m, image_dir, log=log, **opts)
        parts.append(wback.data)
        info["wall_backdrop"] = winfo
        info["added"] += int(wback.n)
    out = plyio.GaussianPly(np.concatenate(parts), list(train.comments))
    return out, info


def fitted_wall_planes(ctx: StageContext, model: Path) -> tuple[list | None, list[str] | None, str]:
    """fill.walls = fitted 에 쓸 (모든 면, 바탕층 깔 면 id, 이유). 못 쓰면 (None, None, 이유).
    조건: 벽 기능이 이 구간에 적용(도면 좌표·walls.enabled), planes.json 이 fill 이 쓰는 모델에서 나옴,
    맞춘 벽(fit source 가 seed 와 같은 기준: fit·infer, walls.seed_scaled 면 fit_scaled)이 하나 이상.
    fill.wall_floor_ceiling 이면 같은 기준으로 맞춘 바닥·천장 id 도 (벽 뒤에 이어 붙임)."""
    from .snap import load_planes
    from .walls import model_identity, seed_sources, walls_apply
    p = ctx.paths
    if not walls_apply(ctx):
        return None, None, "도면 좌표 구간이 아니거나 walls.enabled 꺼짐"
    if not p.planes_json.exists():
        return None, None, "walls/planes.json 없음 (walls 단계 먼저)"
    try:
        planes, fit, d = load_planes(p)
    except Exception as e:  # noqa: BLE001
        return None, None, f"planes.json 읽기 실패 {e}"
    if d.get("source_identity") != model_identity(model):
        return None, None, "planes.json 을 만든 모델이 지금 fill 이 쓰는 모델과 다름"
    ok = seed_sources(ctx.project.cfg.walls)
    ids = [q.id for q in planes if q.kind == "wall" and (fit.get(q.id) or {}).get("source") in ok]
    if not ids:
        return None, None, f"맞춘 벽 없음 (source {list(ok)})"
    if getattr(ctx.project.cfg.fill, "wall_floor_ceiling", False):
        ids += [q.id for q in planes if q.kind in ("floor", "ceiling") and (fit.get(q.id) or {}).get("source") in ok]
    return planes, ids, "ok"


def refit_from_splats(planes: list, ids: list[str], P: np.ndarray, op_logit: np.ndarray, max_scale: np.ndarray, *,
                      band: float = 0.5, bin_m: float = 0.02, peak_m: float = 0.03, min_frac: float = 0.25,
                      min_cover: float = 0.3, cell: float = 0.25, max_scale_m: float = 0.05, min_n: int = 500,
                      log=lambda m: None) -> tuple[list, list[str], list[dict]]:
    """ids 에 없는 벽 면을 학습 스플랫 (도면 좌표 P) 으로 다시 맞춤: 면 범위 안·±band 안의 작은 스플랫 (가장 긴 축 <
    max_scale_m) 의 법선 거리 히스토그램 (불투명도 가중) 봉우리 ±peak_m 에 가중치 min_frac 이상, 면 cell 칸 중 min_cover
    이상에 스플랫이 있으면 면을 봉우리로 옮김 (법선은 도면 그대로 = 수직). 돌려줌 (새 면 목록, 늘어난 ids, 기록)."""
    from dataclasses import replace
    small = max_scale < max_scale_m
    w_all = 1.0 / (1.0 + np.exp(-op_logit))
    out, new_ids, recs = [], list(ids), []
    for q in planes:
        if q.kind != "wall" or q.id in ids:
            out.append(q)
            continue
        sd = q.signed_dist(P)
        m = small & (np.abs(sd) < band)
        if m.any():
            m[m] = q.contains_uv(q.uv(P[m]))
        n = int(m.sum())
        rec = {"id": q.id, "splats": n}
        if n < min_n:
            recs.append({**rec, "applied": False, "reason": f"스플랫 {n}개"})
            out.append(q)
            continue
        d, w = sd[m], w_all[m]
        hist, edges = np.histogram(d, bins=np.arange(-band, band + bin_m, bin_m), weights=w)
        k = int(np.argmax(hist))
        c0 = 0.5 * (edges[k] + edges[k + 1])
        near = np.abs(d - c0) < peak_m
        off = float(np.average(d[near], weights=w[near])) if near.any() else c0
        frac = float(w[np.abs(d - off) < peak_m].sum() / w.sum())
        uv = q.uv(P[m][np.abs(d - off) < peak_m])
        nu, nv = max(1, int(np.ceil(q.size[0] / cell))), max(1, int(np.ceil(q.size[1] / cell)))
        iu = np.clip((uv[:, 0] / cell).astype(int), 0, nu - 1)
        iv = np.clip((uv[:, 1] / cell).astype(int), 0, nv - 1)
        cover = len(set(zip(iu.tolist(), iv.tolist()))) / float(nu * nv)
        rec.update(offset_m=round(off, 4), peak_frac=round(frac, 3), cover=round(cover, 3))
        if frac < min_frac or cover < min_cover:
            recs.append({**rec, "applied": False, "reason": f"봉우리 {frac:.0%} / 덮은 칸 {cover:.0%} 모자람"})
            out.append(q)
            continue
        out.append(replace(q, d=float(q.d + off), origin=np.asarray(q.origin, float) + off * np.asarray(q.n, float)))
        new_ids.append(q.id)
        recs.append({**rec, "applied": True})
        log(f"벽 {q.id}: 스플랫으로 다시 맞춤 (도면에서 {off * 100:+.1f} cm, 봉우리 {frac:.0%}, 덮은 칸 {cover:.0%})")
    return out, new_ids, recs


class Fill(Stage):
    name = "fill"

    def applies(self, ctx: StageContext) -> bool:
        return bool(ctx.project.cfg.fill.enabled)      # fill.enabled: false 면 건너뜀 (merge 도 fill 결과를 안 씀)

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.fill_ply]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.fill]

    def is_done(self, ctx: StageContext) -> bool:
        return super().is_done(ctx) and fill_valid(ctx.project, ctx.paths)    # 입력이 바뀌면 (예: 정리 끔) 다시

    def run(self, ctx: StageContext) -> StageResult:
        src = train_ply(ctx)
        if not src.exists():
            return StageResult(False, f"학습 결과 없음: {src} (train 먼저)")
        if ctx.paths.fill_ply.exists() and not fill_valid(ctx.project, ctx.paths):
            from ..colmap.runner import move_aside
            for old in (ctx.paths.fill_ply, ctx.paths.fill / "fill.json"):     # 입력이 바뀐 예전 결과는 덮지 않고 옆으로
                if old.exists():
                    ctx.log(f"입력이 바뀐 예전 {old.name} -> {move_aside(old, 'prev').name}")
        model, image_dir = model_dirs(ctx)
        if model is None:
            return StageResult(False, "data_clean/ 또는 data/ 에 COLMAP 모델(sparse/0) 없음")
        plan = None
        if in_plan_coords(ctx):
            from ..colmap.scale_cue import plan_for_section
            plan, _ = plan_for_section(schemas.load_plan(ctx.project.plan_json), ctx.paths.colmap)
            ctx.log("도면 좌표 구간: 바닥·천장을 plan.json 방에서 정함")
        elif ctx.project.has_space:
            ctx.log("plan.json 은 있지만 이 구간은 도면 좌표로 정합 안 됨(register.json mapper 가 pose_prior_mapper 아님)"
                    " -> 점에서 추정")
        fc = ctx.project.cfg.fill
        from ..config import fill_walls_mode
        mode = fill_walls_mode(fc)
        wall_planes = wall_ids = None
        if mode == "fitted":
            wall_planes, wall_ids, why = fitted_wall_planes(ctx, model)
            if wall_planes is None:
                ctx.log(f"벽 바탕층 안 깜 (fill.walls = fitted): {why}")
            else:
                ctx.log(f"바탕층 원판: 맞춘 면 {len(wall_ids)}개 {wall_ids} (판정 {fc.wall_judge})")
        try:
            train = plyio.read(src)
            refit_recs = None
            if wall_planes is not None and getattr(fc, "wall_refit_splats", False):
                dd = train.data
                P = np.stack([dd["x"], dd["y"], dd["z"]], 1).astype(np.float64)
                ms = np.exp(np.max(np.stack([dd["scale_0"], dd["scale_1"], dd["scale_2"]], 1), 1))
                n0 = len(wall_ids)
                wall_planes, wall_ids, refit_recs = refit_from_splats(
                    wall_planes, wall_ids, P, np.asarray(dd["opacity"], float), ms,
                    band=float(fc.wall_refit_band), log=ctx.log)
                del P, ms
                ctx.log(f"스플랫으로 다시 맞춘 벽 {len(wall_ids) - n0}개 -> 바탕층 면 {len(wall_ids)}개")
            out, info = make_fill(train, model, image_dir, plan, fc.holes_only or mode != "legacy", ctx.log,
                                  wall_planes=wall_planes, wall_ids=wall_ids,
                                  wall_opts=dict(behind=fc.wall_behind, spacing=fc.wall_spacing,
                                                 min_cover=fc.wall_min_cover, judge=fc.wall_judge,
                                                 novel_frac=fc.wall_novel_frac,
                                                 kinds=("wall", "floor", "ceiling") if fc.wall_floor_ceiling
                                                 else ("wall",)))
        except (ValueError, plyio.PlyError) as e:
            return StageResult(False, f"보강 실패: {e}")
        plyio.write(ctx.paths.fill_ply, out)
        schemas.write_json(ctx.paths.fill / "fill.json", {"version": 1, "source": str(src), "model": str(model), **{
            k: v for k, v in info.items()}, **({"wall_refit_splats": refit_recs} if refit_recs is not None else {})})
        return StageResult(True, f"바탕층 {info['added']:,}개 추가 (학습 {info['train']:,})", [ctx.paths.fill_ply])
