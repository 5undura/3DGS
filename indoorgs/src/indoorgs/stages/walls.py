"""3½. 벽 면 맞추기·초기 점 심기 (diagnose 뒤, train 앞). data_clean/ + plan.json -> walls/planes.json, data_seed/

도면을 정합 전에 잡은 이유의 두 번째 절반: 정합 결과가 도면 좌표(pose_prior_mapper)이면
1) 구간 촬영 범위 방(scope.json·project.yaml rooms, 없으면 카메라가 들어 있는 방, scope.py)의
   벽·바닥·천장 면을 plan.json 에서 만들고 (walls/planes.py). planes.json rooms_source = "manual" | "auto"
2) 그 면 근처의 COLMAP 점으로 실제 면 위치를 다시 맞춘 뒤 (walls/refine.py, 줄자 도면 오차·축척 오차 흡수)
3) 흰 벽처럼 점이 없는 면에 사진 색으로 초기 점을 심어 data_seed/ 를 만든다 (walls/seed.py).
   맞춘 면(fit source "fit"·"infer")에만 심음: 도면 그대로인 면은 실제 위치를 몰라 실제 벽 앞·뒤에 가짜 면을 만듦.
   "fit_scaled"(축척으로 옮겨 넓힌 탐색으로 맞춘 먼 끝 벽, walls.scale_search)는 walls.seed_scaled 일 때만 (seed_sources).
   planes.json scale_check: 마주 보는 맞춘 면 쌍의 맞춘 폭/도면 폭 (2% 넘게 다르면 경고, 동선 축척 오차).
   planes.json plan_align: 맞춘 면 -> 도면 면 닮음 변환 (줄자 도면을 축척·수평 기준으로, walls/plan_align.py).
   학습·snap 은 모델 좌표 그대로, merge 가 walls.plan_align 이면 구간 PLY 에 곱함 (원본은 그대로).
   planes.json source_identity (사진 수 + images.bin sha1) 로 train 이 data_seed 가 지금 모델에서 나왔는지 확인.
   학습기는 data_seed/ 가 있으면 그걸 읽음 (stages/train.py). 원본 data/, data_clean/ 은 그대로.
4) walls.depth_seed (12-05, 기본 끔): register.lingbot_depth 가 만든 colmap/depth_points.npz 에서 맞춘 면(fit·infer·fit_scaled)
   또는 깊이 바닥·천장(colmap/depth_planes.json)에서 depth_seed_plane_tol 안인 점만, SfM·면 초기 점이 적은 칸에 하나씩
   (depth_cues.seed_from_depth) -> data_seed 에 같이 넣음. planes.json depth_seed 에 수·이유
학습 뒤 벽에 붙이기는 stages/snap.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import schemas
from ..colmap import model as cmodel
from ..colmap.runner import move_aside
from ..walls import planes as wp
from .base import Stage, StageContext, StageResult
from .diagnose import link_images, model_in_plan_coords


def source_dir(ctx: StageContext) -> Path:
    p = ctx.paths
    return p.data_clean if (p.data_clean / "sparse" / "0").exists() else p.data


def walls_apply(ctx: StageContext) -> bool:
    return ctx.project.cfg.walls.enabled and ctx.project.has_space and model_in_plan_coords(ctx)


def model_identity(model_dir: Path) -> dict | None:
    """COLMAP 모델 폴더의 정체: 사진 수 + images.bin sha1 (data_seed 가 지금 data_clean 에서 만든 것인지 확인용)."""
    import hashlib
    ib = Path(model_dir) / "images.bin"
    if not ib.exists():
        return None
    h = hashlib.sha1()
    with open(ib, "rb") as f:
        n_images = int.from_bytes(f.read(8), "little")
        f.seek(0)
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"n_images": n_images, "images_bin_sha1": h.hexdigest()}


def seed_sources(wc) -> tuple[str, ...]:
    """초기 점을 심을 면의 fit source. "fit_scaled"(축척으로 옮겨 넓힌 탐색으로 맞춘 먼 면)는 walls.seed_scaled 일 때만:
    점 기준(inlier·덮임·기울기)은 같지만 탐색 폭이 최대 1.5 m 라 유리문·가구 앞면·문 너머 벽을 잡았을 위험이 남고,
    잘못 심은 면은 학습에 가짜 벽으로 굳음 (안 심으면 지금과 같음 = 손해 없음). snap·repair 도 이 면은 안 씀."""
    return ("fit", "infer", "fit_scaled") if getattr(wc, "seed_scaled", False) else ("fit", "infer")


def seed_usable(ctx: StageContext) -> tuple[bool, str]:
    """train 이 data_seed 를 써도 되는지와 이유. 조건: 벽 기능이 이 구간에 적용(도면 좌표·walls.enabled)되고
    walls.seed 가 켜져 있고, planes.json 에 적힌 원본 모델 정체가 지금 data_clean(없으면 data) 모델과 같음."""
    p = ctx.paths
    if not (p.data_seed / "sparse" / "0").exists():
        return False, "data_seed 없음"
    if not walls_apply(ctx):
        return False, "벽 기능이 이 구간에 적용 안 됨 (walls.enabled 꺼짐 또는 도면 좌표 아님)"
    if not (ctx.project.cfg.walls.seed or ctx.project.cfg.walls.depth_seed):
        return False, "walls.seed·depth_seed 꺼짐"
    if not p.planes_json.exists():
        return False, "walls/planes.json 없음"
    try:
        rec = schemas.read_json(p.planes_json).get("source_identity")
    except Exception as e:  # noqa: BLE001
        return False, f"planes.json 읽기 실패 {e}"
    now = model_identity(source_dir(ctx) / "sparse" / "0")
    if not rec or rec != now:
        return False, "data_seed 를 만든 원본 모델이 지금 data_clean 과 다름 (diagnose·register 를 다시 돌림?)"
    return True, "ok"


def seethrough_stats(ctx: StageContext, ply_path: Path) -> dict | None:
    """학습 결과 PLY 의 '벽 비침 %' (walls/repair.wall_seethrough, 맞춘 면만, 학습 카메라 광선 확인 = '학습 시점')
    + "novel": '새 시점 비침 %' (repair.novel_seethrough: 학습 카메라를 옆 ±0.5 m·위아래 ±0.3 m·좌우 ±30도·아래로 돌린
    새 시점 광선, 면 종류별. 12-04: 학습 시점만으로는 복도 1·2 가 0.0% 인데 뷰어에서 벽·바닥이 비쳤음)
    + "vr" (walls.vr_seethrough, walls/vrview.vr_seethrough): 동선 둘레 눈높이 1.6·1.2 m 에서 벽 정면·바닥 아래를 본 광선 중
    면 ±walls.vr_band 안 덮임 < 0.5 / < 0.9 비율, 뒤쪽 안개·바닥 아래 거울상이 가린 비율, 최악 면.
    도면 좌표 구간이고 walls/planes.json 이 지금 모델에서 나왔을 때만 (아니면 None). 실패해도 학습은 안 멈춤."""
    p = ctx.paths
    if not walls_apply(ctx) or not p.planes_json.exists():
        return None
    from ..walls import repair
    from .snap import fitted_planes, load_planes
    try:
        all_planes, fit, d = load_planes(p)
        src = source_dir(ctx)
        if d.get("source_identity") != model_identity(src / "sparse" / "0"):
            ctx.log("벽 비침 % 건너뜀: planes.json 을 만든 모델이 지금 data_clean 과 다름")
            return None
        planes = fitted_planes(all_planes, fit)
        if not planes:
            return None
        m = cmodel.read_model(src / "sparse" / "0")
        ims = list(m.images.values())
        cams = np.array([im.center for im in ims]) if ims else None
        from .. import plyio
        ply = plyio.read(ply_path)
        r = repair.wall_seethrough(ply, planes, cams)
        out = {"walls_pct": r["walls_pct"], "all_pct": r["all_pct"], "cell": r["cell"], "min_cover": r["min_cover"],
               "faces": r["faces"], "seconds": r["seconds"]}
        if cams is not None:
            try:
                views = repair.novel_views(cams, np.array([im.R for im in ims]), planes)
                out["novel"] = repair.novel_seethrough(ply, planes, views)
            except Exception as e:  # noqa: BLE001
                ctx.log(f"경고: 새 시점 비침 % 계산 실패 {e}")
            wc = ctx.project.cfg.walls
            if wc.vr_seethrough:      # 12-04 N1: VR 눈높이 시점 + 면 ±vr_band 만 막힘 (walls/vrview.py)
                try:
                    from ..walls import vrview
                    vv = vrview.vr_views(planes, cams, np.array([im.R for im in ims]))
                    out["vr"] = vrview.vr_seethrough(ply, planes, vv, band=wc.vr_band)
                except Exception as e:  # noqa: BLE001
                    ctx.log(f"경고: VR 시점 비침 % 계산 실패 {e}")
        return out
    except Exception as e:  # noqa: BLE001
        ctx.log(f"경고: 벽 비침 % 계산 실패 {e}")
        return None


class Walls(Stage):
    name = "walls"
    invalidate_when_skipped = True

    def applies(self, ctx: StageContext) -> bool:
        return walls_apply(ctx)

    def outputs(self, ctx: StageContext) -> list[Path]:
        p = ctx.paths
        outs = [p.planes_json]
        if ctx.project.cfg.walls.seed or ctx.project.cfg.walls.depth_seed:
            outs.append(p.data_seed / "sparse" / "0")
        return outs

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.walls, ctx.paths.data_seed]

    def run(self, ctx: StageContext) -> StageResult:
        from ..walls import refine, seed

        p, wc = ctx.paths, ctx.project.cfg.walls
        src = source_dir(ctx)
        if not (src / "sparse" / "0").exists():
            return StageResult(False, "data_clean/ 또는 data/ 에 COLMAP 모델 없음 (diagnose 먼저)")
        m = cmodel.read_model(src / "sparse" / "0")
        from ..colmap.scale_cue import plan_for_section
        plan, kz = plan_for_section(schemas.load_plan(ctx.project.plan_json), p.colmap)
        if kz:
            ctx.log(f"도면 크기 추정: 천장·문 높이를 도면 좌표로 x{kz:.3f} (카메라 높이 기준)")
        centers = np.array([im.center for im in m.images.values()]) if m.images else np.zeros((0, 3))
        from .. import scope
        try:
            rooms, rooms_source, scope_rec = scope.resolve(plan, ctx.section, p, centers, ctx.log)
        except scope.ScopeError as e:
            return StageResult(False, str(e))
        if not rooms:
            return StageResult(False, "카메라가 들어 있는 방이 없음 (도면 좌표가 맞는지 diagnose.json outside_space 확인, "
                                      "또는 GUI 동선 탭에서 촬영 범위를 직접 고름)")
        if rooms_source == "manual":
            inside = wp.cameras_in_rooms(plan, centers, rooms)
            ctx.log(f"촬영 범위 수동({scope_rec['origin']}): {rooms} (자동이면 {scope_rec['rooms_auto']}), "
                    f"카메라 {inside:.0%} 가 그 안")
            if len(centers) and inside < 0.5:
                ctx.log("경고: 카메라 절반 넘게가 고른 방 밖. 촬영 범위나 도면 좌표 확인")
            scope_rec["cameras_inside"] = round(inside, 3)
        planes = wp.planes_from_plan(plan, rooms)
        xyz = np.array([pt.xyz for pt in m.points.values()]) if m.points else np.zeros((0, 3))
        w = np.array([len(pt.track) for pt in m.points.values()], float) if m.points else None
        rep: dict = {}
        # 도면 크기가 추정이면(source.scale) 천장 높이(짐작 m)와 모델(도면 좌표) 높이를 비교하지 않음 (space/plan_scale.py)
        from ..space import plan_scale
        est = plan_scale.is_estimated(plan.source)
        skip_axes, skip_kinds = (("z",), ("ceiling",)) if est else ((), ())
        fitted, info = refine.refine_planes(planes, xyz, weights=w, search=wc.search,
                                            trust_plan_dims=wc.trust_plan_dims, scale_search=wc.scale_search,
                                            centers=centers, report=rep, scale_skip_axes=skip_axes)
        trusted = [q for q, i in zip(fitted, info) if i.get("source") in seed_sources(wc)]   # 초기 점은 맞춘 면에만
        before = refine.flatness(xyz, planes)
        after = refine.flatness(xyz, fitted)
        n_fit = sum(1 for i in info if i.get("source") in ("fit", "infer", "fit_scaled"))
        ctx.log(f"방 {rooms}: 면 {len(planes)}개 중 {n_fit}개를 정합 점으로 다시 맞춤")
        for i in info:
            if i.get("source") in ("fit", "fit_scaled") and abs(i.get("shift_m", 0)) >= 0.05:
                tag = " (축척으로 옮겨 넓힌 탐색)" if i["source"] == "fit_scaled" else ""
                ctx.log(f"  {i['id']}: 도면보다 {i['shift_m'] * 100:+.0f}cm, 기울기 {i.get('tilt_deg', 0):.1f}도{tag}")
        # 축척 확인: 2차 탐색에 쓴 것(fit 만)과 최종(fit + fit_scaled, 먼 끝 벽 쌍까지)
        sc = refine.scale_check(planes, fitted, info, sources=("fit", "fit_scaled"), skip_axes=skip_axes)
        sc["used_for_search"] = rep.get("scale_check", {}).get("scale")
        if sc["warn"]:
            ctx.log("경고: " + sc["message"])
        # 도면 벽을 축척·수평 기준으로: 맞춘 면 -> 도면 면 닮음 변환 (기록만, merge 가 walls.plan_align 이면 곱함)
        from ..walls import plan_align
        pal = plan_align.fit_plan_align(planes, fitted, info, centers=centers, skip_kinds=skip_kinds)
        pal["enabled"] = bool(wc.plan_align)
        ctx.log(pal["message"] + ("" if wc.plan_align else " (walls.plan_align 꺼짐: merge 에서 안 씀)"))
        p.walls.mkdir(parents=True, exist_ok=True)
        out = {"version": schemas.VERSION, "rooms": rooms, **scope_rec, "source_model": src.name,
               "source_identity": model_identity(src / "sparse" / "0"),
               "planes": [wp.plane_to_json(q) for q in fitted],
               "plan_planes": [wp.plane_to_json(q) for q in planes],
               "fit": info, "room_widths": refine.room_widths(planes, fitted), "scale_check": sc,
               "scale_search": rep.get("scale_search"),
               "plan_align": pal,
               "points_flatness_before": before, "points_flatness_after": after}

        msg = f"면 {len(planes)}개 (맞춤 {n_fit})"
        if sc["warn"]:
            msg += f", 축척 경고 {sc['scale']:.3f}"
        if wc.seed or wc.depth_seed:
            seed_dir = p.data_seed
            if seed_dir.exists():
                ctx.log(f"끝나지 않은 data_seed -> {move_aside(seed_dir).name}")
            try:
                if not wc.seed:
                    sxyz, srgb = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
                    sinfo = {"n_added": 0, "reason": "walls.seed 꺼짐"}
                elif trusted:
                    sxyz, srgb, sinfo = seed.seed_points(trusted, m, src / "images", spacing=wc.seed_spacing)
                else:
                    sxyz, srgb = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
                    sinfo = {"n_added": 0, "reason": "맞춘 면 없음"}
                sinfo["planes"] = [q.id for q in trusted]
                dxyz, drgb = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
                if wc.depth_seed:
                    dxyz, drgb, dinfo = self._depth_seed(ctx, m, plan, rooms, fitted, info, xyz, sxyz)
                    out["depth_seed"] = dinfo
                    msg += f", 깊이 초기 점 {len(dxyz):,}개"
                seed.write_seeded_model(m, np.concatenate([sxyz, dxyz]), np.concatenate([srgb, drgb]),
                                        seed_dir / "sparse" / "0_tmp")
                link_images(src / "images", seed_dir / "images")
                (seed_dir / "sparse" / "0_tmp").rename(seed_dir / "sparse" / "0")
            except Exception as e:  # noqa: BLE001
                old = move_aside(seed_dir)
                return StageResult(False, f"초기 점 심기 실패: {e} (중간 결과 {old.name if old else '-'})")
            out["seed"] = sinfo
            msg += f", 초기 점 {len(sxyz):,}개 추가 (기존 {len(m.points):,})"
        schemas.write_json(p.planes_json, out)
        return StageResult(True, msg, self.outputs(ctx))

    @staticmethod
    def _depth_seed(ctx: StageContext, m, plan, rooms, fitted, info, sfm_xyz, plane_seed_xyz):
        """walls.depth_seed: colmap/depth_points.npz -> 초기 점 (xyz, rgb, 기록). 없거나 실패하면 0개 + 이유 (단계는 안 멈춤)."""
        from .. import depth_cues as dc
        p, wc = ctx.paths, ctx.project.cfg.walls
        none = np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
        f = p.colmap / dc.DEPTH_POINTS
        if not f.exists():
            ctx.log("경고: walls.depth_seed 인데 colmap/depth_points.npz 없음 (register.lingbot_depth: true 로 register 먼저)")
            return (*none, {"n_added": 0, "reason": "depth_points.npz 없음"})
        try:
            dp = dc.load_points(f)
            planes_ok = [q for q, i in zip(fitted, info) if i.get("source") in ("fit", "infer", "fit_scaled")]
            horiz = []
            fp = p.colmap / dc.DEPTH_PLANES
            if fp.exists():
                rec = schemas.read_json(fp)
                polys = {r.id: [tuple(map(float, q)) for q in r.floor] for r in plan.rooms}
                groups = [(rid, g) for rid, g in (rec.get("rooms") or {}).items() if rid in rooms]
                if not groups and rec.get("section"):
                    groups = [(None, rec["section"])]
                for rid, g in groups:
                    for kind in ("floor", "ceiling"):
                        if g.get(f"{kind}_z") is not None:
                            horiz.append({"kind": kind, "z": float(g[f"{kind}_z"]), "polygon": polys.get(rid)})
            names = {im.name for im in m.images.values()}
            dxyz, drgb, dinfo = dc.seed_from_depth(
                dp, planes_ok, sfm_xyz, plane_seed_xyz, horizontal=horiz, cell=wc.depth_seed_cell,
                min_sfm=wc.depth_seed_min_sfm, max_frac=wc.depth_seed_max_frac, plane_tol=wc.depth_seed_plane_tol,
                min_frames=wc.depth_seed_min_frames, names=names)
            dinfo["planes"] = [q.id for q in planes_ok]
            dinfo["horizontal"] = horiz and [{k: h[k] for k in ("kind", "z")} for h in horiz]
        except Exception as e:  # noqa: BLE001
            ctx.log(f"경고: 깊이 초기 점 실패 ({e}) -> 0개")
            return (*none, {"n_added": 0, "reason": str(e)[:300]})
        ctx.log(f"깊이 초기 점 {dinfo['n_added']:,}개 (면에 맞는 칸 {dinfo.get('cells_on_plane', 0):,}, 면과 안 맞아 뺀 칸 "
                f"{dinfo.get('cells_off_plane', 0):,}, SfM 많아 건너뛴 칸 {dinfo.get('cells_dense_skipped', 0):,}, "
                f"상한 {dinfo.get('cap', 0):,})")
        return dxyz, drgb, dinfo
