"""6. 합치기 (담당 C, 프로젝트 범위). 구간별 최종 PLY -> merged/building.ply + layout.json

구간 PLY: 유효한 train/<run>/finetune/splat_ft.ply > fill/holes_backdrop.ply > 최신 train/<학습기>_<프리셋>[_N] 의 best_ply.
구간 변환(모델 좌표 -> 건물 좌표, 4x4):
1. 공간 정합 구간 (plan.json + 구간 register.json mapper = pose_prior_mapper): 이미 도면 좌표 -> 단위 행렬.
   walls.plan_align 이고 walls/planes.json plan_align.apply 면 그 닮음 변환 (마주 보는 맞춘 면 쌍으로 동선 축척 오차·
   기울기를 줄자 도면에 맞춤, plan_align_matrix). source "floorplan+walls".
   plan.json 의 문 근처에서 겹치는 구간끼리 작은 강체 정렬(점-점 ICP, 회전 3도·이동 0.3m 이하,
   나아지지 않으면 변환 안 함). 첫 구간이 기준, 뒤 구간을 앞 구간에 맞춤.
2. 아니면 사용자가 둔 merged/layout.json:
   - IndoorGS 형식 {"version":1, "sections": {"<구간>": {"matrix_4x4": [[..]]}}}
   - 또는 tools/layout_v4.json 형식 {"<키>": {"matrix_4x4": [[..]], ...}}. 키가 구간 이름과 다르면
     최상위 "section_keys": {"<구간>": "<키>"} 로 이어 줌. p_건물 = M[:3,:3] p + M[:3,3] (realign_layout.py 와 같은 수식).
     unity_fix_4x4 (Unity 좌표에서 나중에 곱하던 보정)는 적용하지 않고 layout.json notes 에 적음.
3. 구간이 하나뿐이면 단위 행렬.
겹치는 곳 자르기 (merge.crop_to_scope, 도면 좌표 구간이 둘 이상일 때만): 구간마다 촬영 범위 방(scope.json·project.yaml
rooms = "manual", 없으면 카메라가 들어 있는 방 = "auto", scope.py)의 바닥 다각형 + crop_margin 밖 스플랫 중심을 뺌
(복도 영상이 문 너머로 본 방 = 그 방 구간과 중복). 범위 방의 문 중심 수평 문 폭/2 + crop_door 안은 늘 남김 (이음매).
높이로는 안 자름. 구간 변환(plan_align·ICP)을 곱한 도면 좌표에서 판정. 입력 PLY 는 그대로, layout.json sections[].crop 에
kept·dropped 기록. layout.json 배치(도면 좌표 아님) 구간은 안 자름.
쓰기 전에 사용자가 둔 layout.json 은 merged/layout_input_<시각>.json 으로 옮겨 보존.
"""
from __future__ import annotations

import datetime as dt
import math
import shutil
import warnings
from pathlib import Path

import numpy as np

from .. import plyio, schemas
from ..fillcore import align
from .base import Stage, StageContext, StageResult

DOOR_RADIUS = 1.5      # 문 중심에서 이 수평 거리 안 스플랫을 ICP 에 씀 (m)
ICP_MAX_PTS = 20000
ICP_MIN_PTS = 200


def section_ply(project, sec, paths) -> Path:
    """유효한 재학습 결과(train/<run>/finetune/splat_ft.ply) > fill/holes_backdrop.ply > 최신 학습 (_2, _3 ...) 의
    메운 것 > 정리한 것 > 벽에 붙인 것 > splat.ply (설정·시각·입력 확인, stages/finetune.section_ply)."""
    from .finetune import section_ply as pick
    return pick(project, paths)


def read_layout(path: Path, names: list[str]) -> tuple[dict[str, np.ndarray], list[str]]:
    """{구간: 4x4}, 메모. 형식은 모듈 주석."""
    d = schemas.read_json(path)
    notes = []
    if isinstance(d.get("sections"), dict):
        table, keys = d["sections"], {n: n for n in names}
        fmt = "indoorgs"
    else:
        table = {k: v for k, v in d.items() if isinstance(v, dict) and "matrix_4x4" in v}
        keys = {n: str(d.get("section_keys", {}).get(n, n)) for n in names}
        fmt = "layout_v4"
    out = {}
    for n in names:
        e = table.get(keys[n])
        if e is None:
            continue
        M = np.array(e["matrix_4x4"], float)
        plyio.similarity_parts(M)             # 닮음 변환인지 검사 (아니면 ValueError)
        out[n] = M
        if "unity_fix_4x4" in e:
            notes.append(f"{n}: unity_fix_4x4 는 적용 안 함 (Unity 좌표에서 따로 곱하던 보정)")
    notes.insert(0, f"입력 layout 형식: {fmt}")
    return out, notes


def door_points(ply: plyio.GaussianPly, door, plan, seed: int = 0, matrix: np.ndarray | None = None) -> np.ndarray:
    """문 중심 수평 DOOR_RADIUS 안, 바닥~문 높이+0.5m, 불투명도 > 0.5 인 스플랫 중심 (최대 ICP_MAX_PTS).
    matrix: 구간 배치(4x4, 예: plan_align)를 먼저 곱한 위치로 고름 (돌려주는 점도 그 좌표)."""
    rooms = [r for r in plan.rooms if r.id in door.rooms]
    fz = min((r.floor_z for r in rooms), default=0.0)
    P = ply.xyz if matrix is None else align.apply(matrix, ply.xyz)
    m = (np.hypot(P[:, 0] - door.center[0], P[:, 1] - door.center[1]) < DOOR_RADIUS) \
        & (P[:, 2] > fz - 0.2) & (P[:, 2] < fz + door.height + 0.5) & (ply.opacity() > 0.5)
    Q = P[m]
    if len(Q) > ICP_MAX_PTS:
        Q = Q[np.random.default_rng(seed).choice(len(Q), ICP_MAX_PTS, replace=False)]
    return Q


def refine_at_doors(names: list[str], door_pts: dict[str, dict[str, np.ndarray]], log=lambda m: None,
                    **icp_kw) -> dict[str, tuple[np.ndarray, dict]]:
    """door_pts[구간][문 id] = 점. 첫 구간 기준, 뒤 구간을 이미 정한 앞 구간에 맞춤.
    반환 {구간: (보정 4x4, 기록)}"""
    out: dict[str, tuple[np.ndarray, dict]] = {}
    for i, n in enumerate(names):
        if i == 0:
            out[n] = (np.eye(4), {"icp": "기준 구간"})
            continue
        best = None
        for m in names[:i]:
            for did, P in door_pts.get(n, {}).items():
                Q = door_pts.get(m, {}).get(did)
                if Q is None or len(P) < ICP_MIN_PTS or len(Q) < ICP_MIN_PTS:
                    continue
                k = min(len(P), len(Q))
                if best is None or k > best[0]:
                    best = (k, m, did)
        if best is None:
            out[n] = (np.eye(4), {"icp": "겹치는 문 없음"})
            continue
        _, m, did = best
        T, info = align.icp(door_pts[n][did], align.apply(out[m][0], door_pts[m][did]), **icp_kw)
        rec = {"icp_door": did, "icp_to": m, **info}
        if T is None:
            log(f"{n}: 문 {did} 에서 {m} 에 맞추기 안 함 ({info.get('reason')})")
            out[n] = (np.eye(4), rec)
        else:
            log(f"{n}: 문 {did} 에서 {m} 에 맞춤 (회전 {info['rot_deg']}도, 이동 {info['trans']}m, "
                f"거리 중앙값 {info['median_before']} -> {info['median_after']})")
            out[n] = (T, rec)
    return out


def plan_align_matrix(project, paths) -> tuple[np.ndarray | None, str]:
    """도면 좌표 구간의 walls/planes.json plan_align (맞춘 면 -> 도면 면 닮음 변환, walls/plan_align.py).
    쓰는 조건: walls.plan_align 켜짐, planes.json 이 있고 plan_align.apply, planes.json 의 원본 모델 정체가
    지금 data_clean(없으면 data) 과 같음 (학습한 PLY 와 같은 모델 좌표). 돌려줌 (4x4 또는 None, 이유)."""
    if not project.cfg.walls.plan_align:
        return None, "walls.plan_align 꺼짐"
    if not paths.planes_json.exists():
        return None, "walls/planes.json 없음"
    try:
        d = schemas.read_json(paths.planes_json)
    except Exception as e:  # noqa: BLE001
        return None, f"planes.json 읽기 실패 {e}"
    pal = d.get("plan_align") or {}
    if not pal:
        return None, "planes.json 에 plan_align 없음 (walls 를 다시 돌리면 생김)"
    if not pal.get("apply"):
        return None, "적용 안 함: " + str(pal.get("message", ""))
    from .walls import model_identity
    src = paths.data_clean if (paths.data_clean / "sparse" / "0").exists() else paths.data
    if d.get("source_identity") != model_identity(src / "sparse" / "0"):
        return None, "planes.json 을 만든 모델이 지금 data_clean 과 다름 (walls 다시)"
    M = np.asarray(pal["matrix_4x4"], float)
    plyio.similarity_parts(M)
    return M, (f"축척 {pal.get('scale')}, 회전 {pal.get('rot_deg')}도, 이동 {pal.get('shift_m')} m, "
               f"면 잔차 RMS {pal.get('rms_before_m')} -> {pal.get('rms_after_m')} m")


def scope_rooms(sec, paths, plan, log=lambda m: None) -> tuple[list[str], str, dict]:
    """자를 범위 방. 수동(scope.resolve) > walls/planes.json rooms(자동으로 만든 것) > 카메라 위치. 기록 dict."""
    from .. import scope
    rooms, source, rec = scope.resolve(plan, sec, paths, None, log)      # 수동 아니면 rooms = []
    if source == "manual":
        return rooms, source, rec
    if paths.planes_json.exists():
        try:
            d = schemas.read_json(paths.planes_json)
            if d.get("rooms_source", "auto") == "auto" and d.get("rooms"):
                ok, _ = scope.check_rooms(plan, d["rooms"])
                if ok:
                    return ok, "auto", {"rooms_source": "auto", "basis": "walls/planes.json"}
        except Exception:  # noqa: BLE001
            pass
    from ..walls.planes import rooms_for_cameras
    C = scope.camera_centers(paths)
    if C is None or not len(C):
        return [], "auto", {"rooms_source": "auto", "basis": "카메라 없음 (정합 모델 없음)"}
    return rooms_for_cameras(plan, C), "auto", {"rooms_source": "auto", "basis": "cameras"}


def crop_mask(P: np.ndarray, plan, rooms, margin: float, door_m: float) -> tuple[np.ndarray, list[str]]:
    """도면 좌표 점 P (N, 3) 중 rooms 바닥 다각형 + margin 안, 또는 그 방들 문 근처(문 폭/2 + door_m)인 것. (mask, 문 id)"""
    from ..walls.planes import DOOR_TOL_ROOM, in_polygon
    keep = np.zeros(len(P), bool)
    polys = [r.floor for r in plan.rooms if r.id in rooms]
    for poly in polys:
        keep |= in_polygon(P[:, 0], P[:, 1], poly, margin)
    doors = []
    for d in plan.doors:
        mine = bool(set(d.rooms) & set(rooms)) if d.rooms else any(
            in_polygon(np.array([d.center[0]]), np.array([d.center[1]]), poly, DOOR_TOL_ROOM)[0] for poly in polys)
        if mine:
            keep |= np.hypot(P[:, 0] - d.center[0], P[:, 1] - d.center[1]) < d.width / 2 + door_m
            doors.append(d.id)
    return keep, doors


def scale_correction(project, secs, on_plan: list[str], layout: dict, log=lambda m: None) -> dict:
    """실제 크기 자동 (colmap/scale_cue.py). 도면 축척이 추정(plan.json source.scale)이고 scale.auto 면
    구간별 카메라 높이 단서(register.json scale_cue.cue.k = 모델/실제)에 구간 변환 축척(plan_align·ICP)을 곱해
    도면 좌표/실제 k_i 를 모으고 도면 추정 사전과 합쳐(scale_cue.combine) factor = 1/k 를 구함.
    돌려줌 layout.json "scale" 기록. "applied" 면 모든 구간 변환 앞에 원점 기준 factor 배 (바닥 z = 0 은 그대로)."""
    from ..colmap import scale_cue
    from ..space import plan_scale
    if not (project.has_space and on_plan):
        return {"applied": False, "reason": "도면 좌표 구간 없음"}
    plan = schemas.load_plan(project.plan_json)
    pinfo = plan_scale.plan_scale_info(plan.source)
    cues, per = [], {}
    for sec, paths in secs:
        if sec.name not in on_plan:
            continue
        f = paths.colmap / "register.json"
        rec = (schemas.read_json(f).get("scale_cue") or {}) if f.exists() else {}
        cue = rec.get("cue")
        if not cue:
            per[sec.name] = {"used": False, "reason": rec.get("reason", "카메라 높이 기록 없음 (register 다시 돌리면 생김)")}
            continue
        sM = float(np.cbrt(np.linalg.det(np.asarray(layout[sec.name]["matrix"], float)[:3, :3])))
        k = float(cue["k"]) * sM
        cues.append({"k": k, "rel_sigma": float(cue["rel_sigma"])})
        per[sec.name] = {"used": True, "k_model": cue["k"], "section_scale": round(sM, 5), "k_plan": round(k, 5),
                         "rel_sigma": cue["rel_sigma"], "h_model": cue.get("h_model"), "h_assumed": cue.get("h_assumed")}
    comb = scale_cue.combine(pinfo["rel_sigma"], cues)
    out = {"plan_scale": pinfo, "sections": per, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in comb.items()}}
    if pinfo["source"] == "measured":
        out.update(applied=False, factor=1.0, reason="도면이 실측 크기 (예전 그대로, 카메라 높이는 확인용)")
        if cues and abs(math.log(comb.get("k_cues", 1.0))) > 0.15:
            out["warn"] = f"카메라 높이로 보면 도면 크기가 {comb['k_cues']:.2f} 배: 도면 치수나 path.json camera_height 확인"
            log("참고: " + out["warn"])
        return out
    if not project.cfg.scale.auto:
        out.update(applied=False, factor=1.0, reason="scale.auto 꺼짐")
        return out
    if not cues:
        out.update(applied=False, factor=1.0, reason=comb["message"])
        log("경고: " + comb["message"])
        return out
    out["applied"] = True
    log(comb["message"])
    return out


class Merge(Stage):
    name = "merge"
    scope = "project"

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.project.building_ply, ctx.project.layout_json]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        # layout.json 은 다음 merge 의 입력이기도 함 -> 그대로 두고 run 이 layout_input_<시각>.json 으로 보존
        return [ctx.project.building_ply]

    def run(self, ctx: StageContext) -> StageResult:
        pr = ctx.project
        secs = pr.sections()
        names = [s.name for s, _ in secs]
        plys = {s.name: section_ply(pr, s, p) for s, p in secs}
        missing = [f"{n} ({p})" for n, p in plys.items() if not p.exists()]
        if missing:
            return StageResult(False, "구간 PLY 없음: " + ", ".join(missing))
        from .diagnose import paths_in_plan_coords
        on_plan = [s.name for s, p in secs if pr.has_space and paths_in_plan_coords(p)]
        user_layout, notes = {}, []
        if pr.layout_json.exists():
            try:
                user_layout, notes = read_layout(pr.layout_json, [n for n in names if n not in on_plan])
            except (ValueError, KeyError) as e:
                return StageResult(False, f"merged/layout.json 읽기 실패: {e}")
        layout: dict[str, dict] = {}
        pal_by = {s.name: plan_align_matrix(pr, p) for s, p in secs if s.name in on_plan}
        for n in names:
            if n in on_plan:
                M, why = pal_by[n]
                if M is not None:
                    layout[n] = {"matrix": M, "source": "floorplan+walls", "plan_align": why}
                    ctx.log(f"{n}: 도면 벽 기준 변환 적용 ({why})")
                else:
                    layout[n] = {"matrix": np.eye(4), "source": "floorplan", "plan_align": why}
            elif n in user_layout:
                layout[n] = {"matrix": user_layout[n], "source": "layout.json"}
            elif len(names) == 1:
                layout[n] = {"matrix": np.eye(4), "source": "single"}
        lost = [n for n in names if n not in layout]
        if lost:
            return StageResult(False, f"배치가 없는 구간 {lost}: 도면 정합(plan.json + pose_prior_mapper)이나 "
                                      "merged/layout.json 에 구간별 matrix_4x4 를 넣을 것")
        # 문 근처 미세 정렬 (도면 좌표 구간끼리)
        plan = schemas.load_plan(pr.plan_json) if len(on_plan) > 1 else None
        if plan is not None:
            if plan.doors:
                pts = {}
                for n in on_plan:
                    ply = plyio.read(plys[n])
                    M0 = layout[n]["matrix"]
                    pts[n] = {d.id: door_points(ply, d, plan, matrix=None if np.allclose(M0, np.eye(4)) else M0)
                              for d in plan.doors}
                    del ply
                for n, (T, rec) in refine_at_doors(on_plan, pts, ctx.log).items():
                    layout[n]["matrix"] = T @ layout[n]["matrix"]
                    layout[n].update(rec)
                    if not np.allclose(T, np.eye(4)):
                        layout[n]["source"] += "+icp"
        # 겹치는 곳 자르기 (도면 좌표 구간이 둘 이상)
        masks: dict[str, np.ndarray] = {}
        mc = pr.cfg.merge
        if mc.crop_to_scope and plan is not None:
            secmap = {s.name: (s, p) for s, p in secs}
            for n in on_plan:
                try:
                    rooms, src_kind, rec = scope_rooms(*secmap[n], plan, ctx.log)
                except Exception as e:  # noqa: BLE001  (scope.ScopeError, scope.json 오류)
                    return StageResult(False, f"{n}: 촬영 범위 오류: {e}")
                if not rooms:
                    layout[n]["crop"] = {"applied": False, **rec, "reason": "범위 방 없음"}
                    notes.append(f"{n}: 자르지 않음 (범위 방 없음, {rec.get('basis', '')})")
                    continue
                M = layout[n]["matrix"]
                P = plyio.read_xyz(plys[n])
                if not np.allclose(M, np.eye(4)):
                    P = align.apply(M, P)
                keep, doors = crop_mask(P, plan, rooms, mc.crop_margin, mc.crop_door)
                k, dropped = int(keep.sum()), int(len(keep) - keep.sum())
                masks[n] = keep
                layout[n]["crop"] = {"applied": True, "rooms": rooms, **rec, "doors_kept": doors,
                                     "margin_m": mc.crop_margin, "door_m": mc.crop_door,
                                     "kept": k, "dropped": dropped}
                msg = (f"{n}: 범위 밖 스플랫 {dropped:,}개 뺌, {k:,}개 남김 (방 {rooms}, {src_kind}, "
                       f"여유 {mc.crop_margin} m, 문 {doors})")
                notes.append(msg)
                ctx.log(msg)
                del P
        elif mc.crop_to_scope and on_plan:
            notes.append("자르지 않음: 도면 좌표 구간이 하나뿐 (겹칠 구간 없음)")
        elif not mc.crop_to_scope and len(on_plan) > 1:
            notes.append("자르지 않음: merge.crop_to_scope 꺼짐")
        # 실제 크기 (도면 축척이 추정일 때): 모든 구간에 원점 기준 같은 배율 (자르기는 도면 좌표에서 끝남)
        scale_rec = scale_correction(pr, secs, on_plan, layout, ctx.log)
        if scale_rec.get("applied"):
            S = np.diag([scale_rec["factor"]] * 3 + [1.0])
            for n in names:
                layout[n]["matrix"] = S @ layout[n]["matrix"]
            notes.append(scale_rec["message"])
        elif scale_rec.get("warn"):
            notes.append(scale_rec["warn"])
        # 합치기
        items = [(plys[n], None if np.allclose(layout[n]["matrix"], np.eye(4)) else layout[n]["matrix"]) for n in names]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", plyio.ShNotRotatedWarning)
            res = plyio.merge_files(pr.building_ply, items,
                                    comments=["comment IndoorGS merged building", "comment Vertical axis: see layout.json"],
                                    masks=[masks.get(n) for n in names])
        for w in {str(w.message) for w in caught}:
            ctx.log("경고: " + w)
            notes.append(w)
        if pr.layout_json.exists():
            keep = pr.merged / f"layout_input_{dt.datetime.now():%Y%m%d_%H%M%S}.json"
            shutil.move(str(pr.layout_json), str(keep))
            notes.append(f"입력 layout.json 은 {keep.name} 로 옮겨 보존")
        out = {"version": 1, "count": res["count"], "notes": notes, "scale": scale_rec, "sections": {}}
        for n, k in zip(names, res["parts"]):
            e = layout[n]
            out["sections"][n] = {"matrix_4x4": [[round(float(v), 8) for v in row] for row in e["matrix"]],
                                  "source": e["source"], "ply": str(plys[n]), "count": k,
                                  **{a: b for a, b in e.items() if a not in ("matrix", "source")}}
        schemas.write_json(pr.layout_json, out)
        return StageResult(True, f"{len(names)}개 구간 {res['count']:,}개 스플랫", [pr.building_ply, pr.layout_json])
