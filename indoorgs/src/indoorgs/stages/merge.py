"""6. 합치기 (담당 C, 프로젝트 범위). 구간별 최종 PLY -> merged/building.ply + layout.json

구간 PLY: 유효한 train/<run>/finetune/splat_ft.ply > fill/holes_backdrop.ply > 최신 train/<학습기>_<프리셋>[_N] 의 best_ply.
구간 변환(모델 좌표 -> 건물 좌표, 4x4):
1. 공간 정합 구간 (plan.json + 구간 register.json mapper = pose_prior_mapper): 이미 도면 좌표 -> 단위 행렬.
   walls.plan_align 이고 walls/planes.json plan_align.apply 면 그 닮음 변환 (마주 보는 맞춘 면 쌍으로 동선 축척 오차·
   기울기를 줄자 도면에 맞춤, plan_align_matrix). source "floorplan+walls".
   이어서 (12-01 실제 영상 복도 1·2 뒤, seams.py, merge.level_floor·seam_align 기본 켬) 구간 순서대로
   바닥 수평(스플랫 바닥 평면 -> 도면 floor_z, 기울기 3도·높이 0.3 m 까지) -> 수평 회전(주된 벽 방향 -> 도면 벽 방향,
   seam_max_yaw 까지) -> 뒤 구간은 앞 구간들과 이음부 벽 단면 상호상관으로 수평 이동(축마다 뚜렷할 때만, seam_max_shift 까지).
   layout.json sections[].level, seam, seam_correction_4x4 에 기록. source 에 "+seam".
   plan.json 의 문 근처에서 겹치는 구간끼리 작은 강체 정렬(점-점 ICP, 회전 3도·이동 0.3m 이하,
   나아지지 않으면 변환 안 함, merge.door_icp). 결과에서 수평 회전·수평 이동만 씀 (높이·기울기는 버림, icp_dropped_z_m:
   실제로 겹침이 적을 때 높이를 12 cm 틀어 놓았음). 첫 구간이 기준, 뒤 구간을 앞 구간에 맞춤.
2. 아니면 사용자가 둔 merged/layout.json:
   - IndoorGS 형식 {"version":1, "sections": {"<구간>": {"matrix_4x4": [[..]]}}}
   - 또는 tools/layout_v4.json 형식 {"<키>": {"matrix_4x4": [[..]], ...}}. 키가 구간 이름과 다르면
     최상위 "section_keys": {"<구간>": "<키>"} 로 이어 줌. p_건물 = M[:3,:3] p + M[:3,3] (realign_layout.py 와 같은 수식).
     unity_fix_4x4 (Unity 좌표에서 나중에 곱하던 보정)는 적용하지 않고 layout.json notes 에 적음.
3. 구간이 하나뿐이면 단위 행렬.
나누기 (merge.split = trajectory, 기본, 구간 둘 이상): 각 스플랫은 정합 카메라 중심이 수평으로 더 가까운 구간 것만 남김.
거리 차이 split_band(0.5 m) 안 이음부는 그 자리를 본 카메라가 많은 구간, split_bias {구간: m} 로 손 보정 (seams.split_owner).
카메라(정합 모델)가 없는 구간은 다 남김. layout.json sections[].split 에 kept·dropped. 배치를 곱한 뒤 판정.
예전 방식 겹치는 곳 자르기 (merge.crop_to_scope, 12-01 부터 기본 끔: 벽 색을 만들던 방 밖 스플랫까지 버려 검은 구멍,
같은 방을 두 구간이 가지면 겹침이 남음): 구간마다 촬영 범위 방(scope.json·project.yaml
rooms = "manual", 없으면 카메라가 들어 있는 방 = "auto", scope.py)의 바닥 다각형 + crop_margin 밖 스플랫 중심을 뺌.
범위 방의 문 중심 수평 문 폭/2 + crop_door 안은 늘 남김. 높이로는 안 자름. layout.json sections[].crop 에
kept·dropped 기록. 켜면 자른 뒤 나누기. layout.json 배치(도면 좌표 아님) 구간은 안 자름.
쓰기 전에 사용자가 둔 layout.json 은 merged/layout_input_<시각>.json 으로 옮겨 보존.
손 위치 (12-02, GUI "위치 손보기"): sections/<구간>/manual_offset.json {"dx", "dy", "yaw_deg", "pivot": [x, y]} 이 있으면
구간 변환(plan_align 등) 뒤·바닥 수평·이음부 맞춤 앞에 곱함 (도면 좌표 x' = R(yaw)(x - pivot) + pivot + (dx, dy)).
자동 이음부 맞춤은 거기서 다듬음 (2.5 m 넘게 어긋난 것을 사람이 대충 옮기면 됨). layout.json sections[].manual, source "+manual".
manual_offset.json 이 building.ply 보다 새것이면 merge 는 안 끝난 것으로 봄. 다시 돌 때 이전 building.ply 는 _prev_ 로.
이음부 사진 맞춤 (12-04, merge.seam_image_align 기본 켬, colmap/seam_register.py): 손 위치까지 곱한 시작 배치로 카메라가
seam_image_dist(3 m) 안에서 앞 구간과 가까운 뒤 구간(B)은 이음부 사진을 앞 구간(A) 모델에 image_registrator 로 붙여 닮음 변환 S
(B 모델 -> A 모델)를 구하고 M_B = M_A S (A 의 바닥 수평·ICP 등이 끝난 최종 배치에 이음). 되면 B 는 도면 기준 변환·바닥 수평·
벽 방향·이음부 이동·문 ICP 를 안 함 (그 대신). 안 되면(COLMAP 없음, 사진 부족, 잔차 큼, 시작 배치와 너무 다름) 예전 방식 그대로.
layout.json sections[].seam_image_align, source 에 "+seamimg". 시작 배치(도면·layout.json·손 위치)는 이음부 사진 고르기와
"너무 다름" 판정에만 쓰임 -> 손 위치·layout_v4 행렬은 대충이면 됨. 임시 작업 merged/seam_work/<B>__<A>/ (구간 출력은 안 건드림).
"""
from __future__ import annotations

import datetime as dt
import math
import shutil
import warnings
from pathlib import Path

import numpy as np

from .. import plyio, schemas, seams
from ..colmap import seam_register
from ..fillcore import align
from ..walls import planes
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
        if fmt == "indoorgs" and str(e.get("source", "")).startswith("room_hint"):
            continue                          # 방 힌트로 놓은 것은 매번 다시 구함 (찍은 방을 바꿀 수 있음)
        # 지난 merge 결과를 다시 읽을 때: 손 위치·자동 맞춤 전 시작 배치 (없으면 예전처럼 최종 행렬)
        M = np.array(e.get("input_matrix_4x4") or e["matrix_4x4"], float)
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
                    fixed: set | None = None, **icp_kw) -> dict[str, tuple[np.ndarray, dict]]:
    """door_pts[구간][문 id] = 점. 첫 구간 기준, 뒤 구간을 이미 정한 앞 구간에 맞춤.
    fixed: 맞추지 않는 구간 (이음부 사진 맞춤이 된 구간, 다른 구간의 기준으로는 씀).
    반환 {구간: (보정 4x4, 기록)}"""
    out: dict[str, tuple[np.ndarray, dict]] = {}
    for i, n in enumerate(names):
        if i == 0:
            out[n] = (np.eye(4), {"icp": "기준 구간"})
            continue
        if fixed and n in fixed:
            out[n] = (np.eye(4), {"icp": "이음부 사진 맞춤 구간이라 안 함"})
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


def section_geometry(secs, layout: dict) -> tuple[dict, dict]:
    """구간마다 맞춘 면(walls/planes.json, source fit·fit_scaled)과 카메라 중심 중앙 xy 를 지금 배치(layout 행렬)로 옮김.
    돌려줌 ({구간: [Plane]}, {구간: (x, y)}). planes.json·모델이 없는 구간은 빠짐 (known_length·일치 검사용)."""
    from ..colmap import known_length as kl
    from ..colmap import model as cm
    from ..walls.plan_align import apply_to_plane
    sp, ref = {}, {}
    for sec, paths in secs:
        if sec.name not in layout:
            continue
        M = np.asarray(layout[sec.name]["matrix"], float)
        try:
            if paths.planes_json.exists():
                d = schemas.read_json(paths.planes_json)
                fit = {f["id"]: f for f in d.get("fit", [])}
                pl = [planes.plane_from_json(q) for q in d["planes"]
                      if (fit.get(q["id"]) or {}).get("source") in kl.MEASURE_SOURCES]
                if pl:
                    sp[sec.name] = [apply_to_plane(M, q) for q in pl]
            mdir = next((dd / "sparse" / "0" for dd in (paths.data_clean, paths.data)
                         if (dd / "sparse" / "0" / "images.bin").exists()), None)
            if mdir is not None:
                ims = cm._read_images_bin(mdir / "images.bin")
                if ims:
                    C = np.array([im.center for im in ims.values()]) @ M[:3, :3].T + M[:3, 3]
                    ref[sec.name] = (float(np.median(C[:, 0])), float(np.median(C[:, 1])))
            if sec.name not in ref and sec.name in sp:        # 모델이 없으면 바닥 면 가운데 (없으면 면 원점 평균)
                fl = [q for q in sp[sec.name] if q.kind == "floor"]
                c = (fl[0].point(fl[0].size[0] / 2, fl[0].size[1] / 2) if fl
                     else np.mean([q.point(q.size[0] / 2, q.size[1] / 2) for q in sp[sec.name]], 0))
                ref[sec.name] = (float(c[0]), float(c[1]))
        except Exception:  # noqa: BLE001  (기록용 측정이라 merge 를 멈추지 않음)
            continue
    return sp, ref


def _scaled(sp: dict, ref: dict, f: float) -> tuple[dict, dict]:
    from ..walls.plan_align import apply_to_plane
    if f == 1.0:
        return sp, ref
    S = np.diag([f, f, f, 1.0])
    return ({k: [apply_to_plane(S, q) for q in v] for k, v in sp.items()},
            {k: (v[0] * f, v[1] * f) for k, v in ref.items()})


def scale_correction(project, secs, on_plan: list[str], layout: dict, log=lambda m: None) -> dict:
    """실제 크기 (colmap/scale_cue.py, colmap/known_length.py). 돌려줌 layout.json "scale" 기록.
    "applied" 면 모든 구간 변환 앞에 원점 기준 factor 배 (바닥 z = 0 은 그대로).
    1. scale.known_length (줄자 실측) 가 있으면 그것만으로 (가장 먼저, 도면 출처·scale.auto 와 무관). 항목별 남은 차이 기록.
    2. 없으면 예전 그대로: 도면 축척이 추정(plan.json source.scale)이고 scale.auto 면 구간별 카메라 높이 단서
       (register.json scale_cue.cue.k = 모델/실제)에 구간 변환 축척(plan_align·ICP)을 곱해 도면 좌표/실제 k_i 를 모으고
       도면 추정 사전과 합쳐(scale_cue.combine) factor = 1/k.
    늘: 최종 배치에서 구간끼리 천장 높이·복도 폭 일치 검사 ("consistency", 2% 넘게 다르면 warn)."""
    sp, ref = section_geometry(secs, layout)
    rec = _scale_correction(project, secs, on_plan, layout, log, sp, ref)
    f = float(rec.get("factor") or 1.0) if rec.get("applied") else 1.0
    from ..colmap import known_length as kl
    con = kl.consistency(*_scaled(sp, ref, f), tol=project.cfg.scale.consistency_tol)
    rec["consistency"] = con
    if con.get("warn"):
        log("경고: " + con["warn"])
    elif con.get("message"):
        log(con["message"])
    return rec


def _known(project, sp: dict, ref: dict, log) -> dict | None:
    from ..colmap import known_length as kl
    entries = project.cfg.scale.known_length or []
    if not entries:
        return None
    cur = 1.0
    if project.layout_json.exists():          # 지난 merge 결과 (building_factor 를 안 적은 항목용)
        try:
            ps = schemas.read_json(project.layout_json).get("scale") or {}
            cur = float(ps.get("factor") or 1.0) if ps.get("applied") else 1.0
        except Exception:  # noqa: BLE001
            cur = 1.0
    items = [kl.measure(e, sp, ref, cur) for e in entries]
    for it in items:
        if it.get("error"):
            log(f"경고: 줄자 {it['kind']} {it['value_m']} m: {it['error']}")
        elif it.get("warn"):
            log(f"참고: 줄자 {it['kind']}: {it['warn']}")
    comb = kl.combine(items)
    return {"items": items, **(comb or {"used": 0})}


def _scale_correction(project, secs, on_plan: list[str], layout: dict, log, sp: dict, ref: dict) -> dict:
    from ..colmap import scale_cue
    from ..space import plan_scale
    known = _known(project, sp, ref, log)
    if known and known.get("used"):
        out = {"applied": True, "source": "known_length", "factor": known["factor"], "k": known["k"],
               "message": known["message"], "known_length": known}
        log(known["message"])
        for it in known["items"]:
            if it.get("k"):
                log(f"  {it['kind']} 실측 {it['value_m']} m, 보정 뒤 {it['after_m']} m ({it['resid_pct']:+.1f}%) [{it['how']}]")
        return out
    if not (project.has_space and on_plan):
        out = {"applied": False, "reason": "도면 좌표 구간 없음"}
        if known:
            out["known_length"] = known
            out["warn"] = "줄자 실측이 있지만 하나도 못 잼 (layout.json scale.known_length 의 error 참고) -> 크기 그대로"
        return out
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
    if known:          # 줄자 항목이 있었지만 하나도 못 잼 -> 기록하고 예전 방식
        out["known_length"] = known
        out["known_warn"] = "줄자 실측을 하나도 못 잼 (layout.json scale.known_length.items 의 error) -> 카메라 높이·도면 방식"
        log("경고: " + out["known_warn"])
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


MANUAL_OFFSET = "manual_offset.json"


def manual_matrix(paths) -> tuple[np.ndarray | None, dict]:
    """sections/<구간>/manual_offset.json -> (도면 좌표 4x4, 기록). 없거나 모두 0 이면 (None, 기록)."""
    f = paths.root / MANUAL_OFFSET
    if not f.exists():
        return None, {}
    d = schemas.read_json(f)
    dx, dy, yaw = float(d.get("dx", 0.0)), float(d.get("dy", 0.0)), float(d.get("yaw_deg", 0.0))
    piv = [float(v) for v in (d.get("pivot") or [0.0, 0.0])[:2]]
    rec = {"dx": dx, "dy": dy, "yaw_deg": yaw, "pivot": piv}
    if abs(dx) < 1e-9 and abs(dy) < 1e-9 and abs(yaw) < 1e-9:
        return None, rec
    M = seams.rot_z(yaw, (piv[0], piv[1], 0.0))
    M[0, 3] += dx
    M[1, 3] += dy
    return M, rec


def convert_input_layout(pr, mats: dict, plan, secmap: dict, log=lambda m: None) -> tuple[dict, dict | None]:
    """layout_v4 형식 입력이면 위 축 y-down -> z-up, 예전 건물 -> 도면 (placement.convert_layout). 다른 형식은 그대로."""
    from .. import placement, scope
    d = schemas.read_json(pr.layout_json)
    if isinstance(d.get("sections"), dict) or not mats:
        return mats, None
    mc = pr.cfg.merge

    def rooms_of(n):
        try:
            return scope.manual_rooms(*secmap[n])[0]
        except Exception:  # noqa: BLE001
            return []

    def cams_of(n):
        c = seams.section_cameras(secmap[n][1])
        return None if c is None else c[0]
    return placement.convert_layout(d, mats, has_plan=plan is not None, axes_mode=mc.layout_axes,
                                    to_plan_mode=mc.layout_to_plan, plan=plan, rooms_of=rooms_of, cameras_of=cams_of,
                                    log=log)


def room_hint_section(pr, sec, paths, plan, log=lambda m: None) -> tuple[np.ndarray | None, dict]:
    """배치가 없는 구간: 찍은 방(수동)이 있으면 placement.room_hint 로 대충 놓음 (이음부 사진 맞춤이 다듬음)."""
    from .. import placement, scope
    from ..colmap import model as cmodel
    try:
        ids = scope.manual_rooms(sec, paths)[0]
    except Exception as e:  # noqa: BLE001
        return None, {"applied": False, "reason": str(e)}
    if not ids:
        return None, {"applied": False, "reason": "찍은 방을 안 고름"}
    model = None
    for src in (paths.data_clean, paths.data):
        try:
            model = cmodel.read_model(src / "sparse" / "0")
            break
        except FileNotFoundError:
            continue
    if model is None:
        return None, {"applied": False, "reason": "정합 모델 없음"}
    reg = schemas.read_json(paths.colmap / "register.json") if (paths.colmap / "register.json").exists() else {}
    h = float(pr.cfg.register.route_free_camera_height)
    M, rec = placement.room_hint_model(model, plan, ids, h_cam=h)
    if M is not None:
        rec["register_mode"] = reg.get("mode")
        log(f"{sec.name}: 찍은 방 {ids} 에 대충 놓음 (방향 {rec['yaw_deg']}도, 벽 맞음 {rec['fit']:.0%}, 축척 x{rec['scale']}"
            + (", 180° 반대도 비슷 -> 이음부 사진 맞춤·위치 손보기로 확인" if rec.get("ambiguous") else "") + ")")
    else:
        log(f"{sec.name}: 찍은 방으로 놓기 못 함 ({rec.get('reason')})")
    return M, rec


class _Points:
    """door_points 에 넘기는 가벼운 점 묶음 (PLY 전체를 읽지 않으려고)."""

    def __init__(self, xyz: np.ndarray, opacity_logit: np.ndarray):
        self.xyz, self._o = xyz, opacity_logit

    def opacity(self) -> np.ndarray:
        return seams.sigmoid(self._o)


def align_sections(on_plan: list[str], plys: dict, layout: dict, plan, mc, log=lambda m: None,
                   img: dict | None = None) -> None:
    """도면 좌표 구간마다 (순서대로) 바닥 수평 -> 수평 회전(도면 벽 방향) -> 앞 구간들과 이음부 수평 이동.
    layout[n]["matrix"] 앞에 곱하고 layout[n]["level"], ["seam"] 에 기록 (seams.py 주석).
    img {구간: (기준 구간, S)}: 이음부 사진 맞춤이 된 구간은 M = M_기준 S 로 두고 위 셋을 안 함 (뒤 구간 이동의 기준으로는 씀)."""
    placed: list[np.ndarray] = []
    for n in on_plan:
        if img and n in img:
            ref, S = img[n]
            layout[n]["matrix"] = layout[ref]["matrix"] @ S
            layout[n]["seam"] = {"skipped": f"이음부 사진 맞춤 ({ref} 에 붙임)"}
            if mc.seam_align:
                placed.append(seams.wall_band(align.apply(layout[n]["matrix"], seams.read_cloud(plys[n])), plan))
            continue
        M0 = layout[n]["matrix"]
        P = align.apply(M0, seams.read_cloud(plys[n]))
        T = np.eye(4)
        if mc.level_floor:
            L, rec = seams.level_floor(P, plan)
            layout[n]["level"] = rec
            if rec.get("applied"):
                T, P = L @ T, align.apply(L, P)
                log(f"{n}: 바닥 수평 (기울기 {rec['tilt_deg']}도, 높이 {rec['dz_m']:+.3f} m, 바닥 칸 {rec['cells']})")
            else:
                log(f"{n}: 바닥 수평 안 함 ({rec.get('reason')})")
        if mc.seam_align:
            Q = seams.wall_band(P, plan)
            ref = np.concatenate(placed) if placed else None
            yaw, yrec = seams.yaw_to_plan(Q, plan, mc.seam_max_yaw)
            srec: dict = {"yaw": yrec}
            if yaw:
                near = Q[seams._dilated_mask(Q, ref, mc.seam_max_shift + 0.5)] if ref is not None else Q[:0]
                piv = (near if len(near) >= 500 else Q).mean(0)
                R = seams.rot_z(yaw, piv)
                T, P, Q = R @ T, align.apply(R, P), align.apply(R, np.c_[Q, np.zeros(len(Q))])[:, :2]
                yrec["pivot"] = [round(float(v), 3) for v in piv]
                log(f"{n}: 수평 회전 {yaw:+.2f}도 (벽 {yrec['wall_deg']}도 -> 도면 {yrec['plan_deg']}, 중심 {yrec['pivot']})")
            elif yrec.get("reason"):
                log(f"{n}: 수평 회전 안 함 ({yrec['reason']})")
            if ref is not None and "한도" in str(yrec.get("reason", "")):
                srec["shift"] = {"applied": False, "reason": "수평 회전이 한도를 넘어 안 돌림 -> 벽 단면 상관을 못 믿음"}
                log(f"{n}: 이음부 이동 안 함 (수평 회전 한도 넘음)")
            elif ref is not None:
                axis = yrec["wall_deg"] + yaw if "wall_deg" in yrec else (seams.plan_angles(plan) or [0.0])[0]
                d, shrec = seams.seam_shift(Q, ref, axis, mc.seam_max_shift)
                srec["shift"] = shrec
                if shrec.get("applied"):
                    S = np.eye(4)
                    S[:2, 3] = d
                    T, Q = S @ T, Q + d
                    log(f"{n}: 이음부 벽 맞춤 이동 {shrec['shift_m']} m (축별 뚜렷함 {shrec['ratio_uv']})")
                else:
                    log(f"{n}: 이음부 이동 안 함 ({shrec.get('reason')})")
            layout[n]["seam"] = srec
            placed.append(Q)
        if not np.allclose(T, np.eye(4)):
            layout[n]["matrix"] = T @ M0
            layout[n]["source"] += "+seam"
            layout[n]["seam_correction_4x4"] = [[round(float(v), 8) for v in row] for row in T]


def _seam_leaves_room(n: str, cams_start, lay: dict, M_new: np.ndarray, plan, min_in: float = 0.4,
                      max_drop: float = 0.2) -> str | None:
    """찍은 방(room_hint)으로 놓은 구간이 사진 맞춤 뒤 그 방을 벗어나면 이유 (12-07 final_v2 room4: 비슷한 다른 문에
    붙어 카메라 90% 가 복도 안, 방 안 3%). 시작 배치 방 안 비율보다 max_drop 넘게 줄고 min_in 미만이면 거절."""
    from ..walls.planes import in_polygon
    ids = set((lay.get("room_hint") or {}).get("rooms") or [])
    rooms = [r for r in plan.rooms if r.id in ids]
    if not rooms or cams_start is None:
        return None
    C0 = np.asarray(cams_start, float)
    M0 = np.asarray(lay["matrix"], float)
    C_model = (C0 - M0[:3, 3]) @ np.linalg.inv(M0[:3, :3]).T
    C1 = C_model @ np.asarray(M_new, float)[:3, :3].T + np.asarray(M_new, float)[:3, 3]

    def frac(C):
        k = np.zeros(len(C), bool)
        for r in rooms:
            k |= in_polygon(C[:, 0], C[:, 1], r.floor, 0.1)
        return float(k.mean())
    f0, f1 = frac(C0), frac(C1)
    if f1 < min_in and f1 < f0 - max_drop:
        return (f"맞춘 뒤 카메라가 찍은 방 {sorted(ids)} 을 벗어남 (방 안 {f0:.0%} -> {f1:.0%}, 비슷한 다른 문에 붙은 듯)"
                " -> 안 씀")
    return None


def image_seams(names: list[str], secmap: dict, layout: dict, plan, cfg, root: Path,
                log=lambda m: None) -> dict[str, tuple[str, np.ndarray]]:
    """이음부 사진 맞춤 (모듈 주석, colmap/seam_register.py). 뒤 구간마다 시작 배치로 카메라가 seam_image_dist 안에 가까운
    (또는 같은 도면 문 근처에 둘 다 카메라가 있는) 앞 구간 중 가까운 카메라가 많은 순으로 두 개까지 해 봄.
    돌려줌 {구간: (기준 구간, S = 구간 모델 -> 기준 모델 4x4)}. layout[n]["seam_image_align"] 에 기록."""
    from scipy.spatial import cKDTree
    mc = cfg.merge
    out: dict[str, tuple[str, np.ndarray]] = {}
    if not mc.seam_image_align or len(names) < 2:
        return out
    opts = seam_register.Opts(dist=float(mc.seam_image_dist), max_images=int(mc.seam_image_max),
                              min_images=int(mc.seam_image_min), max_resid=float(mc.seam_image_max_resid),
                              max_change=float(mc.seam_image_max_change))
    srcs = {n: seam_register.section_source(n, secmap[n][1]) for n in names}
    cams = {}
    for n in names:
        c = seams.section_cameras(secmap[n][1]) if srcs[n] is not None else None
        cams[n] = None if c is None else seams.place_cameras(c, layout[n]["matrix"])[0]
    doors = [(d.id, tuple(d.center[:2])) for d in plan.doors] if plan is not None else None

    def near_door(C) -> set:
        return {did for did, c in (doors or []) if np.any(np.hypot(C[:, 0] - c[0], C[:, 1] - c[1]) < opts.dist)}
    for i, n in enumerate(names):
        if i == 0:
            continue
        if cams[n] is None:
            layout[n]["seam_image_align"] = {"applied": False, "reason": "정합 모델 없음"}
            continue
        cand = []
        for m in names[:i]:
            if cams[m] is None:
                continue
            close = int((cKDTree(cams[m][:, :2]).query(cams[n][:, :2])[0] < opts.dist).sum())
            if close or (near_door(cams[m]) & near_door(cams[n])):
                cand.append((close, m))
        if not cand:
            layout[n]["seam_image_align"] = {"applied": False,
                                             "reason": f"시작 배치에서 {opts.dist} m 안에 카메라가 가까운 앞 구간 없음"}
            continue
        cand.sort(key=lambda t: -t[0])
        tried = []
        for _, m in cand[:2]:
            S, rec = seam_register.align_pair(cfg.tools.colmap, srcs[m], srcs[n], layout[m]["matrix"], layout[n]["matrix"],
                                              root / seam_register.SEAM_DIR / f"{n}__{m}", opts, log,
                                              cfg.register.extract_args, cfg.register.match_args, doors)
            if S is not None and plan is not None:
                why = _seam_leaves_room(n, cams[n], layout[n], layout[m]["matrix"] @ S, plan)
                if why:
                    rec = {**rec, "applied": False, "reason": why}
                    S = None
            if S is not None:
                out[n] = (m, S)
                layout[n]["seam_image_align"] = rec
                vs = rec.get("vs_start", {})
                log(f"{n}: 이음부 사진 맞춤 -> {m} (B 사진 {rec.get('registered_b')}장 중 inlier {rec.get('inliers')}, "
                    f"잔차 {rec['resid_cm']['rms']} cm / {rec['resid_deg']['median']}도, 시작 배치와 이음부 {vs.get('shift_m')} m·"
                    f"회전 {vs.get('rot_deg')}도·축척 x{vs.get('scale_ratio')})")
                break
            tried.append(rec)
            log(f"{n}: 이음부 사진 맞춤 ({m}) 안 함: {rec.get('reason')}")
        else:
            layout[n]["seam_image_align"] = {**tried[0], "applied": False,
                                             "tried": [t.get("ref") for t in tried]}
    return out


def split_sections(names: list[str], plys: dict, layout: dict, secmap: dict, masks: dict, mc, notes: list,
                   log=lambda m: None) -> None:
    """각 스플랫을 카메라 중심이 수평으로 더 가까운 구간 것만 남기는 masks (seams.split_owner). 카메라(정합 모델)가
    없는 구간은 주인이 못 되고 제 스플랫은 다 남김. layout[n]["split"] 에 kept·dropped."""
    cams = []
    for n in names:
        c = seams.section_cameras(secmap[n][1])
        cams.append(None if c is None else seams.place_cameras(c, layout[n]["matrix"]))
    have = [n for n, c in zip(names, cams) if c is not None]
    if len(have) < 2:
        notes.append(f"나누지 않음: 카메라(정합 모델)가 있는 구간이 둘 미만 ({have})")
        return
    bias = [float(mc.split_bias.get(n, 0.0)) for n in names]
    # 1차: 구간마다 주인 판정 (배치 곱한 좌표)
    pts, owners, recs = {}, {}, {}
    for i, n in enumerate(names):
        if cams[i] is None:
            continue
        pts[n] = align.apply(layout[n]["matrix"], plyio.read_xyz(plys[n]))
        owners[n], recs[n] = seams.split_owner(pts[n], cams, mc.split_band, bias)
    # 2차 (12-05 구멍 진단): 남 몫으로 넘긴 스플랫은 그 주인 구간이 그 자리(split_cover m 안)에 실제로 남긴 스플랫이
    # 있을 때만 뺌. 벽 뒤 '배경막'처럼 다른 구간에는 없는 스플랫을 빼면 반투명 면 뒤가 비침 (복도 2: 27만 개 뺌).
    cover = float(getattr(mc, "split_cover", 0.0) or 0.0)
    # 걸어간 길(모든 구간 카메라 중심)에서 3D split_cover_cam_m 안은 복도 안 공중 -> 남기지 않음 (merge_v4: 이음부 뜬 덩어리 되살아남).
    # 3D 거리: merge_v5 는 수평 거리라 길 바로 아래 바닥 밑 배경막까지 지워 바닥 분홍이 늘었음
    near_m = float(getattr(mc, "split_cover_cam_m", 0.0) or 0.0)
    trees, camtree = {}, None
    if cover > 0:
        from scipy.spatial import cKDTree
        if near_m > 0:
            camtree = cKDTree(np.concatenate([c[0][:, :3] for c in cams if c is not None]))
        for i, n in enumerate(names):
            if n in owners:
                own = owners[n] == i
                trees[i] = cKDTree(pts[n][own]) if own.any() else None
    for i, n in enumerate(names):
        if cams[i] is None:
            layout[n]["split"] = {"applied": False, "reason": "정합 모델 없음 (다 남김)"}
            notes.append(f"{n}: 나누지 않음 (정합 모델 없음)")
            continue
        owner, rec, P = owners[n], recs[n], pts[n]
        keep = owner == i
        rescued = 0
        if cover > 0:
            for j, t in trees.items():
                if j == i:
                    continue
                cand = np.flatnonzero(owner == j)
                if not len(cand):
                    continue
                if t is None:
                    lone = cand
                    if camtree is not None:
                        dc, _ = camtree.query(P[lone, :3], k=1)
                        lone = lone[dc > near_m]
                    keep[lone] = True
                    rescued += len(lone)
                    continue
                d, _ = t.query(P[cand], k=1, distance_upper_bound=cover)
                lone = cand[~np.isfinite(d)]
                if camtree is not None and len(lone):
                    dc, _ = camtree.query(P[lone, :3], k=1)
                    lone = lone[dc > near_m]
                keep[lone] = True
                rescued += len(lone)
        if n in masks:
            keep &= masks[n]
        k = int(keep.sum())
        masks[n] = keep
        layout[n]["split"] = {"applied": True, "kept": k, "dropped": int(len(keep) - k), "cameras": int(len(cams[i][0])),
                              "bias_m": bias[i], "cover_m": cover, "kept_no_cover": int(rescued), **rec}
        msg = (f"{n}: 촬영 위치 기준 나누기 {k:,}개 남김, {len(keep) - k:,}개 뺌 "
               f"(이음부 {rec['seam_points']:,}개 중 본 카메라 수로 바꾼 것 {rec['seam_by_views']:,}"
               + (f", 남의 몫이지만 그 구간에 {cover} m 안 스플랫이 없어 남김 {rescued:,}" if cover > 0 else "") + ")")
        notes.append(msg)
        log(msg)
    del pts, trees


def far_mask(P: np.ndarray, plan=None, cams: np.ndarray | None = None, *, margin: float = 1.0, z_pad: float | None = 0.5,
             cam_m: float = 8.0, cam_z: float | None = 3.0) -> tuple[np.ndarray | None, str]:
    """촬영한 곳 바깥 멀리 떠다니는 스플랫 빼기 (True = 남김). P 는 건물(도면) 좌표.
    도면이 있으면 모든 방 바닥 다각형 + margin 안, 높이는 가장 낮은 바닥 - z_pad ~ 가장 높은 천장 + z_pad.
    도면이 없으면 카메라 중심에서 수평 cam_m 안, 높이는 카메라 높이 범위 ± cam_z. 둘 다 없으면 (None, 이유)."""
    if plan is not None and plan.rooms:
        x, y = P[:, 0], P[:, 1]
        lo = np.array([np.min(np.asarray(r.floor)[:, :2], 0) for r in plan.rooms]).min(0) - margin
        hi = np.array([np.max(np.asarray(r.floor)[:, :2], 0) for r in plan.rooms]).max(0) + margin
        keep = np.zeros(len(P), bool)
        box = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
        idx = np.flatnonzero(box)
        for r in plan.rooms:                                   # 상자 밖은 계산 안 함 (멀리 뜬 것 대부분)
            if not len(idx):
                break
            inside = planes.in_polygon(x[idx], y[idx], r.floor, margin)
            keep[idx[inside]] = True
            idx = idx[~inside]
        if z_pad is None:
            return keep, f"도면 방 + {margin} m (높이는 안 자름)"
        fz = min(r.floor_z for r in plan.rooms)
        cz = max((r.ceiling_z if r.ceiling_z is not None else r.floor_z + 3.0) for r in plan.rooms)
        keep &= (P[:, 2] >= fz - z_pad) & (P[:, 2] <= cz + z_pad)
        return keep, f"도면 방 + {margin} m, 높이 {fz - z_pad:.2f}~{cz + z_pad:.2f} m"
    if cams is not None and len(cams):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(cams[:, :2]).query(P[:, :2], distance_upper_bound=cam_m + 1e-6)
        keep = np.isfinite(d) & (d <= cam_m)
        if cam_z is None:
            return keep, f"카메라에서 수평 {cam_m} m (높이는 안 자름)"
        keep &= (P[:, 2] >= cams[:, 2].min() - cam_z) & (P[:, 2] <= cams[:, 2].max() + cam_z)
        return keep, f"카메라에서 수평 {cam_m} m, 높이 ±{cam_z} m"
    return None, "도면·정합 모델 없음"


def _space_exit(C: np.ndarray, D: np.ndarray, dist: np.ndarray, plan, step: float) -> np.ndarray:
    """카메라 C 에서 방향 D(단위) 로 갈 때 도면 방(바닥 다각형 + 바닥~천장) 밖으로 처음 나가는 거리 (못 나가면 dist)."""
    fz = min(r.floor_z for r in plan.rooms)
    cz = max((r.ceiling_z if r.ceiling_z is not None else r.floor_z + 3.0) for r in plan.rooms)
    out = dist.copy()
    todo = np.ones(len(C), bool)
    t = step
    while todo.any() and t < float(dist.max()):
        idx = np.flatnonzero(todo & (t < dist))
        if not len(idx):
            break
        X = C[idx] + D[idx] * t
        inside = np.zeros(len(idx), bool)
        for r in plan.rooms:
            inside |= planes.in_polygon(X[:, 0], X[:, 1], r.floor, 0.0)
        inside &= (X[:, 2] >= fz) & (X[:, 2] <= cz)
        hit = idx[~inside]
        out[hit] = t
        todo[hit] = False
        todo[idx[inside & (t + step >= dist[idx])]] = False
        t += step
    return out


def pull_far(n, plys, layout, far: np.ndarray, plan, cams: np.ndarray | None, mc, out_dir: Path | None) -> dict:
    """merge.far_action pull (12-06 B): 먼 껍질 스플랫을 가장 가까운 카메라 쪽으로 같은 방향에서 당겨옴.
    새 거리 = 도면 방 밖으로 처음 나가는 거리 + far_pull_behind (도면 없으면 far_pull_m), 원래보다 멀어지지는 않음.
    크기도 같은 비율로 줄여 그 카메라에서 보이는 자리·크기가 같음. 결과는 out_dir/<구간>.ply (구간 좌표) 로 plys[n] 바꿈."""
    from scipy.spatial import cKDTree
    M = layout[n]["matrix"]
    s, R, t = plyio.similarity_parts(M)
    ply = plyio.read(plys[n])
    d = ply.data
    idx = np.flatnonzero(far)
    P = np.stack([d["x"][idx], d["y"][idx], d["z"][idx]], 1).astype(np.float64)
    Pb = s * P @ R.T + t
    if cams is None or not len(cams):
        return {"pulled": 0, "reason": "카메라 없음", "dist_before_median_m": None, "dist_after_median_m": None}
    _, j = cKDTree(cams).query(Pb, k=1)
    C = cams[j]
    V = Pb - C
    dist = np.linalg.norm(V, axis=1)
    D = V / np.maximum(dist[:, None], 1e-9)
    behind = float(getattr(mc, "far_pull_behind", 0.5))
    if plan is not None and plan.rooms:
        new = _space_exit(C, D, dist, plan, step=0.2) + behind
    else:
        new = np.full(len(dist), float(getattr(mc, "far_pull_m", 4.0)))
    new = np.minimum(new, dist)
    f = new / np.maximum(dist, 1e-9)
    Qb = C + V * f[:, None]
    Q = ((Qb - t) @ R) / s                                  # 건물 -> 구간 좌표
    d = d.copy()
    d["x"][idx], d["y"][idx], d["z"][idx] = Q[:, 0], Q[:, 1], Q[:, 2]
    lf = np.log(np.maximum(f, 1e-6)).astype(d["scale_0"].dtype)
    for k in range(3):
        if f"scale_{k}" in d.dtype.names:
            d[f"scale_{k}"][idx] += lf
    out_dir = Path(out_dir) if out_dir is not None else Path(plys[n]).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    outp = out_dir / f"{n}.ply"
    plyio.write(outp, plyio.GaussianPly(d, ply.comments))
    plys[n] = outp
    return {"pulled": int(len(idx)), "dist_before_median_m": round(float(np.median(dist)), 2),
            "dist_after_median_m": round(float(np.median(new)), 2), "behind_m": behind, "ply": str(outp)}


def far_crop(names, plys, layout, secmap, masks, plan, on_plan, mc, notes, log=lambda m: None,
             out_dir: Path | None = None) -> None:
    """구간마다 far_mask 를 masks 에 곱함. layout[n]["far_crop"] 에 남김·뺀 수.
    도면 기준은 **찍은 방**(모든 도면 구간 촬영 범위의 합, scope_rooms)만 씀 — 대피도의 안 찍은 방 자리에 뜬 것도 뺌.
    찍은 방을 모르면 도면 모든 방. 그리고 모든 구간 카메라에서 수평 far_cam_m 넘게 먼 것도 뺌 (도면이 넓게 틀린 경우)."""
    sub, room_note = plan, "도면 모든 방"
    if plan is not None and on_plan:
        ids: set[str] = set()
        for n in on_plan:
            try:
                rooms, _, _ = scope_rooms(*secmap[n], plan)
            except Exception:  # noqa: BLE001
                rooms = []
            ids |= set(rooms)
        if ids:
            sub = schemas.Plan(rooms=[r for r in plan.rooms if r.id in ids], doors=list(plan.doors))
            room_note = f"찍은 방 {sorted(ids)}"
    allcams = []
    for n in names:
        c = seams.section_cameras(secmap[n][1])
        if c is not None:
            allcams.append(seams.place_cameras(c, layout[n]["matrix"])[0])
    allcams = np.concatenate(allcams) if allcams else None
    for n in names:
        P = plyio.read_xyz(plys[n])
        M = layout[n]["matrix"]
        if not np.allclose(M, np.eye(4)):
            P = align.apply(M, P)
        use_plan = sub if (n in on_plan and sub is not None and getattr(mc, "far_plan", False)) else None
        keep, how = far_mask(P, use_plan, None if use_plan is not None else allcams, margin=mc.far_margin,
                             z_pad=mc.far_z, cam_m=mc.far_cam_m, cam_z=mc.far_cam_z)
        if keep is not None and use_plan is not None and allcams is not None:
            k2, how2 = far_mask(P, None, allcams, cam_m=mc.far_cam_m, cam_z=mc.far_cam_z)
            keep &= k2
            how = f"{how} ({room_note}) + {how2}"
        del P
        if keep is None:
            layout[n]["far_crop"] = {"applied": False, "reason": how}
            notes.append(f"{n}: 멀리 뜬 스플랫 빼기 안 함 ({how})")
            continue
        before = np.ones(len(keep), bool) if n not in masks else masks[n]
        far = before & ~keep
        nfar = int(far.sum())
        action = getattr(mc, "far_action", "drop")
        if action == "keep":
            layout[n]["far_crop"] = {"applied": False, "action": "keep", "basis": how, "far": nfar}
            msg = (f"{n}: 촬영한 곳 바깥 먼 스플랫 {nfar:,}개 그대로 둠 (merge.far_action keep: 안에서 보면 반투명 면 뒤를 "
                   f"가려 주는 배경 껍질, 12-06 J2) ({how})")
        elif action == "pull" and nfar:
            rec = pull_far(n, plys, layout, far, sub if use_plan is not None else None, allcams, mc, out_dir)
            layout[n]["far_crop"] = {"applied": True, "action": "pull", "basis": how, **rec}
            msg = (f"{n}: 촬영한 곳 바깥 먼 스플랫 {nfar:,}개를 가까운 카메라 쪽으로 당겨옴 (방향·보이는 크기 그대로, "
                   f"거리 중앙값 {rec['dist_before_median_m']} -> {rec['dist_after_median_m']} m) ({how})")
        else:
            masks[n] = keep if n not in masks else masks[n] & keep
            layout[n]["far_crop"] = {"applied": True, "action": "drop", "basis": how, "dropped": nfar}
            msg = f"{n}: 촬영한 곳 바깥 멀리 뜬 스플랫 {nfar:,}개 뺌 ({how})"
        notes.append(msg)
        log(msg)


class Merge(Stage):
    name = "merge"
    scope = "project"

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.project.building_ply, ctx.project.layout_json]

    def is_done(self, ctx: StageContext) -> bool:
        if not super().is_done(ctx):
            return False
        t = ctx.project.building_ply.stat().st_mtime      # 손 위치·찍은 방(방 힌트·예전 배치 -> 도면)을 바꿨으면 다시
        return not any(f.exists() and f.stat().st_mtime > t
                       for _, p in ctx.project.sections() for f in (p.root / MANUAL_OFFSET, p.scope_json))

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        # layout.json 은 다음 merge 의 입력이기도 함 -> 그대로 두고 run 이 layout_input_<시각>.json 으로 보존
        return [ctx.project.building_ply]

    def run(self, ctx: StageContext) -> StageResult:
        pr = ctx.project
        secs = pr.sections()
        if pr.building_ply.exists():                      # 손 위치를 바꿔 다시 도는 경우 (덮어쓰지 않음)
            from ..colmap.runner import move_aside
            old = move_aside(pr.building_ply, "prev")
            ctx.log(f"이전 결과 {pr.building_ply.name} -> {old.name}")
        names = [s.name for s, _ in secs]
        plys = {s.name: section_ply(pr, s, p) for s, p in secs}
        missing = [f"{n} ({p})" for n, p in plys.items() if not p.exists()]
        if missing:
            return StageResult(False, "구간 PLY 없음: " + ", ".join(missing))
        from .diagnose import paths_in_plan_coords
        on_plan = [s.name for s, p in secs if pr.has_space and paths_in_plan_coords(p)]
        user_layout, notes = {}, []
        secmap = {s.name: (s, p) for s, p in secs}
        plan_any = schemas.load_plan(pr.plan_json) if pr.has_space else None
        layout_input = None
        if pr.layout_json.exists():
            try:
                user_layout, notes = read_layout(pr.layout_json, [n for n in names if n not in on_plan])
                user_layout, layout_input = convert_input_layout(pr, user_layout, plan_any, secmap, ctx.log)
            except (ValueError, KeyError) as e:
                return StageResult(False, f"merged/layout.json 읽기 실패: {e}")
            if layout_input:
                tp = layout_input.get("to_plan") or {}
                notes.append(f"layout_v4 변환: 위 축 {layout_input.get('axes_applied') or '그대로'}, 도면 맞춤 "
                             + (f"{tp.get('how')} (회전 {tp.get('yaw_deg')}도, 이동 {tp.get('shift')})" if tp.get("applied")
                                else f"안 함 ({tp.get('reason', '-')})"))
        layout: dict[str, dict] = {}
        pal_by = {s.name: plan_align_matrix(pr, p) for s, p in secs if s.name in on_plan}
        # 도면이 거칠면(대피도 사진 등) 벽 맞춤 축척이 1 에서 크게 벗어남 -> 한 구간이라도 그러면 모든 구간에서 안 씀
        # (일부만 쓰면 구간끼리 축척·위치가 달라짐. 동선 제약으로 이미 도면 좌표라 안 써도 놓임)
        far_scale = {n: round(float(np.cbrt(np.linalg.det(M[:3, :3]))), 4) for n, (M, _) in pal_by.items()
                     if M is not None and abs(np.cbrt(np.linalg.det(M[:3, :3])) - 1) > pr.cfg.merge.plan_align_max_scale}
        if far_scale:
            why = (f"도면 벽 기준 변환 안 씀: 축척이 1 ± {pr.cfg.merge.plan_align_max_scale} 밖인 구간 {far_scale} "
                   "(도면 복도 폭·치수가 실제와 다름, 동선 제약 좌표 그대로)")
            ctx.log(why)
            notes.append(why)
            pal_by = {n: (None, why) for n in pal_by}
        for n in names:
            if n in on_plan:
                M, why = pal_by[n]
                if M is not None:
                    layout[n] = {"matrix": M, "source": "floorplan+walls", "plan_align": why}
                    ctx.log(f"{n}: 도면 벽 기준 변환 적용 ({why})")
                else:
                    layout[n] = {"matrix": np.eye(4), "source": "floorplan", "plan_align": why}
            elif n in user_layout:
                layout[n] = {"matrix": user_layout[n], "source": "layout.json", "input": user_layout[n].copy()}
            elif len(names) == 1:
                layout[n] = {"matrix": np.eye(4), "source": "single"}
            elif plan_any is not None and pr.cfg.merge.room_hint:
                M, hrec = room_hint_section(pr, *secmap[n], plan_any, ctx.log)
                if M is not None:
                    layout[n] = {"matrix": M, "source": "room_hint", "room_hint": hrec}
        lost = [n for n in names if n not in layout]
        if lost:
            return StageResult(False, f"배치가 없는 구간 {lost}: 도면 정합(plan.json + pose_prior_mapper)이나 "
                                      "merged/layout.json 에 구간별 matrix_4x4 를 넣거나, GUI 에서 찍은 방(\"이 영상은 어느 방?\")을 고를 것")
        # 손 위치 (GUI "위치 손보기"): 자동 맞춤 앞에 곱함
        for s, p in secs:
            try:
                Mm, mrec = manual_matrix(p)
            except (ValueError, TypeError, KeyError) as e:
                return StageResult(False, f"{s.name}: {MANUAL_OFFSET} 읽기 실패: {e}")
            if Mm is not None:
                layout[s.name]["matrix"] = Mm @ layout[s.name]["matrix"]
                layout[s.name]["source"] += "+manual"
                layout[s.name]["manual"] = mrec
                ctx.log(f"{s.name}: 손 위치 적용 (이동 {mrec['dx']:+.2f}, {mrec['dy']:+.2f} m, 회전 {mrec['yaw_deg']:+.1f}도)")
        mc = pr.cfg.merge
        plan = plan_any if on_plan else None
        # 이음부 사진 맞춤 (시작 배치 = 위까지): 되면 그 구간은 아래 벽 선·ICP 대신 M = M_기준 S
        img = image_seams(names, secmap, layout, plan, pr.cfg, pr.merged, ctx.log)
        # 바닥 수평·벽 방향·이음부 이동 (도면 좌표 구간, seams.py)
        if plan is not None and (mc.level_floor or mc.seam_align):
            align_sections(on_plan, plys, layout, plan, mc, ctx.log, img)
        # 문 근처 미세 정렬 (도면 좌표 구간끼리): 수평 회전·수평 이동만 (높이·기울기는 바닥 수평이 정함)
        if plan is not None and len(on_plan) > 1 and plan.doors and mc.door_icp:
            pts = {}
            for n in on_plan:
                f = plyio.read_fields(plys[n], ["x", "y", "z", "opacity"])
                cloud = _Points(np.stack([f["x"], f["y"], f["z"]], 1), f["opacity"])
                del f
                M0 = layout[n]["matrix"]
                pts[n] = {d.id: door_points(cloud, d, plan, matrix=None if np.allclose(M0, np.eye(4)) else M0)
                          for d in plan.doors}
                del cloud
            doors = {d.id: d for d in plan.doors}
            for n, (T, rec) in refine_at_doors(on_plan, pts, ctx.log, fixed=set(img)).items():
                if not np.allclose(T, np.eye(4)):
                    d = doors[rec["icp_door"]]
                    fz = min((r.floor_z for r in plan.rooms if r.id in d.rooms), default=0.0)
                    T2 = seams.planar(T, (d.center[0], d.center[1], fz + d.height / 2))
                    rec["icp_dropped_z_m"] = round(float(T[2, 3] - T2[2, 3]), 4)
                    rec["icp_planar"] = True
                    T = T2
                    layout[n]["source"] += "+icp"
                layout[n]["matrix"] = T @ layout[n]["matrix"]
                layout[n].update(rec)
        # 이음부 사진 맞춤 구간: 기준 구간 최종 배치에 이음 (순서대로라 기준이 먼저 정해짐. 도면 밖 구간도 여기서)
        for n in names:
            if n in img:
                ref, S = img[n]
                layout[n]["matrix"] = layout[ref]["matrix"] @ S
                if "+seamimg" not in layout[n]["source"]:
                    layout[n]["source"] += "+seamimg"
        # 예전 방식: 촬영 범위 방 밖 자르기 (merge.crop_to_scope, 기본 끔)
        masks: dict[str, np.ndarray] = {}
        if mc.crop_to_scope and plan is not None and len(on_plan) > 1:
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
                keep, doors_kept = crop_mask(P, plan, rooms, mc.crop_margin, mc.crop_door)
                k, dropped = int(keep.sum()), int(len(keep) - keep.sum())
                masks[n] = keep
                layout[n]["crop"] = {"applied": True, "rooms": rooms, **rec, "doors_kept": doors_kept,
                                     "margin_m": mc.crop_margin, "door_m": mc.crop_door,
                                     "kept": k, "dropped": dropped}
                msg = (f"{n}: 범위 밖 스플랫 {dropped:,}개 뺌, {k:,}개 남김 (방 {rooms}, {src_kind}, "
                       f"여유 {mc.crop_margin} m, 문 {doors_kept})")
                notes.append(msg)
                ctx.log(msg)
                del P
        elif mc.crop_to_scope and on_plan:
            notes.append("방 자르기 안 함: 도면 좌표 구간이 하나뿐 (겹칠 구간 없음)")
        # 촬영 위치 기준 나누기 (merge.split = trajectory, 기본)
        if mc.split == "trajectory" and len(names) > 1:
            split_sections(names, plys, layout, secmap, masks, mc, notes, ctx.log)
        elif len(names) > 1:
            notes.append("나누지 않음: merge.split off")
        # 촬영한 곳 바깥 멀리 떠다니는 스플랫 빼기 (merge.far_crop, 기본 켬, 구간 하나여도)
        if mc.far_crop:
            far_crop(names, plys, layout, secmap, masks, plan, on_plan, mc, notes, ctx.log, out_dir=pr.merged / "far_pull")
        # 실제 크기 (도면 축척이 추정일 때): 모든 구간에 원점 기준 같은 배율 (자르기는 도면 좌표에서 끝남)
        scale_rec = scale_correction(pr, secs, on_plan, layout, ctx.log)
        if scale_rec.get("applied"):
            S = np.diag([scale_rec["factor"]] * 3 + [1.0])
            for n in names:
                layout[n]["matrix"] = S @ layout[n]["matrix"]
            notes.append(scale_rec["message"])
        elif scale_rec.get("warn"):
            notes.append(scale_rec["warn"])
        if scale_rec.get("known_warn"):
            notes.append(scale_rec["known_warn"])
        if (scale_rec.get("consistency") or {}).get("warn"):
            notes.append(scale_rec["consistency"]["warn"])
        # 합치기
        items = [(plys[n], None if np.allclose(layout[n]["matrix"], np.eye(4)) else layout[n]["matrix"]) for n in names]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", plyio.ShNotRotatedWarning)
            res = plyio.merge_files(pr.building_ply, items,
                                    comments=["comment IndoorGS merged building", "comment Vertical axis: see layout.json"],
                                    masks=[masks.get(n) for n in names])
        if mc.write_parts:     # 구간별로도 (같은 변환·자르기, 건물 좌표) -> merged/parts/<구간>.ply
            parts = pr.merged / "parts"
            parts.mkdir(parents=True, exist_ok=True)
            for n, it in zip(names, items):
                outp = parts / f"{n}.ply"
                if outp.exists():
                    from ..colmap.runner import move_aside
                    move_aside(outp, "prev")
                plyio.merge_files(outp, [it], comments=[f"comment IndoorGS section {n} (building coords)"],
                                  warn_sh=False, masks=[masks.get(n)])
            notes.append(f"구간별 PLY: merged/parts/<구간>.ply ({len(names)}개)")
        for w in {str(w.message) for w in caught}:
            ctx.log("경고: " + w)
            notes.append(w)
        if pr.layout_json.exists():
            keep = pr.merged / f"layout_input_{dt.datetime.now():%Y%m%d_%H%M%S}.json"
            shutil.move(str(pr.layout_json), str(keep))
            notes.append(f"입력 layout.json 은 {keep.name} 로 옮겨 보존")
        out = {"version": 1, "count": res["count"], "notes": notes, "scale": scale_rec, "sections": {}}
        if layout_input:
            out["layout_input"] = layout_input
        for n, k in zip(names, res["parts"]):
            e = layout[n]
            out["sections"][n] = {"matrix_4x4": [[round(float(v), 8) for v in row] for row in e["matrix"]],
                                  "source": e["source"], "ply": str(plys[n]), "count": k,
                                  **{a: b for a, b in e.items() if a not in ("matrix", "source", "input")}}
            if e.get("input") is not None:      # 다음 merge 가 시작 배치로 다시 읽음 (손 위치를 두 번 곱하지 않게)
                out["sections"][n]["input_matrix_4x4"] = [[round(float(v), 10) for v in row] for row in e["input"]]
        schemas.write_json(pr.layout_json, out)
        return StageResult(True, f"{len(names)}개 구간 {res['count']:,}개 스플랫", [pr.building_ply, pr.layout_json])
