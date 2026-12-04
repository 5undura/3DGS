"""3. 진단·정리 (담당 A). data/ -> diagnose.json + data_clean/

- 순간이동: 저장소 tools/diagnose.py report_jumps 를 함수로. 촬영 순서(파일명의 원본 프레임 번호)대로
  이동 속도를 재서 중앙값의 5배 넘게(그리고 상위 10%) 튄 곳. 가장 빠른 15곳의 앞뒤 사진을 뺌
  (복도 1: 상위 15곳 25장 제외 -> PSNR +0.25)
- outside_space: 공간(plan.json)이 있고 모델이 도면 좌표일 때(pose_prior_mapper 로 정합, 또는 register 가 제약에 직접 맞춤)만.
  어느 방에도 없는 카메라
- far_from_prior: priors.json 이 있고 모델이 도면 좌표일 때만. 제약 위치에서 문턱 넘게 떨어진 카메라.
  문턱: 기본 1 m. register 가 제약에 직접 맞춘(aligned) 모델이면 맞춘 뒤 좌표로 재고, 문턱은 그 맞춤의 잔차 중앙값
  (register.json align.resid_median_m) 에 비례: clip(FAR_K x 잔차, 1 m, FAR_CAP_M) (e2e_v4: 잔차 0.28 m 인데 1 m 는
  맞는 사진 18장(7%)을 뺌, 진짜 틀린 사진은 3 m 넘게 틀림). 쓴 문턱은 diagnose.json far_from_prior_threshold.
  COLMAP 배치 그대로면 맞는 사진도 걸림 (prior_matching RESULTS 5절)
- orientation (도면 좌표일 때만): 짐벌 영상이라 카메라 위 방향(-R 의 둘째 행)이 +z 근처여야 함. 중앙값 z 가
  FLIP_UP_Z 미만이면 모델이 뒤집힘(위아래·좌우 거울로 놓임, e2e_v4 한 번 정합 -0.83) -> data_clean 을 만들지 않고 실패
  (뒤집힌 모델을 train 에 넘기지 않음; 남아 있던 data_clean 도 _prev_ 로 옮김). register.json align 회전 행렬식이 음수(거울)여도 실패.
  TILT_UP_Z 미만이면 경고만.
- route_timing (register.mode anchored): register.json anchored_timing 의 동선 시간 검사 결과를 옮기고 경고면 warnings 에.
  register 가 다시 나눈 동선(priors_retimed.json)으로 정합했으면 far_from_prior 도 그것과 비교
- rotation_jumps: 촬영 순서대로 회전이 둘레(앞뒤 5걸음)보다 갑자기 튄 곳 (짐벌 영상은 부드럽게 돎).
  사진 하나만 튐(spikes: 앞뒤와 둘 다 다른데 앞뒤끼리는 가까움) -> 그 사진, 두 사진 사이 튐(jumps) -> 양쪽.
  문턱 max(15도, 5 x 둘레 회전 속도 중앙값 x 프레임 간격). 위치는 맞는데 방향만 틀린 사진(순간이동이 못 잡음)
- excursions (12-04, colmap/excursion.py): 순번 이웃 걸음이 둘레(앞뒤 10걸음) 중앙 걸음 x 6 넘게 튀어 들어갔다가 되돌려 나오는 구간
  (회전은 둘레 회전 속도 x 5 와 20° 중 큰 것 = 빨리 도는 곳은 문턱도 큼). 12장 이하 구간의 사진을 뺌. 복도 1 external #612~618
  (1.3~1.5 m·38~47°, 이웃은 cm) 을 순간이동(원본 프레임 번호로 나눈 속도 x 전체 중앙 5배)·회전 튐이 못 잡아서. register 의 앞뒤 프레임
  재정합이 같은 검사로 먼저 다시 붙이므로 여기 남은 것은 재정합이 못 고친 것. 더 긴 구간은 경고만.
  12-04 2차: 회전만 갔다 온 구간(kind rot)은 경고만 (복도 2 빠른 고개 돌림이 진짜 움직임이었음)
- low_observations: 3D 점 관측이 min(30, 0.1 x 중앙값) 보다 적은 사진. high_reproj_error: 사진별 평균 재투영 오차가
  max(2 px, 3 x 중앙값) 넘는 사진 (OPENCV 계열 왜곡까지 계산). 둘 다 15% 넘게 나오면 빼지 않고 경고만
- revisit (diagnose.revisit_check, 도면 좌표일 때만, 사진은 안 뺌): 시간이 revisit_min_gap 장 넘게 떨어졌는데 db.db 에서
  일치점이 많은 짝(같은 곳을 다시 찍음)을 register 가 쓴 모델(register.json model)로 에피폴라 오차를 잼 (colmap/revisit.py).
  같은 특징점의 3D 어긋남이 register.refine_max_offset_m 넘는 짝은 닮은 다른 곳(대피도·안내문)으로 보고 뺌.
  같은 특징점이 두 방문에서 각각 놓인 3D 점의 거리(이어져 있으면 같은 점 = 0)도 잼. 사진 번호 50장 단위로 에피폴라 오차 중앙이
  revisit_warn_px 넘거나 3D 어긋남 중앙이 revisit_warn_m 넘는 곳 -> 경고 (이중상 의심). 복도 1 이중상: 보정 전 25~59 px, 보정 후 0.8~0.9 px.
  합성 재방문 장면 이중상(20 cm, 복도 방향)은 에피폴라 0.5 px 로 안 보이고 3D 어긋남 39~53 cm 로 보임
  (PSNR 은 촬영한 길 근처만 봐서 통과했음, RESULT_5070_CORRIDOR12.md 3-4)
- register 접힘 판정(register.json folded)이면 문제 구간과 함께 경고로 옮김
- excluded = 사진 자체가 틀린 증거가 있는 검사들의 합집합 (순간이동, 회전 튐, 갔다 온 구간, 관측 부족, 재투영 오차 큼) -> data_clean/sparse/0
  (원본 data/ 는 그대로). 12-03: outside_space·far_from_prior 는 경고만 (diagnose.exclude_by_position auto 기본: register 가
  모델을 접힘으로 판정했을 때만 뺌 — 접힌 조각은 사진끼리 맞아 다른 검사로 안 걸림). 대충 그린 동선·도면과의 거리는 사진이 틀린
  증거가 아님 (복도 1: "동선에서 멂" 75장을 빼 구멍). 틀린 자세는 register 의 앞뒤 프레임 재정합(recover_neighbors)이 다시 붙이거나
  빼고, 접힘은 register 판정 경고로. true = 예전처럼 늘 뺌, false = 접혀도 안 뺌.
  diagnose.json excluded_by = {이유: 장수} (사진 하나가 여러 이유면 각각 셈), position_warnings = 경고만 한 사진 수

data_clean/images 는 사진을 복사하지 않고 data/images 를 가리킴:
  Windows: 디렉터리 정션(junction). 관리자 권한·개발자 모드가 필요 없고(심볼릭 링크는 필요), 다른 프로그램
  (Brush, LichtFeld)에는 보통 폴더로 보임. 정션이 안 되면 파일별 하드 링크(같은 드라이브, 권한 불필요),
  그것도 안 되면 복사.  리눅스·맥: 심볼릭 링크.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np

from .. import schemas
from ..colmap import model as cmodel
from ..colmap.runner import move_aside
from ..pathing import FRAME_RE
from .base import Stage, StageContext, StageResult

JUMP_FACTOR = 5.0      # 중앙 속도의 몇 배부터 순간이동
JUMP_TOP = 15          # 가장 빠른 몇 곳을 뺄지 (복도 1 실험 값)
FAR_FROM_PRIOR_M = 1.0   # 문턱 아래 한계 (직접 맞춤 잔차가 없으면 이 값)
FAR_K = 5.0              # 직접 맞춤(aligned) 잔차 중앙값의 몇 배까지 '제약 근처'로 볼지
FAR_CAP_M = 2.0          # 문턱 위 한계 (잔차가 크면 모델이 접힌 것일 수 있어 너무 느슨해지지 않게)
FLIP_UP_Z = -0.5         # 카메라 위 방향 z 중앙값이 이보다 작으면 뒤집힌 모델 (실패)
TILT_UP_Z = 0.7          # 이보다 작으면 (위 방향이 45도 넘게 기욺) 경고
OUTSIDE_MAX_FRAC = 0.5  # 이보다 많이 밖이면 좌표가 안 맞는 것으로 보고 빼지 않음 (경고만)
# 자세·관측 품질 (위치만 보는 순간이동 검사가 못 잡는 것). 짐벌 영상이라 회전은 앞뒤 사진과 부드럽게 이어져야 함
ROT_JUMP_MIN_DEG = 15.0  # 앞뒤 사진과의 회전 차이가 이 각도 아래면 튐으로 안 봄 (빠른 돌기 허용)
ROT_JUMP_FACTOR = 5.0    # 둘레(앞뒤 ROT_WINDOW 걸음) 회전 속도 중앙값의 몇 배부터 튐
ROT_WINDOW = 5
ROT_TOP = 15             # 최대 몇 곳 (순간이동 JUMP_TOP 과 같음)
LOW_OBS_ABS = 30         # 3D 점 관측이 이보다 적고
LOW_OBS_REL = 0.1        #   사진 관측 수 중앙값의 이 비율보다 적으면 '관측 부족'
REPROJ_ABS_PX = 2.0      # 사진별 평균 재투영 오차가 이보다 크고
REPROJ_K = 3.0           #   사진별 중앙값의 이 배수보다 크면 '재투영 오차 큼' (COLMAP 관측 문턱 기본 4 px)
QUALITY_MAX_FRAC = 0.15  # 관측 부족·재투영 오차 큼이 이 비율 넘게 나오면 문턱·데이터 문제로 보고 빼지 않음 (경고만)


def frame_no(name: str) -> int | None:
    m = FRAME_RE.match(Path(name).name)
    return int(m.group(2)) if m else None


def find_teleports(names: list[str], C: np.ndarray, k: float = JUMP_FACTOR, top: int = JUMP_TOP) -> list[dict]:
    """촬영 순서대로 이동 속도가 중앙값의 k 배 넘게 튄 곳 (빠른 순, 최대 top 개).
    C: 카메라 중심 (N,3). 돌려줌: [{"from", "to", "speed_x_median", "frames"}]"""
    fr = np.array([frame_no(n) if frame_no(n) is not None else -1 for n in names])
    if np.sum(fr >= 0) < 10:
        return []
    o = np.argsort(fr, kind="stable")
    o = o[fr[o] >= 0]
    C, fr = C[o], fr[o]
    nm = [names[i] for i in o]
    df = np.maximum(np.diff(fr), 1)
    v = np.linalg.norm(np.diff(C, axis=0), axis=1) / df
    mv = max(float(np.median(v)), 1e-12)
    bad = np.where((v > k * mv) & (v >= np.percentile(v, 90)))[0]
    bad = bad[np.argsort(-v[bad])][:top]
    return [{"from": nm[i], "to": nm[i + 1], "speed_x_median": round(float(v[i] / mv), 1), "frames": int(df[i])}
            for i in bad]


def rotation_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """두 회전 사이 각 (도)."""
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def find_rotation_jumps(names: list[str], Rs: list[np.ndarray] | np.ndarray, min_deg: float = ROT_JUMP_MIN_DEG,
                        k: float = ROT_JUMP_FACTOR, window: int = ROT_WINDOW, top: int = ROT_TOP) -> dict:
    """촬영 순서대로 회전이 갑자기 튄 곳. Rs: cam_from_world 회전 (N,3,3).
    - spikes: 사진 하나만 튐 = 앞(a_prev)·뒤(a_next) 사진과 둘 다 크게 다른데 앞뒤 사진끼리는 가까움
      (a_skip < 0.5 min(a_prev, a_next)) -> 그 사진만 뺌
    - jumps: 이웃 둘 사이 회전이 둘레보다 크게 튐 (spike 로 설명 안 되는 것) -> 순간이동처럼 양쪽을 뺌
    '크게' = max(min_deg, k x 둘레 걸음당 회전 중앙값 x 프레임 간격). 돌려줌 {"spikes": [...], "jumps": [...]}"""
    out = {"spikes": [], "jumps": []}
    fr = np.array([frame_no(n) if frame_no(n) is not None else -1 for n in names])
    if np.sum(fr >= 0) < 10:
        return out
    o = np.argsort(fr, kind="stable")
    o = o[fr[o] >= 0]
    R = [np.asarray(Rs[i], float) for i in o]
    nm = [names[i] for i in o]
    fr = fr[o]
    n = len(R)
    df = np.maximum(np.diff(fr), 1).astype(float)
    a = np.array([rotation_deg(R[i + 1], R[i]) for i in range(n - 1)])
    v = a / df

    def ref(i_excl: set[int], center: int) -> float:
        lo, hi = max(0, center - window), min(n - 1, center + window + 1)
        loc = [v[j] for j in range(lo, hi) if j not in i_excl]
        return float(np.median(loc)) if loc else float(np.median(v))

    spikes = []
    for i in range(1, n - 1):
        ap, an = a[i - 1], a[i]
        lim = max(min_deg, k * ref({i - 1, i}, i) * max(df[i - 1], df[i]))
        if min(ap, an) <= lim:
            continue
        ask = rotation_deg(R[i + 1], R[i - 1])
        if ask < 0.5 * min(ap, an):
            spikes.append((min(ap, an), i, ap, an, ask))
    spikes.sort(reverse=True)
    spikes = spikes[:top]
    sp_idx = {s[1] for s in spikes}
    jumps = []
    for i in range(n - 1):
        if i in sp_idx or (i + 1) in sp_idx:
            continue
        lim = max(min_deg, k * ref({i}, i) * df[i])
        if a[i] > lim:
            jumps.append((a[i], i, lim))
    jumps.sort(reverse=True)
    jumps = jumps[:max(0, top - len(spikes))]
    out["spikes"] = [{"image": nm[i], "deg_prev": round(float(ap), 1), "deg_next": round(float(an), 1),
                      "deg_skip": round(float(ask), 1)} for _, i, ap, an, ask in spikes]
    out["jumps"] = [{"from": nm[i], "to": nm[i + 1], "deg": round(float(ai), 1), "limit_deg": round(float(lim), 1),
                     "frames": int(df[i])} for ai, i, lim in jumps]
    return out


def find_excursions(names: list[str], Rs, C: np.ndarray) -> dict:
    """갔다가 돌아오는 구간 (colmap/excursion.find_excursions). Rs: cam_from_world (N,3,3). 돌려줌 {"short", "long", ...}."""
    from ..colmap import excursion
    if len(names) < 3:
        return {"short": [], "long": [], "unpaired": 0, "jumps": 0}
    R_wc = np.transpose(np.asarray(Rs, float).reshape(-1, 3, 3), (0, 2, 1))
    return excursion.find_excursions(list(names), R_wc, np.asarray(C, float))


def find_excursion_images(names: list[str], Rs, C: np.ndarray) -> set[str]:
    """짧은(12장 이하) 구간 사진, 회전만 튄 구간 빼고 (register 앞뒤 프레임 재정합 대상, diagnose 제외)."""
    from ..colmap import excursion
    return excursion.excursion_images(find_excursions(names, Rs, C))


def _project(cam: cmodel.Camera, Xc: np.ndarray) -> np.ndarray | None:
    """카메라 좌표 점 (N,3, z>0) -> 픽셀. SIMPLE_PINHOLE·PINHOLE·SIMPLE_RADIAL·RADIAL·OPENCV 만 (아니면 None)."""
    p = cam.params
    x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    if cam.model == 0:
        fx = fy = p[0]; cx, cy = p[1], p[2]; k1 = k2 = p1 = p2 = 0.0
    elif cam.model == 1:
        fx, fy, cx, cy = p[:4]; k1 = k2 = p1 = p2 = 0.0
    elif cam.model == 2:
        fx = fy = p[0]; cx, cy, k1 = p[1], p[2], p[3]; k2 = p1 = p2 = 0.0
    elif cam.model == 3:
        fx = fy = p[0]; cx, cy, k1, k2 = p[1], p[2], p[3], p[4]; p1 = p2 = 0.0
    elif cam.model == 4:
        fx, fy, cx, cy, k1, k2, p1, p2 = p[:8]
    else:
        return None
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([fx * xd + cx, fy * yd + cy], 1)


def image_quality(m: cmodel.Model) -> dict[str, dict]:
    """사진별 {"n_obs": 3D 점이 있는 관측 수, "reproj_px": 평균 재투영 오차 (계산 못 하면 None)}."""
    if m.points:
        ids = np.fromiter(m.points.keys(), np.int64, len(m.points))
        xyz = np.array([pt.xyz for pt in m.points.values()], float)
        order = np.argsort(ids)
        ids, xyz = ids[order], xyz[order]
    else:
        ids, xyz = np.zeros(0, np.int64), np.zeros((0, 3))
    out = {}
    for im in m.images.values():
        pid = np.asarray(im.pid, np.int64)
        sel = pid >= 0
        if len(ids):
            pos = np.clip(np.searchsorted(ids, pid[sel]), 0, len(ids) - 1)
            ok = ids[pos] == pid[sel]
        else:
            pos, ok = np.zeros(0, int), np.zeros(int(sel.sum()), bool)
        rec = {"n_obs": int(ok.sum()), "reproj_px": None}
        cam = m.cameras.get(im.camera_id)
        if cam is not None and ok.sum() >= 5:
            X = xyz[pos[ok]]
            Xc = X @ im.R.T + im.t
            front = Xc[:, 2] > 1e-6
            if front.sum() >= 5:
                uv = _project(cam, Xc[front])
                if uv is not None:
                    obs = np.asarray(im.xy, float)[sel][ok][front]
                    rec["reproj_px"] = round(float(np.mean(np.linalg.norm(uv - obs, axis=1))), 3)
        out[im.name] = rec
    return out


def quality_flags(q: dict[str, dict]) -> dict:
    """image_quality 결과 -> {"low_obs": [...], "high_reproj": [...], "thresholds": {...}} (문턱은 모듈 상수)."""
    nob = np.array([r["n_obs"] for r in q.values()], float)
    med_obs = float(np.median(nob)) if len(nob) else 0.0
    obs_thr = min(LOW_OBS_ABS, LOW_OBS_REL * med_obs)
    rp = np.array([r["reproj_px"] for r in q.values() if r["reproj_px"] is not None], float)
    med_rp = float(np.median(rp)) if len(rp) else None
    rp_thr = max(REPROJ_ABS_PX, REPROJ_K * med_rp) if med_rp is not None else None
    low = sorted(n for n, r in q.items() if r["n_obs"] < obs_thr)
    high = sorted(n for n, r in q.items() if rp_thr is not None and r["reproj_px"] is not None and r["reproj_px"] > rp_thr)
    return {"low_obs": low, "high_reproj": high,
            "thresholds": {"obs": round(obs_thr, 2), "obs_median": med_obs,
                           "reproj_px": None if rp_thr is None else round(rp_thr, 3),
                           "reproj_median_px": None if med_rp is None else round(med_rp, 3)}}


def link_images(src: Path, dst: Path) -> str:
    """dst 가 src 사진 폴더를 가리키게. 돌려줌: 쓴 방법 이름."""
    src = Path(src).resolve()
    if sys.platform == "win32":
        try:
            import _winapi  # 표준 라이브러리 (문서엔 없지만 3.5 부터 있음)
            _winapi.CreateJunction(str(src), str(dst))
            return "junction"
        except Exception:  # noqa: BLE001
            pass
        dst.mkdir(parents=True, exist_ok=True)
        try:
            for f in src.iterdir():
                os.link(f, dst / f.name)
            return "hardlink"
        except OSError:
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)
            return "copy"
    os.symlink(src, dst, target_is_directory=True)
    return "symlink"


def paths_in_plan_coords(paths) -> bool:
    """구간 모델이 도면 좌표인지 (register.json mapper == pose_prior_mapper, 또는 aligned = 제약에 직접 맞춤).
    모든 단계가 이 판정 하나만 씀 (diagnose 공간 검사, walls·snap, fill 바닥·천장, merge 배치).
    priors.json 이 있어도 mapper 로 바뀌었고 직접 맞추지도 않았으면 아님."""
    info = paths.colmap / "register.json"
    if not info.exists():
        return False
    d = schemas.read_json(info)
    return bool(d.get("aligned")) or d.get("mapper") == "pose_prior_mapper"


def model_in_plan_coords(ctx: StageContext) -> bool:
    return paths_in_plan_coords(ctx.paths)


def far_threshold(reg: dict | None) -> dict:
    """far_from_prior 문턱. register.json 이 직접 맞춤(aligned)이고 align.resid_median_m 이 있으면
    clip(FAR_K x 잔차, FAR_FROM_PRIOR_M, FAR_CAP_M), 아니면 FAR_FROM_PRIOR_M. 돌려줌 {"m", "basis", ...}."""
    al = (reg or {}).get("align") or {}
    r = al.get("resid_median_m")
    if (reg or {}).get("aligned") and isinstance(r, (int, float)) and r > 0:
        thr = min(FAR_CAP_M, max(FAR_FROM_PRIOR_M, FAR_K * float(r)))
        return {"m": round(thr, 3), "basis": "align_resid", "resid_median_m": round(float(r), 4), "k": FAR_K,
                "min_m": FAR_FROM_PRIOR_M, "cap_m": FAR_CAP_M}
    return {"m": FAR_FROM_PRIOR_M, "basis": "default"}


def orientation_check(m: cmodel.Model, reg: dict | None = None) -> dict:
    """도면 좌표 모델이 뒤집히지 않았는지 (짐벌 영상: 카메라 위 방향 ≈ +z).
    up = 카메라 -y 축의 월드 방향 = -R[1] (R = cam_from_world). 돌려줌 {"up_z_median", "up_down_frac", "flipped",
    "mirrored", "tilted", "message"}. mirrored = register.json align 회전 행렬식 < 0."""
    ims = list(m.images.values())
    out = {"n": len(ims), "up_z_median": None, "up_down_frac": None, "flipped": False, "mirrored": False,
           "tilted": False, "message": ""}
    if ims:
        uz = np.array([-im.R[1, 2] for im in ims])
        out["up_z_median"] = round(float(np.median(uz)), 3)
        out["up_down_frac"] = round(float((uz < 0).mean()), 3)
        out["flipped"] = bool(np.median(uz) < FLIP_UP_Z)
        out["tilted"] = bool(not out["flipped"] and np.median(uz) < TILT_UP_Z)
    rot = (((reg or {}).get("align") or {}).get("transform") or {}).get("rotation")
    if rot is not None:
        try:
            out["mirrored"] = bool(np.linalg.det(np.asarray(rot, float)) < 0)
        except Exception:  # noqa: BLE001
            pass
    if out["flipped"]:
        out["message"] = (f"모델이 도면 좌표에서 뒤집힘: 카메라 위 방향 z 중앙값 {out['up_z_median']:+.2f} "
                          f"(사진 {out['up_down_frac'] * 100:.0f}% 가 아래를 위로) -> 접히거나 뒤집힌 정합. "
                          "register pair_verify 를 켜고 다시 정합 (짐벌 수평 맞춤)")
    elif out["mirrored"]:
        out["message"] = "register.json align 변환이 거울(행렬식 < 0) -> 다시 정합"
    elif out["tilted"]:
        out["message"] = f"카메라 위 방향이 +z 에서 45도 넘게 기욺 (z 중앙값 {out['up_z_median']:+.2f}): 수평 맞춤 확인"
    return out


def diagnose_model(m: cmodel.Model, plan=None, priors: dict | None = None, far_m: float = FAR_FROM_PRIOR_M) -> dict:
    ims = list(m.images.values())
    names = [im.name for im in ims]
    C = np.array([im.center for im in ims]) if ims else np.zeros((0, 3))
    tele = find_teleports(names, C)
    rot = find_rotation_jumps(names, [im.R for im in ims])
    exc = find_excursions(names, [im.R for im in ims], C)
    qual = quality_flags(image_quality(m)) if ims else {"low_obs": [], "high_reproj": [], "thresholds": {}}
    outside, far = [], []
    if plan is not None:
        outside = sorted(n for n, c in zip(names, C) if plan.room_at(float(c[0]), float(c[1])) is None)
    if priors:
        pri = {f["image"]: np.asarray(f["xyz"], float) for f in priors.get("frames", [])}
        far = sorted(n for n, c in zip(names, C) if n in pri and np.linalg.norm(c - pri[n]) > far_m)
    return {"teleports": tele, "outside_space": outside, "far_from_prior": far, "rotation_jumps": rot,
            "excursions": {"short": exc["short"], "long": [{k: v for k, v in s.items() if k != "images"}
                                                           for s in exc["long"]]},
            "low_observations": qual["low_obs"], "high_reproj_error": qual["high_reproj"],
            "quality_thresholds": qual["thresholds"]}


def revisit_check(ctx: StageContext, reg: dict | None) -> dict:
    """재방문 일관성 (머리말). 돌려줌 diagnose.json revisit: {"pairs", "median_px", ..., "blocks", "kinds", "warn", "message"}
    또는 {"skipped": 이유}."""
    from ..colmap import revisit
    from .register import best_model
    p, dc = ctx.paths, ctx.project.cfg.diagnose
    rel = (reg or {}).get("model")
    mdir = p.colmap / rel if rel else best_model(p.sparse)[0]
    if mdir is None or not Path(mdir).exists():
        return {"skipped": "정합 모델 없음"}
    if not p.db.exists():
        return {"skipped": "db.db 없음"}
    m = cmodel.read_model(mdir)
    if not m.cameras:
        return {"skipped": "카메라 없음"}
    pd = revisit.read_pairs(p.db, next(iter(m.cameras.values())), min_gap=dc.revisit_min_gap)
    recs = revisit.assess(m, pd, ctx.project.cfg.register.refine_max_offset_m)
    kinds: dict[str, int] = {}
    for r in recs:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    out = {"model": str(Path(mdir).relative_to(p.colmap).as_posix()) if Path(mdir).is_relative_to(p.colmap) else str(mdir),
           "min_gap": dc.revisit_min_gap, "warn_px": dc.revisit_warn_px, "warn_m": dc.revisit_warn_m, "kinds": kinds,
           **revisit.summarize(recs, dc.revisit_warn_px)}
    bl = revisit.blocks(recs, pd.names, warn_px=dc.revisit_warn_px, warn_m=dc.revisit_warn_m)
    out["blocks"] = bl
    out["warn"] = bool(bl)
    refined = bool(((reg or {}).get("refine") or {}).get("applied"))
    if bl:
        where = ", ".join(f"{b['a']} <-> {b['b']} {b['off_median_m'] * 100:.0f} cm·{b['median_px']} px ({b['pairs']}짝)"
                          for b in bl[:5])
        out["message"] = (f"재방문 일관성: 같은 곳을 다시 찍은 짝 {out.get('pairs', 0)}개, 두 방문의 같은 점 3D 어긋남 중앙 "
                          f"{(out.get('off_median_m') or 0) * 100:.0f} cm, 에피폴라 오차 중앙 {out.get('median_px')} px. "
                          f"어긋난 곳 (사진 번호 묶음, 3D 어긋남·에피폴라): {where}"
                          " -> 두 번 지난 곳이 어긋나 같은 물체가 두 겹(이중상)일 수 있음. 3D 로 그 구간을 확인"
                          + (" (재방문 보정 뒤에도 남음)" if refined else
                             " (register.refine_revisits 를 켜고 register 를 다시: data 폴더를 옆으로 옮기고 run)"))
    elif out.get("pairs"):
        out["message"] = (f"재방문 일관성 통과: 같은 곳 짝 {out['pairs']}개, 3D 어긋남 중앙 "
                          f"{(out.get('off_median_m') or 0) * 100:.0f} cm, 에피폴라 오차 중앙 {out['median_px']} px, "
                          f"10 px 넘는 짝 {out['over_10px_frac']:.0%} (닮은 다른 곳 {kinds.get('lookalike', 0)}개 뺌)")
    else:
        out["message"] = "재방문 일관성: 다시 찍은 짝 없음 (검사할 것 없음)"
    return out


class Diagnose(Stage):
    name = "diagnose"

    def outputs(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.diagnose, ctx.paths.data_clean / "sparse" / "0"]

    def prev_targets(self, ctx: StageContext) -> list[Path]:
        return [ctx.paths.diagnose, ctx.paths.data_clean]

    def run(self, ctx: StageContext) -> StageResult:
        p = ctx.paths
        if not p.data_model.exists():
            return StageResult(False, "data/sparse/0 없음 (register 먼저)")
        m = cmodel.read_model(p.data_model)
        total = len(list(p.frames.glob("f_*.jpg"))) if p.frames.exists() else len(m.images)
        in_plan = model_in_plan_coords(ctx)
        plan = schemas.load_plan(ctx.project.plan_json) if (in_plan and ctx.project.has_space) else None
        priors = schemas.read_json(p.priors) if (in_plan and p.priors.exists()) else None
        if ctx.project.has_space and not in_plan:
            ctx.log("참고: 공간은 있지만 모델이 도면 좌표가 아님 (pose_prior_mapper 안 씀) -> 공간 검사 건너뜀")
        reg = None
        if in_plan and (p.colmap / "register.json").exists():
            try:
                reg = schemas.read_json(p.colmap / "register.json")
            except Exception:  # noqa: BLE001
                reg = None
        far = far_threshold(reg)
        timing = (reg or {}).get("anchored_timing") or None
        if priors and timing and timing.get("retimed") and (p.colmap / str(timing.get("priors"))).exists():
            # register 가 동선 시간 경고로 고정점 거리를 다시 나눠 정합함 -> 그 위치 제약과 비교 (원래 동선은 틀렸다고 본 것)
            priors = schemas.read_json(p.colmap / str(timing["priors"]))
            ctx.log(f"동선 시간 경고로 다시 나눈 위치 제약({timing['priors']})과 비교")
        zs = float(((reg or {}).get("scale_cue") or {}).get("z_shift_m") or 0.0)
        if priors and zs:
            # register 가 도면 크기 추정이라 바닥을 z = 0 으로 옮김 -> 제약 높이도 같이 옮겨 비교 (xy 는 그대로)
            priors = {**priors, "frames": [{**f, "xyz": [f["xyz"][0], f["xyz"][1], f["xyz"][2] + zs]}
                                           for f in priors.get("frames", [])]}
            ctx.log(f"제약 높이를 바닥 옮김만큼 ({zs:+.2f}) 옮겨 비교")
        r = diagnose_model(m, plan, priors, far_m=far["m"])
        warn = []
        rv = None
        if in_plan and ctx.project.cfg.diagnose.revisit_check:
            try:
                rv = revisit_check(ctx, reg)
            except Exception as e:  # noqa: BLE001
                rv = {"skipped": f"검사 실패: {type(e).__name__}: {e}"}
            if rv.get("warn"):
                warn.append(rv["message"])
            elif rv.get("message"):
                ctx.log(rv["message"])
            elif rv.get("skipped"):
                ctx.log(f"재방문 일관성 검사 건너뜀: {rv['skipped']}")
        if (reg or {}).get("folded"):
            from ..colmap import fold
            att = [a for a in (reg.get("pass2_attempts") or []) if a.get("chosen")]
            loc = fold.where((att[0].get("fold") if att else None) or {})
            warn.append("register 가 2차 정합을 접힘으로 판정 (" + "; ".join((att[0].get("why") if att else None) or [])
                        + ")" + (f". 문제 구간: {loc}" if loc else "") + " -> 그 구간을 3D 로 확인")
        if timing and timing.get("warn"):
            warn.append(str(timing.get("message", "동선 시간이 틀렸을 수 있음"))
                        + (" -> register 가 다시 나눈 동선으로 다시 정합함" if timing.get("retimed") else ""))
        orient = orientation_check(m, reg) if in_plan else None
        if priors and far["basis"] != "default":
            ctx.log(f"far_from_prior 문턱 {far['m']:.2f} m (직접 맞춤 잔차 중앙 {far['resid_median_m']:.2f} m x {FAR_K:g})")
        if r["outside_space"] and len(r["outside_space"]) > OUTSIDE_MAX_FRAC * len(m.images):
            warn.append(f"방 밖 카메라 {len(r['outside_space'])}장: 절반 넘음 -> 좌표가 안 맞는 것으로 보고 빼지 않음")
            outside_ex = []
        else:
            outside_ex = r["outside_space"]
        dc = ctx.project.cfg.diagnose
        by: dict[str, set] = {}
        folded = bool((reg or {}).get("folded"))
        pos_ex = dc.exclude_by_position is True or (dc.exclude_by_position == "auto" and folded)
        if pos_ex:
            by["outside_space"] = set(outside_ex)
            by["far_from_prior"] = set(r["far_from_prior"])
            n_pos = len(by["outside_space"] | by["far_from_prior"])
            if folded and dc.exclude_by_position == "auto" and n_pos:
                warn.append(f"register 가 접힘으로 판정해 동선·도면에서 먼 사진 {n_pos}장을 뺌 (접힌 조각은 사진끼리는 맞아 "
                            "다른 검사로 안 걸림). 접힘이 아니면 diagnose.exclude_by_position: false 로 다시")
        else:
            pos_only = sorted(set(r["outside_space"]) | set(r["far_from_prior"]))
            if pos_only:
                from ..colmap.recover import ranges
                warn.append(f"동선·도면에서 먼 사진 {len(pos_only)}장 ({ranges(pos_only)}): 대충 그린 동선이면 정상일 수 있어 "
                            f"빼지 않음 (동선에서 {far['m']:.1f} m 넘음 {len(r['far_from_prior'])}, 방 밖 "
                            f"{len(r['outside_space'])}). 3D 로 그 구간이 맞는지 확인 (예전처럼 빼려면 "
                            "diagnose.exclude_by_position: true)" + (" [접힘 판정이지만 exclude_by_position false]" if folded else ""))
        excluded = set().union(*by.values()) if by else set()
        tel = set()
        for t in r["teleports"]:
            tel |= {t["from"], t["to"]}
        by["teleports"] = tel
        excluded |= tel
        rj = r["rotation_jumps"]
        rot = {s_["image"] for s_ in rj["spikes"]}
        for t in rj["jumps"]:
            rot |= {t["from"], t["to"]}
        by["rotation_jumps"] = rot
        excluded |= rot
        exs = r["excursions"]
        ex_cut = [s_ for s_ in exs["short"] if s_.get("kind") != "rot"]     # 회전만 = 빠른 고개 돌림일 수 있음 (복도 2) -> 경고만
        ex_rot = [s_ for s_ in exs["short"] if s_.get("kind") == "rot"]
        exi = set().union(*[set(s_["images"]) for s_ in ex_cut]) if ex_cut else set()
        by["excursions"] = exi
        excluded |= exi
        if ex_cut:
            from ..colmap.recover import ranges
            ctx.log(f"갔다가 돌아오는 구간 {len(ex_cut)}곳 {len(exi)}장 ({ranges(exi)}) 뺌: 이웃 걸음의 "
                    + ", ".join(f"{s_['enter_ratio']:g}·{s_['leave_ratio']:g}배 {s_['enter_deg']:g}°" for s_ in ex_cut[:4])
                    + " (앞뒤 프레임 재정합이 못 고침)")
        if ex_rot:
            warn.append(f"회전만 갔다 온 짧은 구간 {len(ex_rot)}곳 ("
                        + ", ".join(f"{s_['first']}~{s_['last']} {s_['enter_deg']:g}°" for s_ in ex_rot[:4])
                        + "): 빠른 고개 돌림일 수 있어 빼지 않음")
        if exs["long"]:
            warn.append(f"갔다가 돌아오는 긴 구간 {len(exs['long'])}곳 ("
                        + ", ".join(f"{s_['first']}~{s_['last']} {s_['n']}장" for s_ in exs["long"][:3])
                        + "): 빼지 않음. 3D 로 그 구간 방향이 맞는지 확인")
        for key, label in (("low_observations", "3D 점 관측 부족"), ("high_reproj_error", "재투영 오차 큰")):
            bad = r[key]
            if bad and len(bad) > QUALITY_MAX_FRAC * len(m.images):
                warn.append(f"{label} 사진 {len(bad)}장: {QUALITY_MAX_FRAC:.0%} 넘음 -> 문턱·데이터 문제로 보고 빼지 않음")
            else:
                by[key] = set(bad)
                excluded |= set(bad)
        out = {"version": schemas.VERSION, "registered": len(m.images), "total": total,
               "reproj_error_px": None if m.mean_reproj_error() is None else round(m.mean_reproj_error(), 3),
               "teleports": r["teleports"], "outside_space": r["outside_space"],
               "far_from_prior": r["far_from_prior"],
               "rotation_jumps": r["rotation_jumps"], "low_observations": r["low_observations"],
               "excursions": {"short": [{k: v for k, v in s_.items() if k != "images"} for s_ in exs["short"]],
                              "long": exs["long"], "images": sorted(exi)},
               "high_reproj_error": r["high_reproj_error"], "quality_thresholds": r["quality_thresholds"],
               "far_from_prior_threshold": far if priors else None,
               "orientation": orient, "excluded": sorted(excluded), "warnings": warn,
               "exclude_by_position": dc.exclude_by_position, "excluded_position": pos_ex,
               "excluded_by": {k: len(v) for k, v in by.items() if v},
               "position_warnings": 0 if pos_ex else len(set(r["outside_space"]) | set(r["far_from_prior"])),
               "route_timing": None if not timing else {k: timing.get(k) for k in (
                   "warn", "spread", "retimed", "anchor_shift_s", "message", "skipped")},
               "revisit": rv}
        if orient and orient["tilted"]:
            warn.append(orient["message"])
        for w in warn:
            ctx.log("경고: " + w)
        if orient and (orient["flipped"] or orient["mirrored"]):
            out["failed"] = orient["message"]
            clean = p.data_clean
            if clean.exists():   # 예전 data_clean 으로 train 이 돌지 않게 (지우지 않고 옮김)
                ctx.log(f"이전 data_clean -> {move_aside(clean).name} (뒤집힌 모델이라 새로 안 만듦)")
            schemas.write_json(p.diagnose, out)
            return StageResult(False, "뒤집힌 모델: " + orient["message"], [p.diagnose])

        clean = p.data_clean
        if clean.exists():
            ctx.log(f"끝나지 않은 data_clean -> {move_aside(clean).name}")
        try:
            new, n = cmodel.remove_images(m, excluded)
            cmodel.write_model(new, clean / "sparse" / "0_tmp")
            how = link_images(p.data / "images", clean / "images")
            (clean / "sparse" / "0_tmp").rename(clean / "sparse" / "0")
        except Exception as e:  # noqa: BLE001
            old = move_aside(clean)
            return StageResult(False, f"data_clean 만들기 실패: {e} (중간 결과 {old.name if old else '-'})")
        schemas.write_json(p.diagnose, out)
        ctx.log(f"사진 {how} 로 연결")
        return StageResult(True, f"등록 {len(m.images)}/{total}, 순간이동 {len(r['teleports'])}곳, "
                                 f"회전 튐 {len(rj['spikes']) + len(rj['jumps'])}곳, 갔다 온 구간 {len(ex_cut)}곳, 관측 부족 {len(r['low_observations'])}, "
                                 f"재투영 큼 {len(r['high_reproj_error'])}, "
                                 f"방 밖 {len(r['outside_space'])}, 제약에서 멂 {len(r['far_from_prior'])}"
                                 + (" (접힘 판정이라 뺌)" if pos_ex and folded else "" if pos_ex else " (이 둘은 경고만)")
                                 + f" -> {n}장 뺌",
                           [p.diagnose, clean / "sparse" / "0"])
