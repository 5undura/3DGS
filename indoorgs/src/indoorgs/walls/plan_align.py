"""도면 벽을 축척·수평 기준으로: 맞춘 면(모델 좌표) -> 도면 면(도면 좌표) 닮음 변환 다시 맞추기.

정합은 손으로 그린 동선(priors)에 맞춰 도면 좌표에 놓이므로 동선 축척 오차가 그대로 남음 (e2e_v4: 4.8%
작게 -> 옆벽 5~7 cm, 천장 11 cm 안쪽). 줄자로 잰 도면 치수는 동선보다 정확하므로, 마주 보는 면 쌍이 맞춰졌으면
면 위치로 모델 -> 도면 닮음 변환(축척 s, 회전 R, 이동 t)을 다시 맞춤. 바닥·천장·벽 법선으로 수평(기울기)도 바로잡음.

  x_도면 = s R (x - c) + c + t       c = 기준점 (카메라 중심 평균, 없으면 맞춘 면 가운데 평균)

1) 회전: 맞춘 면 법선 n_f 를 도면 법선 n_p 로 (가중 Kabsch/Wahba). 기울기를 실제로 맞춘 면만
   (offset_only·clamped 면은 법선 정보가 없거나 잘린 값이라 뺌). MAX_ROT_DEG 넘으면 회전은 안 함.
2) 축척·이동: 면마다 n_p·(s R(p_f - c) + c + t) = d_p  (p_f = 맞춘 면 가운데). (s, t) 4개 미지수 가중 최소제곱,
   약한 사전값(s = 1, t = 0)으로 면이 없는 방향은 그대로 둠. 그 면을 빼고 맞춘 변환으로 잰 예측 잔차가
   OUTLIER_M + REL_TOL x (기준점에서 면까지 거리) 넘는 면은 (쌍이 남는 한) 가장 큰 것부터 하나씩 뺌.
3) 적용 조건 (apply): 마주 보는 맞춘 면 쌍이 하나 이상 남음 (축척을 잴 수 있음), |s - 1| ≤ MAX_SCALE_DEV,
   |t| ≤ MAX_SHIFT_M. 아니면 기록만.

쓰는 면: sources ("fit", "fit_scaled"). "infer" 는 도면 치수를 이미 옮긴 면이라 축척 정보가 없어 안 씀.
"plan" 은 못 맞춘 면.

변환은 walls/planes.json "plan_align" 에 기록만 하고, 학습·snap·repair 는 모델 좌표 그대로 (맞춘 면도 모델 좌표라
서로 맞음). merge 가 도면 좌표 구간 PLY 를 건물 좌표에 놓을 때 이 행렬을 곱함 (walls.plan_align 켜졌을 때).
원본 PLY·모델은 그대로.
"""
from __future__ import annotations

import math

import numpy as np

from .planes import Plane, WALL

__all__ = ["fit_plan_align", "apply_to_plane", "MAX_ROT_DEG", "MAX_SCALE_DEV", "MAX_SHIFT_M", "OUTLIER_M"]

SOURCES = ("fit", "fit_scaled")
MAX_ROT_DEG = 3.0          # 이보다 큰 회전은 맞추지 않음 (refine max_tilt_deg 와 같은 크기; 짐벌 수평이 이미 맞춤)
MAX_SCALE_DEV = 0.15       # |s - 1| 이 이보다 크면 적용 안 함 (refine.MAX_SCALE_DEV 와 같음)
MAX_SHIFT_M = 1.0          # 이동이 이보다 크면 적용 안 함 (도면 좌표 정합이 이미 1 m 안)
OUTLIER_M = 0.15           # 그 면 없이 맞춘 변환의 예측 잔차가 이것 + REL_TOL x 거리 넘으면 빼고 다시 맞춤 (잘못 잡은 면)
REL_TOL = 0.02             # 거리(기준점 -> 면) 비례 허용 (도면 줄자 오차·축척 차이, refine.SCALE_WARN 과 같음)
PRIOR_W = 1e-3             # 사전값 무게 (면 무게 합 대비)


def _center(p: Plane) -> np.ndarray:
    if p.polygon is not None and len(p.polygon) >= 3:
        xy = np.asarray(p.polygon, float)
        c = np.array([xy[:, 0].mean(), xy[:, 1].mean(), 0.0])
        c[2] = (p.d - p.n[0] * c[0] - p.n[1] * c[1]) / p.n[2] if abs(p.n[2]) > 1e-6 else p.origin[2]
        return c
    return p.point(p.size[0] / 2, p.size[1] / 2)


def _weight(p: Plane, info: dict) -> float:
    cov = info.get("coverage")
    cov = float(cov) if isinstance(cov, (int, float)) and cov > 0 else 0.5
    return math.sqrt(max(p.area(), 1e-3)) * cov


def _kabsch(A: np.ndarray, B: np.ndarray, w: np.ndarray) -> np.ndarray:
    """R 이 A[i] -> B[i] (단위 벡터) 를 가중 최소제곱으로."""
    H = (A * w[:, None]).T @ B
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])
    return Vt.T @ D @ U.T


def _rot_deg(R: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def _opposite_pairs(ids: list[str], planes: dict[str, Plane]) -> list[tuple[str, str]]:
    out = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            pa, pb = planes[a], planes[b]
            if pa.room == pb.room and float(pa.n @ pb.n) < -0.996:   # 175도 넘게 반대
                out.append((a, b))
    return out


def _solve_st(rows, R, c, w):
    """rows: [(n_p, p_f, d_p)]. 돌려줌 s, t."""
    A, y = [], []
    for n_p, p_f, d_p in rows:
        q = R @ (p_f - c)
        A.append([float(n_p @ q), *n_p])
        y.append(float(d_p - n_p @ c))
    A, y = np.asarray(A), np.asarray(y)
    lam = PRIOR_W * float(w.sum())
    # 사전값: s = 1, t = 0
    Ap = np.vstack([A * np.sqrt(w)[:, None], math.sqrt(lam) * np.eye(4)])
    yp = np.concatenate([y * np.sqrt(w), math.sqrt(lam) * np.array([1.0, 0, 0, 0])])
    sol, *_ = np.linalg.lstsq(Ap, yp, rcond=None)
    return float(sol[0]), sol[1:].astype(float)


def matrix(s: float, R: np.ndarray, t: np.ndarray, c: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = c + t - s * R @ c
    return M


def apply_to_plane(M: np.ndarray, p: Plane) -> Plane:
    """닮음 변환 M 을 면에 (법선·원점·축·크기·구멍·다각형)."""
    A = M[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    R = A / s
    n = R @ p.n
    o = A @ p.origin + M[:3, 3]
    U, V = R @ p.U, R @ p.V
    poly = None
    if p.polygon is not None:
        poly = [tuple((A @ np.array([x, y, p.origin[2]]) + M[:3, 3])[:2]) for x, y in p.polygon]
    return Plane(p.id, p.kind, p.room, n, float(n @ o), o, U, V, (p.size[0] * s, p.size[1] * s),
                 [tuple(v * s for v in h) for h in p.holes], poly)


def _residuals(ids, plan_by, fit_by, M):
    out = {}
    for pid in ids:
        q = apply_to_plane(M, fit_by[pid]) if M is not None else fit_by[pid]
        pp = plan_by[pid]
        out[pid] = float(pp.signed_dist(_center(q)))   # + = 도면 면보다 방 안쪽
    return out


def fit_plan_align(plan_planes: list[Plane], fitted: list[Plane], infos: list[dict], *,
                   centers: np.ndarray | None = None, sources=SOURCES, max_rot_deg: float = MAX_ROT_DEG,
                   max_scale_dev: float = MAX_SCALE_DEV, max_shift_m: float = MAX_SHIFT_M,
                   outlier_m: float = OUTLIER_M, rel_tol: float = REL_TOL, skip_kinds=()) -> dict:
    """돌려줌 {"apply", "matrix_4x4", "scale", "rot_deg", "tilt_before_deg", "tilt_after_deg", "shift_m", "pivot",
    "planes_used", "dropped", "pairs", "resid_before_m", "resid_after_m", "rms_before_m", "rms_after_m", "message"}.
    resid = 맞춘 면 가운데의 도면 면까지 부호 거리 (변환 전·후, 도면 좌표).
    skip_kinds: 뺄 면 종류 (도면 크기가 추정이면 ("ceiling",): 천장 높이는 짐작 m 라 도면 좌표 축척과 안 맞음)."""
    src = {i["id"]: i for i in infos}
    plan_by = {p.id: p for p in plan_planes}
    fit_by = {q.id: q for q in fitted}
    ids = [q.id for q in fitted if (src.get(q.id) or {}).get("source") in sources and q.id in plan_by
           and q.kind not in skip_kinds]
    out = {"apply": False, "matrix_4x4": np.eye(4).tolist(), "scale": 1.0, "rot_deg": 0.0, "shift_m": 0.0,
           "planes_used": [], "dropped": [], "pairs": [], "sources": list(sources), "message": ""}
    out["resid_before_m"] = {k: round(v, 4) for k, v in _residuals(ids, plan_by, fit_by, None).items()}
    if not ids:
        out["message"] = "맞춘 면 없음 -> 도면 기준 변환 안 함"
        return out
    w_all = {pid: _weight(fit_by[pid], src[pid]) for pid in ids}
    c = (np.asarray(centers, float).mean(0) if centers is not None and len(centers)
         else np.mean([_center(fit_by[i]) for i in ids], 0))
    c = np.asarray(c, float)
    # 1) 회전 (기울기를 실제로 맞춘 면만)
    rid = [i for i in ids if not src[i].get("offset_only") and not src[i].get("clamped")]
    R = np.eye(3)
    rot_note = ""
    if len(rid) >= 2:
        A = np.array([fit_by[i].n for i in rid])
        B = np.array([plan_by[i].n for i in rid])
        if np.linalg.norm(np.cross(A[:, None, :], A[None, :, :]), axis=-1).max() > 0.1:   # 평행 아닌 법선 2개 이상
            R = _kabsch(A, B, np.array([w_all[i] for i in rid]))
        if _rot_deg(R) > max_rot_deg:
            rot_note = f"회전 {_rot_deg(R):.1f}도 > {max_rot_deg:g}도 -> 회전 안 함"
            R = np.eye(3)
    # 2) 축척·이동 (+ 잘못 잡은 면 하나씩 빼기: 그 면 없이 맞춘 변환으로 잰 예측 잔차가
    #    outlier_m + rel_tol x (기준점에서 면까지 거리) 를 넘는 면 중 가장 큰 것. 거리 항 = 도면 줄자 오차가 긴 쪽에서 커지는 몫)
    def solve(sub):
        rows = [(plan_by[i].n, _center(fit_by[i]), plan_by[i].d) for i in sub]
        s_, t_ = _solve_st(rows, R, c, np.array([w_all[i] for i in sub]))
        return s_, t_, matrix(s_, R, t_, c)

    use = list(ids)
    dropped = []
    while len(use) > 3:
        worst, worst_x = None, 0.0
        for i in use:
            rest = [k for k in use if k != i]
            if not _opposite_pairs(rest, plan_by):
                continue
            pred = _residuals([i], plan_by, fit_by, solve(rest)[2])[i]
            lim = outlier_m + rel_tol * abs(float(plan_by[i].signed_dist(c)))
            if abs(pred) > lim and abs(pred) - lim > worst_x:
                worst, worst_x = i, abs(pred) - lim
                worst_pred = pred
        if worst is None:
            break
        dropped.append({"id": worst, "pred_resid_m": round(float(worst_pred), 4)})
        use = [k for k in use if k != worst]
    s, t, M = solve(use)
    pairs = _opposite_pairs(use, plan_by)
    # 기울기: 바닥 법선의 +z 에서 벗어난 각 (변환 전·후)
    fl = [i for i in use if fit_by[i].kind != WALL and i in rid]

    def tilt(Rm):
        if not fl:
            return None
        ang = []
        for i in fl:
            n = Rm @ fit_by[i].n
            ang.append(math.degrees(math.acos(min(1.0, abs(float(n @ plan_by[i].n))))))
        return round(float(np.mean(ang)), 3)

    shift = float(np.linalg.norm(t))
    res_after = _residuals(ids, plan_by, fit_by, M)
    rb = np.array([out["resid_before_m"][i] for i in use])
    ra = np.array([res_after[i] for i in use])
    out.update(matrix_4x4=[[round(float(v), 8) for v in row] for row in M], scale=round(s, 5),
               rot_deg=round(_rot_deg(R), 3), shift_m=round(shift, 4), pivot=[round(float(v), 4) for v in c],
               tilt_before_deg=tilt(np.eye(3)), tilt_after_deg=tilt(R), planes_used=use, dropped=dropped,
               pairs=[list(p) for p in pairs], resid_after_m={k: round(v, 4) for k, v in res_after.items()},
               rms_before_m=round(float(np.sqrt(np.mean(rb ** 2))), 4),
               rms_after_m=round(float(np.sqrt(np.mean(ra ** 2))), 4))
    why = []
    if not pairs:
        why.append("마주 보는 맞춘 면 쌍 없음 (축척을 잴 수 없음)")
    if abs(s - 1) > max_scale_dev:
        why.append(f"축척 {s:.3f} 이 1 에서 {max_scale_dev * 100:.0f}% 넘게 벗어남 (잘못 맞춘 면?)")
    if shift > max_shift_m:
        why.append(f"이동 {shift:.2f} m > {max_shift_m:g} m")
    out["apply"] = not why
    head = (f"도면 기준 변환: 축척 {s:.4f}, 회전 {out['rot_deg']:.2f}도, 이동 {shift * 100:.1f} cm, "
            f"면 잔차 RMS {out['rms_before_m'] * 100:.1f} -> {out['rms_after_m'] * 100:.1f} cm")
    out["message"] = head + ("" if not why else " / 적용 안 함: " + "; ".join(why)) + (f" / {rot_note}" if rot_note else "")
    return out
