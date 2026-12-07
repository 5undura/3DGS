"""구간 배치 보조 (12-05, merge 가 씀). 동선 없이 정합한 구간(예전 정합 가져오기·LingBot 길 없이)을 도면 좌표에 놓기.

1) layout_v4 입력 변환 (tools/layout_v4.json, AVT 저장소 v4/layout.json 사본)
   - 행렬 = COLMAP 모델 좌표 -> 예전 건물 좌표. "_convention": "Brush/3DGS y-down: floor y=0, up=-y, 1 unit=1 m".
   - IndoorGS 도면 좌표는 z 위 (x 오른쪽, y 위쪽(도면), 바닥 z = 0). y-down -> z-up 고정 회전 AX = [x=X, y=Z, z=-Y]
     (행렬식 +1 인 유일한 것: z = -Y, x = X 이면 y = Z). merge.layout_axes (auto = 도면 있을 때만).
   - 예전 건물 좌표의 수평 원점·방향은 도면(plan.json)과 다름 -> G (건물 z-up -> 도면) 를
     입력 최상위 "to_plan_4x4" 또는 "to_plan": {"yaw_deg", "shift": [x, y(, z)], "scale"} 로 주거나,
     merge.layout_to_plan auto 면 찍은 방(scope.json·project.yaml rooms)이 있는 layout 구간마다 카메라 중심 평균 -> 방 바닥 중심
     짝으로 수평 회전·이동 (2D Umeyama, 방 2개 이상, 1개면 이동만, 축척은 1 고정. 3개 이상이면 잔차 큰 것 하나 빼고 다시).
   - 최종 시작 배치 M = G AX M_v4. 그 뒤 merge 의 이음부 사진 맞춤이 이웃(복도 등)에 붙여 다듬음 (시작 배치 3 m·20° 안이면).
2) 방 힌트 배치 (room_hint): 배치가 전혀 없는 구간이 찍은 방을 골랐을 때 대충 놓기.
   짐벌 수평(pair_verify.level_rotation) -> 카메라 높이로 축척 (scale_cue.measure_floor, h = camera_height)
   -> 벽 띠 점(바닥 + 0.4~1.9 m)의 수평 주 방향을 방 다각형 가장 긴 변 방향에 맞춘 방향 4개 (90° 씩)
   -> 각 방향마다 카메라 중심 평균 = 방 중심에서 시작해 점 -> 방 벽 선분 거리로 이동만 다듬음 (몇 번)
   -> 점수 = 벽 선분 0.15 m 안 점 비율 - 방 밖 카메라 비율 + 문 근처 시작·끝 보너스(영상은 대개 문에서 시작·끝).
   직사각형 방은 180° 가 비슷 (ambiguous 기록) -> 이음부 사진 맞춤·"위치 손보기" 로.
"""
from __future__ import annotations

import math
import re

import numpy as np

AX_Y_DOWN = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, -1.0, 0, 0], [0, 0, 0, 1.0]])   # (X,Y,Z) y-down -> (X, Z, -Y)
AX_Y_UP = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]])     # (X,Y,Z) y-up  -> (X, -Z, Y)


# ---------------------------------------------------------------- layout_v4 변환
def up_axis(d: dict) -> str | None:
    """입력 layout 의 위 축: "-y" | "y" | "z" | None (모름). 최상위 "up_axis" 가 먼저, 없으면 "_convention" 글에서."""
    u = d.get("up_axis")
    if u in ("-y", "y", "z"):
        return u
    txt = str(d.get("_convention", "")).lower()
    if re.search(r"y[\s_-]*down|up\s*=\s*-y", txt):
        return "-y"
    if re.search(r"y[\s_-]*up|up\s*=\s*\+?y\b", txt):
        return "y"
    if re.search(r"z[\s_-]*up", txt):
        return "z"
    return None


def axes_matrix(up: str | None) -> np.ndarray:
    return {"-y": AX_Y_DOWN, "y": AX_Y_UP}.get(up, np.eye(4)).copy()


def rot_z(yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    return M


def to_plan_given(d: dict) -> tuple[np.ndarray | None, dict]:
    """입력에 적힌 건물 -> 도면 변환. 없으면 (None, {})."""
    if d.get("to_plan_4x4") is not None:
        M = np.asarray(d["to_plan_4x4"], float)
        if M.shape != (4, 4):
            raise ValueError("to_plan_4x4 는 4x4")
        return M, {"how": "given", "key": "to_plan_4x4"}
    tp = d.get("to_plan")
    if isinstance(tp, dict):
        sh = [float(v) for v in (tp.get("shift") or [0.0, 0.0])]
        sh = (sh + [0.0, 0.0, 0.0])[:3]
        s = float(tp.get("scale", 1.0))
        M = rot_z(float(tp.get("yaw_deg", 0.0)))
        M[:3, :3] *= s
        M[:3, 3] = sh
        return M, {"how": "given", "key": "to_plan", **{k: tp.get(k) for k in ("yaw_deg", "shift", "scale")}}
    return None, {}


def polygon_centroid(poly) -> tuple[np.ndarray, float]:
    """바닥 다각형 넓이 중심 (2,), 넓이."""
    P = np.asarray(poly, float)[:, :2]
    x, y = P[:, 0], P[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y2 - x2 * y
    a = cr.sum() / 2.0
    if abs(a) < 1e-12:
        return P.mean(0), 0.0
    return np.array([((x + x2) * cr).sum(), ((y + y2) * cr).sum()]) / (6.0 * a), abs(a)


def rooms_centroid(plan, ids) -> tuple[np.ndarray, float] | None:
    """방 여러 개면 넓이 가중 평균 (2,), floor_z 평균."""
    rs = [r for r in plan.rooms if r.id in set(ids)]
    if not rs:
        return None
    cs = [polygon_centroid(r.floor) for r in rs]
    w = np.array([max(a, 1e-6) for _, a in cs])
    c = (np.array([c for c, _ in cs]) * w[:, None]).sum(0) / w.sum()
    return c, float(np.mean([r.floor_z for r in rs]))


def fit_2d(src: np.ndarray, dst: np.ndarray, allow_scale: bool = False) -> tuple[float, float, np.ndarray]:
    """dst ~= s R(yaw) src + t (2D). 돌려줌 (yaw_deg, s, t (2,)). 1점이면 이동만."""
    src, dst = np.asarray(src, float).reshape(-1, 2), np.asarray(dst, float).reshape(-1, 2)
    if len(src) == 1:
        return 0.0, 1.0, dst[0] - src[0]
    ms, md = src.mean(0), dst.mean(0)
    a = (src[:, 0] - ms[0]) + 1j * (src[:, 1] - ms[1])
    b = (dst[:, 0] - md[0]) + 1j * (dst[:, 1] - md[1])
    z = (np.conj(a) * b).sum()
    yaw = math.atan2(z.imag, z.real)
    s = float(abs(z) / max((np.abs(a) ** 2).sum(), 1e-12)) if allow_scale else 1.0
    c, sn = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -sn], [sn, c]])
    t = md - s * R @ ms
    return math.degrees(yaw), s, t


def fit_to_plan_rooms(pairs: list[tuple[str, np.ndarray, np.ndarray, float]], allow_scale: bool = False,
                      drop_k: float = 2.5, drop_min_m: float = 1.0) -> tuple[np.ndarray | None, dict]:
    """pairs = [(구간, 건물 z-up 카메라 중심 평균 (3,), 방 중심 (2,), 방 floor_z)] -> G 4x4 (건물 -> 도면), 기록.
    3개 이상이면 잔차가 중앙값 x drop_k 와 drop_min_m 을 둘 다 넘는 가장 큰 하나를 빼고 다시."""
    if not pairs:
        return None, {"how": "none", "reason": "찍은 방을 고른 layout 구간이 없음"}
    names = [p[0] for p in pairs]
    S = np.array([p[1][:2] for p in pairs], float)
    D = np.array([p[2] for p in pairs], float)
    use = np.ones(len(pairs), bool)
    dropped = []
    for _ in range(2):
        yaw, s, t = fit_2d(S[use], D[use], allow_scale and use.sum() >= 3)
        c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        R = np.array([[c, -sn], [sn, c]])
        res = np.linalg.norm(S @ R.T * s + t - D, axis=1)
        if use.sum() >= 3:
            i = int(np.argmax(np.where(use, res, -1)))
            med = float(np.median(res[use]))
            if res[i] > max(drop_k * med, drop_min_m):
                use[i] = False
                dropped.append(names[i])
                continue
        break
    G = rot_z(yaw)
    G[:3, :3] *= s
    G[:2, 3] = t
    # 높이: 예전 건물 바닥 = 0 (y-down floor y=0) -> 방 floor_z 평균
    G[2, 3] = float(np.mean([p[3] for p, u in zip(pairs, use) if u]))
    rec = {"how": "rooms" if use.sum() >= 2 else "rooms_shift_only", "n": int(use.sum()), "yaw_deg": round(yaw, 3),
           "scale": round(s, 5), "shift": [round(float(v), 4) for v in G[:3, 3]],
           "resid_m": {n: round(float(r), 3) for n, r in zip(names, res)}, "dropped": dropped,
           "rms_m": round(float(np.sqrt(np.mean(res[use] ** 2))), 3)}
    if use.sum() < 2:
        rec["note"] = "방이 하나뿐이라 방향은 모름 (이동만). 다른 방도 고르면 방향도 맞춤"
    return G, rec


def convert_layout(d: dict, mats: dict[str, np.ndarray], *, has_plan: bool, axes_mode: str = "auto",
                   to_plan_mode: str = "auto", plan=None, rooms_of=None, cameras_of=None,
                   log=lambda m: None) -> tuple[dict[str, np.ndarray], dict]:
    """layout_v4 형식 행렬 {구간: M_v4} -> {구간: G AX M_v4}. rooms_of(구간) -> 찍은 방 id 목록 (수동만),
    cameras_of(구간) -> 모델 좌표 카메라 중심 (N,3) 또는 None. 기록 dict (layout.json "layout_input")."""
    up = up_axis(d)
    conv = axes_mode == "z_up" or (axes_mode == "auto" and has_plan)
    rec: dict = {"format": "layout_v4", "up_axis": up, "axes_mode": axes_mode}
    if conv and up in ("-y", "y"):
        AX = axes_matrix(up)
        rec["axes_applied"] = f"{up} -> z (x=X, y={'Z' if up == '-y' else '-Z'}, z={'-Y' if up == '-y' else 'Y'})"
    else:
        AX = np.eye(4)
        rec["axes_applied"] = None
        if conv and up is None:
            rec["axes_note"] = "위 축을 모름 (_convention·up_axis 없음) -> 안 바꿈"
    out = {n: AX @ M for n, M in mats.items()}
    if not conv:
        return out, rec
    G, grec = to_plan_given(d)
    if G is None and to_plan_mode == "auto" and plan is not None and rooms_of is not None and cameras_of is not None:
        pairs = []
        for n, M in out.items():
            ids = rooms_of(n) or []
            rc = rooms_centroid(plan, ids) if ids else None
            C = cameras_of(n)
            if rc is None or C is None or not len(C):
                continue
            Cb = np.asarray(C, float) @ M[:3, :3].T + M[:3, 3]
            pairs.append((n, Cb.mean(0), rc[0], rc[1]))
        G, grec = fit_to_plan_rooms(pairs)
        if G is not None:
            log(f"예전 배치 -> 도면: 찍은 방 {grec['n']}곳으로 수평 회전 {grec['yaw_deg']}도, 이동 {grec['shift'][:2]} "
                f"(방 중심 잔차 RMS {grec['rms_m']} m)" + (f", 뺌 {grec['dropped']}" if grec['dropped'] else ""))
    if G is None:
        grec = {**grec, "how": grec.get("how", "none"), "applied": False}
        if not grec.get("reason"):
            grec["reason"] = "to_plan 없음" + (" (merge.layout_to_plan off)" if to_plan_mode == "off" else "")
        rec["to_plan"] = grec
        return out, rec
    rec["to_plan"] = {**grec, "applied": True, "matrix_4x4": [[round(float(v), 8) for v in r] for r in G]}
    return {n: G @ M for n, M in out.items()}, rec


# ---------------------------------------------------------------- 방 힌트 배치
def _seg_dist(P: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """점 (N,2) -> 선분들 (K,2,2) 가장 가까운 거리 (N,)."""
    A, B = segs[:, 0], segs[:, 1]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    best = np.full(len(P), np.inf)
    for k in range(len(segs)):
        t = np.clip(((P - A[k]) @ AB[k]) / L2[k], 0, 1)
        d = np.linalg.norm(P - (A[k] + t[:, None] * AB[k]), axis=1)
        best = np.minimum(best, d)
    return best


def _seg_nearest(P: np.ndarray, segs: np.ndarray) -> np.ndarray:
    A, B = segs[:, 0], segs[:, 1]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    best, Q = np.full(len(P), np.inf), np.zeros_like(P)
    for k in range(len(segs)):
        t = np.clip(((P - A[k]) @ AB[k]) / L2[k], 0, 1)
        q = A[k] + t[:, None] * AB[k]
        d = np.linalg.norm(P - q, axis=1)
        m = d < best
        best[m], Q[m] = d[m], q[m]
    return Q


def manhattan_angle(xy: np.ndarray, cell: float = 0.05) -> float:
    """수평 점들의 주 방향 (0~90도): 돌린 뒤 x·y 축 히스토그램이 가장 뾰족한 각."""
    xy = np.asarray(xy, float)
    if len(xy) < 10:
        return 0.0
    xy = xy - xy.mean(0)
    best, ba = -1.0, 0.0
    for a in np.arange(0.0, 90.0, 1.0):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        u, v = xy[:, 0] * c + xy[:, 1] * s, -xy[:, 0] * s + xy[:, 1] * c
        sc = 0.0
        for w in (u, v):
            h = np.bincount(np.floor((w - w.min()) / cell).astype(int))
            sc += float((h.astype(float) ** 2).sum())
        if sc > best:
            best, ba = sc, a
    # 1도 칸 안에서 다듬기
    for a in np.arange(ba - 1.0, ba + 1.0, 0.1):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        u, v = xy[:, 0] * c + xy[:, 1] * s, -xy[:, 0] * s + xy[:, 1] * c
        sc = 0.0
        for w in (u, v):
            h = np.bincount(np.floor((w - w.min()) / cell).astype(int))
            sc += float((h.astype(float) ** 2).sum())
        if sc > best:
            best, ba = sc, a
    return float(ba % 90.0)


def room_segments(plan, ids) -> np.ndarray:
    segs = []
    for r in plan.rooms:
        if r.id in set(ids):
            F = np.asarray(r.floor, float)[:, :2]
            segs += [(F[i], F[(i + 1) % len(F)]) for i in range(len(F))]
    return np.array(segs, float).reshape(-1, 2, 2)


def room_hint(C: np.ndarray, R_wc: np.ndarray, X: np.ndarray, plan, ids: list[str], *, h_cam: float = 1.4,
              track_len: np.ndarray | None = None, level: bool = True, scale: float | None = None,
              band=(0.4, 1.9), tol: float = 0.15, door_bonus: float = 0.15,
              corridor_bonus: float = 0.3, corridor_ids: list[str] | None = None) -> tuple[np.ndarray | None, dict]:
    """모델 좌표 카메라 중심 C (N,3, 촬영 순), R_wc (N,3,3), 점 X (M,3) -> 도면 좌표 4x4 (닮음) 와 기록.
    scale 을 주면 카메라 높이로 안 잼 (예: LingBot 축척을 이미 앎).
    방 문이 도면에 없으면 (12-07 final_v2: 4방 모두 180° 후보와 점수가 같았음) 영상 처음·끝 5% 카메라가 복도
    (corridor_ids, 없으면 이름 '복도'·id 'corr' 로 시작하는 방) 에 들어가는 후보에 corridor_bonus x (들어간 끝 비율) 를 더함
    (방 영상은 복도에서 들어가 복도로 나옴)."""
    from .colmap import pair_verify, scale_cue
    rc = rooms_centroid(plan, ids)
    segs = room_segments(plan, ids)
    if rc is None or not len(segs):
        return None, {"applied": False, "reason": f"찍은 방 {ids} 이 도면에 없음"}
    C, X = np.asarray(C, float), np.asarray(X, float)
    if len(C) < 5:
        return None, {"applied": False, "reason": f"카메라 {len(C)}장"}
    Q = pair_verify.level_rotation(np.asarray(R_wc, float), C) if level else np.eye(3)
    Cl, Xl = C @ Q.T, X @ Q.T
    rec: dict = {"rooms": list(ids), "level": bool(level)}
    if scale is None:
        meas = scale_cue.measure_floor(Cl, Xl, track_len, h_cam)
        if meas.get("ok") and meas.get("cam_height", 0) > 0:
            s = h_cam / float(meas["cam_height"])
            floor = float(meas["floor_z"])
            rec["scale_from"] = f"카메라 높이 {meas['cam_height']:.3f} (모델 단위) = {h_cam} m"
        else:
            s, floor = 1.0, float(np.median(Cl[:, 2])) - h_cam
            rec["scale_from"] = f"카메라 높이 못 잼 ({meas.get('reason', '')}) -> 1 단위 = 1 m"
    else:
        s, floor = float(scale), float(np.median(Cl[:, 2])) - h_cam / float(scale)
        rec["scale_from"] = "given"
    rec["scale"] = round(s, 5)
    fz = rc[1]
    Cm = (Cl - [0, 0, floor]) * s
    Xm = (Xl - [0, 0, floor]) * s
    wall = Xm[(Xm[:, 2] > band[0]) & (Xm[:, 2] < band[1])][:, :2]
    if len(wall) > 20000:
        wall = wall[np.random.default_rng(0).choice(len(wall), 20000, replace=False)]
    if len(wall) < 30:
        return None, {**rec, "applied": False, "reason": f"벽 띠 점 {len(wall)}개 (방향을 못 정함)"}
    th = manhattan_angle(wall)
    edges = segs[:, 1] - segs[:, 0]
    k = int(np.argmax(np.linalg.norm(edges, axis=1)))
    phi = math.degrees(math.atan2(edges[k, 1], edges[k, 0])) % 90.0
    doors = [np.asarray(d.center[:2], float) for d in plan.doors if set(d.rooms) & set(ids)]
    from .walls.planes import in_polygon
    rooms = [r for r in plan.rooms if r.id in set(ids)]
    if corridor_ids is None:
        corridor_ids = [r.id for r in plan.rooms if r.id not in set(ids)
                        and ("복도" in (r.name or "") or r.id.lower().startswith("corr"))]
    corrs = [r for r in plan.rooms if r.id in set(corridor_ids) and r.id not in set(ids)]
    cands = []
    for q in range(4):
        yaw = (phi - th) + 90.0 * q
        c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        R2 = np.array([[c, -sn], [sn, c]])
        W = wall @ R2.T
        Cx = Cm[:, :2] @ R2.T
        t = rc[0] - Cx.mean(0)
        for _ in range(15):                        # 이동만 다듬기: 가까운 벽 선분까지 (잘린 평균)
            P = W + t
            d = _seg_dist(P, segs)
            m = d < max(0.5, float(np.percentile(d, 60)))
            if m.sum() < 10:
                break
            dt = (_seg_nearest(P[m], segs) - P[m]).mean(0)
            t = t + dt
            if np.linalg.norm(dt) < 1e-3:
                break
        d = _seg_dist(W + t, segs)
        fit = float((d < tol).mean())
        Cp = Cx + t
        inside = np.zeros(len(Cp), bool)
        for r in rooms:
            inside |= in_polygon(Cp[:, 0], Cp[:, 1], r.floor, 0.1)
        out_frac = float(1 - inside.mean())
        bonus = 0.0
        if doors:
            ends = np.array([Cp[: max(1, len(Cp) // 20)].mean(0), Cp[-max(1, len(Cp) // 20):].mean(0)])
            dd = min(float(np.linalg.norm(e - dc)) for e in ends for dc in doors)
            bonus = door_bonus * math.exp(-dd / 1.0)
        cbonus, ends_in = 0.0, []
        if not doors and corrs:
            k5 = max(1, len(Cp) // 20)
            for e in (Cp[:k5].mean(0), Cp[-k5:].mean(0)):
                ends_in.append(any(in_polygon(np.array([e[0]]), np.array([e[1]]), r.floor, 0.3)[0] for r in corrs))
            cbonus = corridor_bonus * float(np.mean(ends_in))
        cands.append({"yaw_deg": round(yaw % 360.0, 2), "fit": round(fit, 4), "cameras_outside": round(out_frac, 4),
                      "door_bonus": round(bonus, 4), "corridor_ends": ends_in, "corridor_bonus": round(cbonus, 4),
                      "score": round(fit - out_frac + bonus + cbonus, 4),
                      "shift": [round(float(v), 4) for v in t], "_R2": R2, "_t": t})
    cands.sort(key=lambda x: -x["score"])
    b = cands[0]
    M = np.eye(4)
    R3 = np.eye(3)
    R3[:2, :2] = b["_R2"]
    M[:3, :3] = s * R3 @ Q
    M[:3, 3] = np.r_[b["_t"], 0.0] + R3 @ np.array([0, 0, -floor * s]) + [0, 0, fz]
    second = cands[1]
    rec.update(applied=True, wall_points=int(len(wall)), model_wall_deg=round(th, 2), room_edge_deg=round(phi, 2),
               yaw_deg=b["yaw_deg"], fit=b["fit"], cameras_outside=b["cameras_outside"],
               ambiguous=bool(second["score"] >= b["score"] - 0.05),
               candidates=[{k: v for k, v in c.items() if not k.startswith("_")} for c in cands])
    return M, rec


def room_hint_model(model, plan, ids, h_cam: float = 1.4, level: bool = True, scale: float | None = None):
    """cmodel.Model 로 room_hint."""
    ims = sorted(model.images.values(), key=lambda im: im.name)
    C = np.array([im.center for im in ims]).reshape(-1, 3)
    R = np.array([im.R.T for im in ims]).reshape(-1, 3, 3)
    pts = list(model.points.values())
    X = np.array([p.xyz for p in pts]).reshape(-1, 3)
    tl = np.array([len(p.track) for p in pts]) if pts else None
    return room_hint(C, R, X, plan, ids, h_cam=h_cam, track_len=tl, level=level, scale=scale)
