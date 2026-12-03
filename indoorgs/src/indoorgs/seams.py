"""합치기 이음부: 바닥 수평·수평 회전·이음부 이동·구간 나누기 (stages/merge.py 가 씀).

12-01 실제 영상 복도 1·2 (docs/RESULT_5070_CORRIDOR12.md 3-5·3-6) 에서 팀원이 손으로 한 보정
(experiments/real_corridor12/4_align_corridor1.py, 5_partition_merge.py) 을 장소와 상관없게 일반화한 것.
그때 겪은 일: 도면 벽 변환 + 문 ICP 뒤에도 복도 1 이 4.9도 돌고 이음부가 1 m 넘게 어긋남, 바닥 12 cm·0.4도 기울어짐.
문 ICP 는 한도(0.3 m)를 넘거나 겹치는 점이 부족했고, 겹침이 적을 때는 높이를 12 cm 틀어 놓아 못 믿음.
방 단위 자르기는 벽 색을 만들던 방 밖 스플랫을 버려 검은 구멍, 같은 방을 두 구간이 가져 흐린 스플랫 겹침.

모든 좌표는 도면(건물) 좌표, z 위, 미터. 점은 불투명 스플랫 중심 (OPAQUE 넘는 것).

1) 바닥 수평 level_floor: 0.5 m 칸마다 '그 칸 도면 방 floor_z ± 0.45 m' 안 높이의 봉우리(±3 cm 에 칸 점의 40% 이상)를
   바닥으로 보고, 칸별 (높이 - floor_z) 에 평면을 강건하게 맞춤 (팀원 floor_plane 과 같은 방식, 칸 크기·문턱만 일반화).
   칸이 한 줄(복도 폭 < 0.5 m 퍼짐)이면 길이 방향 기울기만. 기울기 ≤ max_tilt, 높이 ≤ max_dz 일 때만 고침.
2) 수평 회전 yaw_to_plan: 벽 높이(바닥 + 0.4~1.9 m) 점을 0.5 m 칸으로 나눠 칸마다 2D 주성분 -> 길쭉한 칸(벽 조각)의
   방향 히스토그램 봉우리 = 구간의 주된 벽 방향. 도면 방 다각형 변 방향(길이 가중 봉우리) 중 가장 가까운 것과의 차이만큼
   돌림 (≤ max_yaw). 두 구간이 같은 도면에 맞으면 서로도 맞음. 회전 중심 = 이미 놓은 구간과 겹치는 곳(이음부)의 가운데
   (이음부가 덜 움직이게, 팀원 PIVOT 과 같은 생각), 없으면 구간 가운데.
3) 이음부 이동 seam_shift: 위 벽 높이 점의 수평 단면을 2 cm 점유 그림으로 만들어, 이미 놓은 구간들과 서로 max_shift + 0.5 m
   안에 있는 부분끼리 2D 상호상관 (FFT). 주된 벽 방향 축(u, v)마다 봉우리가 뚜렷할 때만 그 축을 옮김
   (긴 복도만 겹치면 길이 방향은 안 정해짐 -> 0). 팀원이 벽 선 두 개(남쪽 벽 y·끝 벽 x)를 손으로 고른 것을 그림 전체로.
   높이(z)는 1) 만 정함 (ICP 의 높이는 안 씀).
4) 나누기 split_owner: 각 스플랫을 '카메라 중심(정합된 촬영 위치)이 수평으로 더 가까운 구간' 것만 남김 (팀원 방식, 팀원은
   걸어 다닌 공간을 손으로 상자로 그림 -> 여기서는 카메라 중심). 가장 가까운 구간과 거리 차이가 band 안인 곳(이음부)은
   그 자리를 '바라본' 시점(수평 VIEW_RADIUS 안, 수평 시야 ±VIEW_HALF_DEG 안, 25 cm x 45도 칸마다 하나로 솎음) 수가 많은 구간이 가짐 (본 사진이 많을수록
   학습이 잘 된다는 가정. 팀원이 이음부 네모 구역을 렌더가 선명한 복도 1 에 준 것을 자동으로). 같으면 더 가까운 쪽.
   bias[구간] (m) 을 그 구간 거리에 더함 (음수 = 그 구간이 더 가짐, 손 보정용).
"""
from __future__ import annotations

import math

import numpy as np

from .fillcore import align

OPAQUE = 0.7             # 맞춤에 쓰는 스플랫 불투명도 하한 (팀원 4_align 과 같음)
MAX_POINTS = 1_500_000   # 맞춤에 쓰는 점 수 상한 (넘으면 고정 시드로 골라 씀)
WALL_Z = (0.4, 1.9)      # 벽 단면 높이 (바닥 위, m): 바닥·천장·가구 아래 빼고
VIEW_RADIUS = 4.0        # 나누기: 이 수평 거리 안 카메라만 '본 카메라' 로 셈 (m)
VIEW_HALF_DEG = 45.0     # 나누기: 카메라 수평 시야 반각 (Osmo Pocket 3 가로 약 80도 + 여유)
VIEW_K = 48              # 나누기: 가까운 시점 몇 개까지 셈
VIEW_CELL = 0.25         # 나누기: 시점 솎기 (수평 칸 m x 방향 8칸 마다 하나). 셈이 영상 프레임 간격에 덜 좌우되게
CHUNK = 1 << 20


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def read_cloud(path, seed: int = 0) -> np.ndarray:
    """맞춤용 점: 불투명(> OPAQUE) 스플랫 중심 (모델 좌표, 최대 MAX_POINTS)."""
    from . import plyio
    f = plyio.read_fields(path, ["x", "y", "z", "opacity"])
    P = np.stack([f["x"], f["y"], f["z"]], 1)[sigmoid(f["opacity"]) > OPAQUE]
    if len(P) > MAX_POINTS:
        P = P[np.sort(np.random.default_rng(seed).choice(len(P), MAX_POINTS, replace=False))]
    return P


def rot_z(deg: float, pivot) -> np.ndarray:
    th = math.radians(deg)
    M = np.eye(4)
    M[:2, :2] = [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]
    p = np.asarray(pivot, float)[:3] if len(pivot) == 3 else np.r_[np.asarray(pivot, float), 0.0]
    M[:3, 3] = p - M[:3, :3] @ p
    return M


def planar(T: np.ndarray, pivot) -> np.ndarray:
    """강체 T 에서 수평 회전(yaw)과 수평 이동만 남김 (기울기·높이는 버림). pivot 에서 T 와 같은 수평 위치로 보냄."""
    T = np.asarray(T, float)
    yaw = math.degrees(math.atan2(T[1, 0] - T[0, 1], T[0, 0] + T[1, 1]))
    c = np.asarray(pivot, float)
    M = rot_z(yaw, c)
    M[:2, 3] += (align.apply(T, c[None])[0] - align.apply(M, c[None])[0])[:2]
    return M


# ---------------- 1) 바닥 수평 ----------------
def _room_floor_z(plan, X: np.ndarray) -> np.ndarray:
    """수평 위치마다 그 자리 도면 방의 floor_z (방 밖은 nan)."""
    from .walls.planes import in_polygon
    z = np.full(len(X), np.nan)
    for r in plan.rooms:
        m = np.isnan(z)
        if not m.any():
            break
        inside = np.zeros(len(X), bool)
        inside[m] = in_polygon(X[m, 0], X[m, 1], r.floor, 0.0)
        z[inside] = r.floor_z
    return z


def floor_cells(P: np.ndarray, plan, cell: float = 0.5, win: float = 0.45, band: float = 0.03,
                min_pts: int = 40, min_frac: float = 0.4) -> np.ndarray:
    """(K, 4) 칸 가운데 x, y, 바닥 높이 - 그 방 floor_z, 그 floor_z. 바닥 봉우리가 뚜렷한 칸만."""
    if not len(P):
        return np.zeros((0, 4))
    key = np.floor(P[:, :2] / cell).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    tz = _room_floor_z(plan, (uk + 0.5) * cell)
    rz = P[:, 2] - tz[inv]
    m = np.isfinite(rz) & (np.abs(rz) < win)
    order = np.argsort(inv[m], kind="stable")
    ids, r = inv[m][order], rz[m][order]
    cuts = np.flatnonzero(np.diff(ids)) + 1
    out = []
    for g, rr in zip(np.split(ids, cuts), np.split(r, cuts)):
        if len(rr) < min_pts:
            continue
        h, e = np.histogram(rr, bins=np.arange(-win, win + 1e-9, 0.01))
        h = np.convolve(h, np.ones(3), "same")
        pk = e[np.argmax(h)] + 0.005
        near = np.abs(rr - pk) < band
        if near.sum() < max(min_pts * 0.5, min_frac * len(rr)):
            continue
        c = (uk[g[0]] + 0.5) * cell
        out.append((c[0], c[1], float(np.median(rr[near])), tz[g[0]]))
    return np.array(out).reshape(-1, 4)


def level_floor(P: np.ndarray, plan, max_tilt: float = 3.0, max_dz: float = 0.3) -> tuple[np.ndarray, dict]:
    """P (도면 좌표) 의 바닥을 도면 floor_z 높이 수평면으로 보내는 4x4 (못 믿으면 단위 행렬). 기록 dict."""
    C = floor_cells(P, plan)
    rec = {"cells": int(len(C))}
    if len(C) < 6:
        return np.eye(4), {**rec, "applied": False, "reason": "바닥 칸 부족 (6 미만)"}
    xy = C[:, :2]
    mu = xy.mean(0)
    U, S, Vt = np.linalg.svd(xy - mu, full_matrices=False)
    sd = S / math.sqrt(len(C))
    if sd[0] < 0.75:
        return np.eye(4), {**rec, "applied": False, "reason": f"바닥 칸이 좁게 모임 (퍼짐 {sd[0]:.2f} m)"}
    oneline = sd[1] < 0.25
    uv = (xy - mu) @ Vt.T
    A = np.c_[uv[:, :1], np.ones(len(C))] if oneline else np.c_[uv, np.ones(len(C))]
    Z = C[:, 2]
    w = np.ones(len(C), bool)
    for _ in range(8):
        coef = np.linalg.lstsq(A[w], Z[w], rcond=None)[0]
        res = np.abs(A @ coef - Z)
        w2 = res < max(2.5 * float(np.median(res)), 0.015)
        if w2.sum() < 6 or (w2 == w).all():
            break
        w = w2
    g = np.r_[coef[0], 0.0 if oneline else coef[1]]          # (u, v) 기울기
    a, b = Vt.T @ g                                          # x, y 기울기
    c0 = float(coef[-1])                                     # mu 에서 높이 차이
    tilt = math.degrees(math.atan(math.hypot(a, b)))
    rms = float(np.sqrt(np.mean(res[w] ** 2)))
    rec.update(tilt_deg=round(tilt, 3), dz_m=round(-c0, 4), inliers=int(w.sum()), rms_m=round(rms, 4),
               one_line=bool(oneline))
    if tilt > max_tilt or abs(c0) > max_dz:
        return np.eye(4), {**rec, "applied": False, "reason": f"한도 넘음 (기울기 ≤ {max_tilt}도, 높이 ≤ {max_dz} m)"}
    if tilt < 0.05 and abs(c0) < 0.005:
        return np.eye(4), {**rec, "applied": False, "reason": "이미 수평 (0.05도·5 mm 안)"}
    n = np.array([-a, -b, 1.0])
    n /= np.linalg.norm(n)
    v = np.cross(n, [0.0, 0.0, 1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    RL = np.eye(3) + K + K @ K / (1 + n[2])
    t0 = float(np.median(C[:, 3]))
    p0 = np.array([mu[0], mu[1], t0 + c0])
    L = np.eye(4)
    L[:3, :3] = RL
    L[:3, 3] = np.array([mu[0], mu[1], t0]) - RL @ p0
    return L, {**rec, "applied": True}


def wall_band(P: np.ndarray, plan) -> np.ndarray:
    """벽 높이(그 자리 floor_z + WALL_Z) 점의 수평 위치 (K, 2). 방 밖은 floor_z 0 으로 봄."""
    if not len(P):
        return np.zeros((0, 2))
    fz = _room_floor_z(plan, P[:, :2]) if plan is not None else np.zeros(len(P))
    fz = np.where(np.isfinite(fz), fz, 0.0)
    h = P[:, 2] - fz
    return P[(h > WALL_Z[0]) & (h < WALL_Z[1]), :2]


# ---------------- 2) 수평 회전 ----------------
def wall_angle(Q: np.ndarray, cell: float = 0.5, min_pts: int = 40, lin: float = 6.0) -> tuple[float | None, dict]:
    """벽 단면 점 Q (K, 2) 의 주된 벽 방향 (도, 0..180). 못 정하면 None."""
    if len(Q) < 200:
        return None, {"reason": "벽 점 부족"}
    key = np.floor(Q / cell).astype(np.int64)
    uk, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    ok = cnt >= min_pts
    if ok.sum() < 10:
        return None, {"reason": "벽 칸 부족"}
    n = np.bincount(inv, minlength=len(uk)).astype(float)
    mx = np.bincount(inv, Q[:, 0], len(uk)) / n
    my = np.bincount(inv, Q[:, 1], len(uk)) / n
    dx, dy = Q[:, 0] - mx[inv], Q[:, 1] - my[inv]
    sxx = np.bincount(inv, dx * dx, len(uk)) / n
    syy = np.bincount(inv, dy * dy, len(uk)) / n
    sxy = np.bincount(inv, dx * dy, len(uk)) / n
    tr, det = sxx + syy, sxx * syy - sxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-12)
    good = ok & (l1 / l2 > lin)
    if good.sum() < 10:
        return None, {"reason": "길쭉한 벽 칸 부족", "linear_cells": int(good.sum())}
    ang = np.degrees(0.5 * np.arctan2(2 * sxy[good], sxx[good] - syy[good])) % 180.0
    wgt = cnt[good].astype(float)
    a = _peak_angle(ang, wgt, 180.0)
    d = (ang - a + 90) % 180 - 90
    share = float(wgt[np.abs(d) < 2].sum() / wgt.sum())
    if share < 0.15:
        return None, {"reason": f"뚜렷한 벽 방향 없음 (봉우리 몫 {share:.2f})", "linear_cells": int(good.sum())}
    return a, {"linear_cells": int(good.sum()), "share": round(share, 3)}


def _peak_angle(ang: np.ndarray, w: np.ndarray, period: float, bin_deg: float = 0.1) -> float:
    nb = int(round(period / bin_deg))
    h = np.bincount((np.floor(ang / bin_deg).astype(int)) % nb, w, nb)
    k = np.exp(-0.5 * (np.arange(-15, 16) / 5.0) ** 2)            # σ 0.5도
    hs = np.real(np.fft.ifft(np.fft.fft(h) * np.fft.fft(np.r_[k[15:], np.zeros(nb - 31), k[:15]])))
    pk = (np.argmax(hs) + 0.5) * bin_deg
    d = (ang - pk + period / 2) % period - period / 2
    m = np.abs(d) < 1.0
    return float((pk + np.average(d[m], weights=w[m])) % period) if m.any() else float(pk)


def plan_angles(plan, min_share: float = 0.1) -> list[float]:
    """도면 방 다각형 변 방향 (도, 0..180) 중 전체 길이의 min_share 넘는 봉우리들."""
    A, W = [], []
    for r in plan.rooms:
        P = np.asarray(r.floor, float)
        D = np.roll(P, -1, 0) - P
        L = np.hypot(D[:, 0], D[:, 1])
        A += list(np.degrees(np.arctan2(D[:, 1], D[:, 0])) % 180.0)
        W += list(L)
    A, W = np.asarray(A), np.asarray(W)
    if not len(A) or W.sum() <= 0:
        return []
    out = []
    left = np.ones(len(A), bool)
    while left.any():
        a = _peak_angle(A[left], W[left], 180.0)
        d = np.abs((A - a + 90) % 180 - 90)
        grp = left & (d < 1.0)
        if W[grp].sum() < min_share * W.sum():
            break
        out.append(round(a, 3))
        left &= ~grp
    return out


def yaw_to_plan(Q: np.ndarray, plan, max_yaw: float = 8.0) -> tuple[float, dict]:
    """벽 단면 점 Q 를 도면 벽 방향에 맞추는 수평 회전 (도, 반시계 +). 못 믿으면 0."""
    a, info = wall_angle(Q)
    if a is None:
        return 0.0, {"applied": False, **info}
    targets = plan_angles(plan)
    if not targets:
        return 0.0, {"applied": False, "reason": "도면 벽 방향 없음", "wall_deg": round(a, 3)}
    diffs = [((t - a + 90) % 180 - 90) for t in targets]
    yaw = min(diffs, key=abs)
    rec = {"wall_deg": round(a, 3), "plan_deg": targets, "yaw_deg": round(yaw, 3), **info}
    if abs(yaw) > max_yaw:
        return 0.0, {**rec, "applied": False, "reason": f"한도 넘음 (≤ {max_yaw}도)"}
    if abs(yaw) < 0.1:
        return 0.0, {**rec, "applied": False, "reason": "0.1도 안 (그대로)"}
    return float(yaw), {**rec, "applied": True}


# ---------------- 3) 이음부 이동 ----------------
def _dilated_mask(X: np.ndarray, ref: np.ndarray, reach: float, cell: float = 0.5) -> np.ndarray:
    """X 중 ref 점 칸에서 reach 안(칸 단위로 넉넉히)에 있는 것."""
    from scipy import ndimage
    if not len(X) or not len(ref):
        return np.zeros(len(X), bool)
    lo = np.minimum(X.min(0), ref.min(0)) - reach - cell
    hi = np.maximum(X.max(0), ref.max(0)) + reach + cell
    shape = np.ceil((hi - lo) / cell).astype(int) + 1
    g = np.zeros(shape, bool)
    k = np.floor((ref - lo) / cell).astype(int)
    g[k[:, 0], k[:, 1]] = True
    r = int(math.ceil(reach / cell))
    g = ndimage.binary_dilation(g, np.ones((2 * r + 1, 2 * r + 1), bool))
    k = np.floor((X - lo) / cell).astype(int)
    return g[k[:, 0], k[:, 1]]


def seam_shift(A: np.ndarray, B: np.ndarray, axis_deg: float, max_shift: float = 2.5, res: float = 0.02,
               min_ratio: float = 1.15, min_pts: int = 500) -> tuple[np.ndarray, dict]:
    """벽 단면 A (옮길 구간) 를 B (이미 놓은 구간들) 에 맞추는 수평 이동 (2,). 축(axis_deg 와 그 수직)마다
    상관 봉우리가 뚜렷할 때만 (봉우리 / 0.2 m 넘게 떨어진 곳 최대 >= min_ratio). 못 믿는 축은 0."""
    from scipy import ndimage, signal
    reach = max_shift + 0.5
    Az = A[_dilated_mask(A, B, reach)]
    Bz = B[_dilated_mask(B, A, reach)]
    rec = {"points": [int(len(Az)), int(len(Bz))]}
    if len(Az) < min_pts or len(Bz) < min_pts:
        return np.zeros(2), {**rec, "applied": False, "reason": "겹치는 곳 벽 점 부족"}
    th = math.radians(axis_deg)
    Rt = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])   # 월드 -> (u, v)
    Au, Bu = Az @ Rt.T, Bz @ Rt.T
    lo = np.minimum(Au.min(0), Bu.min(0)) - 0.1
    hi = np.maximum(Au.max(0), Bu.max(0)) + 0.1
    while np.prod(np.ceil((hi - lo) / res)) > 9e6:            # 그림이 너무 크면 칸을 키움
        res *= 1.5
    shape = np.ceil((hi - lo) / res).astype(int) + 1

    def img(X):
        g = np.zeros(shape)
        k = np.floor((X - lo) / res).astype(int)
        g[k[:, 0], k[:, 1]] = 1.0
        return ndimage.gaussian_filter(g, max(0.03 / res, 1.0))

    IA, IB = img(Au), img(Bu)
    C = signal.fftconvolve(IB, IA[::-1, ::-1], mode="full")    # C[k] = Σ IB(x) IA(x - s), s = k - (shape - 1)
    off = shape - 1
    mu, mv = (min(int(math.ceil(max_shift / res)), int(o)) for o in off)
    sub = C[off[0] - mu: off[0] + mu + 1, off[1] - mv: off[1] + mv + 1]
    Su, Sv = np.arange(-mu, mu + 1) * res, np.arange(-mv, mv + 1) * res
    i, j = np.unravel_index(np.argmax(sub), sub.shape)
    peak, zero = float(sub[i, j]), float(sub[mu, mv])

    def refine(p, k):
        if 0 < k < len(p) - 1:
            a, b, c = p[k - 1], p[k], p[k + 1]
            den = a - 2 * b + c
            return float(0.5 * (a - c) / den) if den < 0 else 0.0
        return 0.0

    def ratio(p, S, k):
        far = np.abs(S - S[k]) >= 0.2
        return float(p[k] / max(p[far].max(), 1e-12)) if far.any() else 1.0

    pu, pv = sub[:, j], sub[i, :]
    su = (Su[i] + refine(pu, i) * res)
    sv = (Sv[j] + refine(pv, j) * res)
    ru, rv = ratio(pu, Su, i), ratio(pv, Sv, j)
    edge_u, edge_v = i in (0, len(Su) - 1) and mu > 0, j in (0, len(Sv) - 1) and mv > 0   # 탐색 끝 = 한도 밖일 수 있음
    ok_u, ok_v = ru >= min_ratio and not edge_u, rv >= min_ratio and not edge_v
    d_uv = np.array([su if ok_u else 0.0, sv if ok_v else 0.0])
    d = Rt.T @ d_uv
    rec.update(axis_deg=round(axis_deg, 3), shift_uv=[round(su, 3), round(sv, 3)], ratio_uv=[round(ru, 3), round(rv, 3)],
               at_limit_uv=[bool(edge_u), bool(edge_v)],
               used_uv=[bool(ok_u), bool(ok_v)], gain=round(peak / max(zero, 1e-12), 3), res_m=round(res, 4))
    if not (ok_u or ok_v):
        return np.zeros(2), {**rec, "applied": False, "reason": "상관 봉우리가 뚜렷하지 않음"}
    rec["near_5cm"] = [near_frac(Az, Bz), near_frac(Az + d, Bz)]     # (합성: 맞으면 0.89, 벽 하나만 겹친 잘못 맞춤 0.75)
    if np.hypot(*d) < 0.02:
        return np.zeros(2), {**rec, "applied": False, "reason": "2 cm 안 (그대로)"}
    # 옮긴 뒤 5 cm 안에서 겹치는 벽 점이 늘지 않으면 잘못 맞춘 것 (12-03 5차 복도 2: 1.98 m 옮겨 0.169 -> 0.096)
    if rec["near_5cm"][1] <= rec["near_5cm"][0]:
        return np.zeros(2), {**rec, "applied": False,
                             "reason": f"옮기면 5 cm 안 겹침이 줄어듦 ({rec['near_5cm'][0]} -> {rec['near_5cm'][1]})"}
    return d, {**rec, "applied": True, "shift_m": [round(float(d[0]), 3), round(float(d[1]), 3)]}


def near_frac(A: np.ndarray, B: np.ndarray, tol: float = 0.05, max_n: int = 200_000) -> float:
    """A 중 B 의 0.5 m 안에 있는 점 가운데 tol 안에 B 점이 있는 비율 (겹치는 벽이 얼마나 포개지나)."""
    from scipy.spatial import cKDTree
    if not len(A) or not len(B):
        return 0.0
    rng = np.random.default_rng(0)
    A = A[rng.choice(len(A), max_n, replace=False)] if len(A) > max_n else A
    B = B[rng.choice(len(B), max_n, replace=False)] if len(B) > max_n else B
    d = cKDTree(B).query(A, distance_upper_bound=0.5)[0]
    m = np.isfinite(d)
    return round(float(np.mean(d[m] < tol)), 3) if m.any() else 0.0


# ---------------- 4) 나누기 ----------------
def section_cameras(paths) -> tuple[np.ndarray, np.ndarray] | None:
    """구간 정합 모델(data_clean, 없으면 data)의 (카메라 중심 (N,3), 앞 방향 (N,3)), 모델 좌표. 모델이 없으면 None."""
    from .colmap import model as cmodel
    for src in (paths.data_clean, paths.data):
        try:
            d, ext = cmodel.find_model(src / "sparse" / "0")
        except FileNotFoundError:
            continue
        imgs = cmodel._read_images_bin(d / "images.bin") if ext == "bin" else cmodel.read_model(d).images
        if not imgs:
            return None
        R = np.array([im.R for im in imgs.values()])
        C = np.array([im.center for im in imgs.values()])
        return C, R[:, 2, :]                                    # 카메라 +z (앞) 의 월드 방향 = R 의 세 번째 행
    return None


def place_cameras(cams, M) -> tuple[np.ndarray, np.ndarray]:
    C, F = cams
    M = np.asarray(M, float)
    F2 = F @ M[:3, :3].T
    F2 /= np.maximum(np.linalg.norm(F2, axis=1, keepdims=True), 1e-12)
    return align.apply(M, C), F2


def thin_views(C: np.ndarray, F: np.ndarray, cell: float = VIEW_CELL) -> tuple[np.ndarray, np.ndarray]:
    """시점 솎기: 수평 cell 칸 x 수평 방향 45도 칸마다 하나 (영상 프레임은 몇 cm 간격이라 가까운 몇십 개가 다 한자리)."""
    h = np.floor((np.degrees(np.arctan2(F[:, 1], F[:, 0])) % 360) / 45).astype(np.int64)
    k = np.c_[np.floor(C[:, :2] / cell).astype(np.int64), h]
    _, first = np.unique(k, axis=0, return_index=True)
    first = np.sort(first)
    return C[first], F[first]


def split_owner(P: np.ndarray, cams: list, band: float = 0.5, bias: list[float] | None = None) -> tuple[np.ndarray, dict]:
    """P (N, 3) 각 점의 주인 구간 번호. cams[i] = (중심, 앞) 도면 좌표 또는 None (그 구간은 주인이 안 됨).
    카메라 있는 구간이 없으면 전부 -1. 기록: 이음부(band 안 후보 둘 이상)에서 본 카메라 수로 정한 점 수."""
    from scipy.spatial import cKDTree
    idx = [i for i, c in enumerate(cams) if c is not None and len(c[0])]
    owner = np.full(len(P), -1, np.int32)
    rec = {"band_m": band, "seam_points": 0, "seam_by_views": 0}
    if not idx or not len(P):
        return owner, rec
    bias = list(bias) if bias is not None else [0.0] * len(cams)
    trees = {i: cKDTree(cams[i][0][:, :2]) for i in idx}
    views = {i: thin_views(*cams[i]) for i in idx}
    vtrees = {i: cKDTree(views[i][0][:, :2]) for i in idx}
    fwd = {}
    for i in idx:
        F = views[i][1][:, :2]
        fwd[i] = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
    cos_lim = math.cos(math.radians(VIEW_HALF_DEG))
    for s in range(0, len(P), CHUNK):
        X = P[s:s + CHUNK, :2]
        D = np.stack([trees[i].query(X, k=1)[0] + bias[i] for i in idx], 1)
        dmin = D.min(1)
        cand = D <= dmin[:, None] + band
        best = np.argmin(D, 1)
        ties = np.flatnonzero(cand.sum(1) > 1)
        for t0 in range(0, len(ties), 100_000):            # 메모리: 행 x VIEW_K 배열
            tie = ties[t0:t0 + 100_000]
            V = np.full((len(tie), len(idx)), -1, np.int64)
            for a, i in enumerate(idx):
                rows = tie[cand[tie, a]]
                if not len(rows):
                    continue
                kk = min(VIEW_K, len(views[i][0]))
                dd, nn = vtrees[i].query(X[rows], k=kk, distance_upper_bound=VIEW_RADIUS)
                dd, nn = dd.reshape(len(rows), kk), nn.reshape(len(rows), kk)
                valid = np.isfinite(dd) & (dd > 0.05)
                nn_c = np.where(valid, nn, 0)
                Cc = views[i][0][:, :2][nn_c]                      # (R, k, 2)
                v = X[rows][:, None, :] - Cc
                v /= np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-9)
                see = valid & ((v * fwd[i][nn_c]).sum(2) >= cos_lim)
                V[np.searchsorted(tie, rows), a] = see.sum(1)
            # 본 카메라 수 많은 쪽, 같으면 가까운 쪽
            key = V * 1e6 - D[tie]
            key[V < 0] = -np.inf
            win = np.argmax(key, 1)
            rec["seam_by_views"] += int(np.sum(win != best[tie]))
            best[tie] = win
            rec["seam_points"] += len(tie)
        owner[s:s + CHUNK] = np.asarray(idx)[best]
    return owner, rec
