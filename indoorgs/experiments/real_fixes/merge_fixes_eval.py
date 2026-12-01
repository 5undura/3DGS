"""12-01 합치기 고침 검증 (합성 두 구간). RESULTS_merge.md 의 숫자를 만듦. GPU 안 씀, 1~2분.

  python experiments/real_fixes/merge_fixes_eval.py [반복 수, 기본 5]

장면 (도면 좌표 m, 복도 1·2 이음부를 줄인 ㄱ자): 복도 A x 0~20 y 0~2, 이음부 네모 x 20~22 y 0~2 (A 쪽 방),
복도 B x 20~22 y 2~12 (북쪽). 바닥 z 0, 천장 2.6. 벽마다 게시판(5 cm 튀어나온 판) 몇 개.
카메라: A 는 y 1, x 1→21→1 (앞 ±x), B 는 x 21, y 1→11→1 (앞 ±y), 높이 1.4 m, 5 cm 마다.
구간 스플랫 = 그 구간 카메라가 본 면 (수평 시야 ±45도, 8 m 안, 2D 벽 가림) 위 3 cm 간격 점.
  위치 잡음 σ = 0.5 cm + 1.2 cm x (본 카메라 중 가장 가까운 거리 m)  -> 멀리서 본 것은 흐림 (복도 2 가 본 복도 1 = 실제 '초록 4만 개')
  LichtFeld 처럼 벽 색을 앞(반투명 o 0.55)·뒤(벽 뒤로 |N(0, 12 cm)|, o 0.45) 두 겹이 함께 만듦 (실제 반투명 47~50%).
도면은 손으로 그린 대피도처럼 A 남쪽 벽이 실제보다 15 cm 안쪽 (방 자르기 여유 0.3 m 를 넘는 벽 뒤 스플랫이 잘림).

A. 나누기: 정답 배치에서 (1) 다 남김 (2) 예전 방 자르기 (A 범위 = 방 A, B 범위 = 카메라가 든 방 A+B -> 이음부 방을 둘 다 가짐)
   (3) 촬영 위치 나누기 band 0 (팀원 방식 그대로) (4) band 0.5 + 본 카메라 수 (기본).
   구멍 = 다 남김에서 덮인(α ≥ 0.5) 벽·바닥 5 cm 칸 중 α < 0.5 가 된 비율. 겹침 = 10 cm 칸 중 두 구간 스플랫이 같이 있는 칸.
   먼 흐린 것 = 남긴 스플랫 중 다른 구간 카메라가 더 가깝고 제 구간 카메라는 3 m 넘게 먼 것. 이음부 σ = 이음부 네모 안 남긴 스플랫 잡음 평균.
B. 맞춤: B 에 오차 주입 (수평 회전 5도·바닥 12 cm·옆 기울기 0.4도·이음부 이동 1.2 m, 하나씩과 모두) 뒤
   (1) 예전: 문(이음부 입구) ICP 만 (2) 새: 바닥 수평 -> 도면 벽 방향 -> 이음부 벽 이동 -> 문 ICP(수평만).
   이음부 오차 = 이음부 네모 + 2 m 안 B 정답 점이 남은 변환으로 움직인 거리 (중앙·95%), 높이·기울기·회전 잔차.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from indoorgs import schemas, seams  # noqa: E402
from indoorgs.fillcore import align  # noqa: E402
from indoorgs.stages.merge import crop_mask, door_points, refine_at_doors  # noqa: E402

SP = 0.03
H = 2.6
# 벽 (2D 선분, 안쪽 법선) : 실제 위치
WALLS = [((0, 0), (22, 0), (0, 1)),        # 남쪽 (A + 이음부)
         ((0, 2), (20, 2), (0, -1)),       # A 북쪽
         ((0, 0), (0, 2), (1, 0)),         # A 서쪽 끝
         ((22, 0), (22, 12), (-1, 0)),     # 동쪽 (이음부 + B)
         ((20, 2), (20, 12), (1, 0)),      # B 서쪽
         ((20, 12), (22, 12), (0, -1))]    # B 북쪽 끝
BOARDS = [((5, 0), 1.2), ((11, 0), 0.8), ((16, 2), 1.0), ((21, 0), 0.6), ((22, 5), 1.0), ((20, 9), 0.8), ((3, 2), 0.7)]
PLAN = schemas.parse_plan({"version": 1, "rooms": [
    {"id": "A", "floor": [[0, 0.15], [22, 0.15], [22, 2], [0, 2]], "floor_z": 0, "ceiling_z": H},   # 남쪽 벽 15 cm 안쪽
    {"id": "B", "floor": [[20, 2], [22, 2], [22, 12], [20, 12]], "floor_z": 0, "ceiling_z": H}],
    "doors": [{"id": "AB", "rooms": ["A", "B"], "center": [21, 2], "width": 2.0, "height": 2.4}]})
SEAM_BOX = (20, 22, 0, 2)


def cameras(kind, step=0.05):
    s = np.arange(0, 20.0001, step)
    if kind == "A":
        x = np.r_[1 + s, 21 - s]
        C = np.c_[x, np.full(len(x), 1.0), np.full(len(x), 1.4)]
        F = np.r_[np.tile([1, 0, 0], (len(s), 1)), np.tile([-1, 0, 0], (len(s), 1))]
    else:
        s = s[s <= 10]
        y = np.r_[1 + s, 11 - s]
        C = np.c_[np.full(len(y), 21.0), y, np.full(len(y), 1.4)]
        F = np.r_[np.tile([0, 1, 0], (len(s), 1)), np.tile([0, -1, 0], (len(s), 1))]
    return C, F.astype(float)


def _cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def surfaces():
    """(점, 법선, 종류) 실제 면 위 3 cm 격자. 종류 0 벽, 1 바닥, 2 천장, 3 게시판."""
    P, N, K = [], [], []
    for a, b, n in WALLS:
        a, b, n = np.array(a, float), np.array(b, float), np.array(n, float)
        L = np.linalg.norm(b - a)
        t, z = np.meshgrid(np.arange(SP / 2, L, SP), np.arange(SP / 2, H, SP))
        X = a + np.outer(t.ravel() / L, b - a)
        P.append(np.c_[X, z.ravel()]); N.append(np.tile(np.r_[n, 0], (len(X), 1))); K.append(np.zeros(len(X), int))
    for (cx, cy), w in BOARDS:
        wall = next(wl for wl in WALLS if np.isclose(_cross2(np.subtract(wl[1], wl[0]), np.subtract((cx, cy), wl[0])), 0)
                    and min(wl[0][0], wl[1][0]) <= cx <= max(wl[0][0], wl[1][0])
                    and min(wl[0][1], wl[1][1]) <= cy <= max(wl[0][1], wl[1][1]))
        n = np.r_[wall[2], 0.0]
        d = np.r_[np.subtract(wall[1], wall[0]) / np.linalg.norm(np.subtract(wall[1], wall[0])), 0.0]
        t, z = np.meshgrid(np.arange(-w / 2, w / 2, SP), np.arange(0.9, 1.7, SP))
        X = np.array([cx, cy, 0.0]) + np.outer(t.ravel(), d) + np.c_[np.zeros(t.size), np.zeros(t.size), z.ravel()] + 0.05 * n
        P.append(X); N.append(np.tile(n, (len(X), 1))); K.append(np.full(len(X), 3))
    for z, nz, k in ((0.0, 1.0, 1), (H, -1.0, 2)):
        for x0, x1, y0, y1 in ((0, 22, 0, 2), (20, 22, 2, 12)):
            x, y = np.meshgrid(np.arange(x0 + SP / 2, x1, SP), np.arange(y0 + SP / 2, y1, SP))
            P.append(np.c_[x.ravel(), y.ravel(), np.full(x.size, z)]); N.append(np.tile([0, 0, nz], (x.size, 1)))
            K.append(np.full(x.size, k))
    return np.concatenate(P), np.concatenate(N).astype(float), np.concatenate(K)


def _blocked(C2, X2):
    """C2 (M, 2) -> X2 (M, 2) 선분이 벽을 가로지르는지 (끝 2 cm 는 뺌)."""
    d = X2 - C2
    L = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    E = X2 - d / L * 0.02
    out = np.zeros(len(C2), bool)
    for a, b, _ in WALLS:
        a, b = np.array(a, float), np.array(b, float)
        r, s = E - C2, b - a
        den = r[:, 0] * s[1] - r[:, 1] * s[0]
        q = a - C2
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (q[:, 0] * s[1] - q[:, 1] * s[0]) / den
            u = (q[:, 0] * r[:, 1] - q[:, 1] * r[:, 0]) / den
        out |= (np.abs(den) > 1e-12) & (t > 0) & (t < 1) & (u >= 0) & (u <= 1)
    return out


def section_splats(kind, P, N, K, rng):
    """그 구간 카메라가 본 면 점 -> (스플랫 xyz, 불투명도, σ, 정답 위치)."""
    from scipy.spatial import cKDTree
    C, F = cameras(kind, 0.25)                      # 가림 계산은 25 cm 마다 (가까운 64개가 ±8 m 를 덮게)
    tr = cKDTree(C[:, :2])
    dist = np.full(len(P), np.inf)
    for s in range(0, len(P), 200000):
        X = P[s:s + 200000]
        dd, nn = tr.query(X[:, :2], k=64, distance_upper_bound=8.0)
        best = np.full(len(X), np.inf)
        for j in range(nn.shape[1]):
            ok = np.isfinite(dd[:, j])
            if not ok.any():
                continue
            c = C[np.where(ok, nn[:, j], 0)]
            f = F[np.where(ok, nn[:, j], 0)]
            v = X[:, :2] - c[:, :2]
            nv = np.maximum(np.linalg.norm(v, axis=1), 1e-9)
            ok &= ((v * f[:, :2]).sum(1) / nv >= math.cos(math.radians(45)))
            ok &= np.linalg.norm(X - c, axis=1) < best
            idx = np.flatnonzero(ok)
            if len(idx):
                bl = _blocked(c[idx, :2], X[idx, :2])
                idx = idx[~bl]
                best[idx] = np.linalg.norm(X[idx] - c[idx], axis=1)
        dist[s:s + 200000] = best
    vis = np.isfinite(dist)
    T, Nn, Kk, d = P[vis], N[vis], K[vis], dist[vis]
    sig = 0.005 + 0.012 * d
    X = T + rng.normal(size=T.shape) * sig[:, None]
    op = np.full(len(T), 0.9)
    wall = Kk != 1
    op[wall] = 0.55
    # 벽 뒤 한 겹 (LichtFeld 식 반투명 두 겹)
    back = np.flatnonzero(wall & (Kk != 3))
    back = back[rng.random(len(back)) < 0.6]
    Xb = T[back] - Nn[back] * np.abs(rng.normal(0, 0.12, len(back)))[:, None] + rng.normal(size=(len(back), 3)) * sig[back, None]
    return (np.r_[X, Xb], np.r_[op, np.full(len(back), 0.45)], np.r_[sig, sig[back]], np.r_[T, T[back]],
            np.r_[d, d[back]])


# ---------------- 나누기 평가 ----------------
def alpha_maps(X, op, P, N, K):
    """실제 면(벽·바닥) 5 cm 칸 덮임 α. 면마다 앞 0.1 m ~ 뒤 0.45 m 안 스플랫."""
    out = {}
    for i, (a, b, n) in enumerate(WALLS):
        a, b, n = np.array(a, float), np.array(b, float), np.array(n, float)
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        rel = X[:, :2] - a
        t, w = rel @ u, rel @ n
        m = (t >= 0) & (t < L) & (w > -0.45) & (w < 0.1) & (X[:, 2] > 0.1) & (X[:, 2] < H - 0.1)
        key = np.floor(t[m] / 0.05).astype(int) * 1000 + np.floor(X[m, 2] / 0.05).astype(int)
        tau = -np.log(1 - op[m])
        uk, inv = np.unique(key, return_inverse=True)
        out.update({(i, k): v for k, v in zip(uk.tolist(), (1 - np.exp(-np.bincount(inv, tau))).tolist())})
    return out


def split_eval(rng):
    P, N, K = surfaces()
    sa = section_splats("A", P, N, K, rng)
    sb = section_splats("B", P, N, K, rng)
    cams = [cameras("A"), cameras("B")]
    full_X = np.r_[sa[0], sb[0]]
    full_op = np.r_[sa[1], sb[1]]
    base = alpha_maps(full_X, full_op, P, N, K)
    covered = {k for k, v in base.items() if v >= 0.5}
    from scipy.spatial import cKDTree
    trees = [cKDTree(c[0][:, :2]) for c in cams]

    def measure(keepA, keepB):
        X = np.r_[sa[0][keepA], sb[0][keepB]]
        op = np.r_[sa[1][keepA], sb[1][keepB]]
        al = alpha_maps(X, op, P, N, K)
        holes = sum(1 for k in covered if al.get(k, 0.0) < 0.5)
        ka = np.floor(sa[0][keepA] / 0.1).astype(np.int64) @ [1 << 40, 1 << 20, 1]
        kb = np.floor(sb[0][keepB] / 0.1).astype(np.int64) @ [1 << 40, 1 << 20, 1]
        both = np.intersect1d(ka, kb)
        far = 0
        for (X_, d_, i), keep in (((sa[0], sa[4], 0), keepA), ((sb[0], sb[4], 1), keepB)):
            other = trees[1 - i].query(X_[keep, :2])[0]
            mine = trees[i].query(X_[keep, :2])[0]
            far += int(np.sum((other < mine) & (d_[keep] > 3.0)))
        sbox = lambda X_: (X_[:, 0] > SEAM_BOX[0]) & (X_[:, 0] < SEAM_BOX[1]) & (X_[:, 1] > SEAM_BOX[2]) & (X_[:, 1] < SEAM_BOX[3])
        sig = np.r_[sa[2][keepA & sbox(sa[0])], sb[2][keepB & sbox(sb[0])]]
        return {"kept": int(keepA.sum() + keepB.sum()), "hole_pct": round(100 * holes / max(len(covered), 1), 2),
                "overlap_cells_10cm": int(len(both)), "far_blurry": far,
                "seam_sigma_cm": round(100 * float(sig.mean()), 2) if len(sig) else None}

    res = {"splats": [len(sa[0]), len(sb[0])]}
    res["keep_all"] = measure(np.ones(len(sa[0]), bool), np.ones(len(sb[0]), bool))
    ka, _ = crop_mask(sa[0], PLAN, ["A"], 0.3, 1.0)
    kb, _ = crop_mask(sb[0], PLAN, ["A", "B"], 0.3, 1.0)
    res["room_crop"] = measure(ka, kb)
    for name, band in (("split_band0", 0.0), ("split_default", 0.5)):
        oa, ra = seams.split_owner(sa[0], cams, band)
        ob, _ = seams.split_owner(sb[0], cams, band)
        res[name] = measure(oa == 0, ob == 1)
        res[name]["seam_by_views_A"] = ra["seam_by_views"]
    return res


# ---------------- 맞춤 평가 ----------------
def rigid(yaw=0.0, tilt=0.0, dz=0.0, shift=(0.0, 0.0), pivot=(21.0, 1.0, 0.0)):
    E = seams.rot_z(yaw, pivot)
    a = math.radians(tilt)                                  # x 축 둘레 (옆으로 기울기)
    R = np.eye(4)
    R[1:3, 1:3] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    c = np.asarray(pivot, float)
    R[:3, 3] = c - R[:3, :3] @ c
    S = np.eye(4)
    S[:2, 3] = shift
    S[2, 3] = dz
    return S @ R @ E


def run_align(PA, PB, new: bool):
    """B 를 A 에 맞추는 보정 4x4 (B 의 현재 좌표에 곱함)."""
    from types import SimpleNamespace
    T = np.eye(4)
    if new:
        mc = SimpleNamespace(level_floor=True, seam_align=True, seam_max_yaw=8.0, seam_max_shift=2.5)
        placed = []
        for P, is_b in ((PA, False), (PB, True)):
            Tn = np.eye(4)
            L, _ = seams.level_floor(P, PLAN)
            Tn = L @ Tn
            P2 = align.apply(Tn, P)
            Q = seams.wall_band(P2, PLAN)
            yaw, yrec = seams.yaw_to_plan(Q, PLAN, mc.seam_max_yaw)
            if yaw:
                ref = np.concatenate(placed) if placed else None
                near = Q[seams._dilated_mask(Q, ref, 3.0)] if ref is not None else Q[:0]
                R = seams.rot_z(yaw, (near if len(near) >= 500 else Q).mean(0))
                Tn = R @ Tn
                Q = align.apply(R, np.c_[Q, np.zeros(len(Q))])[:, :2]
            if placed and "한도" not in str(yrec.get("reason", "")):   # stages/merge.align_sections 와 같은 규칙
                axis = yrec["wall_deg"] + yaw if "wall_deg" in yrec else 0.0
                d, _ = seams.seam_shift(Q, np.concatenate(placed), axis, mc.seam_max_shift)
                S = np.eye(4)
                S[:2, 3] = d
                Tn = S @ Tn
                Q = Q + d
            placed.append(Q)
            if is_b:
                T = Tn
            else:
                PA = align.apply(Tn, PA)
                TA = Tn
        PB2 = align.apply(T, PB)
    else:
        TA, PB2 = np.eye(4), PB
    # 문 ICP (예전: 그대로 / 새: 수평만)
    door = PLAN.doors[0]

    class _P:
        def __init__(s, X):
            s.xyz = X

        def opacity(s):
            return np.ones(len(s.xyz))
    pa = door_points(_P(PA), door, PLAN)
    pb = door_points(_P(PB2), door, PLAN)
    out = refine_at_doors(["A", "B"], {"A": {"AB": pa}, "B": {"AB": pb}})
    Ti, rec = out["B"]
    if new and not np.allclose(Ti, np.eye(4)):
        Ti = seams.planar(Ti, (21.0, 2.0, 1.2))
    return Ti @ T, TA, rec


def align_eval(rng, runs):
    P, N, K = surfaces()
    sa = section_splats("A", P, N, K, rng)
    sb = section_splats("B", P, N, K, rng)
    PA = sa[0][sa[1] > 0.5]                     # 맞춤엔 앞 겹(불투명한 쪽)만 (seams.OPAQUE 와 같은 뜻)
    PBt = sb[0][sb[1] > 0.5]
    TB = sb[3][sb[1] > 0.5]
    near = (TB[:, 0] > SEAM_BOX[0] - 2) & (TB[:, 1] < SEAM_BOX[3] + 2)
    G = TB[near]
    cases = [("yaw 5도", dict(yaw=5.0)), ("바닥 12 cm", dict(dz=0.12)), ("옆 기울기 0.4도", dict(tilt=0.4)),
             ("이음부 1.2 m 이동", dict(shift=(0.3, 1.2))),
             ("모두 (5도 + 12 cm + 0.4도 + 1.2 m)", dict(yaw=5.0, dz=0.12, tilt=0.4, shift=(0.3, 1.2))),
             ("오차 없음", dict())]
    out = []
    for name, kw in cases:
        rows = {"old": [], "new": []}
        for r in range(runs):
            jit = dict(kw)
            if r:                                     # 회차마다 조금씩 다르게 (크기 ±20%, 회전 중심 이동)
                f = 1 + 0.2 * (rng.random() * 2 - 1)
                jit = {k: (tuple(np.multiply(v, f)) if isinstance(v, tuple) else v * f) for k, v in kw.items()}
                jit["pivot"] = (21.0 + rng.normal(0, 3), 1.0 + rng.normal(0, 3), 0.0)
            E = rigid(**jit)
            PB = align.apply(E, PBt)
            for tag in ("old", "new"):
                T, TA, rec = run_align(PA, PB, tag == "new")
                M = np.linalg.inv(TA) @ T @ E             # A 를 기준으로 본 B 의 남은 오차
                err = np.linalg.norm(align.apply(M, G) - G, axis=1)
                Rm = M[:3, :3]
                tilt = math.degrees(math.acos(np.clip(Rm[2, 2], -1, 1)))
                yaw = math.degrees(math.atan2(Rm[1, 0], Rm[0, 0]))
                dz = float(np.median(align.apply(M, G)[:, 2] - G[:, 2]))
                rows[tag].append([np.median(err), np.percentile(err, 95), abs(dz), tilt, abs(yaw),
                                  1.0 if rec.get("icp_door") and "reason" not in rec else 0.0])
        before = np.linalg.norm(align.apply(rigid(**kw), G) - G, axis=1)
        o = {"case": name, "before_median_m": round(float(np.median(before)), 3)}
        for tag, v in rows.items():
            v = np.array(v)
            o[tag] = {"median_m": round(float(np.median(v[:, 0])), 3), "p95_m": round(float(np.median(v[:, 1])), 3),
                      "worst_median_m": round(float(v[:, 0].max()), 3), "dz_m": round(float(np.median(v[:, 2])), 3),
                      "tilt_deg": round(float(np.median(v[:, 3])), 2), "yaw_deg": round(float(np.median(v[:, 4])), 2),
                      "icp_used": int(v[:, 5].sum())}
        out.append(o)
        print(f"{name:34s} 전 {o['before_median_m']:.3f} | 예전 {o['old']} | 새 {o['new']}")
    return out


def cell_centers(keys):
    out = []
    for i, k in keys:
        a, b, _ = WALLS[i]
        a, b = np.array(a, float), np.array(b, float)
        u = (b - a) / np.linalg.norm(b - a)
        t, z = (k // 1000 + 0.5) * 0.05, (k % 1000 + 0.5) * 0.05
        out.append([*(a + u * t), z])
    return np.array(out)


def misaligned_eval(rng):
    """B 가 '모두' 오차로 놓였을 때: 예전(배치 그대로 + 방 자르기) vs 새(맞춤 + 촬영 위치 나누기).
    구멍 = 정답 배치에서 각 구간이 가진(카메라가 가까운) 벽 칸 중 남긴 스플랫(정답 자리로 되돌려 잰)이 α < 0.5 인 비율."""
    from scipy.spatial import cKDTree
    P, N, K = surfaces()
    sa = section_splats("A", P, N, K, rng)
    sb = section_splats("B", P, N, K, rng)
    cams = [cameras("A"), cameras("B")]
    base = alpha_maps(np.r_[sa[0], sb[0]], np.r_[sa[1], sb[1]], P, N, K)
    keys = [k for k, v in base.items() if v >= 0.5]
    Cc = cell_centers(keys)
    own = np.argmin(np.stack([cKDTree(c[0][:, :2]).query(Cc[:, :2])[0] for c in cams], 1), 1)
    E = rigid(yaw=5.0, dz=0.12, tilt=0.4, shift=(0.3, 1.2))
    XB = align.apply(E, sb[0])

    def holes(kA, kB, Tb):
        XBt = align.apply(np.linalg.inv(Tb), XB[kB])
        al = alpha_maps(np.r_[sa[0][kA], XBt], np.r_[sa[1][kA], sb[1][kB]], P, N, K)
        miss = np.array([al.get(k, 0.0) < 0.5 for k in keys])
        return {"hole_pct_A": round(100 * float(miss[own == 0].mean()), 2), "hole_pct_B": round(100 * float(miss[own == 1].mean()), 2),
                "kept": int(kA.sum() + kB.sum())}

    ka, _ = crop_mask(sa[0], PLAN, ["A"], 0.3, 1.0)
    kb, _ = crop_mask(XB, PLAN, ["A", "B"], 0.3, 1.0)
    res = {"old_crop": holes(ka, kb, E)}
    PA = sa[0][sa[1] > 0.5]
    T, TA, _ = run_align(PA, align.apply(E, sb[0][sb[1] > 0.5]), True)
    XB2 = align.apply(T, XB)
    camsB = seams.place_cameras(cams[1], T @ E)
    oa, _ = seams.split_owner(sa[0], [cams[0], camsB], 0.5)
    ob, _ = seams.split_owner(XB2, [cams[0], camsB], 0.5)
    res["new_split"] = holes(oa == 0, ob == 1, E)
    res["new_crop_after_align"] = holes(*(crop_mask(sa[0], PLAN, ["A"], 0.3, 1.0)[0], crop_mask(XB2, PLAN, ["A", "B"], 0.3, 1.0)[0]), E)
    return res


def limits_eval(rng):
    """한도 근처·밖 (1회씩): 이음부 오차 중앙 (m)."""
    P, N, K = surfaces()
    sa = section_splats("A", P, N, K, rng)
    sb = section_splats("B", P, N, K, rng)
    PA, PBt, TB = sa[0][sa[1] > 0.5], sb[0][sb[1] > 0.5], sb[3][sb[1] > 0.5]
    G = TB[(TB[:, 0] > SEAM_BOX[0] - 2) & (TB[:, 1] < SEAM_BOX[3] + 2)]
    out = []
    for name, kw in (("이동 2.0 m (복도 폭)", dict(shift=(0.0, 2.0))), ("이동 2.4 m", dict(shift=(0.0, 2.4))),
                     ("7.5도 + 1.8 m + 20 cm", dict(yaw=7.5, shift=(0.5, 1.8), dz=0.2)),
                     ("8.2도 (한도 8도 밖)", dict(yaw=8.2)), ("이동 3.0 m (한도 2.5 m 밖)", dict(shift=(0.0, 3.0)))):
        E = rigid(**kw)
        T, TA, _ = run_align(PA, align.apply(E, PBt), True)
        M = np.linalg.inv(TA) @ T @ E
        out.append({"case": name, "before_m": round(float(np.median(np.linalg.norm(align.apply(E, G) - G, axis=1))), 3),
                    "after_m": round(float(np.median(np.linalg.norm(align.apply(M, G) - G, axis=1))), 3)})
        print(out[-1])
    return out


def main(runs=5):
    t0 = time.time()
    rng = np.random.default_rng(12)
    res = {"split": split_eval(rng)}
    for k, v in res["split"].items():
        print(k, v)
    res["misaligned"] = misaligned_eval(rng)
    print("misaligned", res["misaligned"])
    res["align"] = align_eval(rng, runs)
    res["limits"] = limits_eval(rng)
    res["seconds"] = round(time.time() - t0, 1)
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "merge_fixes.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", HERE / "out" / "merge_fixes.json", res["seconds"], "s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
