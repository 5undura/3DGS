"""자세 궤적의 '갔다가 돌아오는' 오류 구간 찾기 + 바깥 자세 초기값 고치기. numpy (+ DB 검사는 OpenCV·sqlite, anchored).

복도 1 external 실제 (experiments/lingbot/README.md 4절): #612~618 5장이 1.3~1.5 m·38~47° 틀렸는데 diagnose 순간이동
(원본 프레임 번호로 나눈 속도 x 전체 중앙 5배 + 상위 10%)·회전 튐은 못 잡고, compare_poses (순번 1칸 걸음 x 6) 는 611->612, 618->620 을 잡음.
그래서 같은 기준을 '둘레 중앙 걸음' 으로:

  걸음 튐(jump)  순번 이웃 사이 이동이 둘레(앞뒤 window 걸음, 자기 빼고) 중앙 걸음 x k_pos x 순번 간격 넘고, 전체 중앙 걸음 x floor_k
                 x 간격도 넘음 (멈춰 선 곳의 mm 떨림이 튐이 되지 않게). 회전은 둘레 중앙 회전 속도 x k_rot x 간격과 rot_min_deg 중 큰 것
                 넘으면 (빨리 도는 곳은 둘레 회전 속도가 커서 문턱도 큼 = 요 속도 반영)
  구간(excursion) 들어가는 튐 i 와 나오는 튐 j 가 서로 되돌림: 위치는 e + l ≈ 0 (구간 전체가 한 덩어리로 옮겨짐),
                 회전은 Q_l Q_e ≈ I (월드 쪽 또는 카메라 쪽 덩어리 회전). 같은 종류(위치·회전)끼리만, 짧은 짝부터 짝지음
                 -> 길이 max_short 이하 = short (앞뒤로 보간하면 됨), 사진의 max_long_frac 이하 = long (복도 2 의 90° 덩어리)
  DB 검사 (선택)  verified 앞뒤 짝(순번 차 seq 이하) inlier 로 구한 상대 회전과 바깥 자세 상대 회전 차가 tol 넘는 짝 -> 그 짝이
                 걸친 경계마다 비율. 바로 옆 짝이 틀리고 경계를 걸친 짝의 cut_frac 이상이 틀리면 그 걸음을 회전 튐으로 더함
                 (진짜로 빨리 돈 곳은 일치점도 같이 돌아 안 걸림)

clean_external: short -> 앞뒤 정상 자세로 보간 (recover.predict: 회전 slerp, 위치 직선, 비율 = 원본 프레임 번호),
long -> uncertain (초기 모델·짝 정리 기준에서 뺌 -> 나중에 image_registrator·앞뒤 프레임 재정합이 붙임).
"""
from __future__ import annotations

import math

import numpy as np

from .revisit import seq_no

K_POS = 6.0            # 둘레 중앙 걸음의 몇 배부터 위치 튐 (compare_poses teleports 와 같음)
FLOOR_K = 3.0          # 전체 중앙 걸음의 이 배수 아래 이동은 튐 아님 (멈춘 곳 떨림)
K_ROT = 5.0            # 둘레 회전 속도 중앙의 몇 배부터 회전 튐 (diagnose ROT_JUMP_FACTOR 와 같음)
ROT_MIN_DEG = 20.0     # 이 각도 아래 회전은 튐 아님
WINDOW = 10            # 둘레 = 앞뒤 이 걸음
MAX_SHORT = 12         # 이 장수 이하 구간 = short (보간, recover_max_gap 과 같은 값)
MAX_LONG_FRAC = 0.3    # 사진의 이 비율 이하 구간까지 long (uncertain)
PAIR_FRAC = 0.5        # 되돌림 허용: |e + l| <= PAIR_FRAC x min(|e|, |l|) + 둘레 걸음 몫
PAIR_ROT_DEG = 10.0    # 회전 되돌림 허용 아래 한계 (도), 여기에 둘레 회전 속도 x 1.5 x (두 걸음 간격) 더함
LONG_K = 2.0           # long 구간은 들어가고 나오는 튐이 둘 다 문턱의 이 배 (회전 40°, 둘레 걸음 12배) 넘어야 (엉뚱한 짝 막기)
DB_SEQ = 3             # DB 검사: 순번 차 이 이하 짝
DB_TOL_DEG = 10.0      # DB 상대 회전과 이만큼 넘게 다르면 틀린 짝
DB_CUT_FRAC = 0.75     # 경계를 걸친 짝 중 이 비율 이상 틀리면 회전 튐
DB_MIN_INLIERS = 30


def _order(names) -> list[int]:
    return sorted(range(len(names)), key=lambda i: (seq_no(names[i]) if seq_no(names[i]) is not None else 10 ** 9,
                                                   names[i]))


def _ang(R: np.ndarray) -> np.ndarray:
    """(n,3,3) 회전들의 각 (도)."""
    tr = np.trace(R, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def _local_median(v: np.ndarray, i: int, window: int, fallback: float) -> float:
    lo, hi = max(0, i - window), min(len(v), i + window + 1)
    loc = np.concatenate([v[lo:i], v[i + 1:hi]])
    return float(np.median(loc)) if len(loc) else fallback


def step_jumps(names: list[str], R_wc, C, *, k_pos: float = K_POS, floor_k: float = FLOOR_K, k_rot: float = K_ROT,
               rot_min_deg: float = ROT_MIN_DEG, window: int = WINDOW, extra_rot: set | None = None) -> dict:
    """순번 순 걸음마다 위치·회전 튐 판정. R_wc: world_from_cam (n,3,3), C: 중심 (n,3). extra_rot: 회전 튐으로 더할 걸음
    (순번 순 이름 쌍 (a, b) 집합, DB 검사). 돌려줌 {"names" (순번 순), "R", "C", "gap", "d", "a", "pos", "rot", "lm", "lr", "med"}."""
    o = _order(names)
    nm = [names[i] for i in o]
    R = np.asarray(R_wc, float).reshape(-1, 3, 3)[o]
    C = np.asarray(C, float).reshape(-1, 3)[o]
    n = len(nm)
    out = {"names": nm, "R": R, "C": C, "n": n}
    if n < 3:
        out.update(gap=np.ones(0), d=np.zeros(0), a=np.zeros(0), pos=np.zeros(0, bool), rot=np.zeros(0, bool),
                   lm=np.zeros(0), lr=np.zeros(0), med=0.0)
        return out
    seq = np.array([seq_no(x) if seq_no(x) is not None else k for k, x in enumerate(nm)], float)
    gap = np.maximum(np.diff(seq), 1.0)
    d = np.linalg.norm(np.diff(C, axis=0), axis=1)
    a = _ang(np.einsum("nji,njk->nik", R[:-1], R[1:]))
    v, w = d / gap, a / gap
    med = max(float(np.median(v)), 1e-12)
    medr = float(np.median(w))
    lm = np.array([_local_median(v, i, window, med) for i in range(n - 1)])
    lr = np.array([_local_median(w, i, window, medr) for i in range(n - 1)])
    pos = (d > k_pos * np.maximum(lm, 1e-12) * gap) & (d > floor_k * med * gap)
    rot = a > np.maximum(rot_min_deg, k_rot * lr * gap)
    if extra_rot:
        for i in range(n - 1):
            if (nm[i], nm[i + 1]) in extra_rot:
                rot[i] = True
    out.update(gap=gap, d=d, a=a, pos=pos, rot=rot, lm=lm, lr=lr, med=med)
    return out


def find_excursions(names: list[str], R_wc, C, *, max_short: int = MAX_SHORT, max_long_frac: float = MAX_LONG_FRAC,
                    extra_rot: set | None = None, **kw) -> dict:
    """들어가고 나오는 튐이 서로 되돌리는 구간. 돌려줌 {"short": [구간], "long": [구간], "unpaired": 짝 못 지은 튐 수,
    "jumps": 튐 걸음 수}. 구간 = {"first", "last", "images", "n", "kind" (pos|rot|both), "enter_ratio", "leave_ratio"
    (둘레 중앙 걸음의 몇 배), "enter_deg", "leave_deg", "offset" (들어간 이동, 원래 단위), "offset_deg"}."""
    s = step_jumps(names, R_wc, C, extra_rot=extra_rot, **kw)
    n = s["n"]
    out = {"short": [], "long": [], "unpaired": 0, "jumps": 0}
    if n < 3:
        return out
    nm, R, Cc, d, a, pos, rot, lm, gap = s["names"], s["R"], s["C"], s["d"], s["a"], s["pos"], s["rot"], s["lm"], s["gap"]
    jump = np.flatnonzero(pos | rot)
    out["jumps"] = int(len(jump))
    max_long = max(max_short, int(max_long_frac * n))
    used: set[int] = set()

    lr = s["lr"]

    def consistent(i: int, j: int, long: bool) -> str | None:
        kinds = []
        if pos[i] and pos[j]:
            e, l_ = Cc[i + 1] - Cc[i], Cc[j + 1] - Cc[j]
            allow = PAIR_FRAC * min(d[i], d[j]) + 2.0 * (lm[i] * gap[i] + lm[j] * gap[j])
            big = not long or min(d[i] / max(lm[i] * gap[i], 1e-12), d[j] / max(lm[j] * gap[j], 1e-12)) >= LONG_K * K_POS
            if np.linalg.norm(e + l_) <= allow and big:
                kinds.append("pos")
        if rot[i] and rot[j]:
            Qe_w, Ql_w = R[i + 1] @ R[i].T, R[j + 1] @ R[j].T            # 월드 쪽 덩어리 회전
            Qe_c, Ql_c = R[i].T @ R[i + 1], R[j].T @ R[j + 1]            # 카메라 쪽
            res = min(float(_ang((Ql_w @ Qe_w)[None])[0]), float(_ang((Qe_c @ Ql_c)[None])[0]))
            allow = max(PAIR_ROT_DEG, PAIR_FRAC * min(a[i], a[j])) + 1.5 * (lr[i] * gap[i] + lr[j] * gap[j])
            big = not long or min(a[i], a[j]) >= LONG_K * ROT_MIN_DEG
            if res <= allow and big:
                kinds.append("rot")
        if not kinds:
            return None
        return "both" if len(kinds) == 2 else kinds[0]

    # 짧은 구간부터 (사진 하나 튐이 먼 튐과 엉뚱하게 짝지어지지 않게)
    cands = sorted(((int(j - i), int(i), int(j)) for i in jump for j in jump if i < j <= i + max_long))
    for ln, i, j in cands:
        if i in used or j in used:
            continue
        kind = consistent(i, j, ln > max_short)
        if kind is None:
            continue
        seg = {"first": nm[i + 1], "last": nm[j], "images": nm[i + 1:j + 1], "n": ln, "kind": kind,
               "enter_ratio": round(float(d[i] / max(lm[i] * gap[i], 1e-12)), 1),
               "leave_ratio": round(float(d[j] / max(lm[j] * gap[j], 1e-12)), 1),
               "enter_deg": round(float(a[i]), 1), "leave_deg": round(float(a[j]), 1),
               "offset": round(float(d[i]), 4), "offset_deg": round(float(a[i]), 1)}
        out["short" if ln <= max_short else "long"].append(seg)
        used |= {i, j}
    for k in ("short", "long"):
        out[k].sort(key=lambda sg: sg["first"])
    out["unpaired"] = int(len([i for i in jump if i not in used]))
    return out


def excursion_images(res: dict, long: bool = False) -> set[str]:
    out = set()
    for seg in res.get("short", []) + (res.get("long", []) if long else []):
        out |= set(seg["images"])
    return out


def seg_summary(seg: dict, action: str | None = None) -> dict:
    """register.json·diagnose.json 용 (이름 목록 빼고)."""
    o = {k: v for k, v in seg.items() if k != "images"}
    if action:
        o["action"] = action
    return o


# ---------------------------------------------------------------- DB 상대 회전 검사
def db_rotation_check(dbd, names: list[str], R_wc: dict, K: np.ndarray, dist: np.ndarray, seq: int = DB_SEQ,
                      tol_deg: float = DB_TOL_DEG, cut_frac: float = DB_CUT_FRAC,
                      min_inliers: int = DB_MIN_INLIERS) -> dict:
    """dbd: anchored.read_db 결과. names: 순번 순 이름. R_wc: {이름: world_from_cam}.
    순번 차 seq 이하 verified 짝마다 inlier 상대 회전(anchored.relative_pose, 시차 작으면 Procrustes) vs 바깥 자세 상대 회전.
    돌려줌 {"pairs", "bad", "tol_deg", "steps": 회전 튐으로 볼 (a, b) 이름 쌍 set, "bad_steps": 그 수, "median_deg"}."""
    from .anchored import relative_pose
    idx = {n: k for k, n in enumerate(names)}
    id2k = {iid: idx[nm] for iid, nm in dbd.names.items() if nm in idx}
    err: dict[tuple[int, int], float] = {}
    for (ia, ib), g in dbd.geoms.items():
        if ia not in id2k or ib not in id2k or len(g["m"]) < min_inliers or ia not in dbd.keypoints \
                or ib not in dbd.keypoints:
            continue
        ka, kb = id2k[ia], id2k[ib]
        if not 0 < abs(ka - kb) <= seq:
            continue
        m = g["m"]
        r = relative_pose(dbd.keypoints[ia][m[:, 0]], dbd.keypoints[ib][m[:, 1]], K, dist)
        if r is None:
            continue
        Rab = r[0]                                         # cam_b_from_cam_a
        Ra, Rb = R_wc[names[ka]], R_wc[names[kb]]
        Rext = Rb.T @ Ra
        e = float(_ang((Rext.T @ Rab)[None])[0])
        err[(min(ka, kb), max(ka, kb))] = e
    n = len(names)
    steps = set()
    for b in range(n - 1):                                 # 경계 b|b+1
        cross = [e for (i, j), e in err.items() if i <= b < j]
        own = err.get((b, b + 1))
        if own is None or own <= tol_deg or len(cross) < 2:
            continue
        if np.mean(np.array(cross) > tol_deg) >= cut_frac:
            steps.add((names[b], names[b + 1]))
    v = np.array(list(err.values()), float)
    return {"pairs": int(len(v)), "bad": int((v > tol_deg).sum()) if len(v) else 0, "tol_deg": tol_deg,
            "median_deg": round(float(np.median(v)), 2) if len(v) else None, "steps": steps, "bad_steps": len(steps)}


# ---------------------------------------------------------------- 바깥 자세 고치기
def clean_external(E: dict, order: list[str], extra_rot: set | None = None, max_short: int = MAX_SHORT,
                   max_long_frac: float = MAX_LONG_FRAC) -> tuple[dict, set[str], dict]:
    """E: {이름: (R_wc, C)} (바깥 자세, 원래 단위). order: 이름 순 (= 시간 순).
    돌려줌 (고친 E 사본, uncertain 이름 집합, 통계 {"short", "long", "interpolated", "uncertain", "segments", "unpaired"})."""
    from .recover import predict
    nm = [n for n in order if n in E]
    R = np.array([E[n][0] for n in nm]).reshape(-1, 3, 3)
    C = np.array([E[n][1] for n in nm]).reshape(-1, 3)
    res = find_excursions(nm, R, C, max_short=max_short, max_long_frac=max_long_frac, extra_rot=extra_rot)
    short_imgs = excursion_images(res)
    long_imgs = excursion_images({"long": res["long"]}, long=True)
    good = {n: E[n] for n in nm if n not in short_imgs and n not in long_imgs}
    pr = predict(nm, good, sorted(short_imgs), max_gap=max_short + 2, extrap=0)
    out = dict(E)
    for n, p in pr.items():
        out[n] = (np.asarray(p["R"], float), np.asarray(p["C"], float))
    unc = set(long_imgs) | (short_imgs - set(pr))
    segs = [seg_summary(s, "interpolated") for s in res["short"]] + [seg_summary(s, "uncertain") for s in res["long"]]
    st = {"short": len(res["short"]), "long": len(res["long"]), "interpolated": len(pr), "uncertain": len(unc),
          "unpaired_jumps": res["unpaired"], "jumps": res["jumps"], "segments": segs}
    return out, unc, st


def rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Ra.T @ Rb) - 1) / 2)))))
