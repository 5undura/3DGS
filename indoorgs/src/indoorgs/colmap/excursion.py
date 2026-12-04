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

12-04 2차 (실제 복도 1 에서 1차가 나빠짐, README 6절): 등록 1042 -> 910, 맞던 #252~406 155장이 long(58°) 오탐.
LingBot 회전 튐 153곳 대부분은 진짜 돌기라 궤적만으로는 못 가림 -> DB 일치점으로 구간마다 확인 (segment_evidence):
  short: 회전만 튄 구간은 안 고침 (복도 2 고개 돌림), 위치가 튄 구간은 DB 가 틀림을 확인할 때만 보간.
  long: DB 강한 증거일 때만 uncertain, 아니면 경고만. external_clean 자체도 기본 끔 (복도 2 결과 뒤).
  DB 튐을 궤적 튐에 더하던 것(extra_rot, external_clean_db)은 기본 끔.
drift_guard: 마무리 뒤 자세를 처음 바깥 자세와 비교 -> 둘레보다 크게 벗어난 사진 (#612 처럼 LingBot·COLMAP 은 맞는데
external 최종만 틀림) -> register 앞뒤 프레임 재정합 대상.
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
DB_DIR_TOL_DEG = 45.0  # DB 이동 방향과 이만큼 넘게 다르면 틀린 짝 (위치 튐 구간 확인용)
DB_OK_FRAC = 0.25      # 경계를 걸친 짝 중 이 비율 이하만 틀리면 "DB 와 맞음" (그 튐은 진짜 움직임)
DB_STRONG_CROSS = 4    # 긴 구간 uncertain: 두 경계 모두 걸친 짝 이 수 이상
GUARD_POS_M = 0.5      # 마무리 뒤 바깥 자세와 비교: 둘레 차이에서 이만큼 (도면 m) 넘게 벗어나면 걸림
GUARD_ROT_DEG = 15.0   # 같은 것, 회전
GUARD_GROW = 0.4       # 걸린 사진에 붙은 이웃은 문턱의 이 배만 넘어도 걸림
GUARD_MAX_FRAC = 0.1   # 걸린 사진이 이 비율 넘으면 바깥 자세 전체가 안 맞는 것으로 보고 경고만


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


def excursion_images(res: dict, long: bool = False, rot: bool = False) -> set[str]:
    """구간 사진. rot False 면 회전만 튄 구간(kind rot)은 뺌: 실제 복도 2 (README 8절) 에서 빠른 고개 돌림이 회전만 30~50° 들어갔다
    나오는 구간으로 잡혔고, LingBot·COLMAP 2차가 5° 안으로 맞는 진짜 움직임이었음 (보간하니 25~46° 틀림)."""
    out = set()
    for seg in res.get("short", []) + (res.get("long", []) if long else []):
        if rot or seg.get("kind") != "rot":
            out |= set(seg["images"])
    return out


def seg_summary(seg: dict, action: str | None = None) -> dict:
    """register.json·diagnose.json 용 (이름 목록 빼고)."""
    o = {k: v for k, v in seg.items() if k != "images"}
    if action:
        o["action"] = action
    return o


# ---------------------------------------------------------------- DB 상대 회전 검사
def db_pair_errors(dbd, names: list[str], R_wc: dict, K: np.ndarray, dist: np.ndarray, C: dict | None = None,
                   seq: int = DB_SEQ, min_inliers: int = DB_MIN_INLIERS) -> dict:
    """순번 차 seq 이하 verified 짝마다 inlier 상대 자세(anchored.relative_pose) vs 바깥 자세.
    dbd: anchored.read_db 결과. names: 순번 순 이름. R_wc: {이름: world_from_cam}. C: {이름: 중심} (있으면 이동 방향도 봄).
    돌려줌 {(ka, kb) 순번 순 번호: {"rot": 상대 회전 차 도, "dir": 이동 방향 차 도 또는 None, "db_deg": 일치점 상대 회전 도,
    "ext_deg": 바깥 자세 상대 회전 도}}. 방향은 시차 1° 넘고 바깥 자세 걸음이 중앙 걸음의 절반 넘을 때만."""
    from .anchored import relative_pose
    idx = {n: k for k, n in enumerate(names)}
    id2k = {iid: idx[nm] for iid, nm in dbd.names.items() if nm in idx}
    med = None
    if C is not None and len(names) > 2:
        st = [float(np.linalg.norm(C[names[k + 1]] - C[names[k]])) for k in range(len(names) - 1)
              if names[k] in C and names[k + 1] in C]
        med = float(np.median(st)) if st else None
    err: dict[tuple[int, int], dict] = {}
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
        Rab, dab = r[0], r[1]                              # cam_b_from_cam_a, cam_a 좌표의 b 중심 방향
        na, nb = names[ka], names[kb]
        Ra, Rb = R_wc[na], R_wc[nb]
        Rext = Rb.T @ Ra
        e = float(_ang((Rext.T @ Rab)[None])[0])
        de = None
        if dab is not None and C is not None and med and na in C and nb in C:
            v = Ra.T @ (np.asarray(C[nb], float) - np.asarray(C[na], float))
            if np.linalg.norm(v) > 0.5 * med * abs(ka - kb):
                c = float(np.dot(v / np.linalg.norm(v), dab))
                de = float(math.degrees(math.acos(max(-1.0, min(1.0, c)))))
        if ka > kb:                                        # 순번 순으로 (방향·회전 차는 대칭으로 봄)
            ka, kb = kb, ka
        err[(ka, kb)] = {"rot": e, "dir": de, "db_deg": float(_ang(Rab[None])[0]), "ext_deg": float(_ang(Rext[None])[0])}
    return err


def boundary_state(err: dict, b: int, kinds=("rot",), tol_deg: float = DB_TOL_DEG, dir_tol_deg: float = DB_DIR_TOL_DEG,
                   cut_frac: float = DB_CUT_FRAC, ok_frac: float = DB_OK_FRAC, min_cross: int = 2,
                   ok_kinds=None) -> dict:
    """경계 b|b+1 을 걸친 DB 짝으로 바깥 자세 걸음 판정. kinds: 볼 것 "rot" (상대 회전), "dir" (이동 방향).
    bad = 어느 것이든 바로 옆 짝이 틀리고 걸친 짝의 cut_frac 이상이 틀림, ok = ok_kinds (없으면 kinds) 중 하나가 걸친 짝의
    ok_frac 이하만 틀림 (일치점이 바깥 자세와 맞음). 둘 다 아니거나 짝이 min_cross 개 미만이면 None.
    돌려줌 {"state", "cross", "frac_*", "own_*", "db_deg"}."""
    out = {"state": None, "cross": 0}
    states = []
    okk = set(kinds if ok_kinds is None else ok_kinds)
    for kd in kinds:
        tol = tol_deg if kd == "rot" else dir_tol_deg
        cross = [v[kd] for (i, j), v in err.items() if i <= b < j and v.get(kd) is not None]
        own = (err.get((b, b + 1)) or {}).get(kd)
        if len(cross) < min_cross:
            continue
        frac = float(np.mean(np.array(cross) > tol))
        out.update({"cross": max(out["cross"], len(cross)), f"frac_{kd}": round(frac, 2)})
        if own is not None:
            out[f"own_{kd}"] = round(float(own), 1)
        if own is not None and own > tol and frac >= cut_frac:
            states.append("bad")
        elif frac <= ok_frac and kd in okk:
            states.append("ok")
    if (err.get((b, b + 1)) or {}).get("db_deg") is not None:
        out["db_deg"] = round(float(err[(b, b + 1)]["db_deg"]), 1)
    out["state"] = "bad" if "bad" in states else ("ok" if "ok" in states else None)
    return out


def db_rotation_check(dbd, names: list[str], R_wc: dict, K: np.ndarray, dist: np.ndarray, seq: int = DB_SEQ,
                      tol_deg: float = DB_TOL_DEG, cut_frac: float = DB_CUT_FRAC,
                      min_inliers: int = DB_MIN_INLIERS, err: dict | None = None) -> dict:
    """db_pair_errors 의 상대 회전으로 경계마다 회전 튐 (external_clean_db, 12-04 1차. 실제 복도 1 에서 2,582 짝 중 220 bad
    -> 긴 오탐 구간을 만든 것으로 보여 기본 끔). 돌려줌 {"pairs", "bad", "tol_deg", "steps": 회전 튐으로 볼 (a, b) 이름 쌍 set,
    "bad_steps": 그 수, "median_deg"}."""
    if err is None:
        err = db_pair_errors(dbd, names, R_wc, K, dist, seq=seq, min_inliers=min_inliers)
    steps = set()
    for b in range(len(names) - 1):                        # 경계 b|b+1
        if boundary_state(err, b, ("rot",), tol_deg=tol_deg, cut_frac=cut_frac, ok_frac=-1.0)["state"] == "bad":
            steps.add((names[b], names[b + 1]))
    v = np.array([e["rot"] for e in err.values()], float)
    return {"pairs": int(len(v)), "bad": int((v > tol_deg).sum()) if len(v) else 0, "tol_deg": tol_deg,
            "median_deg": round(float(np.median(v)), 2) if len(v) else None, "steps": steps, "bad_steps": len(steps)}


def db_bad_summary(err: dict, tol_deg: float = DB_TOL_DEG) -> dict:
    v = np.array([e["rot"] for e in err.values()], float)
    d = np.array([e["dir"] for e in err.values() if e.get("dir") is not None], float)
    return {"pairs": int(len(v)), "bad": int((v > tol_deg).sum()) if len(v) else 0, "tol_deg": tol_deg,
            "median_deg": round(float(np.median(v)), 2) if len(v) else None,
            "dir_pairs": int(len(d)), "dir_bad": int((d > DB_DIR_TOL_DEG).sum()) if len(d) else 0}


def segment_evidence(err: dict | None, names: list[str], seg: dict) -> dict:
    """구간의 들어가고 나오는 경계를 DB 로 판정. 돌려줌 {"verdict": confirmed|contradicted|unknown, "strong": bool,
    "enter", "leave": boundary_state}. 틀림(bad)은 상대 회전·이동 방향 둘 다 봄. 맞음(ok)은 kind 쪽만
    (pos 구간은 이동 방향, rot 는 회전: 위치만 튄 구간을 회전이 맞다고 반대하지 않게).
    confirmed = 어느 경계든 bad 이고 ok 인 경계 없음. contradicted = ok 인 경계가 있음 (일치점이 바깥 자세 걸음과 맞음).
    strong (긴 구간 uncertain 조건) = 두 경계 모두 bad, 걸친 짝 DB_STRONG_CROSS 개 이상, 일치점 상대 회전이 바깥 자세 튐의 절반 미만
    (사진으로는 그만큼 안 돌았음 = 바깥 자세 튐이 사진과 안 맞음)."""
    if not err:
        return {"verdict": "unknown", "strong": False}
    idx = {n: k for k, n in enumerate(names)}
    i, j = idx[seg["first"]] - 1, idx[seg["last"]]
    okk = {"pos": ("dir",), "rot": ("rot",), "both": ("rot", "dir")}[seg["kind"]]
    en, lv = (boundary_state(err, b, ("rot", "dir"), ok_kinds=okk) for b in (i, j))
    st = [en["state"], lv["state"]]
    verdict = "contradicted" if "ok" in st else ("confirmed" if "bad" in st else "unknown")
    strong = (st == ["bad", "bad"] and min(en["cross"], lv["cross"]) >= DB_STRONG_CROSS
              and all(x.get("db_deg") is not None and x["db_deg"] < 0.5 * a
                      for x, a in ((en, seg["enter_deg"]), (lv, seg["leave_deg"]))))
    return {"verdict": verdict, "strong": bool(strong), "enter": en, "leave": lv}


# ---------------------------------------------------------------- 바깥 자세 고치기
def clean_external(E: dict, order: list[str], extra_rot: set | None = None, max_short: int = MAX_SHORT,
                   max_long_frac: float = MAX_LONG_FRAC, db_err: dict | None = None,
                   long_mode: str = "db") -> tuple[dict, set[str], dict]:
    """E: {이름: (R_wc, C)} (바깥 자세, 원래 단위). order: 이름 순 (= 시간 순).
    db_err: db_pair_errors 결과 (번호 = order 중 E 에 있는 것의 순번 순). 있으면 구간마다 DB 로 확인:
      short -> 회전만 튄 구간(kind rot)은 늘 그대로 (복도 2: 빠른 고개 돌림 12곳 67장을 보간해 25~46° 틀림).
               위치가 튄 구간(pos·both)은 DB 가 틀림을 확인(confirmed)할 때만 보간, DB 가 없거나 비면 궤적만으로 보간
      long  -> long_mode "db": DB 강한 증거(segment_evidence strong)일 때만 uncertain, 아니면 경고만 (12-04 2차: 복도 1 #252~406
               155장 오탐으로 100장 잃음) | "warn": 늘 경고만 | "always": 늘 uncertain (12-04 1차, 실험용)
    돌려줌 (고친 E 사본, uncertain 이름 집합, 통계 {"short", "long", "interpolated", "uncertain", "segments", "kept", ...})."""
    from .recover import predict
    nm = [n for n in order if n in E]
    R = np.array([E[n][0] for n in nm]).reshape(-1, 3, 3)
    C = np.array([E[n][1] for n in nm]).reshape(-1, 3)
    res = find_excursions(nm, R, C, max_short=max_short, max_long_frac=max_long_frac, extra_rot=extra_rot)
    nmo = [nm[k] for k in _order(nm)]
    segs, do_short, do_long = [], [], []
    for sg in res["short"]:
        ev = segment_evidence(db_err, nmo, sg)
        if sg["kind"] == "rot":                            # 회전만: 빠른 고개 돌림과 못 가림 -> 안 고침 (복도 2)
            act = "kept_rot"
        elif ev["verdict"] == "confirmed" or (not db_err and ev["verdict"] == "unknown"):
            act = "interpolated"
        else:                                              # DB 가 맞다고 하거나 DB 는 있는데 판정 못 함 -> 그대로
            act = "kept_db_ok" if ev["verdict"] == "contradicted" else "kept_unknown"
        if act == "interpolated":
            do_short.append(sg)
        segs.append({**seg_summary(sg, act), "db": ev["verdict"]})
    for sg in res["long"]:
        ev = segment_evidence(db_err, nmo, sg)
        unc_ok = long_mode == "always" or (long_mode == "db" and ev["strong"])
        if unc_ok:
            do_long.append(sg)
        segs.append({**seg_summary(sg, "uncertain" if unc_ok else "warn"), "db": ev["verdict"], "db_strong": ev["strong"]})
    short_imgs = excursion_images({"short": do_short})
    long_imgs = excursion_images({"long": do_long}, long=True, rot=True)
    good = {n: E[n] for n in nm if n not in short_imgs and n not in long_imgs}
    pr = predict(nm, good, sorted(short_imgs), max_gap=max_short + 2, extrap=0)
    out = dict(E)
    for n, p in pr.items():
        out[n] = (np.asarray(p["R"], float), np.asarray(p["C"], float))
    unc = set(long_imgs) | (short_imgs - set(pr))
    segs.sort(key=lambda s_: s_["first"])
    st = {"short": len(res["short"]), "long": len(res["long"]), "interpolated": len(pr), "uncertain": len(unc),
          "kept_db_ok": sum(s_["action"] == "kept_db_ok" for s_ in segs),
          "kept_rot": sum(s_["action"] == "kept_rot" for s_ in segs),
          "kept_unknown": sum(s_["action"] == "kept_unknown" for s_ in segs),
          "long_warn": sum(s_["action"] == "warn" for s_ in segs), "long_mode": long_mode,
          "unpaired_jumps": res["unpaired"], "jumps": res["jumps"], "segments": segs}
    return out, unc, st


# ---------------------------------------------------------------- 마무리 뒤 바깥 자세와 비교 (12-04 2차)
def _nearest_refs(k: int, ok: np.ndarray, window: int, reach: int) -> list[int]:
    """번호 k 둘레에서 ok 인 번호를 양쪽 window 개씩 (가까운 순, reach 안)."""
    out = []
    for step in (-1, 1):
        got, j = 0, k + step
        while 0 <= j < len(ok) and abs(j - k) <= reach and got < window:
            if ok[j]:
                out.append(j)
                got += 1
            j += step
    return out


def _robust_rot_mean(Q: np.ndarray, keep: float = 0.5, iters: int = 3) -> np.ndarray:
    """회전들 (n,3,3) 의 강건 평균: 평균에 가까운 keep 비율만 남기며 다시 (둘레에 흐른 사진이 반 가까이 섞여도)."""
    from .pose_compare import _polar
    M = _polar(Q.sum(0))
    for _ in range(iters):
        a = _ang(np.einsum("ji,njk->nik", M, Q))
        k = max(3, int(math.ceil(keep * len(Q))))
        M = _polar(Q[np.argsort(a)[:k]].sum(0))
    return M


def drift_guard(model: dict, ext: dict, trusted: set | None = None, pos_tol: float = GUARD_POS_M,
                rot_tol: float = GUARD_ROT_DEG, window: int = WINDOW, grow: float = GUARD_GROW) -> dict:
    """마무리(자세 고정 삼각측량·BA·재방문 보정) 뒤 자세 model 을 처음 바깥 자세 ext 와 비교 (둘 다 {이름: (R_wc, C)}).
    복도 1 external #612~618: LingBot 과 COLMAP 2차는 서로 맞는데 external 최종만 1.3~1.75 m·40~60° 틀림
    -> 바깥 자세를 닮음 변환(pose_compare.align_sim3, 믿는 사진만)으로 model 좌표에 맞추고, 사진마다 차이(위치 r, 월드 쪽 회전 Q)를
    둘레(앞뒤 window 장, 걸린 사진 빼고) 차이의 중앙과 비교 (LingBot 의 천천히 흐름은 둘레가 같이 가져감).
    pos_tol (model 단위, 도면 m)·rot_tol 넘으면 걸림, 걸린 사진에 붙은 이웃은 그 grow 배만 넘어도 걸림 (부드럽게 흐른 가장자리).
    trusted: 바깥 자세를 믿는 사진 (보간·uncertain 뺌). 그 밖 사진은 안 검.
    돌려줌 {"flagged": 이름 목록, "pred": {이름: recover.predict 꼴 예측 (바깥 자세 + 둘레 차이)}, "fit", "dev_pos", "dev_rot", "worst",
    "far_abs": 전체 중앙 차이에서 2 x pos_tol 넘게 먼 사진 수 (둘레째 흐른 긴 덩어리, 경고만)}."""
    from . import pose_compare as pc
    names = pc.order_names([n for n in model if n in ext])
    tr = [n for n in names if trusted is None or n in trusted]
    out = {"flagged": [], "pred": {}, "checked": len(tr), "fit": None}
    if len(tr) < max(10, 2 * window):
        out["skipped"] = f"비교할 사진 {len(tr)}장"
        return out
    s, A, b, fit = pc.align_sim3({n: ext[n] for n in tr}, {n: model[n] for n in tr})
    out["fit"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fit.items()}
    Ee = pc.apply_sim({n: ext[n] for n in names}, s, A, b)
    n_ = len(names)
    Rm = np.array([model[n][0] for n in names])
    Cm = np.array([model[n][1] for n in names])
    Re = np.array([Ee[n][0] for n in names])
    Ce = np.array([Ee[n][1] for n in names])
    r = Cm - Ce
    Q = np.einsum("nij,nkj->nik", Rm, Re)                  # R_m R_e^T (월드 쪽)
    tmask = np.array([trusted is None or n in trusted for n in names], bool)

    def devs(ok: np.ndarray):
        dp, dr, ref = np.zeros(n_), np.zeros(n_), [None] * n_
        for k in range(n_):
            nb = _nearest_refs(k, ok, window, 3 * window)
            if len(nb) < 3:
                continue
            mr = np.median(r[nb], axis=0)
            Qn = _robust_rot_mean(Q[nb])
            dp[k] = float(np.linalg.norm(r[k] - mr))
            dr[k] = float(_ang((Qn.T @ Q[k])[None])[0])
            ref[k] = (mr, Qn)
        return dp, dr, ref

    dp, dr, _ = devs(tmask)
    core = tmask & ((dp > pos_tol) | (dr > rot_tol))
    flag = core.copy()
    for _ in range(n_):                                    # 걸린 사진에 붙은 이웃으로 넓힘
        nb = np.zeros(n_, bool)
        nb[1:] |= flag[:-1]
        nb[:-1] |= flag[1:]
        add = nb & ~flag & tmask & ((dp > grow * pos_tol) | (dr > grow * rot_tol))
        if not add.any():
            break
        flag |= add
    # 둘레 기준을 걸린 사진 빼고 다시 (예측용)
    dp2, dr2, ref = devs(tmask & ~flag)
    for k in np.flatnonzero(flag):
        if ref[k] is None:
            continue
        mr, Qn = ref[k]
        out["pred"][names[k]] = {"R": Qn @ Re[k], "C": Ce[k] + mr, "how": "external", "gap": 0, "turn": 0.0}
    out["flagged"] = [names[k] for k in np.flatnonzero(flag)]
    out["core"] = int(core.sum())
    # 둘레째 흐른 덩어리 (window 보다 김) 는 둘레 비교로 못 잡음 -> 전체 중앙 차이에서 먼 사진 수만 (경고용)
    ra = np.linalg.norm(r - np.median(r[tmask], axis=0), axis=1)
    far = tmask & (ra > 2 * pos_tol)
    out["far_abs"] = int(far.sum())
    out["far_abs_names"] = [names[k] for k in np.flatnonzero(far)]
    trd = dp[tmask]
    out["dev_pos"] = {"median": round(float(np.median(trd)), 4), "p95": round(float(np.percentile(trd, 95)), 4),
                      "max": round(float(trd.max()), 3)}
    out["dev_rot"] = {"median": round(float(np.median(dr[tmask])), 2), "max": round(float(dr[tmask].max()), 1)}
    worst = np.argsort(-(dp / pos_tol + dr / rot_tol) * tmask)[:10]
    out["worst"] = [{"image": names[k], "pos": round(float(dp[k]), 3), "rot": round(float(dr[k]), 1)} for k in worst]
    return out


# ---------------------------------------------------------------- 마지막 등록을 예측 근처에서만 (12-04 3차)
def prior_predict(model: dict, prior: dict, targets, window: int = WINDOW) -> dict[str, dict]:
    """모델에 없는 사진(targets)의 예측 = 처음 자세(prior: 바깥 자세·자세 그래프, 초기 모델)를 지금 모델 좌표로.
    prior -> model 닮음 변환(공통 사진) 뒤, 사진마다 둘레(순번 앞뒤 window 장, 모델에 있는 사진) 차이의 중앙(위치)·강건 평균(회전)을
    더함 (BA 가 고친 천천히 흐름을 둘레가 가져감). 둘레 3장 미만이면 예측 없음.
    model·prior: {이름: (R_wc, C)}. 돌려줌 {이름: recover.predict 꼴 {"R", "C", "how": "prior", "gap", "turn"}}."""
    from . import pose_compare as pc
    common = [n for n in model if n in prior]
    if len(common) < 3:
        return {}
    s, A, b, _ = pc.align_sim3({n: prior[n] for n in common}, {n: model[n] for n in common})
    names = pc.order_names(set(common) | {t for t in targets if t in prior})
    Pe = pc.apply_sim({n: prior[n] for n in names}, s, A, b)
    have = np.array([n in model for n in names], bool)
    r = np.array([model[n][1] - Pe[n][1] if n in model else np.zeros(3) for n in names])
    Q = np.array([model[n][0] @ Pe[n][0].T if n in model else np.eye(3) for n in names])
    out = {}
    tset = set(targets)
    for k, n in enumerate(names):
        if n not in tset or have[k]:
            continue
        nb = _nearest_refs(k, have, window, 3 * window)
        if len(nb) < 3:
            continue
        Qn = _robust_rot_mean(Q[nb])
        out[n] = {"R": Qn @ Pe[n][0], "C": Pe[n][1] + np.median(r[nb], axis=0), "how": "prior",
                  "gap": int(min(abs(j - k) for j in nb)), "turn": 0.0}
    return out


def chunk_far(model: dict, prior: dict, pos_tol: float = GUARD_POS_M) -> list[str]:
    """BA 뒤 다시 보기: prior 를 model 에 닮음 맞춤한 뒤 전체 중앙 차이에서 2 x pos_tol 넘게 먼 사진 (덩어리째 흐름).
    합성 seed 1: 관측 부족 사진(#106~111, #199~205)을 빼고 BA 를 두 번 하면 그 사이 #108~#201 이 2번째 BA 에서 0.5~2.8 m 흐름."""
    g = drift_guard(model, prior, pos_tol=pos_tol)
    return list(g.get("far_abs_names") or [])


def rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Ra.T @ Rb) - 1) / 2)))))
