"""앞뒤 프레임으로 다시 정합 (register.recover_neighbors). numpy + OpenCV + sqlite 만.

복도 1 실제 (docs/RESULT_5070_CORRIDOR12.md, REPORT.md 11-2): 1,100장 중 정합 안 됨 83 + 진단이 뺀 75 + 평가 118
-> 학습 약 820장 -> 구멍·뜬 스플랫. 영상 프레임은 앞뒤가 수 cm 떨어져 있는데 COLMAP incremental mapper 는 이것을 안 씀.
그래서 빠진 사진(정합 안 됨)과 자세가 틀린 사진(순간이동·회전 튐)을 버리지 않고:

  predict      앞뒤 정상 프레임 자세로 위치·회전 예측 (회전 slerp, 위치 직선, 시간 = 원본 프레임 번호).
               양쪽 정상 이웃의 순번 간격이 max_gap 이하일 때만. 한쪽만 있으면 extrap 장 안에서만 그쪽 두 장으로 연장
  restrict_db  모델 DB 사본에서 대상 사진의 짝을 "앞뒤 window 장 + 예측 위치 near_m 안의 정상 사진" 만 남김
               (짝은 db.db 원본에서 가져옴 = 짝 검증이 지운 앞뒤 짝도 다시 씀). 예측이 없는 빠진 사진은 짝을 모두 지움
               (COLMAP image_registrator 가 아무 데나 붙이지 않게)
  judge        image_registrator 가 붙인 자세가 예측에서 pos_tol 안·rot_tol 안이고 관측·재투영 오차가 괜찮으면 받음
register 가 image_registrator -> judge -> point_triangulator (rounds 번) -> bundle_adjuster -> 원래 좌표로 -> 다시 판정.
"""
from __future__ import annotations

import bisect
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from . import model as cmodel
from .pair_verify import pair_id, slerp_pose, MAX_ID

REASONS = {"no_prediction": "앞뒤 정상 프레임이 멀어 예측 못 함", "not_registered": "COLMAP 이 못 붙임",
           "far": "예측 위치와 멂", "rotation": "예측 회전과 다름", "reprojection": "재투영 오차 큼",
           "few_points": "3D 점 관측 적음", "after_ba": "다듬기 뒤 순간이동·회전 튐"}


def frame_time(name: str) -> int | None:
    """f_<순번>_<원본 프레임 번호>.jpg -> 원본 프레임 번호 (없으면 None)."""
    a = Path(name).stem.split("_")
    try:
        return int(a[2])
    except (IndexError, ValueError):
        return None


def poses_of(m: cmodel.Model, names=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{이름: (R_world_from_cam, 중심)}."""
    return {im.name: (im.R.T, im.center) for im in m.images.values() if names is None or im.name in names}


def rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, float(c)))))


def predict(order: list[str], good: dict[str, tuple[np.ndarray, np.ndarray]], targets, max_gap: int,
            extrap: int) -> dict[str, dict]:
    """targets 사진의 예측 자세. order = 이름 순 (= 시간 순). good = 정상 사진 자세.
    돌려줌 {이름: {"R": R_wc, "C": 중심, "how": "interp"|"extrap", "gap": 정상 이웃 순번 간격,
    "turn": 예측에 쓴 두 정상 사진 사이 회전 (도, 연장이면 연장한 만큼)}} (예측 못 하면 없음).
    turn 이 크면(빨리 도는 곳) slerp 회전 예측이 덜 맞음 -> judge 가 회전 허용을 turn 의 절반만큼 넓힘
    (합성 재방문 장면 유턴: 정답과 0.1° 인 사진이 예측과 10~16° 달랐음)."""
    idx = {n: k for k, n in enumerate(order)}
    gi = sorted(idx[n] for n in good if n in idx)
    tm = [frame_time(n) for n in order]
    if any(v is None for v in tm):
        tm = list(range(len(order)))

    def u_of(i, a, b):
        d = tm[b] - tm[a]
        return None if d == 0 else (tm[i] - tm[a]) / d

    out = {}
    for t in targets:
        if t not in idx:
            continue
        i = idx[t]
        pos = bisect.bisect_left(gi, i)
        L = gi[pos - 1] if pos > 0 else None
        R = gi[pos] if pos < len(gi) else None
        if R == i:                                  # 정상 사진 자체 (부르는 쪽 실수) -> 그 자세
            Rw, C = good[order[i]]
            out[t] = {"R": Rw, "C": C, "how": "self", "gap": 0, "turn": 0.0}
            continue
        if L is not None and R is not None and R - L <= max_gap:
            u = u_of(i, L, R)
            if u is not None:
                Rw, C = slerp_pose(*good[order[L]], *good[order[R]], u)
                out[t] = {"R": Rw, "C": C, "how": "interp", "gap": R - L,
                          "turn": rot_deg(good[order[L]][0], good[order[R]][0])}
                continue
        # 한쪽 연장: 가까운 쪽 정상 두 장 (그 둘 간격도 max_gap 이하)
        cands = []
        if L is not None and i - L <= extrap and pos - 2 >= 0 and L - gi[pos - 2] <= max_gap:
            cands.append((i - L, gi[pos - 2], L))
        if R is not None and R - i <= extrap and pos + 1 < len(gi) and gi[pos + 1] - R <= max_gap:
            cands.append((R - i, gi[pos + 1], R))
        if not cands:
            continue
        d, a, b = min(cands)
        u = u_of(i, a, b)
        if u is None:
            continue
        Rw, C = slerp_pose(*good[order[a]], *good[order[b]], u)
        out[t] = {"R": Rw, "C": C, "how": "extrap", "gap": d,
                  "turn": rot_deg(good[order[a]][0], good[order[b]][0]) * max(1.0, abs(u - 1.0))}
    return out


def rot_tol_for(pred: dict, rot_tol: float) -> float:
    """회전 허용 (도) = rot_tol + 예측에 쓴 회전(turn)의 절반."""
    return float(rot_tol) + 0.5 * float(pred.get("turn") or 0.0)


def pose_error(Rw: np.ndarray, C: np.ndarray, pred: dict) -> tuple[float, float]:
    """(위치 차이, 회전 차이 도)."""
    return float(np.linalg.norm(np.asarray(C) - pred["C"])), rot_deg(Rw, pred["R"])


def split_suspects(model: cmodel.Model, order: list[str], suspects, max_gap: int, extrap: int, pos_tol: float,
                   rot_tol: float) -> tuple[set[str], set[str], set[str]]:
    """순간이동·회전 튐으로 걸린 사진(suspects)을 나눔. 예측은 걸리지 않은 정상 사진으로.
    돌려줌 (bad = 예측과 달라 다시 붙일 것, ok = 예측과 맞아 그대로 둠, unknown = 예측 못 해 그대로 둠)."""
    sus = {s for s in suspects if any(im.name == s for im in model.images.values())}
    good = poses_of(model)
    for s in sus:
        good.pop(s, None)
    pr = predict(order, good, sus, max_gap, extrap)
    cur = poses_of(model, sus)
    bad, ok, unknown = set(), set(), set()
    for s in sus:
        if s not in pr:
            unknown.add(s)
            continue
        dp, dr = pose_error(*cur[s], pr[s])
        (ok if dp <= pos_tol and dr <= rot_tol_for(pr[s], rot_tol) else bad).add(s)
    return bad, ok, unknown


def restrict_db(dbr: Path, db_full: Path, order: list[str], good_C: dict[str, np.ndarray], preds: dict[str, dict],
                window: int, near_m: float, keep=()) -> dict:
    """dbr (모델 DB 사본) 을 고침: 정상 사진(good_C) 이 아닌 모든 사진의 짝을 지우고, 예측이 있는 대상(preds) 은
    db_full(db.db) 에서 "순번 window 장 안" 또는 "예측 위치 near_m 안의 정상 사진·다른 대상" 짝만 다시 넣음.
    keep: 정상 사진과의 짝을 그대로 두는 사진 (예측 없이 붙여도 되는 것, register 마지막 등록의 uncertain).
    돌려줌 통계 {"deleted", "restored", "restored_temporal", "restored_spatial", "targets_without_pairs"}."""
    oi = {n: k for k, n in enumerate(order)}
    out = {"deleted": 0, "restored": 0, "restored_temporal": 0, "restored_spatial": 0, "targets_without_pairs": 0}
    with closing(sqlite3.connect(str(dbr))) as c:
        ids = {n: i for i, n in c.execute("SELECT image_id, name FROM images")}
        name = {i: n for n, i in ids.items()}
        good_ids = {ids[n] for n in good_C if n in ids}
        keep_ids = {ids[n] for n in keep if n in ids}
        rows = [r[0] for r in c.execute("SELECT pair_id FROM two_view_geometries")]
        drop = []
        for pid in rows:
            b = pid % MAX_ID
            a = (pid - b) // MAX_ID
            if (a not in good_ids or b not in good_ids) and not (
                    (a in keep_ids and b in good_ids) or (b in keep_ids and a in good_ids)):
                drop.append(pid)
        with c:
            c.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", [(int(p),) for p in drop])
        out["deleted"] = len(drop)
        # 대상 짝 후보 (db_full 에 있는 것만 실제로 들어감)
        tgt = [t for t in preds if t in ids]
        want: dict[int, str] = {}
        gnames = [n for n in good_C if n in ids]
        G = np.array([good_C[n] for n in gnames]) if gnames else np.zeros((0, 3))
        for t in tgt:
            ct = np.asarray(preds[t]["C"], float)
            it = oi.get(t)
            for j in range(max(0, it - window), min(len(order), it + window + 1)) if it is not None else []:
                nj = order[j]
                if nj != t and nj in ids and (ids[nj] in good_ids or nj in preds):
                    want.setdefault(pair_id(ids[t], ids[nj]), "temporal")
            if len(G):
                d = np.linalg.norm(G - ct, axis=1)
                for k in np.where(d <= near_m)[0]:
                    want.setdefault(pair_id(ids[t], ids[gnames[k]]), "spatial")
            for t2 in tgt:
                if t2 != t and np.linalg.norm(np.asarray(preds[t2]["C"], float) - ct) <= near_m:
                    want.setdefault(pair_id(ids[t], ids[t2]), "spatial")
    # ATTACH 는 트랜잭션 밖에서
    con = sqlite3.connect(str(dbr), isolation_level=None)
    try:
        con.execute("ATTACH DATABASE ? AS src", (str(Path(db_full).resolve()),))
        have = {r[0] for r in con.execute("SELECT pair_id FROM src.two_view_geometries")}
        got = [p for p in want if p in have]
        con.execute("BEGIN")
        con.executemany("INSERT OR REPLACE INTO main.two_view_geometries SELECT * FROM src.two_view_geometries "
                        "WHERE pair_id=?", [(int(p),) for p in got])
        con.execute("COMMIT")
        con.execute("DETACH DATABASE src")
    finally:
        con.close()
    out["restored"] = len(got)
    out["restored_temporal"] = sum(1 for p in got if want[p] == "temporal")
    out["restored_spatial"] = len(got) - out["restored_temporal"]
    paired = set()
    for p in got:
        b = p % MAX_ID
        a = (p - b) // MAX_ID
        paired |= {name.get(a), name.get(b)}
    out["targets_without_pairs"] = sum(1 for t in tgt if t not in paired)
    return out


def drop_pairs_of(dbr: Path, names) -> int:
    """dbr 에서 names 사진의 짝을 모두 지움 (판정에서 떨어진 사진이 다음 차례에 다시 붙지 않게)."""
    names = set(names)
    if not names:
        return 0
    with closing(sqlite3.connect(str(dbr))) as c:
        ids = {i for i, n in c.execute("SELECT image_id, name FROM images") if n in names}
        rows = [r[0] for r in c.execute("SELECT pair_id FROM two_view_geometries")]
        drop = [p for p in rows if (p // MAX_ID) in ids or (p % MAX_ID) in ids]
        with c:
            c.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", [(int(p),) for p in drop])
    return len(drop)


def judge(m: cmodel.Model, names, preds: dict[str, dict], pos_tol: float, rot_tol: float,
          quality: dict | None = None) -> tuple[list[str], dict[str, str]]:
    """새로 붙은 사진(names) 판정. quality = diagnose.quality_flags 결과 (low_obs, high_reproj).
    돌려줌 (받은 이름, {떨어진 이름: 이유 키})."""
    cur = poses_of(m, set(names))
    low = set((quality or {}).get("low_obs") or [])
    high = set((quality or {}).get("high_reproj") or [])
    acc, rej = [], {}
    for n in sorted(names):
        if n not in cur or n not in preds:
            rej[n] = "not_registered" if n in preds else "no_prediction"
            continue
        dp, dr = pose_error(*cur[n], preds[n])
        if dp > pos_tol:
            rej[n] = "far"
        elif dr > rot_tol_for(preds[n], rot_tol):
            rej[n] = "rotation"
        elif n in low:
            rej[n] = "few_points"
        elif n in high:
            rej[n] = "reprojection"
        else:
            acc.append(n)
    return acc, rej


def count_reasons(rej: dict[str, str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in rej.values():
        out[v] = out.get(v, 0) + 1
    return out


def reason_text(counts: dict[str, int]) -> str:
    return ", ".join(f"{REASONS.get(k, k)} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))


def ranges(names, top: int = 6) -> str:
    """사진 이름들 -> '#12~#15, #40' (순번 이어진 묶음)."""
    seq = sorted(int(Path(n).stem.split("_")[1]) for n in names if len(Path(n).stem.split("_")) > 1
                 and Path(n).stem.split("_")[1].isdigit())
    if not seq:
        return ""
    groups, a, b = [], seq[0], seq[0]
    for s in seq[1:]:
        if s == b + 1:
            b = s
        else:
            groups.append((a, b))
            a = b = s
    groups.append((a, b))
    txt = [f"#{x}" if x == y else f"#{x}~#{y}" for x, y in groups]
    return ", ".join(txt[:top]) + (f" 외 {len(txt) - top}곳" if len(txt) > top else "")
