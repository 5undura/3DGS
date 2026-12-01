"""2차 정합 결과가 접혔는지(모델 일부가 엉뚱한 곳·방향에 놓임) 제약 맞춤 통계로 판정 + 어디가 문제인지.

register 의 2차 정합 뒤, 수평·제약 맞춤(pair_verify.align_model_to_priors)까지 한 모델로 판정한다:
- far_frac: 제약 위치에서 far_m 넘게 떨어진 사진 비율
- resid_median_m: 제약 맞춤 잔차 중앙
- teleports: 촬영 순서로 이동 속도가 튄 곳 수 (diagnose.find_teleports 와 같은 판정)
- rot_frac: 1차 기준 자세(pass1, 도면 좌표)와 카메라 회전이 rot_tol_deg 넘게 다른 사진 비율.
  거울·좌우 뒤집힘·반대로 놓인 구간처럼 위치는 비슷해도 방향이 틀린 경우를 잡음

문턱을 동선 불확실성에 맞춤 (12-01, 실제 영상 복도 1·2 헛경고: docs/RESULT_5070_CORRIDOR12.md 3-2·3-3):
대충 그린 동선(오차 0.5~1 m)에서는 맞은 모델도 제약과 1 m 넘게 떨어진 사진이 30%, 잔차 중앙 0.80 m (복도 2: 0.62 m) 라
예전 고정 문턱(1 m, 20%)이 접힘으로 판정, 다시 해도 수치가 같았음 (회당 2~3시간).
- 동선 오차 s = max(path.json sigma_xy, 잔차 중앙 / 1.177, 잔차 75% / 1.665) (2차원 정규 오차 크기 = Rayleigh 분포의
  중앙값·75 백분위). 대충 그린 동선은 오차가 몰린 구간이 있어(멈춘 곳·고정점 시간) 꼬리가 길어 75 백분위도 봄.
  측정값 쪽은 SIGMA_CAP_M 까지만 (모델이 크게 접혀 잔차가 커져도 far_m 이 3 m 를 넘지 않게)
- far_m = max(1 m, far_sigma x s): sigma 0.5·잔차 0.28 (합성 v4 맞음) -> 1.5 m, 잔차 0.80 (복도 1) -> 2.04 m
- 잔차 중앙 문턱 = max(fold_resid_m, 2.5 x sigma_xy) (path.json 값만, 측정값 안 씀)
- 회전: 1차 조각(모델)마다 요 차이 중앙값을 먼저 뺌. 1차가 여러 조각이면 짧은 조각은 대충 그린 동선에 맞출 때 요가
  수십 도 틀릴 수 있음 (그러면 그 조각 사진이 모두 "회전 다름"). 조각 안에서 따로 돈 구간(접힘)만 셈. 조각별 요 차이는 기록만
순간이동은 동선과 상관없으므로 그대로.
어디가 문제인지: 촬영 순서로 "먼 사진" 또는 "회전 다른 사진"이 이어진 구간 (사진 번호 범위, 잔차 중앙) = segments,
50장 단위 잔차 중앙 = blocks. register.json pass2_attempts[].fold 와 로그에 씀.
"""
from __future__ import annotations

import math

import numpy as np

from . import model as cmodel

ROT_TOL_DEG = 30.0
RAYLEIGH_MEDIAN = 1.1774     # 2차원 정규 오차 크기의 중앙값 / sigma
RAYLEIGH_Q75 = 1.6651        # 75 백분위 / sigma
SIGMA_CAP_M = 1.0            # 측정한 동선 오차 추정의 상한 (m)
FAR_MIN_M = 1.0
RESID_SIGMA = 2.5            # 잔차 중앙 문턱 = max(fold_resid_m, RESID_SIGMA x sigma_xy)
SEG_GAP = 5                  # 문제 사진 사이 이 장수 이하로 끊겨도 한 구간
SEG_MIN = 5                  # 이 장수 미만 구간은 안 적음
BLOCK = 50


def rot_diff_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (float(np.trace(Ra.T @ Rb)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def route_sigma(priors: dict | None, default: float = 0.5) -> float:
    """priors.json 의 수평 sigma 중앙값 (= path.json sigma_xy). 없으면 default."""
    s = [float(f["sigma"][0]) for f in (priors or {}).get("frames", []) if f.get("sigma")]
    return float(np.median(s)) if s else default


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _seq(name: str) -> int | None:
    a = name.split("_")
    try:
        return int(a[1])
    except (IndexError, ValueError):
        return None


def _segments(names: list[str], bad: np.ndarray, d: np.ndarray, rot: np.ndarray, top: int = 8) -> list[dict]:
    """촬영 순서(이름 순)로 bad 가 이어진 구간. SEG_GAP 장 이하로 끊긴 것은 이음, SEG_MIN 장 미만은 뺌. 큰 순."""
    o = np.argsort(names)
    nm = [names[i] for i in o]
    b, dd, rr = bad[o], d[o], rot[o]
    idx = np.where(b)[0]
    segs, cur = [], []
    for k in idx:
        if cur and k - cur[-1] > SEG_GAP + 1:
            segs.append(cur)
            cur = []
        cur.append(k)
    if cur:
        segs.append(cur)
    out = []
    for s in segs:
        if len(s) < SEG_MIN:
            continue
        a, z = s[0], s[-1]
        dv = dd[a:z + 1][~np.isnan(dd[a:z + 1])]
        rv = rr[a:z + 1][~np.isnan(rr[a:z + 1])]
        sa, sz = _seq(nm[a]), _seq(nm[z])
        out.append({"from": nm[a], "to": nm[z], "range": f"#{sa}~#{sz}" if sa is not None else f"{nm[a]}~{nm[z]}",
                    "images": int(z - a + 1), "bad": len(s),
                    "resid_median_m": round(float(np.median(dv)), 3) if len(dv) else None,
                    "rot_median_deg": round(float(np.median(rv)), 1) if len(rv) else None})
    out.sort(key=lambda q: -q["bad"])
    return out[:top]


def _blocks(names: list[str], d: np.ndarray, bad: np.ndarray) -> list[list]:
    """사진 번호 BLOCK 장 단위 [시작 #, 끝 #, 잔차 중앙 m, 문제 비율]."""
    g: dict[int, list] = {}
    for n, x, b in zip(names, d, bad):
        q = _seq(n)
        if q is None:
            continue
        g.setdefault(q // BLOCK, []).append((x, b))
    out = []
    for k in sorted(g):
        xs = np.array([x for x, _ in g[k]], float)
        xs = xs[~np.isnan(xs)]
        out.append([k * BLOCK, k * BLOCK + BLOCK - 1, round(float(np.median(xs)), 2) if len(xs) else None,
                    round(float(np.mean([b for _, b in g[k]])), 2)])
    return out


def fold_metrics(model: cmodel.Model, align: dict, ref_poses: dict | None = None,
                 rot_tol_deg: float = ROT_TOL_DEG, priors: dict | None = None, sigma_xy: float | None = None,
                 far_sigma: float = 3.0, ref_group: dict | None = None) -> dict:
    """model: 제약에 맞춘(도면 좌표) 모델. align: align_model_to_priors 통계. ref_poses: {이름: (R_world_from_cam, 중심)}.
    priors 를 주면 사진마다 제약까지 거리를 직접 재어 동선 오차에 맞춘 문턱(far_m)·구간을 씀 (없으면 예전: align far_1m).
    ref_group: {이름: 1차 모델 번호} 면 조각마다 요 차이를 빼고 회전 비교."""
    from ..stages.diagnose import find_teleports          # 순간이동 판정은 diagnose 와 같은 것 하나만
    ims = list(model.images.values())
    names = [im.name for im in ims]
    n_pri = int(align.get("n_priors") or 0)
    far = int(align.get("far_1m") or 0)
    out = {"images": len(ims), "n_priors": n_pri, "far_1m": far,
           "far_frac": round(far / n_pri, 4) if n_pri else None,
           "resid_median_m": round(float(align.get("resid_median_m", float("nan"))), 4)}
    C = np.array([im.center for im in ims]) if ims else np.zeros((0, 3))
    tele = find_teleports(names, C) if ims else []
    out["teleports"] = len(tele)
    if tele:
        out["teleport_at"] = [f"{t['from']}~{t['to']}" for t in tele[:5]]
    d = np.full(len(ims), np.nan)
    if priors and ims:
        pri = {f["image"]: np.asarray(f["xyz"], float) for f in priors.get("frames", [])}
        for k, (nm, c) in enumerate(zip(names, C)):
            if nm in pri:
                d[k] = float(np.linalg.norm(c - pri[nm]))
        ok = ~np.isnan(d)
        if ok.sum():
            s0 = float(sigma_xy) if sigma_xy else route_sigma(priors)
            med = float(np.median(d[ok]))
            q75 = float(np.percentile(d[ok], 75))
            s_meas = max(med / RAYLEIGH_MEDIAN, q75 / RAYLEIGH_Q75)
            s_eff = max(s0, min(s_meas, max(s0, SIGMA_CAP_M)))
            far_m = max(FAR_MIN_M, far_sigma * s_eff)
            nf = int((d[ok] > far_m).sum())
            out.update({"sigma_xy": round(s0, 3), "sigma_eff": round(s_eff, 3), "far_m": round(far_m, 3),
                        "far_n": nf, "far_frac": round(nf / int(ok.sum()), 4), "n_priors": int(ok.sum()),
                        "far_1m": int((d[ok] > 1.0).sum()), "resid_median_m": round(med, 4)})
    rot = np.full(len(ims), np.nan)
    if ref_poses:
        sel = [k for k, nm in enumerate(names) if nm in ref_poses]
        raw = np.array([rot_diff_deg(ref_poses[names[k]][0], ims[k].R.T) for k in sel])
        rot[sel] = raw
        if ref_group:
            # 조각마다 요 차이(새 R ≈ Rz(a) 기준 R) 중앙값을 빼고 다시 잼
            yaw: dict[int, list] = {}
            for k in sel:
                M = ims[k].R.T @ ref_poses[names[k]][0].T
                yaw.setdefault(ref_group.get(names[k], -1), []).append(math.atan2(M[1, 0], M[0, 0]))
            off = {}
            for g, v in yaw.items():
                v = np.array(v)
                m0 = math.atan2(np.sin(v).mean(), np.cos(v).mean())
                off[g] = m0 + float(np.median(np.angle(np.exp(1j * (v - m0)))))
            for k in sel:
                rot[k] = rot_diff_deg(_rz(off[ref_group.get(names[k], -1)]) @ ref_poses[names[k]][0], ims[k].R.T)
            out["group_yaw_deg"] = {str(g): round(math.degrees(a), 1) for g, a in sorted(off.items())}
            out["rot_bad_raw"] = int((raw > rot_tol_deg).sum())
        bad = int((rot[sel] > rot_tol_deg).sum())
        out.update({"rot_checked": len(sel), "rot_bad": bad, "rot_frac": round(bad / len(sel), 4) if sel else None})
    if ims and (priors or ref_poses):
        badv = (np.nan_to_num(d, nan=0.0) > out.get("far_m", np.inf)) | (np.nan_to_num(rot, nan=0.0) > rot_tol_deg)
        out["segments"] = _segments(names, badv, d, rot)
        if priors:
            out["blocks"] = _blocks(names, d, badv)
    return out


def judge(m: dict, far_frac: float, resid_m: float, teleports: int, rot_frac: float) -> list[str]:
    """접힘 이유 목록 (비면 접히지 않음). resid_m 은 fold_metrics 의 sigma_xy 가 있으면 max(resid_m, 2.5 sigma_xy)."""
    why = []
    fm = m.get("far_m", 1.0)
    if m.get("far_frac") is not None and m["far_frac"] > far_frac:
        why.append(f"제약에서 {fm:.2g} m 넘는 사진 {m['far_frac']:.0%} > {far_frac:.0%}")
    r = m.get("resid_median_m")
    lim = max(resid_m, RESID_SIGMA * m["sigma_xy"]) if m.get("sigma_xy") else resid_m
    if r is not None and not math.isnan(r) and r > lim:
        why.append(f"제약 맞춤 잔차 중앙 {r:.2f} m > {lim:g} m")
    if teleports > 0 and m.get("teleports", 0) >= teleports:
        why.append(f"순간이동 {m['teleports']}곳 >= {teleports}")
    if m.get("rot_frac") is not None and m["rot_frac"] > rot_frac:
        why.append(f"1차 기준 자세와 회전이 {ROT_TOL_DEG:g}° 넘게 다른 사진 {m['rot_frac']:.0%} > {rot_frac:.0%}")
    return why


def where(m: dict, top: int = 3) -> str:
    """문제 구간 한 줄 (로그용). 없으면 빈 글."""
    segs = (m or {}).get("segments") or []
    parts = []
    for s in segs[:top]:
        t = f"{s['range']} ({s['bad']}/{s['images']}장"
        if s.get("resid_median_m") is not None:
            t += f", 제약까지 {s['resid_median_m']:.2f} m"
        if s.get("rot_median_deg") is not None:
            t += f", 회전 차 {s['rot_median_deg']:.0f}°"
        parts.append(t + ")")
    if (m or {}).get("teleport_at"):
        parts.append("순간이동 " + ", ".join(m["teleport_at"][:3]))
    return "; ".join(parts)


def score(att: dict) -> tuple:
    """시도 고르기: 접히지 않은 것 > 맞춤 잔차 작은 것 > 등록 사진 많은 것. 맞춤 못 한 시도는 맨 뒤."""
    m = att.get("fold") or {}
    r = m.get("resid_median_m")
    r = float("inf") if r is None or (isinstance(r, float) and math.isnan(r)) else r
    return (0 if att.get("aligned") else 1, 1 if att.get("folded") else 0, r, -int(m.get("images", 0)))


def same_result(a: dict | None, b: dict | None) -> bool:
    """두 시도의 접힘 수치가 사실상 같은지 (복도 2: 다시 해도 같음 -> 더 다시 하지 않음).
    잔차 중앙 차 10% 안, 먼 사진 비율 차 3%p 안, 순간이동 수 차 2 안."""
    if not a or not b:
        return False
    try:
        ra, rb = float(a["resid_median_m"]), float(b["resid_median_m"])
        fa, fb = float(a.get("far_frac") or 0), float(b.get("far_frac") or 0)
    except (KeyError, TypeError, ValueError):
        return False
    return (abs(ra - rb) <= 0.1 * max(ra, rb, 1e-9) and abs(fa - fb) <= 0.03
            and abs(int(a.get("teleports", 0)) - int(b.get("teleports", 0))) <= 2)
