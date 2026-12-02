"""두 자세 출처(COLMAP 모델, 바깥 자세, 동선 위치 제약) 비교. numpy (+ revisit 의 OpenCV·sqlite). 실험 도구
experiments/lingbot/compare_poses.py 와 register.mode external 이 같이 씀.

자세는 모두 {이름: (R_world_from_cam (3,3), 중심 C (3,))} 꼴 (PoseMap).

- align_sim3: 출처 -> 기준 닮음 변환. 회전은 카메라 방향들의 강건 평균(먼 것 빼며 반복), 축척·이동은 그 회전으로 중심끼리
  강건 최소제곱 (Umeyama 와 같은 식, 회전만 방향에서). 일직선 복도에서 위치만으로는 복도 축 둘레 회전이 안 정해지므로 방향을 씀
- align_to_priors: 동선 위치(priors.json)에 맞춤 = pair_verify.similarity_to_priors (짐벌 수평 + 요·축척·이동), register 와 같은 식
- pose_errors: 맞춘 뒤 사진마다 위치(기준 단위)·회전(도) 차
- teleports: 순서 이웃끼리 이동이 중앙 걸음의 k 배 넘는 곳 (번호 간격으로 나눔) + 회전 튐
- revisit_pairs / revisit_relative: 시간은 멀고(번호 차 min_gap 넘게) 자리는 가까운 사진 짝에서 두 출처의 상대 자세 차
- revisit_epipolar: COLMAP DB 의 먼 짝 일치점으로 각 출처 자세의 에피폴라 오차 (px) = 출처와 무관한 재방문 일관성
- chunk_scale: 구간(사진 chunk 장)마다 동선 거리 / 출처 거리 = 축척 흐름(드리프트)
"""
from __future__ import annotations

import math

import numpy as np

from . import model as cmodel
from .pair_verify import rot2qvec, similarity_to_priors
from .revisit import epipolar_px, seq_no

PoseMap = dict  # 이름 -> (R_wc, C)


# ---------------------------------------------------------------- 변환
def from_model(m: cmodel.Model) -> PoseMap:
    return {im.name: (im.R.T, im.center) for im in m.images.values()}


def from_external(ep) -> PoseMap:
    return {n: (np.asarray(T[:3, :3], float), np.asarray(T[:3, 3], float)) for n, T in ep.c2w.items()}


def apply_sim(p: PoseMap, s: float, A: np.ndarray, b: np.ndarray) -> PoseMap:
    """x' = s A x + b. R_wc' = A R_wc."""
    return {n: (A @ R, s * A @ C + b) for n, (R, C) in p.items()}


def order_names(names) -> list[str]:
    """f_<순번>_... 순번 순 (없으면 이름 순)."""
    return sorted(names, key=lambda n: (seq_no(n) if seq_no(n) is not None else 10 ** 9, n))


def _arr(p: PoseMap, names: list[str]):
    R = np.array([p[n][0] for n in names], float).reshape(-1, 3, 3)
    C = np.array([p[n][1] for n in names], float).reshape(-1, 3)
    return R, C


def _angle_deg(R: np.ndarray) -> np.ndarray:
    """(n,3,3) 회전들의 각 (도)."""
    tr = np.trace(R, axis1=1, axis2=2)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def _polar(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


# ---------------------------------------------------------------- 맞춤
def align_sim3(src: PoseMap, dst: PoseMap, iters: int = 8, min_rot_deg: float = 2.0, min_pos: float | None = None,
               use_rotation: bool = True) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """src 를 dst 에 맞추는 닮음 변환 (s, A, b): dst ~= s A src + b. 공통 사진 3장 이상 필요 (ValueError).
    use_rotation: 회전을 카메라 방향 평균으로 (기본). False 면 중심만으로 Umeyama (강건 반복).
    강건: 매번 잔차가 max(3 x 중앙, 문턱) 넘는 사진을 빼고 다시. min_pos 없으면 dst 중앙 걸음 x 2."""
    names = [n for n in order_names(src) if n in dst]
    if len(names) < 3:
        raise ValueError(f"두 출처에 같이 있는 사진이 {len(names)}장 (3장 이상 필요)")
    Rs, Cs = _arr(src, names)
    Rd, Cd = _arr(dst, names)
    if min_pos is None:
        st = np.linalg.norm(np.diff(Cd, axis=0), axis=1)
        min_pos = 2.0 * float(np.median(st)) if len(st) and np.median(st) > 0 else 1e-3
    w = np.ones(len(names), bool)
    A = np.eye(3)
    for _ in range(iters):
        if use_rotation:
            A = _polar(np.einsum("nij,nkj->ik", Rd[w], Rs[w]))           # sum R_d R_s^T
            ra = _angle_deg(np.einsum("ij,njk,nlk->nil", A, Rs, Rd))      # A R_s R_d^T 의 각
        else:
            ra = np.zeros(len(names))
        Xs = Cs @ A.T
        if use_rotation:
            mx, my = Xs[w].mean(0), Cd[w].mean(0)
            xc, yc = Xs[w] - mx, Cd[w] - my
            s = float((xc * yc).sum() / max((xc * xc).sum(), 1e-18))
            b = my - s * mx
        else:
            from .revisit import umeyama
            s, A, b = umeyama(Cs[w], Cd[w])
            Xs = Cs @ A.T
        rp = np.linalg.norm(s * Xs + b - Cd, axis=1)
        keep = (rp <= max(3.0 * float(np.median(rp[w])), min_pos)) & (ra <= max(3.0 * float(np.median(ra[w])), min_rot_deg))
        if keep.sum() < 3 or np.array_equal(keep, w):
            break
        w = keep
    st = {"common": len(names), "inliers": int(w.sum()), "scale": float(s),
          "pos_resid_median": float(np.median(rp[w])), "rot_resid_median_deg": float(np.median(ra[w])),
          "method": "rotation+position" if use_rotation else "umeyama"}
    return float(s), A, b, st


def align_to_priors(p: PoseMap, priors: dict, level: bool = True) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """동선 위치에 맞춤 (짐벌 수평 + 요·축척·이동, register 의 맞춤과 같은 식). 제약 있는 사진 3장 미만이면 ValueError."""
    pri = {f["image"]: np.asarray(f["xyz"], float) for f in priors.get("frames", [])}
    names = [n for n in order_names(p)]
    R, C = _arr(p, names)
    P = np.array([pri.get(n, np.full(3, np.nan)) for n in names], float).reshape(-1, 3)
    sim = similarity_to_priors(R, C, P, level)
    if sim is None:
        raise ValueError(f"동선 위치가 있는 사진이 3장 미만 ({int((~np.isnan(P[:, 0])).sum())}장)")
    s, A, b, st = sim
    d = np.linalg.norm(s * C @ A.T + b - P, axis=1)
    ok = ~np.isnan(d)
    st = {**st, "resid_p90_m": float(np.percentile(d[ok], 90)), "far_1m": int((d[ok] > 1.0).sum()),
          "n": int(ok.sum())}
    return float(s), A, b, st


# ---------------------------------------------------------------- 오차
def _stats(v: np.ndarray, nd: int = 4) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": round(float(np.median(v)), nd), "p90": round(float(np.percentile(v, 90)), nd),
            "max": round(float(v.max()), nd), "mean": round(float(v.mean()), nd)}


def pose_errors(a: PoseMap, b: PoseMap, worst: int = 10) -> dict:
    """같은 좌표의 두 출처 사진별 위치·회전 차. 돌려줌 {"pos": 통계, "rot_deg": 통계, "worst": [...], "per_frame": {이름: [m, 도]}}."""
    names = [n for n in order_names(a) if n in b]
    if not names:
        return {"pos": {"n": 0}, "rot_deg": {"n": 0}, "worst": [], "per_frame": {}}
    Ra, Ca = _arr(a, names)
    Rb, Cb = _arr(b, names)
    dp = np.linalg.norm(Ca - Cb, axis=1)
    dr = _angle_deg(np.einsum("nji,njk->nik", Ra, Rb))
    o = np.argsort(-dp)[:worst]
    return {"pos": _stats(dp), "rot_deg": _stats(dr, 2),
            "worst": [{"image": names[i], "pos": round(float(dp[i]), 3), "rot_deg": round(float(dr[i]), 2)} for i in o],
            "per_frame": {n: [round(float(x), 4), round(float(y), 3)] for n, x, y in zip(names, dp, dr)}}


def teleports(p: PoseMap, k: float = 6.0, rot_jump_deg: float = 25.0, top: int = 20) -> dict:
    """순번 이웃 사이 이동이 중앙 걸음(번호 1칸당) x k x 번호 간격 을 넘으면 순간이동, 회전이 번호 1칸당 rot_jump_deg 넘으면 회전 튐."""
    names = order_names(p)
    if len(names) < 3:
        return {"frames": len(names), "median_step": None, "teleports": 0, "rot_jumps": 0, "list": [], "rot_list": []}
    R, C = _arr(p, names)
    seq = np.array([seq_no(n) if seq_no(n) is not None else i for i, n in enumerate(names)], float)
    gap = np.maximum(np.diff(seq), 1.0)
    d = np.linalg.norm(np.diff(C, axis=0), axis=1)
    per = d / gap
    med = float(np.median(per)) if len(per) else 0.0
    ang = _angle_deg(np.einsum("nji,njk->nik", R[:-1], R[1:])) / gap
    bad = np.flatnonzero(d > k * max(med, 1e-9) * gap)
    rb = np.flatnonzero(ang > rot_jump_deg)
    lst = [{"a": names[i], "b": names[i + 1], "step": round(float(d[i]), 4),
            "ratio": round(float(d[i] / max(med * gap[i], 1e-12)), 1)} for i in bad]
    lst.sort(key=lambda x: -x["ratio"])
    rl = [{"a": names[i], "b": names[i + 1], "deg_per_frame": round(float(ang[i]), 1)} for i in rb]
    return {"frames": len(names), "median_step": med, "teleports": int(len(bad)), "rot_jumps": int(len(rb)),
            "list": lst[:top], "rot_list": rl[:top], "k": k}


# ---------------------------------------------------------------- 재방문
def revisit_pairs(p: PoseMap, min_gap: int = 30, radius: float = 1.0, max_angle_deg: float = 60.0,
                  max_pairs: int = 5000) -> list[tuple[str, str]]:
    """시간은 멀고(순번 차 > min_gap) 자리는 가까운(중심 거리 < radius) 짝 중 보는 방향 차 max_angle_deg 안인 것 (가까운 순)."""
    names = order_names(p)
    if len(names) < 2:
        return []
    R, C = _arr(p, names)
    seq = np.array([seq_no(n) if seq_no(n) is not None else i for i, n in enumerate(names)])
    z = R[:, :, 2]
    cands = []
    for i in range(len(names)):
        d = np.linalg.norm(C[i + 1:] - C[i], axis=1)
        j = np.flatnonzero((d < radius) & (np.abs(seq[i + 1:] - seq[i]) > min_gap)
                           & (z[i + 1:] @ z[i] > math.cos(math.radians(max_angle_deg)))) + i + 1
        cands += [(float(np.linalg.norm(C[jj] - C[i])), names[i], names[jj]) for jj in j]
    cands.sort()
    return [(a, b) for _, a, b in cands[:max_pairs]]


def _rel(p: PoseMap, a: str, b: str):
    Ra, Ca = p[a]
    Rb, Cb = p[b]
    return Ra.T @ Rb, Ra.T @ (Cb - Ca)


def revisit_relative(a: PoseMap, b: PoseMap, pairs: list[tuple[str, str]]) -> dict:
    """같은 좌표·축척에 맞춘 두 출처에서 재방문 짝 상대 자세 차 (이동 차: 기준 단위, 회전 차: 도)."""
    dt, dr, used = [], [], []
    for x, y in pairs:
        if x in a and y in a and x in b and y in b:
            Ra, ta = _rel(a, x, y)
            Rb, tb = _rel(b, x, y)
            dt.append(float(np.linalg.norm(ta - tb)))
            dr.append(float(_angle_deg((Ra.T @ Rb)[None])[0]))
            used.append((x, y))
    return {"pairs": len(used), "trans": _stats(np.array(dt)), "rot_deg": _stats(np.array(dr), 2)}


def _image(n: str, R_wc: np.ndarray, C: np.ndarray, iid: int) -> cmodel.Image:
    Rcw = R_wc.T
    return cmodel.Image(iid, rot2qvec(Rcw), -Rcw @ C, 1, n)


def revisit_epipolar(p: PoseMap, pd, focal: float, ok_px: float = 2.0, min_baseline: float = 0.03) -> dict:
    """revisit.read_pairs 로 읽은 DB 먼 짝마다 이 출처 자세의 에피폴라 오차 (px). 두 사진 다 자세가 있는 짝만.
    돌려줌 {"pairs", "median_px", "p90_px", "ok_frac" (ok_px 이하 비율), "per_pair": {pair_id: px}}.
    기선이 min_baseline(이 출처 단위) 보다 짧은 짝은 nan (뺌). 같은 짝 목록으로 두 출처를 비교할 것."""
    out = {}
    for pid, (ia, ib, m) in pd.pairs.items():
        na, nb = pd.names.get(ia), pd.names.get(ib)
        if na not in p or nb not in p or ia not in pd.kp or ib not in pd.kp:
            continue
        ok = (m[:, 0] < len(pd.kp[ia])) & (m[:, 1] < len(pd.kp[ib]))
        e = epipolar_px(_image(na, *p[na], 1), _image(nb, *p[nb], 2), pd.kp[ia][m[ok, 0]], pd.kp[ib][m[ok, 1]],
                        focal, min_baseline)
        if np.isfinite(e):
            out[pid] = e
    v = np.array(list(out.values()), float)
    if not len(v):
        return {"pairs": 0, "per_pair": {}}
    return {"pairs": int(len(v)), "median_px": round(float(np.median(v)), 2), "p90_px": round(float(np.percentile(v, 90)), 2),
            "ok_frac": round(float(np.mean(v <= ok_px)), 4), "ok_px": ok_px, "per_pair": out}


def common_epipolar(results: dict[str, dict], ok_px: float = 2.0) -> dict:
    """출처별 revisit_epipolar 결과를 모든 출처에 있는 짝으로만 다시 요약 (공정 비교)."""
    keys = None
    for r in results.values():
        k = set(r.get("per_pair", {}))
        keys = k if keys is None else keys & k
    keys = sorted(keys or [])
    out = {"pairs": len(keys)}
    for nm, r in results.items():
        v = np.array([r["per_pair"][k] for k in keys], float)
        out[nm] = {"median_px": round(float(np.median(v)), 2), "p90_px": round(float(np.percentile(v, 90)), 2),
                   "ok_frac": round(float(np.mean(v <= ok_px)), 4)} if len(v) else {}
    return out


# ---------------------------------------------------------------- 축척
def chunk_scale(p: PoseMap, ref: dict, chunk: int = 100, min_ref_m: float = 1.0) -> dict:
    """사진 chunk 장마다 기준 거리 / 출처 거리 (구간 처음·끝 중심 사이 직선 거리). ref: {이름: xyz} (동선·COLMAP).
    돌려줌 {"ratios": [{"a","b","ref_m","k"}], "median", "spread" (최대/최소 - 1)}. 축척이 일정하면 spread 가 작음."""
    names = [n for n in order_names(p) if n in ref]
    rows = []
    for s0 in range(0, max(0, len(names) - 1), chunk):
        a, b = names[s0], names[min(s0 + chunk, len(names) - 1)]
        dr = float(np.linalg.norm(np.asarray(ref[b], float) - np.asarray(ref[a], float)))
        de = float(np.linalg.norm(p[b][1] - p[a][1]))
        if dr >= min_ref_m and de > 1e-9:
            rows.append({"a": a, "b": b, "ref_m": round(dr, 3), "k": round(dr / de, 4)})
    ks = np.array([r["k"] for r in rows], float)
    return {"chunk": chunk, "ratios": rows, "median": round(float(np.median(ks)), 4) if len(ks) else None,
            "spread": round(float(ks.max() / ks.min() - 1.0), 4) if len(ks) >= 2 else None}
