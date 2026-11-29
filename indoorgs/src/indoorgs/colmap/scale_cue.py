"""영상에서 실제 크기 단서: 카메라 높이 (바닥 위 몇 m 에서 찍었나). 도면 축척을 모를 때(추정) 최종 크기를 고침.

왜: 한 대 카메라 SfM 은 실제 크기를 모른다. 정합은 도면 좌표 동선(priors)에 맞추므로 도면 축척 오차 k
(도면 좌표 = k x 실제)가 모델 xy 에 그대로 남는다. 동선은 모두 같은 높이(camera_height, 기본 1.4)라
z 제약은 xy 축척과 싸우지 않고 높이 차이만 만든다: 직접 맞춤(pair_verify.fit_to_priors) 뒤 카메라 z 평균 = 1.4,
바닥은 1.4 - k x h_실제 에 놓임. 그래서 "모델에서 잰 바닥 위 카메라 높이 / 가정한 카메라 높이" = k.

measure_floor(): 정합 점(트랙 3 이상)에서 가장 가까운 카메라(수평) 기준 높이 차 dz 히스토그램 (2 cm 칸)
  -> 카메라 아래 가장 낮은 뚜렷한 봉우리(가장 큰 봉우리의 절반 이상) = 바닥, 그 둘레 ±6 cm 점 중앙값.
  벽 점은 높이로 고르게 퍼져 바탕이 되고, 바닥(테라조·타일 줄눈)은 날카로운 봉우리. 책상 윗면 같은 높은 봉우리는
  '가장 낮은' 것을 골라서 피함. 천장도 같은 방식(위쪽 가장 높은 봉우리)으로 잼 (기록만: 지하 천장은 배관·흰 면이라 덜 믿음).
  촬영 순서로 카메라를 CHUNKS 묶음으로 나눠 묶음마다 바닥 높이 -> 흩어짐 = 잰 값 불확실.
combine(): log k 를 도면 추정(사전: 평균 0, rel_sigma = plan.source.scale.rel_sigma)과 카메라 높이 단서들
  (rel_sigma = sqrt((camera_height_sigma / h)^2 + 흩어짐^2))로 역분산 가중. 단서가 사전과 2.5σ 넘게 어긋나면
  도면 추정이 크게 틀린 것으로 보고 영상 단서만 씀 (기록 prior_dropped).
"""
from __future__ import annotations

import math

import numpy as np

BIN = 0.02
MIN_TRACK = 3
MAX_R = 8.0              # 카메라에서 수평 이 거리 안 점만 (도면 좌표 단위)
CHUNKS = 6
PEAK_FRAC = 0.5
PROMINENCE = 3.0         # 봉우리 / 둘레 바탕
OUTLIER_SIGMA = 2.5
K_MIN, K_MAX = 0.25, 4.0  # 이 밖이면 잘못 잰 것으로 보고 안 씀 (실제 대피도 추정은 0.5 배까지 틀림)


def _nearest_cam(xy_pts: np.ndarray, xy_cam: np.ndarray, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    try:
        from scipy.spatial import cKDTree
        d, i = cKDTree(xy_cam).query(xy_pts)
        return np.asarray(i), np.asarray(d)
    except ImportError:
        idx, dist = np.empty(len(xy_pts), int), np.empty(len(xy_pts))
        for a in range(0, len(xy_pts), chunk):
            D = np.linalg.norm(xy_pts[a:a + chunk, None, :] - xy_cam[None], axis=2)
            idx[a:a + chunk] = D.argmin(1)
            dist[a:a + chunk] = D.min(1)
        return idx, dist


def _peak(dz: np.ndarray, lo: float, hi: float, lowest: bool) -> float | None:
    """[lo, hi] 안 히스토그램(2 cm) 봉우리 중 둘레 바탕(±30 cm, 가운데 ±8 cm 뺀 중앙값)보다 PROMINENCE 배 넘게 높고
    가장 뚜렷한 것의 PEAK_FRAC 이상인 것 중 가장 낮은(lowest)/높은 것 -> ±3칸 점 중앙값. 없으면 None."""
    sel = dz[(dz >= lo) & (dz <= hi)]
    if len(sel) < 20:
        return None
    edges = np.arange(lo, hi + BIN, BIN)
    h, _ = np.histogram(sel, edges)
    k = np.array([1, 2, 3, 2, 1], float)
    hs = np.convolve(h, k / k.sum(), mode="same")
    pad = np.pad(hs, 15, mode="edge")
    cand = []
    for i in range(1, len(hs) - 1):
        if not (hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] > 0):
            continue
        win = np.r_[pad[i:i + 11], pad[i + 20:i + 31]]       # i-15..i-5, i+5..i+15
        bg = float(np.median(win))
        if hs[i] >= PROMINENCE * bg + 4:
            cand.append((i, hs[i] - bg))
    if not cand:
        return None
    top = max(v for _, v in cand)
    good = [i for i, v in cand if v >= PEAK_FRAC * top]
    i = min(good) if lowest else max(good)
    c = (edges[i] + edges[i + 1]) / 2
    near = sel[np.abs(sel - c) <= 3 * BIN]
    return float(np.median(near)) if len(near) else float(c)


def measure_floor(C: np.ndarray, X: np.ndarray, track_len: np.ndarray | None = None,
                  h_guess: float = 1.4) -> dict:
    """C: 카메라 중심 (촬영 순서, N,3), X: 3D 점 (M,3). z 위 (수평 맞춘 모델).
    돌려줌 {"ok", "floor_z", "ceiling_z", "cam_height", "cam_height_chunks", "spread_rel", "n_floor", "n_points", "reason"}."""
    C, X = np.asarray(C, float), np.asarray(X, float)
    out: dict = {"ok": False, "n_points": int(len(X))}
    if len(C) < 5 or len(X) < 50:
        out["reason"] = "카메라·점이 너무 적음"
        return out
    if track_len is not None:
        X = X[np.asarray(track_len) >= MIN_TRACK]
    idx, dist = _nearest_cam(X[:, :2], C[:, :2])
    keep = dist < MAX_R
    X, idx = X[keep], idx[keep]
    dz = X[:, 2] - C[idx, 2]
    span = 4.0 * max(h_guess, 0.5)
    f = _peak(dz, -span, -0.3 * h_guess, lowest=True)
    if f is None:
        out["reason"] = "카메라 아래에 바닥 점 봉우리가 없음 (바닥이 안 보였거나 무늬가 없음)"
        return out
    n_floor = int((np.abs(dz - f) <= 3 * BIN).sum())
    chunks = []
    order = np.arange(len(C))
    for part in np.array_split(order, min(CHUNKS, max(1, len(C) // 10))):
        m = np.isin(idx, part)
        g = _peak(dz[m], f - 0.25 * h_guess, f + 0.25 * h_guess, lowest=True) if m.sum() >= 40 else None
        if g is not None:
            chunks.append(-g)
    ch = np.array(chunks, float)
    n_parts = min(CHUNKS, max(1, len(C) // 10))
    if n_parts >= 3 and len(ch) < 2:
        out["reason"] = f"바닥 봉우리가 촬영 구간 {n_parts} 묶음 중 {len(ch)} 묶음에서만 보임 (믿기 어려움)"
        return out
    h = -f
    spread = float(1.4826 * np.median(np.abs(ch - np.median(ch))) / h) if len(ch) >= 3 else 0.1
    c = _peak(dz, 0.2 * h_guess, span, lowest=False)
    floor_z = float(np.median(X[np.abs(dz - f) <= 3 * BIN, 2]))
    out.update({"ok": True, "floor_z": floor_z, "cam_height": h, "cam_height_chunks": [round(v, 4) for v in chunks],
                "spread_rel": spread, "n_floor": n_floor,
                "ceiling_z": (floor_z + h + c) if c is not None else None,
                "room_height": (h + c) if c is not None else None})
    return out


def measure_model(model, h_guess: float = 1.4) -> dict:
    """cmodel.Model -> measure_floor (카메라는 이름 순 = 촬영 순)."""
    ims = sorted(model.images.values(), key=lambda im: im.name)
    C = np.array([im.center for im in ims]) if ims else np.zeros((0, 3))
    pts = list(model.points.values())
    X = np.array([p.xyz for p in pts]) if pts else np.zeros((0, 3))
    tl = np.array([len(p.track) for p in pts]) if pts else None
    return measure_floor(C, X, tl, h_guess)


def camera_cue(meas: dict, h_assumed: float, cam_sigma_m: float) -> dict | None:
    """바닥 잰 값 -> 축척 단서 {"k", "rel_sigma", "h_model", "h_assumed"}. k = 도면 좌표 / 실제."""
    if not meas.get("ok") or h_assumed <= 0:
        return None
    k = meas["cam_height"] / h_assumed
    rs = math.sqrt((cam_sigma_m / h_assumed) ** 2 + meas.get("spread_rel", 0.1) ** 2)
    return {"k": k, "rel_sigma": rs, "h_model": meas["cam_height"], "h_assumed": h_assumed}


def combine(prior_rel_sigma: float, cues: list[dict], outlier_sigma: float = OUTLIER_SIGMA) -> dict:
    """도면 축척 사전(log k ~ N(0, σp)) + 단서들(log k_i ~ N(log k, σ_i)) -> {"k", "rel_sigma", "factor", "prior_dropped",
    "used", "message"}. factor = 1/k = 최종 크기에 곱할 값."""
    cues = [c for c in cues if c and K_MIN <= c["k"] <= K_MAX]
    if not cues:
        return {"k": 1.0, "rel_sigma": prior_rel_sigma, "factor": 1.0, "prior_dropped": False, "used": 0,
                "message": "영상에서 크기 단서를 못 찾음 -> 도면 추정 크기 그대로"}
    w = np.array([1 / c["rel_sigma"] ** 2 for c in cues])
    lk = np.array([math.log(c["k"]) for c in cues])
    lc, sc = float((w * lk).sum() / w.sum()), 1 / math.sqrt(w.sum())
    dropped = abs(lc) > outlier_sigma * math.sqrt(sc ** 2 + prior_rel_sigma ** 2)
    if dropped:
        lk_post, s_post = lc, sc
    else:
        wp = 1 / prior_rel_sigma ** 2
        lk_post = (w * lk).sum() / (w.sum() + wp)
        s_post = 1 / math.sqrt(w.sum() + wp)
    k = math.exp(lk_post)
    msg = (f"영상으로 크기 맞춤: 카메라 높이 기준 도면이 실제의 {k:.3f} 배 -> x{1 / k:.3f} (±{s_post * 100:.0f}%)"
           + (" · 도면 추정과 크게 달라 영상 값만 씀" if dropped else ""))
    return {"k": k, "rel_sigma": s_post, "factor": 1 / k, "prior_dropped": bool(dropped), "used": len(cues),
            "k_cues": math.exp(lc), "message": msg}


def plan_for_section(plan, colmap_dir):
    """register 가 도면 크기 추정으로 바닥을 옮긴 구간(register.json scale_cue.applied)이면 plan 의 높이(천장·문, 실제 m 짐작)를
    도면 좌표로: 바닥 위 높이 x k (k = 카메라 높이 단서). xy 는 그대로. 돌려줌 (plan, k 또는 None). 원본 plan.json 은 안 바꿈.
    walls·snap·cleanup·fill 이 씀 (천장 면을 실제 모델 천장 근처에 두려고. 안 그러면 k=1.3 이면 천장이 0.8 m 낮게 놓임)."""
    import copy
    from pathlib import Path

    from .. import schemas
    f = Path(colmap_dir) / "register.json"
    try:
        sc = (schemas.read_json(f).get("scale_cue") or {}) if f.exists() else {}
    except Exception:  # noqa: BLE001
        return plan, None
    cue = sc.get("cue") or {}
    if not sc.get("applied") or not cue.get("k"):
        return plan, None
    k = float(cue["k"])
    p2 = copy.deepcopy(plan)
    for r in p2.rooms:
        if r.ceiling_z is not None:
            r.ceiling_z = r.floor_z + (r.ceiling_z - r.floor_z) * k
    for d in p2.doors:
        d.height = d.height * k
    return p2, k
