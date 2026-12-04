"""VR 시점 비침 (12-04 N1, docs/REVIEW_LINGBOT_FABLE.md 2-2). 서서 둘러보는 VR 사용자 눈으로 면(벽·바닥·천장)이 비치는지.

예전 지표(repair.novel_seethrough)의 두 문제를 고침:
1. 덮임 구간: 면 앞 6 cm ~ 뒤 50 cm 불투명도를 다 더해서, 벽이 30 cm 뒤 안개로 그려져도(바닥은 바닥 아래 거울상) '덮임'.
   VR 은 두 눈·움직임이 있어 깊이가 틀린 안개는 비쳐 보임. -> 면 ±band (기본 4 cm) 안 불투명도만 '막힘(면 위)'.
   band 밖 면 뒤(band ~ behind)가 가려 주는 것은 따로 '뒤쪽 안개가 가림' (바닥은 '바닥 아래 거울상') 으로 셈.
2. 시점: 학습 카메라를 조금 흔든 것뿐이라 벽 정면·바닥 수직 아래를 안 봄. -> 동선 둘레 격자의 눈높이(1.6·1.2 m)에서
   벽 정면(수평·조금 아래), 바닥 수직 아래·비스듬히, 천장 위, 수평 8방향.

공개 API
  vr_views(planes, cams, rotations=None, ...)      -> 시점 dict (repair.novel_views 와 같은 꼴 + "kind", "eye_h", "point")
  vr_seethrough(ply, planes, views, ...)           -> 면별·종류별 '비침 %' (덮임 < 0.5 / < 0.9), 뒤쪽 안개 %, 예전 구간 %, 최악 면
  band_mask(ply, planes, band)                      -> 면 ±band 안 스플랫 (그림 '면 위만')

정한 것
- 눈 자리: 카메라 중심들의 수평 범위를 grid(1 m) 격자로, 가장 가까운 카메라에서 수평 near_path(1.5 m) 안인 점.
  눈 = 그 자리 바닥 + eye_h x 위쪽. 바닥 = 그 점을 덮는 맞춘 바닥 면 (없으면 가장 가까운 바닥 면, 바닥 면이 아예 없으면
  카메라 높이 중앙값 - cam_height(1.4)). 위쪽 = repair._up_vector (바닥 법선).
  버림: 면(문 구멍 제외) wall_margin(0.3 m) 안, 가장 가까운 카메라 -> 눈 선분이 면을 지남(방 밖·벽 너머), 천장 위.
  max_points 개가 넘으면 고르게 무작위로 줄임 (CPU 시간).
- 방향 (눈마다): 벽 정면 = 눈에서 수평 max_wall_dist(6 m) 안이고 발(눈을 면에 내린 점)이 면 안인 벽마다 -n 수평, 숙임 0·-25도.
  바닥: 수직 아래 1 + 숙임 -50도 4방향. 천장(맞춘 천장 면이 있으면): 수직 위 1. 둘레: 숙임 -15도 8방향.
- 화각: hfov x vfov = 90 x 90 도 (VR 헤드셋 근처).
- 잴 칸: repair.novel_seethrough_cells 와 같음 (cell 20 cm, 면마다 최대 max_cells 칸 무작위, 칸마다 그 칸을 보는 시점 중
  rays_per_cell 개 무작위). 면 가장자리·문 구멍 edge(10 cm) 안 칸은 뺌 (옆 면 스플랫이 가리는 모서리 = 예전 지표에서 늘 '비침'
  으로 나온 곳. RESULTS.md 의 B 0.86% 대부분).
- 면 맞춤 오차 (합성 B: 면별 중앙값 -5~+1 cm, 스플랫 퍼짐 ±5~10 cm): band 중심을 면 ±1.5 recenter 안 (가장자리 0.2 m 밖)
  스플랫의 불투명도 가중 중앙값으로 옮김 (±recenter(10 cm) 까지, 면별 offset_m 기록). 30 cm 뒤 안개로 그린 벽은 이 범위 밖이라 옮겨지지 않음.
- 광선 하나 = 세 구간 덮임 (repair._ray_cov_rays windows): 면 위 (중심 ±band(5 cm)), 뒤 (band ~ behind), 예전 (앞 6 cm ~ 뒤 50 cm).
  덮임 c = 1 - Π(1 - α). 문턱 thr (0.5, 0.9) 마다: 비침 = c_면위 < thr. 그중 1-(1-c_면위)(1-c_뒤) >= thr 이면 '뒤쪽 안개가 가림'.
  칸마다 광선 비율 -> 면은 칸 평균, 종류별은 본 넓이 가중. 최악 면 = 광선 min_rays_worst(30) 이상인 면 중 가장 높은 %.
"""
from __future__ import annotations

import time

import numpy as np

from ..plyio import GaussianPly
from .planes import Plane
from .repair import _blocked, _Grid, _ray_cov_rays, _rng, _seen, _up_vector

EYE_HEIGHTS = (1.6, 1.2)
VR_GRID = 1.0
VR_NEAR_PATH = 1.5
VR_WALL_MARGIN = 0.3
VR_MAX_POINTS = 40
VR_HFOV = 90.0
VR_VFOV = 90.0
VR_BAND = 0.05
VR_RECENTER = 0.10        # 면 위치 맞춤 오차: 면 ±이 거리 안 스플랫 불투명도 가중 중앙값으로 band 중심을 옮김 (이만큼까지)
VR_BEHIND = 0.5
OLD_FRONT = 0.06            # 예전 구간 (repair.novel_seethrough 기본) 비교용
OLD_BEHIND = 0.5
VR_EDGE = 0.10
THRESHOLDS = (0.5, 0.9)
CAM_HEIGHT = 1.4            # 바닥 면이 없을 때 카메라 높이 가정 (path.json 기본과 같음)

FOG_LABEL = {"wall": "뒤쪽 안개가 가림", "ceiling": "뒤쪽 안개가 가림", "floor": "바닥 아래 거울상이 가림"}


def _horizontal_basis(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = a - (a @ up) * up
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(up, e1)


def _floor_at(points: np.ndarray, floors: list[Plane], up: np.ndarray, fallback: float) -> np.ndarray:
    """points (N,3) 마다 위쪽(up) 방향 바닥 높이 (up·x). 덮는 바닥 면 > 가장 가까운 바닥 면 > fallback."""
    h = np.full(len(points), np.nan)
    best = np.full(len(points), np.inf)
    for f in floors:
        den = float(f.n @ up)
        if abs(den) < 0.5:
            continue
        t = (f.d - points @ f.n) / den                       # points + t up 가 면 위
        X = points + t[:, None] * up
        inside = f.contains_uv(f.uv(X), 0.0)
        uv = f.uv(X)
        du = np.maximum(0, np.maximum(-uv[:, 0], uv[:, 0] - f.size[0]))
        dv = np.maximum(0, np.maximum(-uv[:, 1], uv[:, 1] - f.size[1]))
        dist = np.where(inside, 0.0, np.hypot(du, dv) + 1e-3)
        m = dist < best
        h[m] = (X @ up)[m]
        best[m] = dist[m]
    h[np.isnan(h)] = fallback
    return h


def _dir(head: np.ndarray, pitch_deg: float, up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """수평 방향 head 에서 pitch 만큼 숙인/든 시선 -> (fwd, right, up). 수직(±90도)에서도 right 가 정해짐."""
    p = np.radians(pitch_deg)
    fwd = np.cos(p) * head + np.sin(p) * up
    right = np.cross(head, up)
    right /= np.linalg.norm(right)
    return fwd / np.linalg.norm(fwd), right, np.cross(right, fwd)


def vr_views(planes: list[Plane], cams, rotations=None, *, heights=EYE_HEIGHTS, grid: float = VR_GRID,
             near_path: float = VR_NEAR_PATH, wall_margin: float = VR_WALL_MARGIN, max_points: int | None = VR_MAX_POINTS,
             max_wall_dist: float = 6.0, ring: int = 8, cam_height: float = CAM_HEIGHT, rng=0) -> dict:
    """VR 사용자 눈 시점. cams (M,3) 학습 카메라 중심 (동선), rotations (M,3,3) COLMAP R (위쪽을 바닥 면 없을 때 정함).
    돌려줌 {"pos", "fwd", "right", "up" (K,3), "kind" (K,) 'wall'|'floor'|'ceiling'|'ring', "eye_h" (K,), "point" (K,) 눈 자리 번호,
            "points" (P,3) 눈 자리, "n_grid" 버리기 전 격자 수, "culled" {이유: 수}}."""
    rng = _rng(rng)
    planes = list(planes)
    C = np.asarray(cams, float).reshape(-1, 3)
    out = {k: np.zeros((0, 3)) for k in ("pos", "fwd", "right", "up")}
    out.update(kind=np.zeros(0, "<U7"), eye_h=np.zeros(0), point=np.zeros(0, np.int64), points=np.zeros((0, 3)),
               n_grid=0, culled={})
    if len(C) == 0:
        return out
    up = _up_vector(planes, None if rotations is None else np.asarray(rotations, float).reshape(-1, 3, 3))
    e1, e2 = _horizontal_basis(up)
    a, b = C @ e1, C @ e2
    ga = np.arange(a.min() - near_path, a.max() + near_path + 1e-9, grid)
    gb = np.arange(b.min() - near_path, b.max() + near_path + 1e-9, grid)
    A, B = [m.ravel() for m in np.meshgrid(ga, gb)]
    from scipy.spatial import cKDTree
    dist, near = cKDTree(np.stack([a, b], 1)).query(np.stack([A, B], 1))
    keep = dist < near_path
    out["n_grid"] = int(keep.sum())
    A, B, near = A[keep], B[keep], near[keep]
    hc = float(np.median(C @ up))
    base = A[:, None] * e1 + B[:, None] * e2
    floors = [p for p in planes if p.kind == "floor"]
    ceilings = [p for p in planes if p.kind == "ceiling"]
    fz = _floor_at(base + hc * up, floors, up, hc - cam_height)
    culled = {"면 가까움": 0, "벽 너머·방 밖": 0}
    P_all, H_all = [], []
    for h in heights:
        E = base + (fz + h)[:, None] * up
        ok = np.ones(len(E), bool)
        if planes:
            near_face = np.zeros(len(E), bool)
            for p in planes:
                sd = p.signed_dist(E)
                m = np.abs(sd) < wall_margin
                if m.any():
                    idx = np.flatnonzero(m)
                    near_face[idx[p.contains_uv(p.uv(E[idx]))]] = True
            crossed = _blocked(planes, C[near], E, 0.0) & ~near_face
            culled["면 가까움"] += int(near_face.sum())
            culled["벽 너머·방 밖"] += int(crossed.sum())
            ok = ~near_face & ~crossed
        P_all.append(E[ok])
        H_all.append(np.full(int(ok.sum()), float(h)))
    P = np.concatenate(P_all) if P_all else np.zeros((0, 3))
    H = np.concatenate(H_all) if H_all else np.zeros(0)
    if max_points is not None and len(P) > max_points:
        sel = np.sort(rng.choice(len(P), max_points, replace=False))
        culled["줄임"] = int(len(P) - max_points)
        P, H = P[sel], H[sel]
    out["culled"] = culled
    out["points"] = P
    rows = []                                                # (점 번호, kind, head, pitch)
    walls = [p for p in planes if p.kind == "wall"]
    for i, E in enumerate(P):
        for w in walls:
            sd = float(w.signed_dist(E[None])[0])
            nh = w.n - (w.n @ up) * up
            if not (wall_margin * 0.5 < sd < max_wall_dist) or np.linalg.norm(nh) < 0.5:
                continue
            foot = E - sd * w.n
            if not w.contains_uv(w.uv(foot[None]), 0.0)[0]:
                continue
            if _blocked([q for q in planes if q is not w], E[None], foot[None] + 0.05 * w.n, 0.0)[0]:
                continue
            head = -nh / np.linalg.norm(nh)
            rows += [(i, "wall", head, 0.0), (i, "wall", head, -25.0)]
        rows.append((i, "floor", e1, -90.0))
        for k in range(4):
            t = 2 * np.pi * k / 4
            rows.append((i, "floor", np.cos(t) * e1 + np.sin(t) * e2, -50.0))
        if ceilings:
            rows.append((i, "ceiling", e1, 90.0))
        for k in range(ring):
            t = 2 * np.pi * (k + 0.5) / ring
            rows.append((i, "ring", np.cos(t) * e1 + np.sin(t) * e2, -15.0))
    if not rows:
        return out
    F, R, U = zip(*[_dir(hd, pt, up) for _, _, hd, pt in rows])
    idx = np.array([r[0] for r in rows], np.int64)
    out.update(pos=P[idx], fwd=np.array(F), right=np.array(R), up=np.array(U),
               kind=np.array([r[1] for r in rows]), eye_h=H[idx], point=idx)
    return out


def _in_fov_chunked(views: dict, k: np.ndarray, T: np.ndarray, hfov: float, vfov: float, chunk: int = 512) -> np.ndarray:
    out = np.zeros((len(T), len(k)), bool)
    th, tv = np.tan(np.radians(hfov / 2)), np.tan(np.radians(vfov / 2))
    pos, fw, rt, uv = views["pos"][k], views["fwd"][k], views["right"][k], views["up"][k]
    for s in range(0, len(T), chunk):
        D = T[s:s + chunk, None, :] - pos[None]
        z = np.einsum("nkc,kc->nk", D, fw)
        x = np.einsum("nkc,kc->nk", D, rt)
        y = np.einsum("nkc,kc->nk", D, uv)
        out[s:s + chunk] = (z > 0.05) & (np.abs(x) < th * z) & (np.abs(y) < tv * z)
    return out


def _edge_ok(pl: Plane, u: np.ndarray, v: np.ndarray, edge: float) -> np.ndarray:
    """칸 중심이 면 가장자리·문 구멍에서 edge 넘게 안쪽인지."""
    if edge <= 0:
        return np.ones(len(u), bool)
    ok = pl.contains_uv(np.stack([u, v], 1), 0.0)
    for du, dv in ((edge, 0), (-edge, 0), (0, edge), (0, -edge)):
        ok &= pl.contains_uv(np.stack([u + du, v + dv], 1), 0.0)
    return ok


def vr_seethrough_cells(ply: GaussianPly, planes: list[Plane], j: int, views: dict, *, cell: float = 0.2,
                        max_cells: int | None = 600, rays_per_cell: int = 3, band: float = VR_BAND,
                        behind: float = VR_BEHIND, max_view_dist: float = 8.0, max_view_deg: float = 80.0,
                        hfov: float = VR_HFOV, vfov: float = VR_VFOV, edge: float = VR_EDGE,
                        recenter: float = VR_RECENTER, rng=0) -> dict:
    """면 planes[j] 의 칸별 광선 덮임 (면 위 / 뒤 / 예전 구간).
    돌려줌 {"n_seen", "iv", "iu", "cov" (잰 칸, rays, 3) [면 위, 뒤, 예전] (nan = 광선 없음), "view" (잰 칸, rays) 시점 번호,
            "offset" band 중심을 옮긴 거리 (m, + = 방 안쪽)}."""
    rng = _rng(rng)
    pl = planes[j]
    gr = _Grid(pl, cell)
    res = {"n_seen": 0, "offset": 0.0, "iv": np.zeros(0, np.int64), "iu": np.zeros(0, np.int64),
           "cov": np.zeros((0, rays_per_cell, 3)), "view": np.zeros((0, rays_per_cell), np.int64)}
    pos = np.asarray(views.get("pos", np.zeros((0, 3))), float).reshape(-1, 3)
    if not gr.inside.any() or len(pos) == 0:
        return res
    cv_, cu_ = np.nonzero(gr.inside)
    uc, vc = (cu_ + 0.5) * cell, (cv_ + 0.5) * cell
    m_edge = _edge_ok(pl, uc, vc, edge)
    cv_, cu_, uc, vc = cv_[m_edge], cu_[m_edge], uc[m_edge], vc[m_edge]
    if len(cv_) == 0:
        return res
    T = pl.point(uc, vc)
    front = np.flatnonzero(pos @ pl.n - pl.d > 0.05)
    if len(front) == 0:
        return res
    _, vmat, vcams = _seen(pl, j, planes, T, pos, max_dist=max_view_dist, max_deg=max_view_deg, cell=cell,
                           max_cams=len(pos) + 1, return_matrix=True)
    vmat &= _in_fov_chunked(views, front, T, hfov, vfov)
    vis = vmat.any(1)
    res["n_seen"] = int(vis.sum())
    sel = np.flatnonzero(vis)
    if max_cells is not None and len(sel) > max_cells:
        sel = np.sort(rng.choice(sel, max_cells, replace=False))
    if len(sel) == 0:
        return res
    vm = vmat[sel]
    pick = np.zeros_like(vm)
    for i in range(len(sel)):
        ks = np.flatnonzero(vm[i])
        if len(ks) > rays_per_cell:
            ks = rng.choice(ks, rays_per_cell, replace=False)
        pick[i, ks] = True
    xyz = ply.xyz
    reach = max(behind, OLD_BEHIND)
    sd_all = xyz @ pl.n - pl.d
    g = np.flatnonzero((sd_all > -(reach + 0.3)) & (sd_all < OLD_FRONT + 0.3)
                       & pl.contains_uv(pl.uv(xyz), 3.0 * reach))
    off = 0.0
    if recenter > 0 and len(g):          # 면 안쪽(가장자리 0.2 m 밖) 스플랫만: 옆 면(모서리) 스플랫이 중심을 끌지 않게
        uvg = pl.uv(xyz[g])
        inner = _edge_ok(pl, uvg[:, 0], uvg[:, 1], 0.2)
        off = _offset(sd_all[g][inner], ply.opacity()[g][inner], recenter)
    res["offset"] = round(off, 4)
    # 예전 구간은 맞춘 면 그대로 (예전 지표와 같게), 면 위·뒤는 옮긴 중심 기준. 부호 거리 sd 에서 front = 앞으로 +, behind = 뒤로 +
    wins = [(band + off, band - off), (-(band - off), behind - off), (OLD_FRONT, OLD_BEHIND)]
    rt, rc, cov = _ray_cov_rays(ply.data, g, pl, T[sel], pick, vcams, behind=reach + abs(off), front=OLD_FRONT + abs(off),
                                n_cams=rays_per_cell, windows=wins)
    Cv = np.full((len(sel), rays_per_cell, 3), np.nan)
    Wv = np.full((len(sel), rays_per_cell), -1, np.int64)
    if len(rt):
        order = np.argsort(rt, kind="stable")
        rts = rt[order]
        first = np.searchsorted(rts, rts, side="left")
        slot = np.arange(len(rts)) - first
        Cv[rts, slot] = cov[order]
        Wv[rts, slot] = front[rc[order]]
    res.update(iv=cv_[sel], iu=cu_[sel], cov=Cv, view=Wv)
    return res


def _offset(sd: np.ndarray, op: np.ndarray, lim: float) -> float:
    """면 ±1.5 lim 안 스플랫의 불투명도 가중 중앙값 (면 맞춤 오차), ±lim 로 자름. 스플랫이 적으면 0."""
    m = np.abs(sd) < 1.5 * lim
    if m.sum() < 50:
        return 0.0
    s, w = sd[m], op[m]
    o = np.argsort(s)
    cw = np.cumsum(w[o])
    med = float(s[o][np.searchsorted(cw, 0.5 * cw[-1])])
    return float(np.clip(med, -lim, lim))


def _key(thr: float) -> str:
    return f"{thr:g}".replace("0.", "")          # 0.5 -> "5", 0.9 -> "9"


def vr_seethrough(ply: GaussianPly, planes: list[Plane], views: dict, *, cell: float = 0.2,
                  max_cells: int | None = 600, rays_per_cell: int = 3, band: float = VR_BAND, behind: float = VR_BEHIND,
                  thresholds=THRESHOLDS, max_view_dist: float = 8.0, max_view_deg: float = 80.0, hfov: float = VR_HFOV,
                  vfov: float = VR_VFOV, edge: float = VR_EDGE, recenter: float = VR_RECENTER, min_rays_worst: int = 30,
                  rng=0, per_view: bool = False) -> dict:
    """'VR 시점 비침 %'. 면마다 {"kind", "seen_m2", "rays", "pct_<t>" (면 위 덮임 < t 비율 %), "fog_<t>" (그중 뒤쪽이 가려
    결국 덮임 >= t 인 비율 %), "old_<t>" (같은 광선을 예전 구간으로 잰 비율 %)}, t = 5 (0.5), 9 (0.9).
    종류별 "walls_pct_5" ... "all_pct_9", "walls_fog_5" ..., "walls_old_5" ... (본 넓이 가중),
    "worst": {kind: {"id", "pct_5", "pct_9"}} (광선 min_rays_worst 이상인 면 중 pct_9 가 가장 높은 면).
    per_view=True 면 "per_view": {"rays", "bad_5", "bad_9"} (시점별 광선 수, 면 위 덮임 < t 수; 그림 고르기용)."""
    t0 = time.time()
    rng = _rng(rng)
    ths = tuple(float(t) for t in thresholds)
    K = int(len(views.get("pos", [])))
    v_rays = np.zeros(K, np.int64)
    v_bad = {t: np.zeros(K, np.int64) for t in ths}
    faces: dict = {}
    a = cell * cell
    for j, pl in enumerate(planes):
        r = vr_seethrough_cells(ply, planes, j, views, cell=cell, max_cells=max_cells, rays_per_cell=rays_per_cell,
                                band=band, behind=behind, max_view_dist=max_view_dist, max_view_deg=max_view_deg,
                                hfov=hfov, vfov=vfov, edge=edge, recenter=recenter, rng=rng)
        cov = r["cov"]
        ok = np.isfinite(cov[..., 0])
        f = {"kind": pl.kind, "seen_m2": round(r["n_seen"] * a, 3), "rays": int(ok.sum()), "offset_m": r["offset"]}
        if K and ok.any():
            np.add.at(v_rays, r["view"][ok], 1)
        m = ok.sum(1) > 0
        for t in ths:
            k = _key(t)
            f[f"pct_{k}"] = f[f"fog_{k}"] = f[f"old_{k}"] = None
            if not m.any():
                continue
            cb, ck, co = cov[..., 0], cov[..., 1], cov[..., 2]
            comb = 1 - (1 - cb) * (1 - ck)
            see = ok & (cb < t)
            fog = see & (comb >= t)
            old = ok & (co < t)
            if K:
                np.add.at(v_bad[t], r["view"][see], 1)
            n = ok.sum(1)[m]
            f[f"pct_{k}"] = round(100.0 * float((see.sum(1)[m] / n).mean()), 2)
            f[f"fog_{k}"] = round(100.0 * float((fog.sum(1)[m] / n).mean()), 2)
            f[f"old_{k}"] = round(100.0 * float((old.sum(1)[m] / n).mean()), 2)
        faces[pl.id] = f

    def wavg(kind, key):
        fs = [f for f in faces.values() if (kind is None or f["kind"] == kind) and f.get(key) is not None]
        sm = sum(f["seen_m2"] for f in fs)
        return round(sum(f["seen_m2"] * f[key] for f in fs) / sm, 2) if sm > 0 else None
    out = {"faces": faces, "views": K, "cell": cell, "band": band, "behind": behind, "edge": edge, "recenter": recenter,
           "thresholds": list(ths), "rays_per_cell": rays_per_cell, "max_cells": max_cells,
           "old_window": [OLD_FRONT, OLD_BEHIND]}
    hi = _key(max(ths))
    for name, kind in (("walls", "wall"), ("floor", "floor"), ("ceiling", "ceiling"), ("all", None)):
        for t in ths:
            k = _key(t)
            for part in ("pct", "fog", "old"):
                out[f"{name}_{part}_{k}"] = wavg(kind, f"{part}_{k}")
    worst = {}
    for kind in ("wall", "floor", "ceiling"):
        fs = [(pid, f) for pid, f in faces.items() if f["kind"] == kind and f["rays"] >= min_rays_worst
              and f.get(f"pct_{hi}") is not None]
        if fs:
            pid, f = max(fs, key=lambda x: (x[1][f"pct_{hi}"], x[1][f"pct_{_key(min(ths))}"] or 0))
            worst[kind] = {"id": pid, **{f"pct_{_key(t)}": f[f"pct_{_key(t)}"] for t in ths}, "rays": f["rays"]}
    out["worst"] = worst
    if per_view:
        out["per_view"] = {"rays": v_rays.tolist(), **{f"bad_{_key(t)}": v_bad[t].tolist() for t in ths}}
    out["seconds"] = round(time.time() - t0, 2)
    return out


def band_mask(ply: GaussianPly, planes: list[Plane], band: float = VR_BAND, margin: float = 0.1) -> np.ndarray:
    """면 ±band 안이고 면 범위(+margin) 안인 스플랫 (그림 '면 위만': 분홍 = 면 위 덮임이 모자람)."""
    P = ply.xyz
    keep = np.zeros(len(P), bool)
    for p in planes:
        m = np.abs(p.signed_dist(P)) < band
        if m.any():
            idx = np.flatnonzero(m)
            keep[idx[p.contains_uv(p.uv(P[idx]), margin)]] = True
    return keep


def summary_text(vr: dict) -> list[str]:
    """measure.py·로그용 몇 줄."""
    f = lambda v: "-" if v is None else f"{v:.1f}%"  # noqa: E731
    ks = [_key(t) for t in vr["thresholds"]]
    lines = []
    for name, label in (("walls", "벽"), ("floor", "바닥"), ("ceiling", "천장"), ("all", "전체")):
        if vr.get(f"{name}_pct_{ks[0]}") is None:
            continue
        fl = FOG_LABEL["floor" if name == "floor" else "wall"]
        parts = [f"덮임<{t:g} {f(vr[f'{name}_pct_{k}'])} (그중 {fl} {f(vr[f'{name}_fog_{k}'])}, "
                 f"예전 구간 {f(vr[f'{name}_old_{k}'])})" for t, k in zip(vr["thresholds"], ks)]
        lines.append(f"  {label}: " + " · ".join(parts))
    for kind, w in (vr.get("worst") or {}).items():
        lines.append(f"  최악 {kind}: {w['id']} " + " / ".join(f"<{t:g} {f(w[f'pct_{k}'])}"
                                                               for t, k in zip(vr["thresholds"], ks)))
    return lines
