"""동선 고정(route-anchored) 정합: 그린 동선을 강한 자세 정보로 써서 incremental SfM 없이 자세를 정함 (실험용).
결과·비교: experiments/anchored/RESULTS.md. COLMAP 명령 순서는 stages/register.py (register.mode: anchored).

흐름:
  1) route_headings: 동선 위치(priors.json)의 진행 방향 -> 사진별 요(yaw) 초기값. 멈춤(속도 ~0)·급회전은 표시(flag),
     표시된 사진은 동선 요 제약을 안 씀 (회전은 상대 회전으로만)
  2) select_pairs: 앞뒤 seq_window 장 + 동선 거리 max_dist_m 안이고 요 차이 max_yaw_deg 안인 짝만
     -> pairs.txt -> COLMAP matches_importer (기하 검증은 COLMAP 그대로). 요는 앞뒤 짝만으로 구한 회전(graph_yaw)
  3) solve_graph (점 없음): 검증된 짝의 inlier 로 상대 자세 (essential / 순수 회전은 방향 벡터 Procrustes)
     -> solve_rotations (상대 회전 + 롤 0(짐벌) + 약한 동선 요, 잔차 큰 먼 짝 빼기)
     -> translation_averaging (이동 방향 + 동선 위치). scale_ratios(점 깊이로 기선 비)는 v4 에서 축척이 줄어 기본 안 씀
  4) initial_model (점 없는 cameras/images) -> point_triangulator (자세 고정) -> weak_images 빼기 -> 마무리
     (pose_prior_mapper --input_path, 또는 bundle_adjuster 반복 / 창 BA(windows, merge_windows) + image_registrator)
초점거리: 영상 프레임에 EXIF 가 없어 feature_extractor 의 초기값(1.2 x 긴 변)이 틀림 -> estimate_focal 로
F 행렬들에서 추정 (K^T F K 의 두 특이값이 같아지는 f, 1차원 탐색). config 로 직접 줄 수도 있음.

numpy + OpenCV + sqlite. 큰 희소 최소제곱은 scipy.sparse 가 있으면 씀 (없으면 numpy 밀집, 사진 수가 많으면 느림).
"""
from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import model as cmodel
from .pair_verify import MAX_ID, pair_id, rot2qvec


# ---------------------------------------------------------------- 1) 동선 -> 초기 자세
def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def route_headings(P: np.ndarray, t: np.ndarray, window_s: float = 1.0, stop_speed: float = 0.15,
                   turn_deg_s: float = 45.0, dilate_s: float = 0.5) -> dict:
    """동선 위치 P (N,3), 시간 t (N,) -> {"yaw": (N,) rad, "speed": (N,) m/s, "flag": (N,) bool, "reason": [str]}.
    진행 방향 = t±window_s 사이 위치 차. 속도 stop_speed 미만(멈춤/제자리 회전) 또는 요 변화가 turn_deg_s 넘는 곳은 flag
    (앞뒤 dilate_s 초까지 넓힘). 멈춘 곳의 요는 앞뒤 움직인 곳에서 이어받음."""
    P, t = np.asarray(P, float), np.asarray(t, float)
    n = len(P)
    if n == 0:
        return {"yaw": np.zeros(0), "speed": np.zeros(0), "flag": np.zeros(0, bool), "reason": []}
    lo = np.searchsorted(t, t - window_s, "left")
    hi = np.clip(np.searchsorted(t, t + window_s, "right") - 1, 0, n - 1)
    d = P[hi, :2] - P[lo, :2]
    dt = np.maximum(t[hi] - t[lo], 1e-6)
    speed = np.linalg.norm(d, axis=1) / dt
    yaw = np.arctan2(d[:, 1], d[:, 0])
    moving = speed >= stop_speed
    if moving.any():
        idx = np.flatnonzero(moving)
        for i in np.flatnonzero(~moving):                 # 가장 가까운 움직인 사진의 요
            yaw[i] = yaw[idx[np.argmin(np.abs(idx - i))]]
    rate = np.zeros(n)
    if n > 1:
        dy = _wrap(np.diff(yaw)) / np.maximum(np.diff(t), 1e-6)
        rate[1:] = np.abs(dy)
        rate[:-1] = np.maximum(rate[:-1], np.abs(dy))
    turn = rate > math.radians(turn_deg_s)
    raw = ~moving | turn
    flag = raw.copy()
    for i in np.flatnonzero(raw):
        flag |= np.abs(t - t[i]) <= dilate_s
    reason = ["stop" if not moving[i] else "turn" if turn[i] else ("near" if flag[i] else "") for i in range(n)]
    return {"yaw": yaw, "speed": speed, "flag": flag, "reason": reason}


def yaw_pitch_to_R(yaw: float, pitch: float = 0.0) -> np.ndarray:
    """요·피치(롤 0) -> R world_from_cam (COLMAP 카메라: x 오른쪽, y 아래, z 앞). 월드 z 가 위."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    z = np.array([cy * cp, sy * cp, sp])
    x = np.array([sy, -cy, 0.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def R_yaw(R_wc: np.ndarray) -> float:
    f = R_wc[:, 2]
    if math.hypot(f[0], f[1]) < 1e-6:                       # 똑바로 위/아래: 오른쪽 축으로
        x = R_wc[:, 0]
        return math.atan2(-x[0], x[1])
    return math.atan2(f[1], f[0])


# ---------------------------------------------------------------- 2) 짝 고르기
def select_pairs(P: np.ndarray, yaw: np.ndarray, seq_window: int = 10, max_dist_m: float = 4.0,
                 max_yaw_deg: float = 60.0, max_per_image: int = 30) -> list[tuple[int, int]]:
    """사진 순서(=시간) 번호 쌍 (i<j). 앞뒤 seq_window 장은 모두 + 그 밖은 수평 거리 max_dist_m 안,
    요 차이 max_yaw_deg 안인 짝을 사진마다 가까운 순 max_per_image 개까지 (양쪽 중 한쪽이라도 고르면 넣음)."""
    P = np.asarray(P, float)
    n = len(P)
    out = set()
    for i in range(n):
        for j in range(i + 1, min(n, i + seq_window + 1)):
            out.add((i, j))
    if n < 2 or max_per_image <= 0 or max_dist_m <= 0:
        return sorted(out)
    yaw = np.asarray(yaw, float)
    ct = math.cos(math.radians(max_yaw_deg))
    for i in range(n):
        d = np.linalg.norm(P[:, :2] - P[i, :2], axis=1)
        ok = (d <= max_dist_m) & (np.cos(yaw - yaw[i]) >= ct) & (np.abs(np.arange(n) - i) > seq_window)
        cand = np.flatnonzero(ok)
        for j in cand[np.argsort(d[cand], kind="stable")][:max_per_image]:
            out.add((min(i, j), max(i, j)))
    return sorted(out)


def write_pairs_file(path: Path, names: list[str], pairs: list[tuple[int, int]]) -> int:
    """COLMAP matches_importer --match_type pairs 형식: 줄마다 '이름1 이름2'."""
    Path(path).write_text("".join(f"{names[i]} {names[j]}\n" for i, j in pairs), encoding="utf-8")
    return len(pairs)


# ---------------------------------------------------------------- DB 읽기
@dataclass
class DbData:
    names: dict[int, str]                       # image_id -> 이름
    camera: tuple                               # (camera_id, model, width, height, params)
    image_camera: dict[int, int]
    keypoints: dict[int, np.ndarray]
    geoms: dict[tuple[int, int], dict] = field(default_factory=dict)    # (id1<id2) -> {"m": (k,2), "config", "F"}


def read_db(db: Path, min_inliers: int = 15, exclude: set | None = None) -> DbData:
    """exclude: 빼고 읽을 짝 (이름 쌍 집합, 순서 상관없음. anchored 의 반대 방향 짝은 자세 그래프에 안 씀)."""
    with closing(sqlite3.connect(str(db))) as c:
        names = dict(c.execute("SELECT image_id, name FROM images"))
        imcam = dict(c.execute("SELECT image_id, camera_id FROM images"))
        cams = c.execute("SELECT camera_id, model, width, height, params FROM cameras").fetchall()
        kp = {i: np.frombuffer(b, np.float32).reshape(r, cc)[:, :2].astype(np.float64)
              for i, r, cc, b in c.execute("SELECT image_id, rows, cols, data FROM keypoints") if r}
        rows = c.execute("SELECT pair_id, rows, data, config, F FROM two_view_geometries WHERE rows >= ?",
                         (min_inliers,)).fetchall()
    cid, model, w, h, pb = cams[0]
    cam = (cid, model, w, h, np.frombuffer(pb, np.float64).copy())
    geoms = {}
    ex = {frozenset(p) for p in (exclude or ())}
    for pid, r, blob, cfg, F in rows:
        i2 = pid % MAX_ID
        i1 = (pid - i2) // MAX_ID
        if ex and frozenset((names.get(i1), names.get(i2))) in ex:
            continue
        geoms[(i1, i2)] = {"m": np.frombuffer(blob, np.uint32).reshape(r, 2), "config": cfg,
                           "F": None if F is None or len(F) != 72 else np.frombuffer(F, np.float64).reshape(3, 3)}
    return DbData(names, cam, imcam, kp, geoms)


# ---------------------------------------------------------------- 초점거리
def estimate_focal(Fs: list[np.ndarray], width: int, height: int, lo: float = 0.3, hi: float = 3.0,
                   steps: int = 200) -> tuple[float | None, dict]:
    """F 행렬들 -> 초점거리(px). 주점 = 화면 가운데. f 마다 E = K^T F K 의 특이값 s1>=s2 로 (s1-s2)/(s1+s2) 의
    중앙값을 구해 가장 작은 f (로그 격자, lo..hi x 긴 변) + 주변 3점 포물선 보정."""
    Fs = [F for F in Fs if F is not None and np.all(np.isfinite(F))]
    if len(Fs) < 5:
        return None, {"n": len(Fs)}
    L = max(width, height)
    fs = L * np.exp(np.linspace(math.log(lo), math.log(hi), steps))
    cx, cy = width / 2.0, height / 2.0
    Fa = np.stack(Fs)
    cost = []
    for f in fs:
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        E = np.einsum("ji,njk,kl->nil", K, Fa, K)
        s = np.linalg.svd(E, compute_uv=False)
        cost.append(float(np.median((s[:, 0] - s[:, 1]) / np.maximum(s[:, 0] + s[:, 1], 1e-12))))
    cost = np.array(cost)
    k = int(np.argmin(cost))
    f = fs[k]
    if 0 < k < steps - 1:
        a, b, c = cost[k - 1], cost[k], cost[k + 1]
        den = a - 2 * b + c
        if den > 0:
            u = 0.5 * (a - c) / den
            f = float(math.exp(math.log(fs[k]) + u * (math.log(fs[1]) - math.log(fs[0]))))
    edge = k in (0, steps - 1)
    return (None if edge else float(f)), {"n": len(Fs), "cost": float(cost[k]), "at_edge": edge, "f_grid": float(fs[k])}


# ---------------------------------------------------------------- 3) 상대 자세
@dataclass
class RelPose:
    i: int                  # 순서 번호 (collect_relposes 는 i < j 로 맞춤)
    j: int
    R: np.ndarray           # cam_j_from_cam_i
    d: np.ndarray | None    # cam_i 좌표의 cam_j 중심 방향 (단위). 시차가 작으면 None
    n: int                  # inlier 수
    parallax_deg: float
    kp: tuple | None = None  # (i 쪽 특징점 번호, j 쪽 특징점 번호) inlier


def _bearings(pts: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    n = cv2.undistortPoints(pts.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    b = np.hstack([n, np.ones((len(n), 1))])
    return b / np.linalg.norm(b, axis=1, keepdims=True)


def _procrustes(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """b2 ~ R b1 인 회전 (순수 회전일 때 정확)."""
    U, _, Vt = np.linalg.svd(b2.T @ b1)
    D = np.diag([1, 1, np.linalg.det(U @ Vt)])
    return U @ D @ Vt


def relative_pose(p1: np.ndarray, p2: np.ndarray, K: np.ndarray, dist: np.ndarray,
                  min_parallax_deg: float = 1.0) -> tuple[np.ndarray, np.ndarray | None, float] | None:
    """inlier 매칭 -> (R cam2_from_cam1, cam1 좌표의 cam2 중심 방향 또는 None, 시차 중앙값°). 실패하면 None.
    시차(회전을 빼고 남은 방향 차이)가 min_parallax_deg 미만이면 이동 방향을 안 믿고 회전은 Procrustes 로."""
    if len(p1) < 8:
        return None
    b1, b2 = _bearings(p1, K, dist), _bearings(p2, K, dist)
    Rr = _procrustes(b1, b2)
    par_rot = float(np.degrees(np.median(np.arccos(np.clip(np.sum((b1 @ Rr.T) * b2, 1), -1, 1)))))
    if par_rot < min_parallax_deg:
        return Rr, None, par_rot
    n1, n2 = b1[:, :2] / b1[:, 2:], b2[:, :2] / b2[:, 2:]
    try:
        E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1.5 / K[0, 0])
        if E is None or E.shape != (3, 3):
            return Rr, None, par_rot
        _, R, t, mask2 = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask)
    except cv2.error:
        return Rr, None, par_rot
    if mask2 is None or int((mask2.ravel() > 0).sum()) < max(8, len(p1) // 4):
        return Rr, None, par_rot
    return R, (-R.T @ t).ravel() / max(1e-12, float(np.linalg.norm(t))), par_rot


def collect_relposes(dbd: DbData, order: list[str], K: np.ndarray, dist: np.ndarray, seq_graph: int = 5,
                     extra_per_image: int = 5, min_inliers: int = 30, min_parallax_deg: float = 1.0) -> list[RelPose]:
    """자세 그래프의 변: 순서 차 seq_graph 이하 짝 모두 + 그 밖은 사진마다 inlier 많은 순 extra_per_image 개."""
    idx = {n: k for k, n in enumerate(order)}
    id2k = {iid: idx[nm] for iid, nm in dbd.names.items() if nm in idx}
    seq, other = [], {}
    for (a, b), g in dbd.geoms.items():
        if a not in id2k or b not in id2k or len(g["m"]) < min_inliers or g["config"] in (7,):   # 7 = WATERMARK
            continue
        ka, kb = id2k[a], id2k[b]
        if abs(ka - kb) <= seq_graph:
            seq.append((a, b))
        else:
            other.setdefault(ka, []).append((len(g["m"]), a, b))
            other.setdefault(kb, []).append((len(g["m"]), a, b))
    chosen = set(seq)
    for lst in other.values():
        for _, a, b in sorted(lst, reverse=True)[:extra_per_image]:
            chosen.add((a, b))
    out = []
    for a, b in sorted(chosen):
        if a not in dbd.keypoints or b not in dbd.keypoints:
            continue
        m = dbd.geoms[(a, b)]["m"]
        r = relative_pose(dbd.keypoints[a][m[:, 0]], dbd.keypoints[b][m[:, 1]], K, dist, min_parallax_deg)
        if r is None:
            continue
        ka, kb, Rr, d = id2k[a], id2k[b], r[0], r[1]
        ia, ib = m[:, 0], m[:, 1]
        if ka > kb:                                     # 항상 i < j (시간 순)로: R -> R^T, 방향 -> -(R d)
            ka, kb, Rr, d, ia, ib = kb, ka, Rr.T, (None if d is None else -(Rr @ d)), ib, ia
        out.append(RelPose(ka, kb, Rr, d, len(m), r[2], (ia, ib)))
    return out


def _depths(R: np.ndarray, d: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """기선 1 짝 (cam2_from_cam1 = R, cam1 좌표 cam2 중심 = d) 에서 점들의 (cam1 거리, cam2 거리) (k,2). 중점 삼각측량."""
    r2 = b2 @ R                                          # cam2 광선을 cam1 좌표로 (R^T b2)
    a11 = np.sum(b1 * b1, 1)
    a12 = -np.sum(b1 * r2, 1)
    a22 = np.sum(r2 * r2, 1)
    c1, c2 = b1 @ d, -(r2 @ d)
    det = a11 * a22 - a12 * a12
    det = np.where(np.abs(det) < 1e-12, np.nan, det)
    l1 = (c1 * a22 - a12 * c2) / det
    l2 = (a11 * c2 - a12 * c1) / det
    return np.stack([l1, l2], 1)


def scale_ratios(dbd: DbData, rels: list[RelPose], order: list[str], K: np.ndarray, dist: np.ndarray,
                 min_common: int = 15, max_span: int = 12) -> list[tuple[int, int, float, int]]:
    """두 변 (i,j), (j,k) (i<j<k, 둘 다 이동 방향 있음) 이 사진 j 의 같은 특징점을 보면 그 점의 j 거리로 기선 비
    s_jk / s_ij = z_ij / z_jk (중앙값). 돌려줌 [(변 a 번호, 변 b 번호, 비, 공통 점 수)]. 변 번호 = rels 안 위치."""
    byname = {nm: iid for iid, nm in dbd.names.items()}
    idx_of = {k: byname[nm] for k, nm in enumerate(order) if nm in byname}
    into: dict[int, list] = {}
    outof: dict[int, list] = {}
    for e, r in enumerate(rels):
        if r.d is None or getattr(r, "kp", None) is None or r.j - r.i > max_span:
            continue
        into.setdefault(r.j, []).append(e)
        outof.setdefault(r.i, []).append(e)
    bear = {}

    def B(k):
        if k not in bear:
            bear[k] = _bearings(dbd.keypoints[idx_of[k]], K, dist)
        return bear[k]
    out = []
    for j in sorted(set(into) & set(outof)):
        for ea in into[j]:
            ra = rels[ea]
            za = _depths(ra.R, ra.d, B(ra.i)[ra.kp[0]], B(j)[ra.kp[1]])[:, 1]          # j 쪽 거리
            ma = dict(zip(ra.kp[1].tolist(), za.tolist()))
            for eb in outof[j]:
                rb = rels[eb]
                zb = _depths(rb.R, rb.d, B(j)[rb.kp[0]], B(rb.j)[rb.kp[1]])[:, 0]
                common = [(ma[q], z) for q, z in zip(rb.kp[0].tolist(), zb.tolist()) if q in ma]
                if len(common) < min_common:
                    continue
                c = np.array(common)
                ok = np.isfinite(c).all(1) & (c[:, 0] > 0) & (c[:, 1] > 0)
                if ok.sum() < min_common:
                    continue
                out.append((ea, eb, float(np.exp(np.median(np.log(c[ok, 0] / c[ok, 1])))), int(ok.sum())))
    return out


# ---------------------------------------------------------------- 회전 평균
def _log(R: np.ndarray) -> np.ndarray:
    v, _ = cv2.Rodrigues(np.ascontiguousarray(R))
    return v.ravel()


def _exp(w: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))
    return R


def _solve_ls(rows: list, cols: list, vals: list, rhs: list, n: int) -> np.ndarray:
    """희소 최소제곱 (scipy 있으면 lsqr 대신 정규방정식 spsolve, 없으면 numpy 밀집)."""
    m = len(rhs)
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import spsolve
        A = csr_matrix((vals, (rows, cols)), shape=(m, n))
        AtA = (A.T @ A).tocsc()
        AtA = AtA + 1e-9 * _speye(n)
        return np.asarray(spsolve(AtA, A.T @ np.asarray(rhs, float))).ravel()
    except ImportError:
        # scipy 없음: 정규방정식을 밀집 n x n 으로 직접 모음 (A 를 m x n 으로 만들면 1,380장에서 GB 단위)
        r, c, v = np.asarray(rows), np.asarray(cols), np.asarray(vals, float)
        b = np.asarray(rhs, float)
        AtA = np.zeros((n, n))
        Atb = np.zeros(n)
        np.add.at(Atb, c, v * b[r])
        order = np.argsort(r, kind="stable")
        r, c, v = r[order], c[order], v[order]
        starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
        cnt = np.diff(np.r_[starts, len(r)])
        for k in range(1, int(cnt.max()) + 1):              # 줄마다 0이 아닌 값이 몇 개 안 됨 (여기선 3개 이하)
            for a in range(k):
                for bb in range(k):
                    sel = starts[cnt == k]
                    np.add.at(AtA, (c[sel + a], c[sel + bb]), v[sel + a] * v[sel + bb])
        AtA[np.diag_indices(n)] += 1e-9
        return np.linalg.solve(AtA, Atb)


def _speye(n):
    from scipy.sparse import identity
    return identity(n, format="csc")


def chain_rotations(n: int, rels: list[RelPose], R0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """가장 inlier 많은 변부터 넓혀 가는 신장 트리(최대 가중)로 회전 초기값. 돌려줌 (R (n,3,3), 연결됨 (n,) bool)."""
    R = np.tile(np.eye(3), (n, 1, 1))
    done = np.zeros(n, bool)
    adj: dict[int, list] = {}
    for r in rels:
        adj.setdefault(r.i, []).append((r.n, r.i, r.j, r.R))
        adj.setdefault(r.j, []).append((r.n, r.j, r.i, r.R.T))
    import heapq
    for start in range(n):
        if done[start] or start not in adj:
            continue
        R[start] = R0[start]
        done[start] = True
        heap = [(-w, a, b, Rab) for (w, a, b, Rab) in adj[start]]
        heapq.heapify(heap)
        while heap:
            _, a, b, Rba = heapq.heappop(heap)          # Rba = cam_b_from_cam_a
            if done[b]:
                continue
            R[b] = R[a] @ Rba.T                          # world_from_b = world_from_a @ a_from_b
            done[b] = True
            for (w, x, y, Rxy) in adj.get(b, []):
                if not done[y]:
                    heapq.heappush(heap, (-w, x, y, Rxy))
    return R, done


def rotation_averaging(n: int, rels: list[RelPose], yaw_prior: np.ndarray, yaw_w: np.ndarray,
                       R_init: np.ndarray, sigma_rel_deg: float = 1.0, sigma_roll_deg: float = 2.0,
                       sigma_pitch_deg: float = 60.0, huber_deg: float = 2.0, iters: int = 15) -> tuple[np.ndarray, dict]:
    """R world_from_cam (n,3,3) 를 상대 회전 + 롤 0(짐벌: 카메라 오른쪽 축이 수평) + 약한 동선 요(yaw_w 가중, 0 = 안 씀)
    + 아주 약한 피치 0 으로 맞춤 (Gauss-Newton, 월드 쪽 섭동 R <- exp(w) R, Huber IRLS).
    상대 회전 R_ij = cam_j_from_cam_i: (w_i - w_j) = -R_i log(R_ij^T R_j^T R_i)."""
    R = R_init.copy()
    sr, sroll, sp = math.radians(sigma_rel_deg), math.radians(sigma_roll_deg), math.radians(sigma_pitch_deg)
    hub = math.radians(huber_deg)
    res = np.zeros(len(rels))
    for it in range(iters):
        rows, cols, vals, rhs = [], [], [], []
        m = 0
        for k, r in enumerate(rels):
            e = _log(r.R.T @ R[r.j].T @ R[r.i])
            res[k] = np.linalg.norm(e)
            w = math.sqrt(min(1.0, hub / max(res[k], 1e-12))) / sr     # Huber 가중 (sqrt)
            g = -R[r.i] @ e
            for a in range(3):
                rows += [m, m]
                cols += [3 * r.i + a, 3 * r.j + a]
                vals += [w, -w]
                rhs.append(w * g[a])
                m += 1
        for i in range(n):
            x, f = R[i][:, 0], R[i][:, 2]
            # 롤: x_z + (w x x)_z = 0 -> w0 * x1 - w1 * x0 = -x_z
            ws = 1.0 / sroll
            rows += [m, m]; cols += [3 * i, 3 * i + 1]; vals += [ws * x[1], -ws * x[0]]; rhs.append(-ws * x[2]); m += 1
            ws = 1.0 / sp
            rows += [m, m]; cols += [3 * i, 3 * i + 1]; vals += [ws * f[1], -ws * f[0]]; rhs.append(-ws * f[2]); m += 1
            if yaw_w[i] > 0:
                ws = math.sqrt(yaw_w[i])
                rows.append(m); cols.append(3 * i + 2); vals.append(ws)
                rhs.append(ws * float(_wrap(yaw_prior[i] - R_yaw(R[i])))); m += 1
        dw = _solve_ls(rows, cols, vals, rhs, 3 * n).reshape(n, 3)
        for i in range(n):
            R[i] = _exp(dw[i]) @ R[i]
        if np.max(np.linalg.norm(dw, axis=1)) < 1e-6:
            break
    for k, r in enumerate(rels):
        res[k] = np.linalg.norm(_log(r.R.T @ R[r.j].T @ R[r.i]))
    deg = np.degrees(res)
    return R, {"iters": it + 1, "rel_res_median_deg": float(np.median(deg)) if len(deg) else None,
               "rel_res_p90_deg": float(np.percentile(deg, 90)) if len(deg) else None,
               "rel_outliers_5deg": int((deg > 5).sum())}


def translation_averaging(R: np.ndarray, rels: list[RelPose], P: np.ndarray, sigma: np.ndarray,
                          sigma_dir_deg: float = 3.0, min_base_m: float = 0.05, iters: int = 5,
                          huber: float = 2.0, smooth_sigma_m: float = 0.0, ratios: list | None = None,
                          sigma_ratio: float = 0.15) -> tuple[np.ndarray, dict]:
    """카메라 중심 C (n,3): 상대 이동 방향 d_ij (월드 = R_i d) 과 동선 위치 P (sigma (n,3)) 로.
    변마다 미지 길이 s_ij: C_j - C_i - s_ij d_ij = 0 (가중 1/(sigma_dir x 동선 기선)), 위치 (C_i - P_i)/sigma.
    길이 s 가 음수로 나온 변(방향이 뒤집힘)은 다음 반복에서 뺌. 잔차 Huber IRLS."""
    n = len(P)
    eidx = [k for k, r in enumerate(rels) if r.d is not None]
    pos = {k: q for q, k in enumerate(eidx)}
    E = [rels[k] for k in eidx]
    rat = [(pos[a], pos[b], rho, c) for a, b, rho, c in (ratios or []) if a in pos and b in pos]
    sd = math.radians(sigma_dir_deg)
    wts = np.ones(len(E))
    keep = np.ones(len(E), bool)
    C = P.copy()
    for it in range(iters):
        rows, cols, vals, rhs = [], [], [], []
        m = 0
        nv = 3 * n + len(E)
        for k, r in enumerate(E):
            if not keep[k]:
                continue
            b = max(min_base_m, float(np.linalg.norm(P[r.j] - P[r.i])))
            w = wts[k] / (sd * b)
            dw = R[r.i] @ r.d
            for a in range(3):
                rows += [m, m, m]
                cols += [3 * r.j + a, 3 * r.i + a, 3 * n + k]
                vals += [w, -w, -w * dw[a]]
                rhs.append(0.0)
                m += 1
        for qa, qb, rho, c in rat:                   # s_b - rho s_a = 0
            if not (keep[qa] and keep[qb]):
                continue
            ba = max(min_base_m, float(np.linalg.norm(P[E[qa].j] - P[E[qa].i])))
            w = 1.0 / (sigma_ratio * ba * max(rho, 0.1))
            rows += [m, m]; cols += [3 * n + qb, 3 * n + qa]; vals += [w, -w * rho]; rhs.append(0.0); m += 1
        for i in range(n):
            for a in range(3):
                w = 1.0 / sigma[i, a]
                rows.append(m); cols.append(3 * i + a); vals.append(w); rhs.append(w * P[i, a]); m += 1
        if smooth_sigma_m > 0:
            for i in range(1, n - 1):
                for a in range(3):
                    w = 1.0 / smooth_sigma_m
                    rows += [m, m, m]; cols += [3 * (i - 1) + a, 3 * i + a, 3 * (i + 1) + a]
                    vals += [w, -2 * w, w]; rhs.append(0.0); m += 1
        x = _solve_ls(rows, cols, vals, rhs, nv)
        C = x[:3 * n].reshape(n, 3)
        s = x[3 * n:]
        # 잔차 (방향 각도 오차)
        ang = np.zeros(len(E))
        for k, r in enumerate(E):
            v = C[r.j] - C[r.i]
            nv_ = np.linalg.norm(v)
            ang[k] = math.degrees(math.acos(max(-1.0, min(1.0, float(v @ (R[r.i] @ r.d)) / max(nv_, 1e-9)))))
        keep = keep & (s > 0)
        wts = np.minimum(1.0, huber * sigma_dir_deg / np.maximum(ang, 1e-9)) ** 0.5
    dp = np.linalg.norm(C - P, axis=1)
    return C, {"edges": len(E), "ratios": len(rat), "edges_used": int(keep.sum()), "dir_res_median_deg": float(np.median(ang)) if len(E) else None,
               "dir_res_p90_deg": float(np.percentile(ang, 90)) if len(E) else None,
               "moved_from_prior_median_m": float(np.median(dp)), "moved_from_prior_max_m": float(dp.max())}


# ---------------------------------------------------------------- 4) 초기 모델 쓰기
def initial_model(dbd: DbData, order: list[str], R_wc: np.ndarray, C: np.ndarray, use: np.ndarray,
                  focal: float | None) -> cmodel.Model:
    """점 없는 COLMAP 모델 (cameras + images, DB 의 image_id·camera_id 그대로). focal 을 주면 카메라 초점거리·주점(가운데)을
    바꾸고 왜곡은 0 (point_triangulator 가 이 카메라를 씀). frames.bin/rigs.bin 은 안 씀 (4.2.1 은 없으면 사진마다 frame 을 만듦:
    pycolmap 4.2.1 Reconstruction 읽기로 확인. TODO(PC): COLMAP.bat point_triangulator 로 확인)."""
    cid, mdl, w, h, params = dbd.camera
    params = np.array(params, float)
    if focal:
        name = cmodel.CAM_NAMES.get(mdl)
        if name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            params[0], params[1], params[2] = focal, w / 2.0, h / 2.0
            params[3:] = 0.0
        elif name in ("PINHOLE", "OPENCV", "FULL_OPENCV"):
            params[0] = params[1] = focal
            params[2], params[3] = w / 2.0, h / 2.0
            params[4:] = 0.0
        else:
            raise ValueError(f"카메라 모델 {name} 은 초점거리 바꾸기 미지원")
    cams = {cid: cmodel.Camera(cid, mdl, int(w), int(h), params)}
    byname = {nm: iid for iid, nm in dbd.names.items()}
    images = {}
    for k, nm in enumerate(order):
        if not use[k] or nm not in byname:
            continue
        iid = byname[nm]
        Rcw = R_wc[k].T
        images[iid] = cmodel.Image(iid, rot2qvec(Rcw), -Rcw @ C[k], dbd.image_camera.get(iid, cid), nm)
    return cmodel.Model(cams, images, {})


def camera_K(dbd: DbData, focal: float | None) -> tuple[np.ndarray, np.ndarray]:
    from .pair_verify import camera_to_cv
    cid, mdl, w, h, params = dbd.camera
    if focal:
        return np.array([[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1.0]]), np.zeros(4)
    return camera_to_cv(cmodel.Camera(cid, mdl, w, h, params))


# ---------------------------------------------------------------- 점 줄이기 (BA 크기 줄이기 실험)
def thin_points(m: cmodel.Model, max_per_image: int = 0, min_track: int = 2) -> tuple[cmodel.Model, dict]:
    """트랙 길이 min_track 미만 점을 빼고, max_per_image > 0 이면 사진마다 트랙 긴 순으로 그 개수 안에 드는 점만 남김
    (한 사진이라도 고르면 남김). 빠진 점의 관측은 사진에서 -1."""
    pts = {pid: p for pid, p in m.points.items() if len(p.track) >= min_track}
    if max_per_image > 0:
        tl = {pid: len(p.track) for pid, p in pts.items()}
        keep = set()
        for im in m.images.values():
            ids = [int(x) for x in im.pid if x >= 0 and int(x) in tl]
            keep.update(sorted(ids, key=lambda x: -tl[x])[:max_per_image])
        pts = {pid: p for pid, p in pts.items() if pid in keep}
    ids = np.array(sorted(pts), np.int64)
    images = {}
    for iid, im in m.images.items():
        pid = im.pid.copy()
        if len(pid):
            pid[~np.isin(pid, ids)] = -1
        images[iid] = cmodel.Image(im.id, im.q, im.t, im.camera_id, im.name, im.xy, pid)
    return cmodel.Model(m.cameras, images, pts, m.frames, m.rigs_bytes), {"points_before": len(m.points),
                                                                           "points_after": len(pts)}


def rel_residuals_deg(R: np.ndarray, rels: list[RelPose]) -> np.ndarray:
    return np.array([math.degrees(np.linalg.norm(_log(r.R.T @ R[r.j].T @ R[r.i]))) for r in rels])


def solve_rotations(n: int, rels: list[RelPose], yaw_route: np.ndarray, flag: np.ndarray, seq_graph: int = 5,
                    sigma_yaw_deg: float = 30.0, prune_deg: tuple = (15.0, 5.0), **kw) -> tuple[np.ndarray, np.ndarray, list, dict]:
    """회전 정하기 전체: 앞뒤 짝만으로 신장 트리 초기값 -> 동선 요에 전체 요 맞춤 -> 앞뒤 아닌 짝은 잔차가 prune_deg 넘으면 빼며
    rotation_averaging 반복. 돌려줌 (R world_from_cam, 연결됨, 쓴 변, 통계).
    동선 요는 flag(멈춤·급회전) 아닌 사진에만 sigma_yaw_deg 로 약하게 (영상이 진행 방향에서 흔들리는 만큼 크게)."""
    R0 = np.array([yaw_pitch_to_R(y) for y in yaw_route])
    seq = [r for r in rels if abs(r.i - r.j) <= seq_graph]
    Rc, conn = chain_rotations(n, seq, R0)
    if conn.any():                                       # 연결 조각마다 동선 요에 맞춤 (원형 평균)
        lab = _components(n, seq)
        for c in set(lab[conn]):
            ids = np.flatnonzero((lab == c) & conn)
            w = np.where(flag[ids], 0.1, 1.0)
            off = float(np.angle(np.sum(w * np.exp(1j * _wrap(yaw_route[ids] - np.array([R_yaw(Rc[i]) for i in ids]))))))
            Q = _exp([0, 0, off])
            Rc[ids] = np.einsum("ij,njk->nik", Q, Rc[ids])
    yw = np.where(flag | ~conn, 0.0, 1.0 / math.radians(sigma_yaw_deg) ** 2)
    used = [r for r in rels if conn[r.i] and conn[r.j]]
    R = Rc
    st = {}
    for thr in prune_deg:
        res = rel_residuals_deg(R, used)
        used = [r for r, e in zip(used, res) if abs(r.i - r.j) <= seq_graph or e <= thr]
        R, st = rotation_averaging(n, used, yaw_route, yw, R, **kw)
    st.update({"connected": int(conn.sum()), "edges": len(used), "edges_all": len(rels)})
    return R, conn, used, st


def _components(n: int, rels: list[RelPose]) -> np.ndarray:
    par = list(range(n))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for r in rels:
        par[f(r.i)] = f(r.j)
    return np.array([f(i) for i in range(n)])


def pose_error_stats(R_wc: np.ndarray, C: np.ndarray, use: np.ndarray, rels: list[RelPose]) -> dict:
    """그래프 품질 (정답 없이): 쓴 사진 수, 연결 안 된 사진 수."""
    deg = np.zeros(len(R_wc), int)
    for r in rels:
        deg[r.i] += 1
        deg[r.j] += 1
    return {"used": int(use.sum()), "isolated": int((deg == 0).sum())}


# ---------------------------------------------------------------- 전체 묶음 (stages/register.py 가 부름)
@dataclass
class GraphParams:
    focal: float | None = None          # 초점거리 px (None = F 행렬로 추정, 실패하면 DB 카메라 값)
    seq_graph: int = 5                  # 자세 그래프: 순서 차 이 이하 짝은 모두
    extra_per_image: int = 5            # 그 밖 짝은 사진마다 inlier 많은 순 이만큼
    min_inliers: int = 30
    sigma_yaw_deg: float = 30.0         # 동선 요 약한 제약 (v4 합성 영상은 진행 방향에서 ±40° 까지 흔들림)
    max_shift_m: float = 3.0            # 자세 그래프 위치가 동선에서 이보다 멀면 초기 모델에서 뺌 (순간이동 방지)
    exclude: frozenset = frozenset()    # 그래프에 안 쓸 짝 (이름 쌍). 반대 방향 짝: 회전이 E 행렬로 잘 안 나옴 (RESULTS.md 7절)


def route_order(priors: dict, names: list[str] | None = None, fps: float = 30.0):
    """priors.json -> (사진 이름 순서, P (n,3), t (n,), sigma (n,3)). 순서 = 이름 순 (= 시간 순, extract 의 f_<번호>).
    names 를 주면 그 안에 있는 사진만. t 가 없으면 번호/fps."""
    fr = {f["image"]: f for f in priors.get("frames", [])}
    order = sorted(n for n in fr if names is None or n in set(names))
    P = np.array([fr[n]["xyz"] for n in order], float).reshape(-1, 3)
    T = np.array([float(fr[n].get("t", k / fps)) for k, n in enumerate(order)])
    S = np.array([fr[n].get("sigma", [1.0, 1.0, 1.0]) for n in order], float).reshape(-1, 3)
    S = np.maximum(S, 1e-3)
    return order, P, T, S


def _focal_from_db(dbd: DbData, order: list[str], lo_gap: int = 3, hi_gap: int = 10):
    idx = {n: k for k, n in enumerate(order)}
    id2k = {iid: idx[nm] for iid, nm in dbd.names.items() if nm in idx}
    Fs = [g["F"] for (a, b), g in dbd.geoms.items()
          if a in id2k and b in id2k and lo_gap <= abs(id2k[a] - id2k[b]) <= hi_gap and g["config"] in (2, 3)]
    _, _, w, h, _ = dbd.camera
    return estimate_focal(Fs, int(w), int(h))


def solve_graph(db: Path, priors: dict, names: list[str] | None = None, prm: GraphParams | None = None) -> dict:
    """DB 의 검증된 짝(two_view_geometries) + 동선 -> 사진별 초기 자세 (점 없음, 자세 그래프만).
    돌려줌 dict: order, R (n,3,3 world_from_cam), C (n,3), use (n,) bool, focal, K, dist, heading(route_headings),
    rels(쓴 변), stats(JSON 가능)."""
    import time
    prm = prm or GraphParams()
    t0 = time.time()
    order, P, T, S = route_order(priors, names)
    n = len(order)
    if n < 3:
        raise ValueError(f"동선 위치가 있는 사진이 {n}장 (3장 이상 필요)")
    head = route_headings(P, T)
    dbd = read_db(db, exclude=prm.exclude)
    focal, finfo = (prm.focal, {"given": True}) if prm.focal else _focal_from_db(dbd, order)
    K, dist = camera_K(dbd, focal)
    rels = collect_relposes(dbd, order, K, dist, seq_graph=prm.seq_graph, extra_per_image=prm.extra_per_image,
                            min_inliers=prm.min_inliers)
    if not rels:
        raise ValueError("자세 그래프 변이 없음 (매칭 결과 확인)")
    t1 = time.time()
    R, conn, used, rst = solve_rotations(n, rels, head["yaw"], head["flag"], seq_graph=prm.seq_graph,
                                         sigma_yaw_deg=prm.sigma_yaw_deg)
    t2 = time.time()
    C, tst = translation_averaging(R, used, P, S)
    shift = np.linalg.norm(C - P, axis=1)
    far = conn & (shift > prm.max_shift_m)
    use = conn & ~far
    flag = np.asarray(head["flag"], bool)
    yaw_dev = np.degrees(np.abs(_wrap(np.array([R_yaw(r) for r in R]) - head["yaw"])))
    st = {"frames": n, "focal": None if focal is None else round(float(focal), 2), "focal_info": finfo,
          "relposes": len(rels), "relposes_with_direction": int(sum(r.d is not None for r in rels)),
          "rotation": rst, "translation": tst, "connected": int(conn.sum()), "used": int(use.sum()),
          "dropped_far": int(far.sum()), "route_flagged": int(flag.sum()),
          "route_flag_reasons": {k: int(sum(1 for r in head["reason"] if r == k)) for k in ("stop", "turn", "near")},
          "yaw_off_route_median_deg": round(float(np.median(yaw_dev[conn])), 2) if conn.any() else None,
          "yaw_off_route_p90_deg": round(float(np.percentile(yaw_dev[conn], 90)), 2) if conn.any() else None,
          "seconds": {"relposes": round(t1 - t0, 2), "rotations": round(t2 - t1, 2),
                      "translations": round(time.time() - t2, 2)}}
    return {"order": order, "R": R, "C": C, "use": use, "focal": focal, "K": K, "dist": dist, "heading": head,
            "rels": used, "dbd": dbd, "stats": st}


def pair_ids(db: Path, name_pairs) -> dict:
    """이름 쌍 -> DB pair_id (두 사진이 다 있는 것만). 돌려줌 {frozenset(이름 쌍): pair_id}."""
    with closing(sqlite3.connect(str(db))) as c:
        ids = {n: i for i, n in c.execute("SELECT image_id, name FROM images")}
    out = {}
    for a, b in name_pairs:
        if a in ids and b in ids:
            out[frozenset((a, b))] = pair_id(ids[a], ids[b])
    return out


def delete_pairs(db: Path, pids) -> int:
    """two_view_geometries 에서 짝 삭제 (사본에만 쓸 것). 돌려줌 지운 줄 수."""
    with closing(sqlite3.connect(str(db))) as c, c:
        cur = c.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", [(int(p),) for p in pids])
        return cur.rowcount if cur.rowcount is not None else 0


def graph_yaw(g: dict) -> np.ndarray:
    """짝 고르기용 요: 연결된 사진은 회전 평균 값, 아니면 동선 요."""
    yaw = np.array(g["heading"]["yaw"], float).copy()
    for i in np.flatnonzero(g["use"]):
        yaw[i] = R_yaw(g["R"][i])
    return yaw


def reference_from_graph(g: dict):
    """pair_verify.verify_pairs 에 넘길 기준 자세 (회전만 믿을 만함 -> 방향 검사는 끄고 쓸 것)."""
    from .pair_verify import Reference
    poses = {nm: (g["R"][k], g["C"][k]) for k, nm in enumerate(g["order"]) if g["use"][k]}
    return Reference(poses, g["K"], g["dist"], {"poses": len(poses), "source": "anchored"})


def observation_counts(m: cmodel.Model) -> dict[str, int]:
    return {im.name: int((np.asarray(im.pid) >= 0).sum()) for im in m.images.values()}


def weak_images(m: cmodel.Model, min_obs: int) -> set[str]:
    """3D 점 관측이 min_obs 미만인 사진 이름 (자세가 점으로 확인 안 됨 -> 빼고 나중에 다시 등록)."""
    return {nm for nm, c in observation_counts(m).items() if c < min_obs}


# ---------------------------------------------------------------- 창(window) BA (BA 속도 실험 a)
def windows(order: list[str], size: int, step: int | None = None) -> list[tuple[list[str], list[str]]]:
    """영상 순서로 겹치는 창 [(창 사진들, 이 창에서 가져올 가운데 사진들)]. 가운데 = 창 앞뒤 (size-step)/2 를 뺀 부분
    (첫 창은 앞, 마지막 창은 뒤 끝까지). 모든 사진이 정확히 한 창의 가운데에 들어감."""
    n = len(order)
    if n == 0:
        return []
    size = max(2, min(size, n))
    step = max(1, min(step or size // 2, size))
    starts = list(range(0, max(1, n - size + 1), step))
    if starts[-1] + size < n:
        starts.append(n - size)
    ends = [s0 + size for s0 in starts]
    bounds = [0] + [(starts[w + 1] + ends[w]) // 2 for w in range(len(starts) - 1)] + [n]
    out = [(order[s0:e0], order[bounds[w]:bounds[w + 1]]) for w, (s0, e0) in enumerate(zip(starts, ends))]
    return out


def submodel(m: cmodel.Model, names: set[str]) -> cmodel.Model:
    """names 사진만 남긴 모델 (점은 남은 사진 2장 이상이 본 것만)."""
    return cmodel.remove_images(m, {im.name for im in m.images.values() if im.name not in names})[0]


def _umeyama(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    A = U @ D @ Vt
    var = xs.var(0).sum()
    s = float(np.trace(np.diag(S) @ D) / var) if var > 1e-12 else 1.0
    return s, A, mu_d - s * A @ mu_s


def merge_windows(base: cmodel.Model, results: list[tuple[list[str], cmodel.Model]]) -> tuple[cmodel.Model, dict]:
    """창마다 BA 한 모델을 그 창의 입력 자세(base)에 닮음 변환으로 맞춘 뒤 가운데 사진 자세만 base 에 넣음 (점은 버림 ->
    point_triangulator 로 다시). results: [(가운데 사진들, BA 한 창 모델)]."""
    from .pair_verify import transform_model
    byname = {im.name: im for im in base.images.values()}
    images = {iid: cmodel.Image(im.id, im.q, im.t, im.camera_id, im.name) for iid, im in base.images.items()}
    moved = []
    for core, wm in results:
        common = [im.name for im in wm.images.values() if im.name in byname]
        if len(common) < 3:
            continue
        src = np.array([next(i for i in wm.images.values() if i.name == nm).center for nm in common])
        dst = np.array([byname[nm].center for nm in common])
        s, A, b = _umeyama(src, dst)
        wt = transform_model(cmodel.Model(wm.cameras, wm.images, {}, None, None), s, A, b)
        for im in wt.images.values():
            if im.name in core:
                old = byname[im.name]
                images[old.id] = cmodel.Image(old.id, im.q, im.t, old.camera_id, old.name)
                moved.append(float(np.linalg.norm(im.center - old.center)))
    st = {"windows": len(results), "moved_median_m": round(float(np.median(moved)), 3) if moved else None,
          "moved_max_m": round(float(np.max(moved)), 3) if moved else None}
    cams = {cid: c for cid, c in base.cameras.items()}
    if results:                                  # 카메라(초점거리·왜곡)는 가운데 창 BA 값
        cams = dict(results[len(results) // 2][1].cameras)
    return cmodel.Model(cams, images, {}), st


# ---------------------------------------------------------------- 5) 구간 축척 잇기·동선 시간 검사 (RESULTS.md 7절)
# 끝에서 도는 곳처럼 점이 이어지지 않는 곳에서 모델이 단단한 조각(segment) 여럿으로 나뉘면 조각마다 축척을 동선에서 가져옴
# -> 고정점 시간이 틀리면(동선 간격이 틀리면) 조각 축척이 틀린 채 굳음 (v4 +2 s: 앞 조각 10% 작음). 고치는 길:
#   a) 반대 방향 짝 (select_cross_pairs): 같은 벽을 서로 다른 쪽에서 보는 사진(요 차이 60° 넘게, 시선이 앞쪽에서 만남).
#      앞뒤 조각을 3D 점으로 잇는 유일한 짝. 복도 끝끼리 닮아 가짜 짝이 많으므로 회전을 알고(그래프/모델) 이동 방향만
#      RANSAC 으로 구해 inlier 비율로 거름 (verify_cross_pairs). v4: 후보 1,362 -> 281, 가짜 0
#   b) timing_check: 단단한 조각 안에서 고정점 구간마다 (동선 거리 / 모델 거리) = k (동선 간격 / 진짜 간격),
#      조각끼리는 a) 의 3D-3D 대응으로 축척 비. 구간 k 가 서로 다르면 고정점 시간 오차 -> 경고, 새 고정점 시간 추정
#   c) retime_knots: 선(stroke)은 그대로 두고 고정점의 선 위 거리만 다시 나눠 동선을 다시 만들어 그래프부터 다시
def select_cross_pairs(P: np.ndarray, yaw: np.ndarray, max_dist_m: float = 6.0, min_yaw_deg: float = 60.0,
                       max_depth_m: float = 10.0, max_per_image: int = 30, min_gap: int = 20) -> list[tuple[int, int]]:
    """반대 방향 짝 후보 (i<j): 동선 수평 거리 max_dist_m 안, 요 차이 min_yaw_deg 넘음, 순서 차 min_gap 넘음, 두 시선(수평)이
    두 사진 앞 0.3~max_depth_m 에서 만남 (같은 벽 부분을 봄). 사진마다 가까운 순 max_per_image 개."""
    P, yaw = np.asarray(P, float), np.asarray(yaw, float)
    n = len(P)
    ct = math.cos(math.radians(min_yaw_deg))
    U = np.stack([np.cos(yaw), np.sin(yaw)], 1)
    out = set()
    for i in range(n):
        d = np.linalg.norm(P[:, :2] - P[i, :2], axis=1)
        ok = (d <= max_dist_m) & (np.cos(yaw - yaw[i]) < ct) & (np.abs(np.arange(n) - i) > min_gap)
        cand = []
        for j in np.flatnonzero(ok):
            M = np.stack([U[i], -U[j]], 1)
            if abs(np.linalg.det(M)) < 1e-6:
                continue
            lam = np.linalg.solve(M, P[j, :2] - P[i, :2])
            if 0.3 < lam[0] < max_depth_m and 0.3 < lam[1] < max_depth_m:
                cand.append((d[j], int(j)))
        for _, j in sorted(cand)[:max_per_image]:
            out.add((min(i, j), max(i, j)))
    return sorted(out)


def direction_given_rotation(b1: np.ndarray, b2: np.ndarray, R21: np.ndarray, thr_rad: float, iters: int = 200,
                             seed: int = 0) -> tuple[np.ndarray, np.ndarray, float] | None:
    """회전을 알 때 (R21 = cam2_from_cam1) 이동 방향만: cam1 좌표의 cam2 중심 방향 c (단위). 두 점 RANSAC (c = n_a x n_b,
    n = b1 x R21^T b2), 잔차 = cam2 광선이 에피폴라 면에서 벗어난 각. 깊이가 양수인 쪽으로 부호. 돌려줌 (c, inlier, 시차 중앙°)."""
    if len(b1) < 5:
        return None
    r2 = b2 @ R21                                            # cam2 광선을 cam1 방향으로
    nrm = np.cross(b1, r2)
    nn = np.linalg.norm(nrm, axis=1)
    rng = np.random.default_rng(seed)

    def resid(c):
        pl = np.cross(c[None], b1)
        pl /= np.maximum(np.linalg.norm(pl, axis=1, keepdims=True), 1e-12)
        return np.abs(np.sum(pl * r2, 1))
    a = rng.integers(0, len(b1), iters)
    b = (a + rng.integers(1, len(b1), iters)) % len(b1)
    H = np.cross(nrm[a], nrm[b])                             # 가설 (iters, 3)
    hn = np.linalg.norm(H, axis=1)
    H = H[hn > 1e-12] / hn[hn > 1e-12, None]
    if not len(H):
        return None
    pl = np.cross(H[:, None, :], b1[None])                   # (h, n, 3)
    pl /= np.maximum(np.linalg.norm(pl, axis=2, keepdims=True), 1e-12)
    cnt = (np.abs(np.einsum("hnk,nk->hn", pl, r2)) < thr_rad).sum(1)
    best = resid(H[int(np.argmax(cnt))]) < thr_rad
    if best.sum() < 3:
        return None
    sel = best & (nn > 1e-9)
    c = np.linalg.svd(nrm[sel] / nn[sel, None])[2][-1]
    lam = np.array([np.linalg.lstsq(np.stack([u, -v], 1), c, rcond=None)[0] for u, v in zip(b1[sel], r2[sel])])
    if np.sum((lam[:, 0] < 0) & (lam[:, 1] < 0)) > np.sum((lam[:, 0] > 0) & (lam[:, 1] > 0)):
        c = -c
    inl = resid(c) < thr_rad
    par = float(np.degrees(np.median(np.arccos(np.clip(np.sum(b1[inl] * r2[inl], 1), -1, 1))))) if inl.any() else 0.0
    return c, inl, par


def verify_cross_pairs(dbd: DbData, order: list[str], R_wc: dict, K: np.ndarray, dist: np.ndarray,
                       pairs: list[tuple[int, int]], min_inliers: int = 15, min_frac: float = 0.7,
                       min_parallax_deg: float = 3.0, thr_px: float = 2.0) -> list[dict]:
    """반대 방향 짝 검사: DB 의 검증된 매칭 + 알려진 회전 (R_wc: 이름 -> world_from_cam) 으로 이동 방향만 구해
    inlier 가 min_inliers 이상이고 비율 min_frac 이상, 시차 min_parallax_deg 이상인 짝만.
    돌려줌 [{"i", "j", "n", "frac", "parallax_deg", "dir_w" (월드 i->j 방향), "kp": (i 특징점 번호, j 특징점 번호)}]."""
    byname = {nm: iid for iid, nm in dbd.names.items()}
    out = []
    for i, j in pairs:
        ni, nj = order[i], order[j]
        if ni not in R_wc or nj not in R_wc or ni not in byname or nj not in byname:
            continue
        a, b = byname[ni], byname[nj]
        g = dbd.geoms.get((min(a, b), max(a, b)))
        if g is None or len(g["m"]) < min_inliers or a not in dbd.keypoints or b not in dbd.keypoints:
            continue
        m = g["m"] if a < b else g["m"][:, ::-1]
        b1 = _bearings(dbd.keypoints[a][m[:, 0]], K, dist)
        b2 = _bearings(dbd.keypoints[b][m[:, 1]], K, dist)
        Ri, Rj = R_wc[ni], R_wc[nj]
        r = direction_given_rotation(b1, b2, Rj.T @ Ri, thr_px / K[0, 0], seed=i * 7919 + j)
        if r is None:
            continue
        c, inl, par = r
        if inl.sum() < min_inliers or inl.mean() < min_frac or par < min_parallax_deg:
            continue
        out.append({"i": int(i), "j": int(j), "n": int(inl.sum()), "frac": round(float(inl.mean()), 3),
                    "parallax_deg": round(par, 1), "dir_w": Ri @ c, "kp": (m[inl, 0], m[inl, 1])})
    return out


def rigid_segments(m: cmodel.Model, order: list[str], min_shared: int = 20, window: int = 6) -> list[list[int]]:
    """모델 안에서 3D 점으로 이어진 조각: 시간 순 등록 사진에서 앞 window 장과 뒤 window 장이 같이 보는 점이
    min_shared 미만인 곳에서 끊음. 돌려줌 조각마다 순서 번호 목록 (order 기준)."""
    idx = {nm: k for k, nm in enumerate(order)}
    ims = sorted((idx[im.name], im) for im in m.images.values() if im.name in idx)
    if not ims:
        return []
    S = [set(int(x) for x in im.pid if x >= 0) for _, im in ims]
    segs, cur = [], [ims[0][0]]
    for a in range(len(ims) - 1):
        left = set().union(*S[max(0, a - window + 1):a + 1])
        right = set().union(*S[a + 1:a + 1 + window])
        if len(left & right) < min_shared:
            segs.append(cur)
            cur = []
        cur.append(ims[a + 1][0])
    segs.append(cur)
    return segs


def _arc(C: np.ndarray, smooth: int = 2) -> np.ndarray:
    """시간 순 중심 (n,3) 의 수평 누적 거리 (앞뒤 smooth 장 이동 평균 뒤)."""
    if len(C) < 2:
        return np.zeros(len(C))
    Q = C[:, :2]
    if smooth > 0 and len(Q) > 2 * smooth + 1:
        k = np.ones(2 * smooth + 1) / (2 * smooth + 1)
        Q = np.stack([np.convolve(np.pad(Q[:, a], smooth, mode="edge"), k, mode="valid") for a in range(2)], 1)
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]


def _sim3_scale(XA: np.ndarray, XB: np.ndarray, thr: float = 0.3, iters: int = 300, seed: int = 0):
    """XA ~ s R XB + t 의 s (RANSAC 3점 + inlier Umeyama). 돌려줌 (s, inlier 수, inlier 퍼짐 m) 또는 None."""
    n = len(XA)
    if n < 6:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        sel = rng.choice(n, 3, replace=False)
        if np.linalg.norm(np.cross(XB[sel[1]] - XB[sel[0]], XB[sel[2]] - XB[sel[0]])) < 1e-4:
            continue
        s, A, b = _umeyama(XB[sel], XA[sel])
        inl = np.linalg.norm(s * XB @ A.T + b - XA, axis=1) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 6:
        return None
    for _ in range(3):
        s, A, b = _umeyama(XB[best], XA[best])
        best = np.linalg.norm(s * XB @ A.T + b - XA, axis=1) < thr
        if best.sum() < 6:
            return None
    spread = float(np.sqrt(np.sum(XB[best].var(0))))
    return float(s), int(best.sum()), spread


def timing_check(m: cmodel.Model, order: list[str], T: np.ndarray, knots_t: list[float], knots_s: list[float],
                 crosses: list[dict] | None = None, min_part_m: float = 2.0,
                 min_part_frames: int = 8, min_shared: int = 20, min_corr: int = 20, min_spread_m: float = 1.0,
                 warn_frac: float = 0.08) -> dict:
    """동선 시간 검사 + 구간 축척 추정. 고정점 구간 I (knots_t[a]~knots_t[a+1]) 마다 k_I = 동선 간격 / 진짜 간격 (상대값).
      조각 안: log(동선 거리 / 모델 거리) = log k_I - log σ_조각 (σ = 모델 축척, 조각마다 하나)
      조각 사이: 반대 방향 짝(crosses)의 같은 특징점 3D 점끼리 닮음 변환 축척 = σ_A / σ_B
    가중 최소제곱 (가중 = 동선 거리, 대응 수), 기준 = 구간 동선 거리 가중 평균 log k = 0.
    돌려줌 dict: intervals [{t0, t1, k, n_parts, linked}], segments, links, spread (최대/최소 k - 1), warn, ..."""
    idx = {nm: k for k, nm in enumerate(order)}
    ims = {idx[im.name]: im for im in m.images.values() if im.name in idx}
    segs = rigid_segments(m, order, min_shared=min_shared)
    seg_of = {k: s for s, ks in enumerate(segs) for k in ks}
    kt, ks = [float(x) for x in knots_t], [float(x) for x in knots_s]
    nI = max(0, len(kt) - 1)

    def s_at(t):
        return float(np.interp(t, kt, ks)) if kt else 0.0

    def interval(t):
        if nI == 0:
            return None
        return int(min(nI - 1, max(0, np.searchsorted(kt, t, "right") - 1)))
    parts = []
    for s, kk in enumerate(segs):
        C = np.array([ims[k].center for k in kk])
        a = _arc(C)
        lab = np.array([interval(T[k]) if interval(T[k]) is not None else -1 for k in kk])
        for I in sorted(set(lab.tolist()) - {-1}):
            sel = np.flatnonzero(lab == I)
            if len(sel) < min_part_frames:
                continue
            k0, k1 = kk[sel[0]], kk[sel[-1]]
            dr = abs(s_at(T[k1]) - s_at(T[k0]))
            da = a[sel[-1]] - a[sel[0]]
            if dr < min_part_m or da <= 1e-6:
                continue
            parts.append({"segment": s, "interval": I, "frames": [order[k0], order[k1]], "route_m": round(dr, 3),
                          "model_m": round(float(da), 3), "w": min(dr, da)})
    links = []
    if crosses:
        pts = {}                                        # (seg A, seg B) -> [(XA, XB)]
        for c in crosses:
            i, j = c["i"], c["j"]
            if i not in ims or j not in ims or seg_of.get(i) is None or seg_of.get(j) is None:
                continue
            sA, sB = seg_of[i], seg_of[j]
            if sA == sB:
                continue
            pa, pb = ims[i].pid, ims[j].pid
            for ki, kj in zip(*c["kp"]):
                if ki < len(pa) and kj < len(pb) and pa[ki] >= 0 and pb[kj] >= 0 and pa[ki] != pb[kj]:
                    key, xa, xb = ((sA, sB), m.points[int(pa[ki])].xyz, m.points[int(pb[kj])].xyz) if sA < sB else \
                        ((sB, sA), m.points[int(pb[kj])].xyz, m.points[int(pa[ki])].xyz)
                    pts.setdefault(key, []).append((xa, xb))
        for (sA, sB), lst in sorted(pts.items()):
            XA, XB = np.array([p[0] for p in lst]), np.array([p[1] for p in lst])
            r = _sim3_scale(XA, XB)
            ok = r is not None and r[1] >= min_corr and r[2] >= min_spread_m
            links.append({"a": sA, "b": sB, "corr": len(lst), "scale": None if r is None else round(r[0], 4),
                          "inliers": None if r is None else r[1], "spread_m": None if r is None else round(r[2], 2),
                          "used": bool(ok)})
    # 미지수: log k (nI) + log σ (조각 수). 관측 parts, links. 기준: Σ w log k = 0
    nS = len(segs)
    rows, rhs, wts = [], [], []
    for p in parts:
        r = np.zeros(nI + nS)
        r[p["interval"]] = 1.0
        r[nI + p["segment"]] = -1.0
        rows.append(r); rhs.append(math.log(p["route_m"] / p["model_m"])); wts.append(math.sqrt(p["w"]))
    for lk in links:
        if lk["used"]:
            r = np.zeros(nI + nS)
            r[nI + lk["a"]] = 1.0
            r[nI + lk["b"]] = -1.0
            rows.append(r); rhs.append(math.log(lk["scale"])); wts.append(math.sqrt(lk["inliers"]))
    # 연결: 구간-조각 이분 그래프 (parts) + 조각-조각 (links). 가장 큰 덩어리만 비교
    par = list(range(nI + nS))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for p in parts:
        par[f(p["interval"])] = f(nI + p["segment"])
    for lk in links:
        if lk["used"]:
            par[f(nI + lk["a"])] = f(nI + lk["b"])
    observed = sorted({p["interval"] for p in parts})
    comp = {}
    for I in observed:
        comp.setdefault(f(I), []).append(I)
    main = max(comp.values(), key=lambda v: (len(v), sum(ks[I + 1] - ks[I] for I in v)), default=[])
    logk = np.full(nI, np.nan)
    if rows and main:
        rw = np.array(wts)
        Aw = np.array(rows) * rw[:, None]
        bw = np.array(rhs) * rw
        g = np.zeros(nI + nS)
        for I in main:
            g[I] = abs(ks[I + 1] - ks[I])
        g /= max(g.sum(), 1e-9)
        Aw = np.vstack([Aw, 10.0 * g])
        bw = np.r_[bw, 0.0]
        x = np.linalg.lstsq(Aw, bw, rcond=None)[0]
        for I in main:
            logk[I] = x[I]
    ivs = []
    for I in range(nI):
        ivs.append({"t0": kt[I], "t1": kt[I + 1], "route_m": round(abs(ks[I + 1] - ks[I]), 3),
                    "k": None if not np.isfinite(logk[I]) else round(float(math.exp(logk[I])), 4),
                    "n_parts": sum(1 for p in parts if p["interval"] == I)})
    ksel = [math.exp(v) for v in logk if np.isfinite(v)]
    spread = (max(ksel) / min(ksel) - 1.0) if len(ksel) >= 2 else 0.0
    return {"intervals": ivs, "segments": [[order[s[0]], order[s[-1]], len(s)] for s in segs], "parts": parts,
            "links": links, "spread": round(spread, 4), "warn": bool(spread > warn_frac),
            "warn_frac": warn_frac, "compared_intervals": len(ksel)}


def retime_knots(knots_t: list[float], knots_s: list[float], ks: list[float | None]) -> list[float]:
    """구간 k (동선 간격 / 진짜 간격) 로 고정점의 선 위 거리를 다시 나눔: 구간 진짜 거리 ∝ 동선 거리 / k,
    첫·마지막 고정점 거리는 그대로 (선 전체 길이 유지). k 가 없는(비교 못 한) 구간은 1 (동선 그대로)."""
    d = np.diff(np.asarray(knots_s, float))
    kk = np.array([1.0 if k is None else float(k) for k in ks])
    nd = d / kk
    tot = d.sum()
    if abs(nd.sum()) < 1e-12:
        return [float(x) for x in knots_s]
    nd *= tot / nd.sum()
    return [float(x) for x in np.r_[knots_s[0], knots_s[0] + np.cumsum(nd)]]


def anchor_time_shifts(knots_t: list[float], knots_s: list[float], new_s: list[float]) -> list[float]:
    """다시 나눈 동선(new_s, 같은 시간 knots_t) 에서 원래 고정점 거리 knots_s[a] 에 닿는 시간 - 원래 시간."""
    t = np.asarray(knots_t, float)
    ns = np.asarray(new_s, float)
    out = []
    for a, s in enumerate(knots_s):
        if np.all(np.diff(ns) >= 0):
            ta = float(np.interp(s, ns, t))
        else:
            ta = float(t[a])
        out.append(round(ta - float(t[a]), 3))
    return out
