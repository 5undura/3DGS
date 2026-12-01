"""재방문(같은 곳을 다시 찍은 사진) 연결 다시 고르기 + 일관성 재기. numpy + OpenCV + sqlite 만.

복도 1 실제 영상 (docs/RESULT_5070_CORRIDOR12.md 3-4): 짝 검증이 1차 기준 자세가 없는 사진의 먼 짝을 모두 지워
(43,859개 중 20,491개 "기준 없음") 두 번의 방문이 15~20 cm 어긋나 놓임 = 소화전·대피도 이중상. PSNR·진단은 통과.
팀원 스크립트 experiments/real_corridor12/1_refine_poses.py 를 옮김:

  select   db.db 의 먼 짝(이름 순 seq_keep 장 넘게 떨어짐)을 2차 모델로 다시 봄. 일치점 중 두 사진 모두 3D 점이 있는 것이
           min_points 개 이상이면 그 3D 점끼리 거리 중앙값 < max_offset_m 인 짝만 남김 (= 같은 곳).
           대피도·안내문처럼 다른 곳에 똑같이 붙은 것(닮은 다른 곳)은 1 m 넘게 떨어져 있어 빠짐 (복도 1: 9,040개 뺌).
           3D 점이 부족하면 지금 자세의 에피폴라 오차 < epi_keep_px 일 때만 남김. 두 사진 중 하나라도 모델에 없으면 뺌
  measure  남긴 "같은 곳" 짝의 에피폴라 오차 (px) — 이중상이면 크다 (복도 1 보정 전 중앙 25~59 px, 보정 후 0.8~0.9 px)
           + 3D 어긋남 (m): 두 방문이 이어져 있으면 같은 3D 점이라 0. 두 방문이 따로 삼각측량돼 어긋나면 그 거리 = 이중상 크기.
           어긋남이 두 사진의 기선 방향(복도를 따라 걸으며 앞을 봄)이면 에피폴라 오차로는 안 보임 (합성 재방문 장면: 20 cm 어긋났는데
           0.5 px) -> 둘 다 봄 (experiments/real_fixes/RESULTS_register.md)
  align_back  보정한 모델을 원래 좌표에 닮음 변환으로 (크게 움직인 카메라를 빼며 6번)

register 의 재방문 보정 (refine_revisits) 과 diagnose 의 재방문 일관성 검사가 같이 씀.
"""
from __future__ import annotations

import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import model as cmodel
from .pair_verify import MAX_ID, camera_to_cv, transform_model

MIN_POINTS = 10          # 3D 어긋남을 재려면 두 사진 모두 3D 점이 있는 일치점이 이만큼
MIN_BASELINE = 0.03      # 기선이 이보다 짧으면(모델 단위) 에피폴라 오차를 안 잼 (방향이 안 정해짐)


@dataclass
class PairData:
    names: dict[int, str]                    # image_id -> 이름
    order: dict[int, int]                    # image_id -> 이름 순 번호 (= 시간 순)
    kp: dict[int, np.ndarray]                # image_id -> 왜곡 없앤 정규 좌표 (N,2)
    pairs: dict[int, tuple[int, int, np.ndarray]] = field(default_factory=dict)   # pair_id -> (id1, id2, 일치 (M,2))


def seq_no(name: str) -> int | None:
    """f_<순번>_<원본 프레임>.jpg 의 순번 (보고서의 #300 같은 번호)."""
    a = Path(name).name.split("_")
    try:
        return int(a[1])
    except (IndexError, ValueError):
        return None


def read_pairs(db_path: Path, cam: cmodel.Camera, min_inliers: int = 15, min_gap: int = 0) -> PairData:
    """DB 의 two_view_geometries 중 inlier min_inliers 이상이고 이름 순 간격이 min_gap 넘는 짝 + 그 사진들의 특징점."""
    K, dist = camera_to_cv(cam)
    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as c:
        names = dict(c.execute("SELECT image_id, name FROM images"))
        order = {i: k for k, (n, i) in enumerate(sorted((n, i) for i, n in names.items()))}
        pairs = {}
        for pid, r, d in c.execute("SELECT pair_id, rows, data FROM two_view_geometries WHERE rows >= ?",
                                   (min_inliers,)):
            b = pid % MAX_ID
            a = (pid - b) // MAX_ID
            if a not in order or b not in order or abs(order[a] - order[b]) <= min_gap:
                continue
            pairs[pid] = (a, b, np.frombuffer(d, np.uint32).reshape(r, 2).copy())
        need = {i for a, b, _ in pairs.values() for i in (a, b)}
        kp = {}
        for i, r, cc, d in c.execute("SELECT image_id, rows, cols, data FROM keypoints"):
            if i in need and r:
                x = np.frombuffer(d, np.float32).reshape(r, cc)[:, :2].astype(np.float64)
                kp[i] = cv2.undistortPoints(x.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    return PairData(names, order, kp, pairs)


def epipolar_px(A: cmodel.Image, B: cmodel.Image, xa: np.ndarray, xb: np.ndarray, focal: float,
                min_baseline: float = MIN_BASELINE) -> float:
    """두 사진의 자세로 만든 에피폴라선과 일치점(정규 좌표)의 거리 중앙값 (px, 양쪽 합친 Sampson 꼴). 기선이 짧으면 nan."""
    Ra, Rb = A.R, B.R
    R = Rb @ Ra.T
    t = B.t - R @ A.t
    n = float(np.linalg.norm(t))
    if n < min_baseline or len(xa) == 0:
        return float("nan")
    t = t / n
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
    x1 = np.c_[xa, np.ones(len(xa))]
    x2 = np.c_[xb, np.ones(len(xb))]
    l2, l1 = x1 @ E.T, x2 @ E
    d = np.abs(np.sum(x2 * l2, 1)) / np.sqrt(l2[:, 0] ** 2 + l2[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2 + 1e-18)
    return float(np.median(d) * focal)


def _point_lookup(model: cmodel.Model):
    if not model.points:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    ids = np.fromiter(model.points.keys(), np.int64, len(model.points))
    xyz = np.array([p.xyz for p in model.points.values()], float)
    o = np.argsort(ids)
    return ids[o], xyz[o]


def offset_3d(model_pts, A: cmodel.Image, B: cmodel.Image, m: np.ndarray, min_points: int = MIN_POINTS) -> float | None:
    """같은 특징점이 두 방문에서 각각 놓인 3D 점의 거리 중앙값 (모델 단위). 두 사진 모두 3D 점이 있는 일치점이 부족하면 None."""
    ids, xyz = model_pts
    if not len(ids) or len(A.pid) == 0 or len(B.pid) == 0:
        return None
    ok = (m[:, 0] < len(A.pid)) & (m[:, 1] < len(B.pid))
    m = m[ok]
    pa, pb = np.asarray(A.pid)[m[:, 0]], np.asarray(B.pid)[m[:, 1]]
    sel = (pa >= 0) & (pb >= 0)
    if sel.sum() < min_points:
        return None
    ia = np.clip(np.searchsorted(ids, pa[sel]), 0, len(ids) - 1)
    ib = np.clip(np.searchsorted(ids, pb[sel]), 0, len(ids) - 1)
    good = (ids[ia] == pa[sel]) & (ids[ib] == pb[sel])
    if good.sum() < min_points:
        return None
    return float(np.median(np.linalg.norm(xyz[ia[good]] - xyz[ib[good]], axis=1)))


def assess(model: cmodel.Model, pd: PairData, max_offset: float, min_points: int = MIN_POINTS,
           pids: list[int] | None = None) -> list[dict]:
    """짝마다 {"pid", "a", "b", "off", "epi", "kind"}. kind: same (3D 어긋남 < max_offset = 같은 곳),
    lookalike (닮은 다른 곳), unknown (3D 점 부족), missing (한쪽이 모델에 없음). 모델과 DB 의 image_id 가 같아야 함."""
    by_id = model.images
    cam = next(iter(model.cameras.values()))
    K, _ = camera_to_cv(cam)
    f = float(K[0, 0])
    pts = _point_lookup(model)
    out = []
    for pid in (pd.pairs if pids is None else pids):
        if pid not in pd.pairs:
            continue
        a, b, m = pd.pairs[pid]
        A, B = by_id.get(a), by_id.get(b)
        if A is None or B is None or A.name != pd.names[a] or B.name != pd.names[b]:
            out.append({"pid": pid, "a": a, "b": b, "off": None, "epi": float("nan"), "kind": "missing"})
            continue
        e = float("nan")
        if a in pd.kp and b in pd.kp:
            ok = (m[:, 0] < len(pd.kp[a])) & (m[:, 1] < len(pd.kp[b]))
            e = epipolar_px(A, B, pd.kp[a][m[ok, 0]], pd.kp[b][m[ok, 1]], f)
        off = offset_3d(pts, A, B, m, min_points)
        kind = "unknown" if off is None else "same" if off < max_offset else "lookalike"
        out.append({"pid": pid, "a": a, "b": b, "off": off, "epi": e, "kind": kind})
    return out


def select(recs: list[dict], epi_keep_px: float) -> tuple[list[int], list[int], dict]:
    """assess 결과 -> (지울 pair_id, 평가용 "같은 곳" pair_id, 통계). 3D 점 부족이면 에피폴라 오차로 판정."""
    drop, same = [], []
    st = defaultdict(int)
    for r in recs:
        k = r["kind"]
        if k == "same":
            same.append(r["pid"])
            st["kept_same_place"] += 1
        elif k == "lookalike":
            drop.append(r["pid"])
            st["drop_lookalike"] += 1
        elif k == "missing":
            drop.append(r["pid"])
            st["drop_not_registered"] += 1
        elif not math.isnan(r["epi"]) and r["epi"] < epi_keep_px:
            st["kept_epipolar"] += 1
        else:
            drop.append(r["pid"])
            st["drop_unchecked"] += 1
    st = {"far_pairs": len(recs), **dict(st), "dropped": len(drop)}
    return drop, same, st


def summarize(recs: list[dict], warn_px: float = 5.0) -> dict:
    """같은 곳 짝들의 에피폴라 오차·3D 어긋남 요약."""
    e = np.array([r["epi"] for r in recs if r["kind"] == "same" and not math.isnan(r["epi"])], float)
    if not len(e):
        return {"pairs": 0}
    o = np.array([r["off"] for r in recs if r["kind"] == "same" and r.get("off") is not None], float)
    out = {"pairs": int(len(e)), "median_px": round(float(np.median(e)), 2),
           "p90_px": round(float(np.percentile(e, 90)), 2), "over_10px_frac": round(float(np.mean(e > 10)), 4),
           "over_warn_frac": round(float(np.mean(e > warn_px)), 4), "warn_px": warn_px}
    if len(o):
        out.update({"off_median_m": round(float(np.median(o)), 4), "off_p90_m": round(float(np.percentile(o, 90)), 4)})
    return out


def blocks(recs: list[dict], names: dict[int, str], block: int = 50, warn_px: float = 5.0, min_pairs: int = 3,
           top: int = 10, warn_m: float | None = None) -> list[dict]:
    """같은 곳 짝을 사진 번호 block 장 단위 (예: #250대 ↔ #300대) 로 묶어 에피폴라 오차 중앙이 warn_px 넘거나
    3D 어긋남 중앙이 warn_m 넘는 묶음 (큰 순, 최대 top)."""
    g = defaultdict(list)
    for r in recs:
        if r["kind"] != "same" or math.isnan(r["epi"]):
            continue
        i, j = seq_no(names[r["a"]]), seq_no(names[r["b"]])
        if i is None or j is None:
            continue
        i, j = sorted((i, j))
        g[(i // block * block, j // block * block)].append((r["epi"], r.get("off") or 0.0))
    out = []
    for (a, b), v in g.items():
        if len(v) < min_pairs:
            continue
        me = float(np.median([x for x, _ in v]))
        mo = float(np.median([y for _, y in v]))
        if me > warn_px or (warn_m is not None and mo > warn_m):
            out.append({"a": f"#{a}~{a + block - 1}", "b": f"#{b}~{b + block - 1}", "pairs": len(v),
                        "median_px": round(me, 1), "off_median_m": round(mo, 3)})
    out.sort(key=lambda d: (-d["off_median_m"] if warn_m is not None else 0.0, -d["median_px"]))
    return out[:top]


def delete_pairs(db_path: Path, pids: list[int]) -> None:
    with closing(sqlite3.connect(str(db_path))) as c, c:
        c.executemany("DELETE FROM two_view_geometries WHERE pair_id=?", [(int(p),) for p in pids])


def umeyama(X: np.ndarray, Y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Y ~= s R X + t (닮음 변환, 최소제곱)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / max(np.mean(np.sum(Xc ** 2, 1)), 1e-18))
    return s, R, my - s * R @ mx


def align_back(new: cmodel.Model, base: cmodel.Model, iters: int = 6, keep_pct: float = 60.0,
               min_keep: float = 0.1) -> tuple[cmodel.Model, dict]:
    """new 를 base 좌표로 (같은 이름 카메라 중심끼리 닮음 변환). 크게 움직인 카메라를 빼며 iters 번:
    다음 번에는 남는 차이가 max(keep_pct 백분위, min_keep) 이하인 카메라만 씀. 돌려줌 (변환한 모델, 통계)."""
    bn = {im.name: im.center for im in base.images.values()}
    ims = [im for im in new.images.values() if im.name in bn]
    if len(ims) < 3:
        raise ValueError(f"보정 전 모델과 겹치는 사진 {len(ims)}장")
    X = np.array([im.center for im in ims])
    Y = np.array([bn[im.name] for im in ims])
    w = np.ones(len(X), bool)
    for _ in range(iters):
        s, R, t = umeyama(X[w], Y[w])
        r = np.linalg.norm(s * X @ R.T + t - Y, axis=1)
        w = r <= max(np.percentile(r, keep_pct), min_keep)
        if w.sum() < 3:
            w = np.argsort(r)[:3]
            w = np.isin(np.arange(len(r)), w)
    return transform_model(new, s, R, t), {
        "scale": round(s, 5), "common": len(ims), "moved_median": round(float(np.median(r)), 4),
        "moved_p95": round(float(np.percentile(r, 95)), 4), "moved_max": round(float(r.max()), 4)}
