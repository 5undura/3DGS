"""벽 바탕층을 맞춘 벽 면(walls/planes.json) 위에 깔기 (fill.walls = "fitted").

예전 벽 바탕층(backdrop.samples_from_plan/points 의 WALL)은 도면 다각형 경계·점 추정 평면 위라 복도 1 에서 80% 가 실제 벽과
5 cm 넘게 어긋났고, 1/4 크기 사진 6장 중간값 색이라 흐려서 반투명 벽 스플랫 뒤로 비치면 뭉개져 보였음 (그래서 holes_only).
여기서는
- 면: walls 단계가 정합 점으로 맞춘 면 (fit source 가 seed 와 같은 기준, stages/walls.seed_sources). 모델 좌표 그대로
  (walls 단계가 scale_cue.plan_for_section 으로 만든 면이라 도면 크기 추정 배율도 이미 들어 있음).
- 어디에: 면을 cell 칸으로 나눠 repair.seethrough_cells 로 '학습 카메라가 본 칸' 중 '학습 스플랫이 안 덮은 칸'
  (면 띠 래스터 -> ±0.3 m -> 학습 카메라 광선, wall_seethrough 와 같은 판정). judge = "novel" (12-04 기본) 이면 더해서
  repair.novel_bad_cells 로 '새 시점'(학습 카메라를 옆 ±0.5 m·위아래 ±0.3 m·좌우 ±30도·아래로 돌린 곳, repair.novel_views)
  광선의 novel_frac 이상이 덮임 < min_cover 인 judge_cell 칸도 (새 시점만 본 칸 포함). 학습 시점만으로는 겹친 반투명 스플랫이
  불투명해 보여 복도 1·2 에서 원판이 1~2만 개뿐이었음. 새 시점으로만 비치는 칸은 면 가장자리·문 구멍에서 novel_edge(15 cm) 안이면 뺌
  (모서리는 옆 면 스플랫이 가려 주는데 덮임 구간(면 앞 6 cm) 밖이라 비친다고 나옴). 둘레로 dilate 칸 넓힘 (본 칸 안에서만).
- 면 종류: kinds (기본 벽만). fill.wall_floor_ceiling 이면 맞춘 바닥·천장 면에도 같은 원판 (stages/fill.py 가 정함).
  문 구멍(Plane.holes)과 그 가장자리 spacing/2 안, 면 범위 밖에는 안 둠.
- 위치: 면에서 behind 만큼 바깥(방 밖 쪽, -n). 실제 벽 스플랫 앞에 서지 않게.
- 색: walls.facetex 사진 투영 텍스처 (노출 이득 보정 + 상위 보기 중앙값, 텍셀 = spacing, 피라미드로 앨리어싱 방지).
  텍스처가 못 본 샘플은 같은 면의 가장 가까운 사진 텍셀 색, 면에 사진 텍셀이 하나도 없으면 안 둠.
- 모양: 면에 붙은 납작한 원판 (축 U, V, n), 불투명 0.99, 지름 방향 σ = 0.6 x spacing, 두께 σ 0.2 mm, f_rest 0.

공개 API
  wall_backdrop(train, planes, use_ids, model, image_dir, *, cameras=None, judge="novel", views=None, kinds=("wall",), ...)
      -> (GaussianPly, info)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from .. import plyio
from ..walls.planes import WALL, Plane

BEHIND = 0.015       # 면 뒤로 (m)
SPACING = 0.025      # 원판 간격 (m)
CELL = 0.05          # 덮임 판정 칸 (m)
MIN_COVER = 0.5      # 덮임이 이보다 낮은 칸 (wall_seethrough 와 같음)
DILATE = 1           # 구멍 칸 둘레로 넓히는 칸 수
JUDGES = ("novel", "train")
NOVEL_FRAC = 1 / 3   # 새 시점 광선 중 이 비율 이상이 덮임 < min_cover 면 바탕층
JUDGE_CELL = 0.10    # 새 시점 판정 칸 (m). 광선 수 = 칸 수 x 3 이라 cell 보다 크게
NOVEL_EDGE = 0.15    # 새 시점으로만 비치는 칸은 면 가장자리·문 구멍에서 이 거리 안이면 안 깜 (모서리: 옆 면 스플랫이 가려 주는데
                     # 면 앞 6 cm 밖이라 덮임으로 안 셈 -> 정상 장면 B 에서 새 원판의 61% 가 모서리 10 cm 안, 테스트 -0.27 dB)


def _to_grid(a: np.ndarray, nv: int, nu: int, cell: float, judge_cell: float) -> np.ndarray:
    """judge_cell 격자 bool (nv', nu') -> cell 격자 (nv, nu): 칸 중심이 든 큰 칸 값."""
    iv = np.clip(((np.arange(nv) + 0.5) * cell / judge_cell).astype(int), 0, a.shape[0] - 1)
    iu = np.clip(((np.arange(nu) + 0.5) * cell / judge_cell).astype(int), 0, a.shape[1] - 1)
    return a[np.ix_(iv, iu)]


def _sub_samples(bad: np.ndarray, cell: float, spacing: float) -> np.ndarray:
    """구멍 칸 (nv,nu) 안의 원판 위치 uv (n,2): 칸마다 k x k 개, k = round(cell / spacing)."""
    k = max(1, int(round(cell / spacing)))
    iv, iu = np.nonzero(bad)
    if len(iu) == 0:
        return np.zeros((0, 2))
    o = (np.arange(k) + 0.5) * (cell / k)
    ou, ov = [m.ravel() for m in np.meshgrid(o, o)]
    u = (iu[:, None] * cell + ou[None]).ravel()
    v = (iv[:, None] * cell + ov[None]).ravel()
    return np.stack([u, v], 1)


def _away_from_holes(pl: Plane, uv: np.ndarray, margin: float) -> np.ndarray:
    ok = pl.contains_uv(uv)
    for (u0, u1, v0, v1) in pl.holes:
        ok &= ~((uv[:, 0] > u0 - margin) & (uv[:, 0] < u1 + margin) & (uv[:, 1] > v0 - margin) & (uv[:, 1] < v1 + margin))
    return ok


def _dilate(bad: np.ndarray, allowed: np.ndarray, n: int) -> np.ndarray:
    if n <= 0 or not bad.any():
        return bad & allowed
    from scipy import ndimage as ndi
    return ndi.binary_dilation(bad, np.ones((3, 3), bool), iterations=n) & allowed


def _colors(tex, uv: np.ndarray) -> np.ndarray | None:
    """텍스처 색 (n,3) 0..1. 못 본 샘플은 가장 가까운 사진 텍셀. 사진 텍셀이 없으면 None."""
    from scipy.spatial import cKDTree
    from ..walls.facetex import SRC_NONE

    known = tex.inside & (tex.source != SRC_NONE)
    if not known.any():
        return None
    rgb, src = tex.sample(uv)
    miss = src == SRC_NONE
    if miss.any():
        ki, kj = np.nonzero(known)
        kuv = np.stack([(kj + 0.5) * tex.res, (ki + 0.5) * tex.res], 1)
        nn = cKDTree(kuv).query(uv[miss])[1]
        rgb[miss] = tex.image[ki[nn], kj[nn]].astype(np.float64)
    return np.clip(rgb / 255.0, 0, 1)


def to_disc_splats(P: np.ndarray, planes_n: np.ndarray, U: np.ndarray, V: np.ndarray, rgb: np.ndarray,
                   spacing: float, names: list[str]) -> plyio.GaussianPly:
    """면에 붙은 불투명 원판 (속성 순서 = names)."""
    Rm = np.stack([U, V, planes_n], 2)
    q = plyio.mat_to_quat(Rm)
    ply = plyio.make(len(P), names, ["comment IndoorGS wall backdrop (fitted planes)"])
    d = ply.data
    for i in range(3):
        d[f"f_dc_{i}"] = (rgb[:, i] - 0.5) / plyio.SH_C0
    d["opacity"] = np.log(0.99 / 0.01)
    for i in range(4):
        d[f"rot_{i}"] = q[:, i]
    d["scale_0"] = np.log(0.6 * spacing)
    d["scale_1"] = np.log(0.6 * spacing)
    d["scale_2"] = np.log(2e-4)
    for i, k in enumerate("xyz"):
        d[k] = P[:, i]
    return ply


def wall_backdrop(train: plyio.GaussianPly, planes: list[Plane], use_ids, model, image_dir, *, cameras=None,
                  behind: float = BEHIND, spacing: float = SPACING, cell: float = CELL, min_cover: float = MIN_COVER,
                  dilate: int = DILATE, max_view_dist: float = 12.0, tex_max_cameras: int = 300,
                  names: list[str] | None = None, textures: dict | None = None, judge: str = "novel",
                  views: dict | None = None, novel_frac: float = NOVEL_FRAC, judge_cell: float = JUDGE_CELL,
                  novel_edge: float = NOVEL_EDGE, kinds=(WALL,), log: Callable = lambda m: None) -> tuple[plyio.GaussianPly, dict]:
    """planes: 모든 면 (가림 판정용, 모델 좌표). use_ids: 바탕층을 깔 면 id (맞춘 면, kinds 종류만). model: colmap.model.Model.
    cameras: 카메라 중심 (M,3), None 이면 model 의 사진 중심. textures: {id: FaceTexture} 를 주면 사진 투영을 건너뜀 (시험용).
    judge: "novel" (학습 시점 + 새 시점) | "train" (학습 시점만, 12-03 까지). views: repair.novel_views 결과, None 이면
    model 사진 (중심·방향, cameras 를 줬으면 그 중심 + 동선 방향) 으로 만듦.
    돌려줌 (바탕층 PLY (names 순서), info)."""
    from ..walls import facetex, repair

    if judge not in JUDGES:
        raise ValueError(f"judge 는 {JUDGES}")
    names = names or train.names
    rots = None
    if cameras is None:
        ims = list(model.images.values()) if model.images else []
        cameras = np.array([im.center for im in ims]) if ims else np.zeros((0, 3))
        rots = np.array([im.R for im in ims]) if ims else None
    cams = np.asarray(cameras, float).reshape(-1, 3)
    use = set(use_ids)
    todo = [(j, p) for j, p in enumerate(planes) if p.kind in kinds and p.id in use]
    if judge == "novel" and views is None and len(cams):
        views = repair.novel_views(cams, rots, planes)
    info: dict = {"mode": "fitted", "behind_m": behind, "spacing_m": spacing, "cell_m": cell, "min_cover": min_cover,
                  "dilate": dilate, "judge": judge, "planes_used": [p.id for _, p in todo], "faces": {}}
    if judge == "novel":
        info.update(novel_frac=round(novel_frac, 3), judge_cell_m=judge_cell, novel_edge_m=novel_edge,
                    novel_views=int(len((views or {}).get("pos", []))))
    per: list[tuple[Plane, np.ndarray]] = []
    for j, pl in todo:
        r = repair.seethrough_cells(train, planes, j, cams if len(cams) else None, cell=cell, min_cover=min_cover,
                                    max_view_dist=max_view_dist)
        bad = r["bad"] & r["seen"]
        seen = r["seen"]
        n_train = int(bad.sum())
        if judge == "novel" and views is not None and len(views.get("pos", [])):
            nb, ns = repair.novel_bad_cells(train, planes, j, views, cell=judge_cell, min_cover=min_cover,
                                            frac=novel_frac, max_view_dist=min(max_view_dist, 8.0))
            k = int(np.ceil(novel_edge / judge_cell - 1e-9))
            if k > 0 and nb.any():
                from scipy import ndimage as ndi
                core = ndi.binary_erosion(repair._Grid(pl, judge_cell).inside, np.ones((3, 3), bool), iterations=k,
                                          border_value=0)
                nb = nb & core
            ns_f = _to_grid(ns, r["nv"], r["nu"], cell, judge_cell) & r["inside"]
            nb_f = _to_grid(nb, r["nv"], r["nu"], cell, judge_cell) & ns_f
            seen = seen | ns_f
            bad = bad | nb_f
        grown = _dilate(bad, seen, dilate)
        uv = _sub_samples(grown, cell, spacing)
        if len(uv):
            uv = uv[_away_from_holes(pl, uv, 0.5 * spacing)]
        a = cell * cell
        info["faces"][pl.id] = {"kind": pl.kind, "seen_m2": round(float(seen.sum()) * a, 3),
                                "seethrough_m2": round(float(bad.sum()) * a, 3),
                                "seethrough_train_m2": round(n_train * a, 3),
                                "backdrop_m2": round(float(grown.sum()) * a, 3), "samples": int(len(uv))}
        if len(uv):
            per.append((pl, uv))
    if per and textures is None:
        textures = facetex.build_face_textures(planes, model, image_dir, res=spacing, inpaint=False,
                                               faces=[p.id for p, _ in per], max_cameras=tex_max_cameras)
    Ps, Ns, Us, Vs, Cs = [], [], [], [], []
    for pl, uv in per:
        tex = (textures or {}).get(pl.id)
        rgb = _colors(tex, uv) if tex is not None else None
        if rgb is None:
            info["faces"][pl.id]["skipped"] = "사진 텍셀 없음"
            info["faces"][pl.id]["samples"] = 0
            continue
        X = pl.point(uv[:, 0], uv[:, 1])
        X = X - (pl.signed_dist(X) + behind)[:, None] * pl.n          # 면 위로 투영한 뒤 behind 만큼 바깥
        Ps.append(X)
        Ns.append(np.tile(pl.n, (len(X), 1)))
        Us.append(np.tile(pl.U, (len(X), 1)))
        Vs.append(np.tile(np.cross(pl.n, pl.U), (len(X), 1)))
        Cs.append(rgb)
    if Ps:
        out = to_disc_splats(np.concatenate(Ps), np.concatenate(Ns), np.concatenate(Us), np.concatenate(Vs),
                             np.concatenate(Cs), spacing, names)
    else:
        out = plyio.make(0, names, ["comment IndoorGS wall backdrop (fitted planes)"])
    info["added"] = int(out.n)
    info["seethrough_m2"] = round(sum(f["seethrough_m2"] for f in info["faces"].values()), 3)
    info["seethrough_train_m2"] = round(sum(f["seethrough_train_m2"] for f in info["faces"].values()), 3)
    info["seen_m2"] = round(sum(f["seen_m2"] for f in info["faces"].values()), 3)
    jt = (f" (학습 시점만으로는 {info['seethrough_train_m2']:.2f} m², 새 시점 {info.get('novel_views', 0)}개 판정 더함)"
          if judge == "novel" else " (학습 시점 판정)")
    log(f"바탕층 원판(맞춘 면 {len(todo)}개): 본 넓이 {info['seen_m2']:.2f} m² 중 비치는 곳 {info['seethrough_m2']:.2f} m²{jt} "
        f"-> 원판 {info['added']:,}개 (면 뒤 {behind * 100:.1f} cm, 간격 {spacing * 100:.1f} cm)")
    return out, info
