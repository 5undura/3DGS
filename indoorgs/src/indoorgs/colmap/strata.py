"""후보 짝을 거리 띠별로 솎아 고르기 (register.candidates: strata). spatial_matcher 대신 matches_importer --match_type pairs.

COLMAP 4.2.1 spatial_matcher (controllers/pairing.cc SpatialPairGenerator) 는 사진마다 위치가 가까운 순
max_num_neighbors 장 (faiss kNN, max_distance 넘으면 끊음)을 고른다. 촘촘한 영상(1,380장)에서는 가까운 300장이
수 m 안에서 다 차서, 모델을 멀리서 이어 주는 먼 짝(복도 끝을 같은 방향으로 보는 짝 등)이 빠진다
(prior_matching/RESULTS.md 결론 4: 6 m·80장은 7번 중 6번 실패).

여기서는 위치 제약(priors.json, 수평 거리만 = spatial ignore_z 1 과 같음)으로:
  - 앞뒤 seq_overlap 장 안의 짝은 뺌 (sequential_matcher 가 이미 매칭)
  - 거리 near_m 안: 모두
  - near_m ~ max_distance: band_m 너비 띠마다, 사진 i 의 후보(i 보다 뒤 사진, 순서대로) 중 every 장에 1장만.
    (순번 + i) % every == 0 으로 골라 사진마다 다른 후보가 뽑히게 (띠 전체로는 고르게 덮음)
돌려주는 짝은 (i, j), i < j (이름 순 = 시간 순 번호).
"""
from __future__ import annotations

import math

import numpy as np


def strata_pairs(P: np.ndarray, seq_overlap: int, near_m: float, band_m: float, max_distance: float,
                 every: int) -> tuple[list[tuple[int, int]], dict]:
    """P: (N,2|3) 위치 (시간 순, 위치 없으면 nan). 돌려줌: (짝 목록, 띠별 짝 수 통계)."""
    P = np.asarray(P, float)[:, :2]
    n = len(P)
    every = max(1, int(every))
    band_m = max(1e-6, float(band_m))
    n_bands = max(0, math.ceil((max_distance - near_m) / band_m))
    counts = {"near": 0, **{f"band{b}": 0 for b in range(1, n_bands + 1)}}
    cand = {"near": 0, **{f"band{b}": 0 for b in range(1, n_bands + 1)}}
    pairs: list[tuple[int, int]] = []
    ok = ~np.isnan(P).any(axis=1)
    for i in range(n):
        if not ok[i]:
            continue
        j0 = i + seq_overlap + 1
        if j0 >= n:
            break
        js = np.arange(j0, n)
        js = js[ok[js]]
        d = np.linalg.norm(P[js] - P[i], axis=1)
        near = js[d <= near_m]
        pairs.extend((i, int(j)) for j in near)
        counts["near"] += len(near)
        cand["near"] += len(near)
        for b in range(1, n_bands + 1):
            lo, hi = near_m + (b - 1) * band_m, min(max_distance, near_m + b * band_m)
            jb = js[(d > lo) & (d <= hi)]
            cand[f"band{b}"] += len(jb)
            keep = [int(j) for r, j in enumerate(jb) if (r + i) % every == 0]
            pairs.extend((i, j) for j in keep)
            counts[f"band{b}"] += len(keep)
    pairs.sort()
    return pairs, {"pairs": len(pairs), "per_band": counts, "candidates_per_band": cand,
                   "near_m": near_m, "band_m": band_m, "max_distance": max_distance, "every": every,
                   "seq_overlap": seq_overlap}


def priors_positions(priors: dict, names: list[str]) -> np.ndarray:
    """priors.json -> 이름 순서대로 위치 (없으면 nan)."""
    m = {f["image"]: f["xyz"] for f in priors.get("frames", [])}
    return np.array([m.get(nm, [np.nan, np.nan, np.nan]) for nm in names], float)
