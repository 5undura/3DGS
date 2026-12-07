"""Thin out candidate pairs by distance band (register.candidates: strata). matches_importer --match_type pairs instead
of spatial_matcher.

COLMAP 4.2.1 spatial_matcher (controllers/pairing.cc SpatialPairGenerator) picks, per image, the max_num_neighbors
nearest by position (faiss kNN, cut beyond max_distance). In dense video (1,380 images) the nearest 300 all fall within
a few m, so the distant pairs that tie the model together (e.g. pairs looking down a corridor end in the same direction)
are missed (prior_matching/RESULTS.md conclusion 4: 6 m / 80 images failed 6 of 7 runs).

Here, using position priors (priors.json, horizontal distance only = same as spatial ignore_z 1):
  - pairs within seq_overlap images are skipped (sequential_matcher already matched them)
  - within near_m: all
  - near_m ~ max_distance: per band of width band_m, only 1 in every images of image i's candidates (later images, in
    order). Chosen by (index + i) % every == 0 so each image gets different candidates (the band as a whole is evenly
    covered)
Returned pairs are (i, j), i < j (name order = time-order indices).
"""
from __future__ import annotations

import math

import numpy as np


def strata_pairs(P: np.ndarray, seq_overlap: int, near_m: float, band_m: float, max_distance: float,
                 every: int) -> tuple[list[tuple[int, int]], dict]:
    """P: (N,2|3) positions (time order, nan if none). Returns (pair list, pair count stats per band)."""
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
    """priors.json -> positions in name order (nan if none)."""
    m = {f["image"]: f["xyz"] for f in priors.get("frames", [])}
    return np.array([m.get(nm, [np.nan, np.nan, np.nan]) for nm in names], float)
