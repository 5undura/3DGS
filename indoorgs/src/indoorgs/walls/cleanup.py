"""Automatic post-training splat cleanup (no user input, CPU only, 3-6M splats in tens of seconds).

Problems seen in VR (corridor 1, Brush/LichtFeld): stripes on walls at grazing angles (needles ~16%), see-through
walls, floaters in rooms, colors popping as the view changes. This module fixes the ones that can be fixed from the
splats alone, independent of planes. (Floaters behind walls: snap.remove_behind_walls; see-through planes: repair.)

# ---------------------------------------------------------------------------
# Attribution (Apache License 2.0): some ideas in remove_floaters are adapted from splat-repair
#   splat-repair, Copyright 2026 Nicolas Drum, https://github.com/NicolasDrum/splat-repair
#   core/splatcore/cleanup.py, commit cef0d2c7ed9c44402bb59ec22b980117fa4c4162 (2026-11-26).
#   Notice in indoorgs/NOTICE, license text in indoorgs/licenses/Apache-2.0.txt.
# Adapted:
#   - "isolation alone is not evidence": kNN-distance isolation removes only **together** with faintness (low opacity)
#     or bulk (cleanup.analyse v_iso x max(v_faint, v_bulk)). Here an AND of two thresholds instead of soft scores
#     (conservative, easy to explain).
#   - "detached small clusters": connected components from cleanup._detached. The original removes components smaller
#     than 0.1% of the total (max 5000) in a Gaussian kNN graph (distance < reach x median spacing or 2σ touch).
#     Here components of a voxel (default 10 cm) 26-neighbour graph, with a much smaller cap (default min(300, max(20,
#     5e-5 N))), since hanging signs and lights indoors are hundreds to thousands of splats.
#   Not ported: hidden/fringe/reveal measured by GPU rendering (fog seen from below - indoors 'below' is the floor,
#   not applicable).
# New in IndoorGS: fog in front of cameras (cameras), plane protection (planes), rooms only (plan), voxel kNN isolation.
# Criteria C (see-through) and D (air) and their values are ported from tools/fill/clean_section.py in this repo
# (cleanup used on real corridor 1 data) (see_through_votes, remove_floaters model=). Fixed in meters by multiplying
# scale S = camera height/0.67 ≈ 2.1 m (plan coords).
# split_needles target follows tools/flatten.py --aniso (cap on elongation along walls, help says 6 / code default 10):
# flatten cuts the long axis and loses length; here it is split into pieces and keeps its length.
# ---------------------------------------------------------------------------

Public API
  split_needles(ply, *, ratio=10, max_pieces=8, keep_volume=True, target=3, ...)  -> (ply, info)  split needles
  remove_floaters(ply, *, planes=None, plan=None, cameras=None, ...)              -> (ply, info)  remove floaters
  fix_huge(ply, *, max_axis=0.5, ...)                                             -> (ply, info)  huge splats
  damp_sh(ply, *, max_ratio=1.0, factor=0.3, ...)                                 -> (ply, info)  damp color popping
  ply_quality(ply)                                                                -> dict  before/after summary
  cleanup_file(in_ply, out_ply, *, planes, plan, cameras, steps, needles={..}, ...) -> info

Common
- Properties by name (plyio). rot_0..3 = (w,x,y,z), possibly unnormalized -> normalized only for axis math, values
  copied as is. scale_* = log(std σ, m), opacity = logit. Direction of axis a = column a of R(q) (Σ = R diag(σ²) Rᵀ).
- Untouched rows stay bit-identical and in order. Split rows are dropped, pieces appended at the end. Property order
  and comments kept.

1) Needle splitting (split_needles)
  Why: needles (long/mid axis > 10, same definition as plyio.stats) cover walls well head-on, but at grazing angles
  (a) 3DGS rasterizers (incl. the Unity plugin) project a Gaussian with **one perspective Jacobian at its center** (EWA
  affine approximation); the far ends of long Gaussians deviate from true perspective, leaving gaps/overlaps with
  neighbours (stripes),
  (b) sorting also uses one center depth, so front/back order flips along the needle. Short pieces shrink both errors
    in proportion
  to piece length. (Synthetic measurements: tests/test_h_cleanup.py and the report)
  How (only the 1D profile along the long axis changes; the other two axes, rotation, color, SH unchanged):
  - σ_L = long-axis σ, σ_M = mid-axis σ. Piece σ_p = target·σ_M (piece aspect ≤ target).
  - Discretize the Gaussian convolution identity N(0, σ_L²) = N(0, σ_p²) * N(0, s²), s² = σ_L² - σ_p²:
      g_L(t) = exp(-t²/2σ_L²) ≈ Σ_i f_i · exp(-(t - t_i)²/2σ_p²)
    t_i = u_i · s, u_i = k evenly spaced points in [-span, +span] (span default 1.8 = ±1.8 s),
    w_i = exp(-u_i²/2) (density of N(0, s²)), f_i = σ_L·w_i / (σ_p·Σw)  -> Σ f_i·σ_p = σ_L
    i.e. the alpha integrated along the axis ∫ o·g dt is preserved exactly (o = original opacity).
  - Piece count k = ceil(2·span·s / (spacing·σ_p)) + 1 (piece spacing ≤ spacing·σ_p, spacing default 2.0:
    a row of Gaussians spaced 2σ ripples ~1.4% of amplitude). If k > max_pieces, set k = max_pieces and grow σ_p to fit
    the spacing: σ_p = 2·span·σ_L / sqrt(spacing²(k-1)² + 4·span²) (piece aspect then > target, counted in info).
    Max head-on profile error (σ_L/σ_p = 3.3): k=6 9%, k=7 ~6%, k=8 3% (rest is tail truncation + ripple).
  - Opacity (keep_volume=True, piece_opacity): mean of two limits
      o_i = ½·[ min(f_i·o, 0.99)  +  (1 - (1-o)^{f_i}) ]
    first term = preserves alpha sum (exact when transparent / at needle edges; opaque side under-covers due to 1-Π(1-α)
    compositing of overlapping pieces), second = splits optical depth τ = -ln(1-o) by f_i (exact at opaque centers,
    tails get denser). For small o both are f_i·o -> axial integrated alpha Σ o_i σ_p = o σ_L preserved. Head-on
    coverage difference on synthetic walls (o = 0.3/0.7/0.95): alpha sum -3..-7%, optical depth +2..+10%, mean -1..+3%
    (tests/test_h_cleanup.py, report). keep_volume=False keeps the original o per piece (denser, for comparison).
  - Note: pieces are more transparent than the original, so plyio.stats translucent_ratio (< 0.5 fraction) **rises**
    (visible coverage unchanged). Count also grows (1 needle -> usually 7-8 pieces; max_pieces lowers it at the cost
    of longer pieces).
2) Floaters (remove_floaters) - see function docstring.
3) Huge splats (fix_huge): longest axis σ > max_axis. Removed if sigmoid(opacity) < translucent(0.3) (faint fog spread
  over
   the whole room = cause of see-through walls and hazy views). Otherwise split each axis with σ > max_axis in turn as
   in 1) (σ_p cap = max_axis). If two or three axes are large, piece counts multiply (up to max_pieces per axis).
4) SH popping (damp_sh) - see function docstring.
"""
from __future__ import annotations

import inspect
import time
from pathlib import Path

import numpy as np

from .. import plyio
from ..plyio import GaussianPly

CHUNK = 1 << 20              # Gaussians per chunk (memory cap)
HUGE_AXIS = 0.5              # ply_quality "huge" threshold (longest axis σ, m)
_O_EPS = 1e-7
_KEY_BITS = 21               # 21 bits per axis for voxel ids (105 km at 5 cm)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def _logit(o):
    o = np.clip(o, _O_EPS, 1 - _O_EPS)
    return np.log(o) - np.log1p(-o)


def _scales(d, sel=slice(None)) -> np.ndarray:
    return np.exp(np.stack([d[f"scale_{i}"][sel] for i in range(3)], 1).astype(np.float64))


def _xyz(d, sel=slice(None)) -> np.ndarray:
    return np.stack([d["x"][sel], d["y"][sel], d["z"][sel]], 1).astype(np.float64)


def _axis_dirs(d, sel: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Direction (M,3) of axis `axis` for rows sel = column of R(q). Quaternions are normalized only here."""
    q = np.stack([d[f"rot_{i}"][sel] for i in range(4)], 1).astype(np.float64)
    nq = np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(nq > 1e-12, q, np.array([1.0, 0, 0, 0]))
    R = plyio.quat_to_mat(q)
    return R[np.arange(len(sel)), :, axis]


def _replace(ply: GaussianPly, drop: np.ndarray, new: list[np.ndarray]) -> GaussianPly:
    """New PLY without rows marked drop (rest bit-identical, in order) with new appended. Allocates once."""
    d = ply.data
    keep = ~drop
    n_new = sum(len(a) for a in new)
    out = np.empty(int(keep.sum()) + n_new, d.dtype)
    pos = 0
    for s in range(0, len(d), CHUNK):
        part = d[s:s + CHUNK][keep[s:s + CHUNK]]
        out[pos:pos + len(part)] = part
        pos += len(part)
    for a in new:
        out[pos:pos + len(a)] = a
        pos += len(a)
    return GaussianPly(out, list(ply.comments))


# ---------------- shared 1D split math ----------------
def split_layout(sigma_long, sigma_piece_max, max_pieces: int = 8, span: float = 1.8, spacing: float = 2.0):
    """Piece count k (int array), piece σ_p (array). Formulas in module docstring 1).  k = 1 if sigma_long <=
    sigma_piece_max."""
    sL = np.asarray(sigma_long, np.float64)
    sp = np.minimum(np.asarray(sigma_piece_max, np.float64), sL)
    s = np.sqrt(np.maximum(sL ** 2 - sp ** 2, 0.0))
    k = np.ceil(2 * span * s / (spacing * np.maximum(sp, 1e-30)) - 1e-9).astype(np.int64) + 1
    k = np.where(sL > sp * (1 + 1e-9), np.maximum(k, 2), 1)
    mp = np.maximum(1, np.asarray(max_pieces, np.int64))     # scalar or per-row cap (fix_huge total cap)
    cap = k > mp
    k = np.minimum(k, mp)
    sp = np.where(cap, 2 * span * sL / np.sqrt(spacing ** 2 * (k - 1) ** 2 + 4 * span ** 2), sp)
    return k, sp


def split_weights(k: int, sigma_long, sigma_piece, span: float = 1.8):
    """Piece position fractions u (k,), positions t_i (M,k), optical depth fractions f_i. Σ f_i σ_p = σ_L."""
    u = np.linspace(-span, span, k) if k > 1 else np.zeros(1)
    w = np.exp(-0.5 * u ** 2)
    sL = np.asarray(sigma_long, np.float64)[:, None]
    sp = np.asarray(sigma_piece, np.float64)[:, None]
    s = np.sqrt(np.maximum(sL ** 2 - sp ** 2, 0.0))
    t = u[None] * s
    f = sL * w[None] / (sp * w.sum())
    return t, f


OPACITY_MODE = "mix"


def piece_opacity(o: np.ndarray, f: np.ndarray, mode: str | None = None) -> np.ndarray:
    """Original opacity o (M,) and fractions f (M,k) -> piece opacities (M,k)."""
    mode = mode or OPACITY_MODE
    lin = np.minimum(o[:, None] * f, 0.99)
    dep = -np.expm1(np.log1p(-o)[:, None] * f)
    if mode == "alpha":
        return lin
    if mode == "depth":
        return dep
    return 0.5 * (lin + dep)


def _split_rows(d: np.ndarray, idx: np.ndarray, axis: np.ndarray, sp_max: np.ndarray, *, max_pieces: int,
                span: float, spacing: float, keep_volume: bool) -> tuple[np.ndarray, dict]:
    """Piece rows (structured array) splitting d[idx] along axis (0..2 per row). Other two axes, rotation, color, SH
    unchanged."""
    st = {"n_split": 0, "n_pieces": 0, "n_capped": 0, "parent": np.zeros(0, np.int64)}
    if len(idx) == 0:
        return d[:0].copy(), st
    S = _scales(d, idx)
    sL = S[np.arange(len(idx)), axis]
    k, sp = split_layout(sL, sp_max, max_pieces, span, spacing)
    k0, _ = split_layout(sL, sp_max, 1 << 30, span, spacing)
    st["n_capped"] = int(np.sum(k0 > k))
    outs, parents = [], []
    for kk in np.unique(k):
        if kk < 2:
            continue
        g = np.nonzero(k == kk)[0]
        for s0 in range(0, len(g), CHUNK // 8):
            gg = g[s0:s0 + CHUNK // 8]
            rows = idx[gg]
            a = _axis_dirs(d, rows, axis[gg])                        # (M,3)
            t, f = split_weights(int(kk), sL[gg], sp[gg], span)       # (M,k)
            P = _xyz(d, rows)[:, None, :] + t[..., None] * a[:, None, :]
            new = np.repeat(d[rows], kk)
            for i, c in enumerate("xyz"):
                new[c] = P[..., i].ravel()
            ax = np.repeat(axis[gg], kk)
            lsp = np.repeat(np.log(sp[gg]), kk)
            for j in range(3):
                m = ax == j
                if m.any():
                    col = new[f"scale_{j}"]
                    col[m] = lsp[m]
            if keep_volume:
                o = np.minimum(_sigmoid(d["opacity"][rows]), 1 - _O_EPS)
                new["opacity"] = _logit(piece_opacity(o, f)).ravel()
            outs.append(new)
            parents.append(np.repeat(gg, kk))           # position in idx of each piece's source row
            st["n_split"] += len(gg)
            st["n_pieces"] += len(gg) * int(kk)
    if parents:
        st["parent"] = np.concatenate(parents)
    return (np.concatenate(outs) if outs else d[:0].copy()), st


def _needle_ratio(S: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(long/mid axis, long-axis index, mid-axis σ)."""
    order = np.argsort(S, 1)
    r = np.arange(len(S))
    sl, sm = S[r, order[:, 2]], S[r, order[:, 1]]
    return sl / np.maximum(sm, 1e-12), order[:, 2], sm


# ---------------- 1) needle splitting ----------------
def split_needles(ply: GaussianPly, *, ratio: float = 10.0, max_pieces: int = 8, keep_volume: bool = True,
                  target: float = 3.0, span: float = 1.8, spacing: float = 2.0,
                  min_opacity: float = 0.0) -> tuple[GaussianPly, dict]:
    """Split Gaussians with long/mid axis > ratio into k pieces along the long axis (module docstring 1). Piece aspect
    ≤ target (may exceed when capped by max_pieces, info n_capped). Needles more transparent than min_opacity (0..1)
    are left as is."""
    plyio.check_required(ply.names)
    if target >= ratio:
        raise ValueError("target must be less than ratio")
    d = ply.data
    N = len(d)
    needle = np.zeros(N, bool)
    axis = np.zeros(N, np.int8)
    spm = np.zeros(N)
    for s in range(0, N, CHUNK):
        S = _scales(d, slice(s, s + CHUNK))
        r, a, sm = _needle_ratio(S)
        m = r > ratio
        if min_opacity > 0:
            m &= _sigmoid(d["opacity"][s:s + CHUNK]) >= min_opacity
        needle[s:s + CHUNK] = m
        axis[s:s + CHUNK] = a
        spm[s:s + CHUNK] = target * sm
    idx = np.nonzero(needle)[0]
    new, st = _split_rows(d, idx, axis[idx].astype(np.int64), spm[idx], max_pieces=max_pieces, span=span,
                          spacing=spacing, keep_volume=keep_volume)
    out = _replace(ply, needle, [new])
    info = {"n_in": N, "n_needles": int(len(idx)), "n_pieces": st["n_pieces"], "n_capped": st["n_capped"],
            "n_out": out.n, "params": {"ratio": ratio, "max_pieces": max_pieces, "keep_volume": keep_volume,
                                       "target": target, "span": span, "spacing": spacing,
                                       "min_opacity": min_opacity}}
    return out, info


# ---------------- 3) huge splats ----------------
def fix_huge(ply: GaussianPly, *, max_axis: float = HUGE_AXIS, translucent: float = 0.3, max_pieces: int = 8,
             span: float = 1.8, spacing: float = 2.0, keep_volume: bool = True, max_total_pieces: int = 64,
             max_growth: float | None = 0.5, return_removed: bool = False) -> tuple[GaussianPly, dict]:
    """Longest axis σ > max_axis (m): remove if transparent (sigmoid < translucent), else split each axis with σ >
    max_axis.
    Caps (review 12-19: up to 8 pieces on each of the three axes = 512 pieces from one splat): one splat becomes at
    most max_total_pieces pieces over all axes (later axes get fewer pieces, each a bit longer), and if the split would
    add more than max_growth x the input count, the per-splat cap is halved until it fits (or reaches 2);
    info["growth_capped"] records it. None disables the growth cap."""
    plyio.check_required(ply.names)
    d = ply.data
    N = len(d)
    huge = np.zeros(N, bool)
    for s in range(0, N, CHUNK):
        huge[s:s + CHUNK] = _scales(d, slice(s, s + CHUNK)).max(1) > max_axis
    hi = np.nonzero(huge)[0]
    op = _sigmoid(d["opacity"][hi])
    rm = hi[op < translucent]
    sp_idx = hi[op >= translucent]
    total_cap = max(1, int(max_total_pieces))
    growth_capped = False
    while True:
        work, n_pieces_capped = _split_huge(d[sp_idx].copy(), max_axis, max_pieces, total_cap, span, spacing,
                                            keep_volume)
        if max_growth is None or len(work) - len(sp_idx) <= max_growth * N or total_cap <= 2:
            break
        total_cap = max(2, total_cap // 2)
        growth_capped = True
    out = _replace(ply, huge, [work])
    info = {"n_in": N, "n_huge": int(len(hi)), "n_removed": int(len(rm)), "n_split": int(len(sp_idx)),
            "n_pieces": int(len(work)), "n_capped": int(n_pieces_capped), "n_out": out.n,
            "growth_capped": growth_capped,
            "params": {"max_axis": max_axis, "translucent": translucent, "max_pieces": max_pieces,
                       "max_total_pieces": total_cap, "max_growth": max_growth}}
    if return_removed:
        info["removed"] = GaussianPly(d[rm].copy(), list(ply.comments))
    return out, info


def _split_huge(work: np.ndarray, max_axis: float, max_pieces: int, total_cap: int, span: float, spacing: float,
                keep_volume: bool) -> tuple[np.ndarray, int]:
    """Split rows once per axis (longest first) with at most total_cap pieces per original row. (pieces, n capped)"""
    mult = np.ones(len(work), np.int64)                 # pieces the original row has become so far
    n_capped = 0
    for _ in range(3):                                   # once per axis (longest first)
        if len(work) == 0:
            break
        S = _scales(work)
        a = np.argmax(S, 1)
        big = S[np.arange(len(work)), a] > max_axis * (1 + 1e-6)
        allow = np.minimum(max_pieces, total_cap // mult)
        big &= allow >= 2                                # total cap reached: left as is
        if not big.any():
            continue
        bi = np.nonzero(big)[0]
        pieces, st = _split_rows(work, bi, a[bi], np.full(len(bi), max_axis), max_pieces=allow[bi], span=span,
                                 spacing=spacing, keep_volume=keep_volume)
        n_capped += st["n_capped"]
        par = st["parent"]
        kk = np.bincount(par, minlength=len(bi))
        mult = np.concatenate([mult[~big], mult[bi][par] * kk[par]])
        work = np.concatenate([work[~big], pieces])
    return work, n_capped


# ---------------- 2) floaters ----------------
# a floater rule removing more than this fraction of all splats is not applied (review 12-19)
MAX_RULE_FRAC = 0.2

def _grid_origin(P: np.ndarray) -> np.ndarray:
    """Voxel grid origin from the bulk of the splats, not the single lowest one (review 12-17: one splat 200 km out put
    every real splat past the 21-bit key range, they were clipped into one voxel and every faint splat counted as
    isolated). Far splats below it clip to index 0, away from the real ones."""
    lo, hi = np.quantile(P, [0.001, 0.999], axis=0)
    span = hi - lo
    inb = np.all((P >= lo - span - 1.0) & (P <= hi + span + 1.0), axis=1)
    return (P[inb] if inb.any() else P).min(0) - 1.0


def _voxel_index(P: np.ndarray, v: float, origin: np.ndarray) -> np.ndarray:
    lim = (1 << _KEY_BITS) - 1
    return np.clip(np.floor((P - origin) / v), 0, lim).astype(np.int64)


def _pack(I: np.ndarray) -> np.ndarray:
    return (I[:, 0] << (2 * _KEY_BITS)) | (I[:, 1] << _KEY_BITS) | I[:, 2]


def _unpack(k: np.ndarray) -> np.ndarray:
    m = (1 << _KEY_BITS) - 1
    return np.stack([(k >> (2 * _KEY_BITS)) & m, (k >> _KEY_BITS) & m, k & m], 1)


def _voxel_components(keys_u: np.ndarray) -> np.ndarray:
    """Sorted unique voxel ids -> 26-neighbour connected component ids."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    V = len(keys_u)
    I = _unpack(keys_u)
    lim = (1 << _KEY_BITS) - 1
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]
    ii, jj = [], []
    for o in offs:                                       # 13 directions (opposites are symmetric)
        J = I + np.array(o)
        ok = np.all((J >= 0) & (J <= lim), 1)
        nk = _pack(J[ok])
        src = np.nonzero(ok)[0]
        pos = np.searchsorted(keys_u, nk)
        pos = np.minimum(pos, V - 1)
        hit = keys_u[pos] == nk
        ii.append(src[hit])
        jj.append(pos[hit])
    ii = np.concatenate(ii) if ii else np.zeros(0, np.int64)
    jj = np.concatenate(jj) if jj else np.zeros(0, np.int64)
    g = coo_matrix((np.ones(len(ii), np.int8), (ii, jj)), shape=(V, V))
    _, lab = connected_components(g, directed=False)
    return lab


def _intrinsics(cam) -> tuple[float, float, float, float]:
    """COLMAP camera -> fx, fy, cx, cy (distortion ignored: training input is undistorted PINHOLE)."""
    p = np.asarray(cam.params, np.float64)
    if cam.model in (1, 4, 5, 6):                         # PINHOLE, OPENCV, OPENCV_FISHEYE, FULL_OPENCV: fx fy cx cy ..
        return p[0], p[1], p[2], p[3]
    return p[0], p[0], p[1], p[2]                         # SIMPLE_*, RADIAL*, FOV: f cx cy ..


def _model_points(model, max_error: float) -> np.ndarray:
    pts = [pt.xyz for pt in model.points.values() if pt.error < max_error]
    return np.asarray(pts, np.float64).reshape(-1, 3)


def see_through_votes(P: np.ndarray, model, *, max_views: int = 100, grid=(48, 27), min_pts: int = 3,
                      near: float = 0.10, front_frac: float = 0.7, front_gap: float = 0.21,
                      agree_frac: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Criterion C (port of 'see-through floaters' in tools/fill/clean_section.py; values converted to meters with
    scale S≈2.1 m). Per photo, depth of COLMAP points actually observed in it, as per-grid-cell minimum (cells with <
    min_pts points are unknown); a splat center depth z is through if z < front_frac·d and d - z > front_gap (clearly
    in front of the seen surface = air), agree if |z - d| < agree_frac·d. Up to max_views photos, evenly spaced
    (original: every 3rd). Returns (through, agree) int16."""
    N = len(P)
    through = np.zeros(N, np.int16)
    agree = np.zeros(N, np.int16)
    ims = [im for im in model.images.values() if len(im.pid) and np.sum(im.pid >= 0) >= 50]
    if not ims:
        return through, agree
    if len(ims) > max_views:
        ims = [ims[i] for i in np.linspace(0, len(ims) - 1, max_views).round().astype(int)]
    pid_xyz = {pid: pt.xyz for pid, pt in model.points.items()}
    GX, GY = grid
    P32 = P.astype(np.float32)
    for im in ims:
        cam = model.cameras[im.camera_id]
        fx, fy, cx, cy = _intrinsics(cam)
        W_, H_ = float(cam.width), float(cam.height)
        R, t = im.R, np.asarray(im.t, np.float64)
        ok = np.array([p in pid_xyz for p in im.pid.tolist()], bool) & (im.pid >= 0)
        if ok.sum() < 50:
            continue
        X = np.array([pid_xyz[p] for p in im.pid[ok].tolist()])
        dz = (X @ R.T + t)[:, 2]
        uv = im.xy[ok]
        cid = (np.clip((uv[:, 1] / H_ * GY).astype(int), 0, GY - 1) * GX
               + np.clip((uv[:, 0] / W_ * GX).astype(int), 0, GX - 1))
        dmin = np.full(GX * GY, np.inf)
        np.minimum.at(dmin, cid, dz)
        dmin[np.bincount(cid, minlength=GX * GY) < min_pts] = np.inf
        R32, t32 = R.astype(np.float32), t.astype(np.float32)
        for s in range(0, N, CHUNK):
            Sc = P32[s:s + CHUNK] @ R32.T + t32
            z = Sc[:, 2]
            ii = np.nonzero(z > near)[0]
            if len(ii) == 0:
                continue
            zi = z[ii]
            u = fx * Sc[ii, 0] / zi + cx
            v = fy * Sc[ii, 1] / zi + cy
            vis = (u >= 0) & (u < W_) & (v >= 0) & (v < H_)
            ii, zi, u, v = ii[vis], zi[vis], u[vis], v[vis]
            ds = dmin[np.clip((v / H_ * GY).astype(int), 0, GY - 1) * GX + np.clip((u / W_ * GX).astype(int), 0, GX - 1)]
            known = np.isfinite(ds)
            th = known & (zi < ds * front_frac) & (ds - zi > front_gap)
            ag = known & (np.abs(zi - ds) < ds * agree_frac)
            through[s + ii[th]] += 1
            agree[s + ii[ag]] += 1
    return through, agree


def remove_floaters(ply: GaussianPly, *, planes=None, plan=None, cameras=None, model=None,
                    through_min: int = 4, through_ratio: float = 3.0, through_views: int = 100,
                    air_gap: float = 0.17, air_wall: float = 0.25, point_max_error: float = 2.0,
                    return_removed: bool = False,
                    faint: float = 0.1, iso_voxel: float = 0.05, solid_opacity: float = 0.25, iso_k: int = 4,
                    iso_m: float = 0.15, big_rel: float = 4.0, big_min: float = 0.05, big_max_opacity: float = 0.5,
                    cluster_voxel: float = 0.10, cluster_min_opacity: float = 0.1, cluster_max: int | None = None,
                    cam_radius: float = 0.2, face_keep: float = 0.10, face_uv_margin: float = 0.05,
                    protect=None, weak_planes=None, weak_band: float = 1.0,
                    max_rule_frac: float | None = MAX_RULE_FRAC,
                    unit: float = 1.0) -> tuple[GaussianPly, dict]:
    """Remove floaters inside rooms. Reasons (counted once, first match wins, info["removed_by"]):
    If model (indoorgs.colmap.model.Model, registration in plan coords) is given, also use real-data criteria C/D from
    tools/fill/clean_section.py (values used for corridor 1; A below floor / B above ceiling are done by
    snap.remove_behind_walls):
    - through (C): see_through_votes through >= through_min and through > through_ratio x agree
                (clearly in front of the observed surface in several photos). Cells without points (white ceilings
                etc.) are not judged.
    - air (D):  more than air_gap (17 cm = 0.08 S) from observed points (reprojection error < point_max_error), and
      not within
                air_wall (25 cm) of any plane (textureless white walls have no points, so they are protected). Needs
                planes, so only with planes or plan (plan only -> planes_from_plan). Near floor/ceiling is protected
                by plane distance too (original: 0.1 S above floor/below ceiling).
    If model is given without cameras, camera centers come from model.
    return_removed: info["removed"] gets a GaussianPly of removed rows only (for manual inspection, cleanup_file
    removed_ply).
    - camera:   within cam_radius of a camera center (cameras (M,3), plan coords). The camera (and its operator) stood
      there, so no real
                object can be there -> "fog in front of the camera" (formed in front of the lens to explain one or two
                training photos).
    - detached: small components (Gaussian count < cluster_max, default min(300, max(20, 5e-5 N))) of the 26-neighbour
      graph of
                cluster_voxel voxels. Only sigmoid >= cluster_min_opacity builds the graph (so faint fog strands don't
                link floaters to walls). Adapted from splat-repair cleanup._detached.
    - faint:    sigmoid(opacity) < faint and isolated: iso_k-th distance to iso_voxel voxel centers (cKDTree) holding
      at least one
                Gaussian with sigmoid >= solid_opacity > iso_m. (An opacity 'sum' threshold was dropped: it flagged
                real surfaces in sparse areas (dark corners) as isolated; one splat means something is there)
    - big:      longest axis σ > max(big_min, big_rel x scene median), sigmoid < big_max_opacity, and isolated as above.
    Protected (never removed): with planes, anything with |signed distance| < face_keep to any plane and inside its
    extent (uv_margin) (near planes is snap/repair's job). With plan, anything outside all rooms (polygon +
    floor..ceiling) (behind walls is snap.remove_behind_walls's job; outside the plan past doors is kept).
    Isolation alone never removes (splat-repair: dark corners and thin objects are sparse too).
    Review 12-19 safeguards (sections without a plan had no protection at all):
    - protect: extra planes used only for the face_keep protection (e.g. detected planes of a plan-free section);
      they do not enable the air criterion.
    - weak_planes: ids of planes whose real position is unknown (planes.json fit source not "fit"/"infer"); with
      plan-only planes (planes_from_plan) every plane is weak. The air criterion protects weak planes within
      weak_band (the refit search distance, default walls SEARCH_WEAK 1 m) instead of air_wall.
    - detached ignores splats whose longest σ exceeds cluster_voxel (large sparse splats on textureless walls do not
      touch each other's voxels but are not floaters).
    - max_rule_frac: a rule that would remove more than this fraction of all splats is not applied (counted in
      info["skipped_rules"], message in info["warnings"]). None disables it.
    unit: model units per metre. Every length option above is in metres and is multiplied by unit (sections in
    arbitrary COLMAP units, P14-2: at 4.8 m/unit the 0.2 'm' camera sphere was 0.96 m and dug into walls)."""
    from scipy.spatial import cKDTree

    if unit != 1.0:
        air_gap, air_wall, iso_voxel, iso_m, big_min, weak_band = (v * unit for v in (air_gap, air_wall, iso_voxel,
                                                                                       iso_m, big_min, weak_band))
        cluster_voxel, cam_radius, face_keep, face_uv_margin = (v * unit for v in (cluster_voxel, cam_radius, face_keep,
                                                                                   face_uv_margin))

    plyio.check_required(ply.names)
    d = ply.data
    N = len(d)
    if cameras is None and model is not None and model.images:
        cameras = np.array([im.center for im in model.images.values()])
    info = {"n_in": N, "removed_by": {"camera": 0, "detached": 0, "through": 0, "air": 0, "faint": 0, "big": 0},
            "protected_face": 0, "protected_outside": 0, "n_removed": 0, "skipped_rules": {}, "warnings": []}
    if N == 0:
        info["n_out"] = 0
        return GaussianPly(d.copy(), list(ply.comments)), info
    P = _xyz(d)
    op = _sigmoid(d["opacity"])
    smax = np.empty(N)
    for s in range(0, N, CHUNK):
        smax[s:s + CHUNK] = _scales(d, slice(s, s + CHUNK)).max(1)
    origin = _grid_origin(P)
    reason = np.zeros(N, np.int8)                         # 0 none, 1 camera, 2 detached, 3 faint, 4 big

    # camera
    if cameras is not None and len(cameras) and cam_radius > 0:
        ct = cKDTree(np.asarray(cameras, np.float64).reshape(-1, 3))
        for s in range(0, N, CHUNK):
            dd, _ = ct.query(P[s:s + CHUNK], k=1, distance_upper_bound=cam_radius)
            r = reason[s:s + CHUNK]
            r[(dd < cam_radius) & (r == 0)] = 1

    # detached
    if cluster_max is None:
        cluster_max = int(min(300, max(20, 5e-5 * N)))
    g = np.nonzero(op >= cluster_min_opacity)[0]
    n_comp = 0
    if len(g):
        keys = _pack(_voxel_index(P[g], cluster_voxel, origin))
        ku, inv = np.unique(keys, return_inverse=True)
        lab = _voxel_components(ku)
        n_comp = int(lab.max()) + 1
        cnt = np.bincount(lab[inv], minlength=n_comp)
        small = (cnt[lab[inv]] < cluster_max) & (smax[g] <= cluster_voxel)   # big splats bridge their own voxels
        sel = g[small]
        reason[sel[reason[sel] == 0]] = 2
        del keys, ku, inv, lab

    # C see-through, D air (when model is given, clean_section.py)
    if model is not None and model.points:
        through, agree = see_through_votes(P, model, max_views=through_views, near=0.10 * unit,
                                           front_gap=0.21 * unit)
        rc = (through >= through_min) & (through > through_ratio * agree) & (reason == 0)
        reason[rc] = 5
        info["n_through_votes"] = int(np.sum(through > 0))
        face_planes = list(planes) if planes else None
        weak = set(weak_planes or ())
        if face_planes is None and plan is not None:
            from .planes import planes_from_plan
            face_planes = planes_from_plan(plan)
            weak = {q.id for q in face_planes}          # plan position only: real wall up to the search distance off
        X = _model_points(model, point_max_error)
        if face_planes and len(X):
            ct = cKDTree(X)
            cand_d = np.nonzero(reason == 0)[0]
            far = np.zeros(len(cand_d), bool)
            for s in range(0, len(cand_d), CHUNK):
                dd, _ = ct.query(P[cand_d[s:s + CHUNK]], k=1, distance_upper_bound=air_gap * 3)
                far[s:s + CHUNK] = dd > air_gap
            cd = cand_d[far]
            if len(cd):
                from .snap import assign
                strong = [q for q in face_planes if q.id not in weak]
                loose = [q for q in face_planes if q.id in weak]
                idx, _ = assign(P[cd], strong, air_wall, face_uv_margin)
                if loose:
                    idx2, _ = assign(P[cd], loose, max(weak_band, air_wall), face_uv_margin)
                    idx = np.maximum(idx, idx2)
                reason[cd[idx < 0]] = 6

    # faint / big + isolation
    big_thr = max(big_min, big_rel * float(np.median(smax)))
    cand = np.nonzero((reason == 0) & ((op < faint) | ((smax > big_thr) & (op < big_max_opacity))))[0]
    if len(cand):
        I = _voxel_index(P, iso_voxel, origin)
        keys = _pack(I)
        ku, inv = np.unique(keys, return_inverse=True)
        top = np.zeros(len(ku))
        np.maximum.at(top, inv, op)
        solid = _unpack(ku[top >= solid_opacity]).astype(np.float64)
        del keys, I, inv
        if len(solid) >= iso_k:
            tree = cKDTree((solid + 0.5) * iso_voxel + origin)
            iso = np.empty(len(cand))
            for s in range(0, len(cand), CHUNK):
                dd, _ = tree.query(P[cand[s:s + CHUNK]], k=iso_k)
                iso[s:s + CHUNK] = dd[:, -1] if iso_k > 1 else dd
        else:
            iso = np.full(len(cand), np.inf)
        isolated = iso > iso_m
        c = cand[isolated]
        reason[c[op[c] < faint]] = 3
        c = c[reason[c] == 0]
        reason[c] = 4

    # protection
    hit = np.nonzero(reason > 0)[0]
    if len(hit) and plan is not None:
        from .snap import _inside_any_room, _rooms_3d
        rooms = _rooms_3d(plan)
        if rooms:
            ins = _inside_any_room(P[hit], rooms, 0.0)
            info["protected_outside"] = int(np.sum(~ins))
            reason[hit[~ins]] = 0
            hit = hit[ins]
    keep_planes = list(planes or []) + list(protect or [])
    if len(hit) and keep_planes:
        from .snap import assign
        idx, _ = assign(P[hit], keep_planes, face_keep, face_uv_margin)
        near = idx >= 0
        info["protected_face"] = int(near.sum())
        reason[hit[near]] = 0
    for code, name in ((1, "camera"), (2, "detached"), (3, "faint"), (4, "big"), (5, "through"), (6, "air")):
        n = int(np.sum(reason == code))
        if max_rule_frac is not None and n > max_rule_frac * N:
            info["skipped_rules"][name] = n
            info["warnings"].append(f"floaters: rule '{name}' would remove {n:,} of {N:,} splats ({n / N:.0%} > "
                                    f"{max_rule_frac:.0%}); not applied (wrong unit or settings?)")
            reason[reason == code] = 0
            n = 0
        info["removed_by"][name] = n
    rm = reason > 0
    info["n_removed"] = int(rm.sum())
    out = _replace(ply, rm, [])
    if return_removed:
        info["removed"] = GaussianPly(ply.data[rm].copy(), list(ply.comments))
    info["n_out"] = out.n
    info["n_components"] = n_comp
    info["params"] = {"faint": faint, "iso_voxel": iso_voxel, "solid_opacity": solid_opacity, "iso_k": iso_k,
                      "iso_m": iso_m, "big_thr": big_thr, "big_max_opacity": big_max_opacity,
                      "cluster_voxel": cluster_voxel, "cluster_min_opacity": cluster_min_opacity,
                      "cluster_max": cluster_max, "cam_radius": cam_radius, "face_keep": face_keep,
                      "model": model is not None, "through_min": through_min, "through_ratio": through_ratio,
                      "air_gap": air_gap, "air_wall": air_wall, "unit": unit}
    return out, info


# ---------------- 4) SH popping ----------------
def _sh_ratio(d, sel=slice(None)) -> tuple[np.ndarray, np.ndarray]:
    """(q = upper bound of view-dependent color change / brightness, whether higher-order SH exist).
    Color change bound: for channel c higher-order coefficient vector e_c, |Σ_k e_ck Y_k(d)| <= ||e_c||·||Y(d)||,
    ||Y(d)||² = Σ_{l>=1} (2l+1)/4π = K/4π (same in every direction regardless of degree). swing = max_c
    ||e_c||·sqrt(K/4π). Brightness = mean of DC color (0.5 + C0 f_dc) over three channels clipped to [0.2, 1] (no
    division by 0 in dark corners)."""
    names = d.dtype.names
    K = sum(1 for k in names if k.startswith("f_rest_")) // 3
    n = len(d[sel])
    if K == 0:
        return np.zeros(n), np.zeros(n, bool)
    e = np.zeros(n)
    for c in range(3):
        ec = np.zeros(n)
        for k in range(K):
            v = d[f"f_rest_{c * K + k}"][sel].astype(np.float64)
            ec += v * v
        e = np.maximum(e, ec)
    swing = np.sqrt(e) * np.sqrt(K / (4 * np.pi))
    rgb = 0.5 + plyio.SH_C0 * np.stack([d[f"f_dc_{i}"][sel] for i in range(3)], 1).astype(np.float64)
    bright = np.clip(rgb.mean(1), 0.2, 1.0)
    return swing / bright, swing > 0


def _sh_outliers(d, max_ratio: float, z_max: float, min_ratio: float) -> tuple[np.ndarray, dict]:
    N = len(d)
    q = np.empty(N)
    has = np.empty(N, bool)
    for s in range(0, N, CHUNK):
        q[s:s + CHUNK], has[s:s + CHUNK] = _sh_ratio(d, slice(s, s + CHUNK))
    out = q > max_ratio
    st = {"median_ratio": None, "z_thr_ratio": None}
    if has.sum() >= 20:
        lq = np.log(q[has])
        med = float(np.median(lq))
        mad = float(np.median(np.abs(lq - med))) * 1.4826
        if mad > 1e-9:
            thr = float(np.exp(med + z_max * mad))
            out |= (q > thr) & (q > min_ratio)
            st["z_thr_ratio"] = thr
        st["median_ratio"] = float(np.exp(med))
    return out, st


def damp_sh(ply: GaussianPly, *, max_ratio: float = 1.0, factor: float = 0.3, z_max: float = 5.0,
            min_ratio: float = 0.25) -> tuple[GaussianPly, dict]:
    """Damp view-dependent color popping. Why: training cameras lie only on the path (corridor center, 1.4 m), so
    higher-order SH can grow large to fit photos from those few directions at no cost. In VR the head moves
    sideways/up to unseen directions, so such Gaussians suddenly turn bright or change color (sparkles/blotches on
    white walls). Zeroing higher-order SH also kills reflections and lighting, so only popping ones are scaled by
    factor. Popping test: q = color change bound / brightness (_sh_ratio) exceeds max_ratio (change larger than base
    color), or the robust z of scene-wide log q (median, 1.4826 MAD) > z_max with q > min_ratio. Only f_rest changes;
    everything else (incl. f_dc) is bit-identical."""
    plyio.check_required(ply.names)
    if not 0 <= factor <= 1:
        raise ValueError("factor must be in 0..1")
    d = ply.data.copy()
    rest = [k for k in d.dtype.names if k.startswith("f_rest_")]
    out_mask, st = _sh_outliers(d, max_ratio, z_max, min_ratio)
    idx = np.nonzero(out_mask)[0]
    for k in rest:
        col = d[k]
        col[idx] = (col[idx].astype(np.float64) * factor).astype(col.dtype)
    info = {"n_in": len(d), "n_damped": int(len(idx)), **st,
            "params": {"max_ratio": max_ratio, "factor": factor, "z_max": z_max, "min_ratio": min_ratio}}
    return GaussianPly(d, list(ply.comments)), info


# ---------------- summary ----------------
def ply_quality(ply: GaussianPly, *, huge_axis: float = HUGE_AXIS) -> dict:
    """For before/after comparison: needle_ratio, translucent_ratio (same definitions as plyio.stats), huge count, SH
    popping count (damp_sh defaults)."""
    d = ply.data
    N = len(d)
    nd, hg = 0, 0
    for s in range(0, N, CHUNK):
        S = _scales(d, slice(s, s + CHUNK))
        nd += int(np.sum(_needle_ratio(S)[0] > 10))
        hg += int(np.sum(S.max(1) > huge_axis))
    op = _sigmoid(d["opacity"]) if N else np.zeros(0)
    sh, _ = _sh_outliers(d, 1.0, 5.0, 0.25) if N else (np.zeros(0, bool), {})
    return {"count": int(N),
            "needle_ratio": round(nd / N, 4) if N else 0.0, "n_needles": nd,
            "translucent_ratio": round(float(np.mean(op < 0.5)), 4) if N else 0.0,
            "n_huge": hg, "n_sh_outliers": int(sh.sum())}


# ---------------- file level ----------------
STEPS = {"floaters": remove_floaters, "huge": fix_huge, "needles": split_needles, "sh": damp_sh}
_CTX = {"planes", "plan", "cameras", "model", "return_removed"}


def _step_keys(fn) -> set[str]:
    return {p.name for p in inspect.signature(fn).parameters.values()
            if p.kind == p.KEYWORD_ONLY} - _CTX


def cleanup_file(in_ply, out_ply, *, planes=None, plan=None, cameras=None, model=None, removed_ply=None,
                 steps=("floaters", "huge", "needles", "sh"), unit: float | None = 1.0, **opts) -> dict:
    """Read -> run steps in order -> write a new file. Refuses in_ply == out_ply (never overwrite the original).
    opts: per-step option dicts, e.g. needles={"max_pieces": 4}, floaters={"cam_radius": 0.3}. Unknown steps/options
    raise TypeError. planes/plan/cameras/model go to floaters only. With removed_ply, splats removed by floaters/huge
    are written separately (like clean_section.py, to check no real objects were removed). Returns
    quality_before/after, per-step info, elapsed seconds.
    unit: model units per metre for the metre thresholds of floaters and huge (1.0 = metres / plan coords). None = unit
    unknown: those two steps are skipped (info["skipped"]), since removing by a guessed size can eat walls."""
    bad = set(opts) - set(STEPS)
    if bad:
        raise TypeError(f"unknown options {sorted(bad)} (steps: {sorted(STEPS)})")
    for name, o in opts.items():
        if not isinstance(o, dict):
            raise TypeError(f"{name} options must be a dict")
        b = set(o) - _step_keys(STEPS[name])
        if b:
            raise TypeError(f"{name}: unknown options {sorted(b)}")
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise ValueError(f"unknown steps {unknown}")
    in_ply, out_ply = Path(in_ply), Path(out_ply)
    if in_ply.resolve() == out_ply.resolve():
        raise ValueError("out_ply is the same as in_ply; refusing to overwrite the original")
    if removed_ply is not None and Path(removed_ply).resolve() in (in_ply.resolve(), out_ply.resolve()):
        raise ValueError("removed_ply is the same as in_ply or out_ply")
    t0 = time.perf_counter()
    ply = plyio.read(in_ply)
    ply, nonfinite = plyio.drop_nonfinite(ply)
    info: dict = {"in": str(in_ply), "out": str(out_ply), "steps": list(steps),
                  "quality_before": ply_quality(ply), "seconds": {"read": round(time.perf_counter() - t0, 2)}}
    if nonfinite:
        info["nonfinite_dropped"] = nonfinite       # NaN/inf splats (diverged training) removed before any step
    removed: list[np.ndarray] = []
    for name in steps:
        t = time.perf_counter()
        if unit is None and name in ("floaters", "huge"):
            info.setdefault("skipped", {})[name] = "model unit unknown (no floor found for a metric scale)"
            continue
        kw = dict(opts.get(name, {}))
        if name == "floaters" and unit != 1.0:
            kw.setdefault("unit", unit)
        if name == "huge" and unit != 1.0:
            kw["max_axis"] = kw.get("max_axis", HUGE_AXIS) * unit
        if name == "floaters":
            kw.update(planes=planes, plan=plan, cameras=cameras, model=model)
        if name in ("floaters", "huge") and removed_ply is not None:
            kw["return_removed"] = True
        ply, info[name] = STEPS[name](ply, **kw)
        if "removed" in info[name]:
            removed.append(info[name].pop("removed").data)
        info["seconds"][name] = round(time.perf_counter() - t, 2)
    info["quality_after"] = ply_quality(ply)
    t = time.perf_counter()
    plyio.write(out_ply, ply)
    if removed_ply is not None:
        rem = np.concatenate(removed) if removed else ply.data[:0]
        plyio.write(removed_ply, GaussianPly(rem, list(ply.comments)))
        info["removed_ply"] = str(removed_ply)
        info["n_removed_total"] = int(len(rem))
    info["seconds"]["write"] = round(time.perf_counter() - t, 2)
    return info
