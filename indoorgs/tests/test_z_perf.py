"""Large-dataset optimisations (12-19) keep results: each fast path against the code it replaced (kept here as
_ref_* reference implementations) or a property check, on small synthetic inputs."""
from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from indoorgs import depth_cues as dc
from indoorgs import plyio
from indoorgs.colmap import model as cm
from indoorgs.colmap import pair_verify as pv
from indoorgs.colmap import sfm_link
from indoorgs.fillcore import backdrop
from indoorgs.stages import merge, poses, qa, walls


# ---------------------------------------------------------------- reference implementations (pre-optimisation code)
def _ref_covis_pairs(m, names: set[str] | None, k: int, min_shared: int) -> set[tuple[str, str]]:
    """Image pairs sharing >= min_shared 3D points in the model; for each image its top k partners."""
    ims = [im for im in m.images.values() if names is None or im.name in names]
    idx = {im.id: i for i, im in enumerate(ims)}
    by_len: dict[int, list[np.ndarray]] = {}
    for p in m.points.values():
        tr = np.asarray(p.track)
        if len(tr) < 2:
            continue
        u = np.unique([idx[int(i)] for i in tr[:, 0] if int(i) in idx])
        if len(u) >= 2:
            by_len.setdefault(len(u), []).append(u)
    nI = len(ims)
    keys, cnts = [], []
    for L, rows in by_len.items():
        A = np.array(rows, np.int64)
        ii, jj = np.triu_indices(L, 1)
        kk = (A[:, ii] * nI + A[:, jj]).ravel()
        u, c = np.unique(kk, return_counts=True)
        keys.append(u)
        cnts.append(c)
    if not keys:
        return set()
    kk = np.concatenate(keys)
    cc = np.concatenate(cnts)
    order = np.argsort(kk, kind="stable")
    kk, cc = kk[order], cc[order]
    first = np.r_[True, kk[1:] != kk[:-1]]
    u = kk[first]
    c = np.add.reduceat(cc, np.flatnonzero(first))
    ok = c >= min_shared
    u, c = u[ok], c[ok]
    I, J = u // nI, u % nI
    out = set()
    for side_a, side_b in ((I, J), (J, I)):
        o = np.lexsort((-c, side_a))
        a_s, b_s = side_a[o], side_b[o]
        start = np.r_[0, np.flatnonzero(a_s[1:] != a_s[:-1]) + 1]
        for s0, s1 in zip(start, np.r_[start[1:], len(a_s)]):
            for j in range(s0, min(s1, s0 + k)):
                p, q = ims[int(a_s[j])].name, ims[int(b_s[j])].name
                out.add((p, q) if p < q else (q, p))
    return out


def _ref_floor_density(P: np.ndarray, opacity: np.ndarray, lo, shape, cell: float, z_tol: float = 0.12) -> np.ndarray:
    """Opaque floor splats (|z| <= z_tol, plan floor 0) per cell, 3x3 box-smoothed."""
    from scipy import ndimage
    op = 1.0 / (1.0 + np.exp(-opacity))
    X = P[(op > 0.5) & (np.abs(P[:, 2]) <= z_tol), :2]
    ij = np.floor((X - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    D = np.zeros(shape, np.float32)
    np.add.at(D, (ij[ok, 0], ij[ok, 1]), 1.0)
    return ndimage.uniform_filter(D, 3)


def _ref_floor_ownership(names, pts, plys, cams, owners, cell: float, log=lambda m: None,
                    ratio: float = 4.0, min_count: float = 2.0) -> dict:
    """merge.split_floor (12-09): change owners in place by floor masks; return {section: splats forced to drop}
    (over only other sections' floors: not rescued by split_cover)."""
    idx = [i for i, n in enumerate(names) if n in owners]
    allp = np.concatenate([pts[names[i]][:, :2] for i in idx])
    lo = np.percentile(allp, 0.1, axis=0) - 1.0
    hi = np.percentile(allp, 99.9, axis=0) + 1.0
    shape = tuple(np.ceil((hi - lo) / cell).astype(int) + 1)
    D = {}
    for i in idx:
        n = names[i]
        D[i] = _ref_floor_density(pts[n], plyio.read_fields(plys[n], ["opacity"])["opacity"], lo, shape, cell)
    # a section owns a floor cell when its floor is dense there and several times denser than every other section's
    # (a room floor seen by the corridor only through the door is sparse in the corridor model); else shared
    F = {}
    for i in idx:
        other = np.max([D[j] for j in idx if j != i], 0) if len(idx) > 1 else np.zeros(shape, np.float32)
        F[i] = (D[i] >= min_count) & (D[i] >= ratio * other)
    shared = np.zeros(shape, bool)
    for i in idx:
        shared |= D[i] >= min_count
    for i in idx:
        shared &= ~F[i]
    forced = {}
    for i in idx:
        n = names[i]
        ij = np.clip(np.floor((pts[n][:, :2] - lo) / cell).astype(int), 0, np.array(shape) - 1)
        own = F[i][ij[:, 0], ij[:, 1]]
        other = np.full(len(ij), -1, np.int32)
        for j in idx:
            if j != i:
                other[(other < 0) & F[j][ij[:, 0], ij[:, 1]]] = j
        o = owners[n]
        sh = shared[ij[:, 0], ij[:, 1]]
        mine = own
        theirs = other >= 0
        wall = ~own & ~theirs & ~sh
        o[mine | wall] = i
        o[theirs] = other[theirs]
        forced[n] = theirs
        log(f"{n}: floor ownership: own floor {int(mine.sum()):,}, walls/outside kept {int(wall.sum()):,}, "
            f"over other floors dropped {int(theirs.sum()):,}, shared floor (trajectory rule) {int(sh.sum()):,}")
    return forced


def _ref_partition_owner_map(names, pts, ops, cams_xy, cell: float = 0.05, min_count: float = 2.0, open_m: float = 0.30,
                        wall_half_m: float = 0.15, wall_len_m: float = 0.8, grow_m: float = 0.5, door_head_m: float = 0.25, home_m: float = 0.6, log=lambda m: None) -> tuple:
    """merge.split_partition (12-09): exclusive 2D owner map -> (owner (nx,ny) int index into names, lo, record).
    pts/ops: placed trained splat centers and opacities (0..1); cams_xy: placed camera centers (N,2) or None.
    1 footprint per section: its opaque floor (trained splats only), small holes filled (not the long empty line under
      a wall: filling it joined a room's floor to the corridor floor it saw through its door), opened at door necks,
      kept where its home cameras stand, shaved edges given back only along its own floor (never across a wall)
    2 conflicts: the section that walks there shorter from its home cameras without crossing its own walls
    3 grow each claim up to its own walls; 4 the rest (wall cores, outside) to the nearest claim."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    allp = np.concatenate([pts[n][:, :2] for n in names])
    lo = np.percentile(allp, 0.1, axis=0) - 1.0
    hi = np.percentile(allp, 99.9, axis=0) + 1.0
    shape = tuple(np.ceil((hi - lo) / cell).astype(int) + 1)

    def grid(X):
        ij = np.floor((X - lo) / cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
        g = np.zeros(shape, np.float32)
        np.add.at(g, (ij[ok, 0], ij[ok, 1]), 1.0)
        return g

    def cam_cells(C):
        if C is None or not len(C):
            return np.zeros((0, 2), int)
        ij = np.floor((C - lo) / cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
        return ij[ok]

    idx = {n: i for i, n in enumerate(names)}
    home = {}  # home cameras: no camera of another section within home_m (a room video's corridor part is not home)
    for n in names:
        c = cams_xy.get(n)
        if c is None or not len(c):
            home[n] = np.zeros((0, 2))
            continue
        others = [cams_xy[m] for m in names if m != n and cams_xy.get(m) is not None and len(cams_xy[m])]
        if others:
            d, _ = cKDTree(np.concatenate(others)).query(c, k=1)
            home[n] = c[d > home_m]
        else:
            home[n] = c
    ro = max(1, int(round(open_m / cell)))

    def fill_small_holes(m):
        """fill holes in a floor mask except long thin ones (the empty line under a wall between two floors)"""
        lab, k = ndimage.label(~m)
        if not k:
            return m
        ids = np.arange(1, k + 1)
        size = np.asarray(ndimage.sum(np.ones(shape), lab, ids))
        half = np.asarray(ndimage.maximum(ndimage.distance_transform_edt(~m), lab, ids))  # half thickness, cells
        thin_long = (half <= wall_half_m / cell) & (size * cell * cell >= wall_half_m * 2 * wall_len_m)
        fill = np.r_[False, ~thin_long]
        edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        fill[edge] = False
        return m | fill[lab]

    def region(m, n):
        """cells of m in components (after opening = door necks cut) holding home cameras of n; the opening's shaved
        edges given back by growing ro steps inside m only."""
        mo = ndimage.binary_opening(m, merge._disk(ro))
        lab, _ = ndimage.label(mo)
        ij = cam_cells(home[n])
        hit = np.unique(lab[ij[:, 0], ij[:, 1]]) if len(ij) else np.zeros(0, int)
        keep = np.isin(lab, hit[hit > 0])
        if not keep.any():
            return keep
        other = ndimage.binary_dilation(mo & ~keep, merge._disk(1))
        return ndimage.binary_dilation(keep, iterations=ro, mask=m & ~other) | keep

    D = {}
    W = {}
    for n in names:
        P, op = pts[n], ops[n]
        D[n] = ndimage.uniform_filter(grid(P[(op > 0.5) & (np.abs(P[:, 2]) <= 0.12), :2]), 3)
        w = grid(P[(op > 0.5) & (P[:, 2] > 0.3) & (P[:, 2] < 1.8), :2]) >= 1
        W[n] = w | ndimage.binary_closing(w, merge._disk(2))  # own walls, gaps between big flat wall splats bridged
    F = {n: region(fill_small_holes(D[n] >= min_count), n) for n in names}
    _ = {"F": F, "lo": lo, "W": W}  # for boundary drafting tools
    # conflicts: shorter walk from own home cameras without crossing own walls (density lied: a room video sees
    # corridor floor through its door denser than the corridor video)
    claim = np.full(shape, -1, np.int32)
    best = np.full(shape, np.inf)
    for n in names:
        g = merge.walk_distance(ndimage.binary_dilation(F[n], merge._disk(2)), W[n], cam_cells(home[n]), cell)
        g[F[n] & ~np.isfinite(g)] = 1e6   # own floor unreachable on foot still beats nothing
        b = F[n] & (g < best)
        claim[b] = idx[n]
        best[b] = g[b]
    # overlapped areas where one section clearly stood more (cameras inside) go to it whole: the corridor video that
    # walked into room4 has fewer cameras there than the room4 video, though it is often nearer
    nF = sum(F[n].astype(np.int8) for n in names)
    olab, nol = ndimage.label(nF >= 2)
    if nol:
        votes = np.zeros((nol + 1, len(names)), np.int64)
        for n in names:
            ij = cam_cells(cams_xy.get(n))
            if len(ij):
                np.add.at(votes[:, idx[n]], olab[ij[:, 0], ij[:, 1]], 1)
        for k in range(1, nol + 1):
            v = votes[k]
            o = np.argsort(-v)
            if v[o[0]] >= 5 and v[o[0]] >= 2 * v[o[1]]:
                comp = (olab == k) & F[names[o[0]]]
                claim[comp] = o[0]
    rec = {"cell_m": cell, "sections": {}}
    for n in names:  # islands won inside another room go back
        m = claim == idx[n]
        keep = region(m, n)
        claim[m & ~keep] = -1
        rec["sections"][n] = {"home_cameras": int(len(home[n])), "floor_m2": round(float(keep.sum()) * cell * cell, 2),
                              "islands_m2": round(float((m & ~keep).sum()) * cell * cell, 2)}
    # grow each claim through its own free space up to its own walls, in lockstep; rooms first for door_head_m so a
    # doorway (no wall to stop at) is the room's: the corridor video saw a closed or dark opening there, which hid the
    # room behind it, and the room's door leaf and frame are better from inside
    hub = max(names, key=lambda n: rec["sections"][n]["floor_m2"])
    head = int(round(door_head_m / cell))
    grown = 0
    for it in range(head + int(round(grow_m / cell))):
        taken = np.zeros(shape, bool)
        for n in names:
            if it < head and n == hub:
                continue
            c = ndimage.binary_dilation(claim == idx[n], merge._disk(1)) & (claim < 0) & ~W[n] & ~taken
            claim[c] = idx[n]
            taken |= c
        grown += int(taken.sum())
        if not taken.any() and it >= head:
            break
    rec["hub"] = hub
    rec["grown_m2"] = round(grown * cell * cell, 2)
    if (claim < 0).all():
        return None, lo, rec
    _, (ii, jj) = ndimage.distance_transform_edt(claim < 0, return_indices=True)
    owner = claim[ii, jj]
    log(f"partition: owner map {shape[0]}x{shape[1]} cells of {cell} m, floors "
        + ", ".join(f"{n} {r['floor_m2']} m2" for n, r in rec["sections"].items()) + f", grown {rec['grown_m2']} m2")
    return owner, lo, rec


def _ref_frame_scale(im, cam, depth: np.ndarray, conf: np.ndarray, conf_thr: float,
                pts: dict, ds) -> tuple[float | None, int, float | None]:
    """One frame: median of registered-point model z depth / LingBot depth. Returns (s_f, n points, relative MAD)."""
    sel = np.flatnonzero(im.pid >= 0) if len(im.pid) else np.zeros(0, int)
    sel = [k for k in sel if int(im.pid[k]) in pts]
    if len(sel) < 3:
        return None, len(sel), None
    X = np.array([pts[int(im.pid[k])] for k in sel], float)
    xy = np.asarray(im.xy, float)[sel]
    z = (X @ im.R.T + np.asarray(im.t, float))[:, 2]
    u, v = dc.xp.image_to_depth_px(xy[:, 0], xy[:, 1], dc._image_size(cam, ds), ds.input_wh, ds.depth_wh)
    d, ok = dc._sample_nearest(depth, u, v)
    c, _ = dc._sample_nearest(conf, u, v)
    ok &= (d > 1e-6) & (c >= conf_thr) & (z > 0.05)
    if ok.sum() < 3:
        return None, int(ok.sum()), None
    r = z[ok] / d[ok]
    med = float(np.median(r))
    mad = float(1.4826 * np.median(np.abs(r / med - 1.0)))
    return med, int(ok.sum()), mad


def _ref_ply_health(path: Path, chunk: int = 2_000_000) -> dict:
    h = plyio.read_header(path)
    mm = np.memmap(path, dtype=h.dtype, mode="r", offset=h.data_offset, shape=(h.count,))
    names = [n for n in h.dtype.names if h.dtype.fields[n][0].kind == "f"]
    nan = inf = 0
    ops = []
    for k in range(0, h.count, chunk):
        blk = np.asarray(mm[k:k + chunk])
        F = np.stack([blk[n] for n in names], 1)
        nan += int(np.isnan(F).any(1).sum())
        inf += int(np.isinf(F).any(1).sum())
        op = blk["opacity"].astype(np.float64)
        op = op[np.isfinite(op)]
        ops.append(1 / (1 + np.exp(-np.clip(op, -60, 60))))
    del mm
    o = np.concatenate(ops) if ops else np.zeros(0)
    q = np.quantile(o, [0.1, 0.5, 0.9]).round(4).tolist() if len(o) else [None] * 3
    return {"count": int(h.count), "nan_rows": nan, "inf_rows": inf,
            "translucent_ratio": round(float((o < 0.5).mean()), 4) if len(o) else 0.0,
            "opacity_q10_50_90": q}


def _ref_merge_files(out, items, masks):
    heads = [plyio.read_header(p) for p, _ in items]
    dt = plyio.common_dtype([h.names for h in heads])
    total = sum(h.count if m is None else int(np.count_nonzero(m)) for h, m in zip(heads, masks))
    with open(out, "wb") as f:
        f.write(plyio._header_bytes(dt, total, heads[0].comments))
        for (p, M), keep in zip(items, masks):
            ply = plyio.read(p)
            if keep is not None:
                ply = plyio.GaussianPly(ply.data[np.asarray(keep)], ply.comments)
            if M is not None:
                ply = plyio.transform(ply, M)
            f.write(np.ascontiguousarray(plyio.conform(ply.data, dt)).data)


def _ref_hole_cover(train, Q, r):
    from scipy.spatial import cKDTree
    op = train.opacity()
    keep = op > 0.05
    cover = np.zeros(len(Q))
    tree = cKDTree(train.xyz[keep]); opk = op[keep]
    for s in range(0, len(Q), 20000):
        for j, idx in enumerate(tree.query_ball_point(Q[s:s + 20000], r)):
            cover[s + j] = opk[idx].sum()
    return cover


# ---------------------------------------------------------------- helpers
def _rand_ply(rng, n, names, opacity=None):
    p = plyio.make(n, names)
    for k in names:
        p.data[k] = rng.normal(0, 1, n).astype(np.float32)
    if opacity is not None:
        p.data["opacity"] = opacity
    return p


def _similarity(rng, s=1.3):
    from scipy.spatial.transform import Rotation
    M = np.eye(4)
    M[:3, :3] = s * Rotation.from_rotvec(rng.normal(0, 1, 3)).as_matrix()
    M[:3, 3] = rng.normal(0, 3, 3)
    return M


# ---------------------------------------------------------------- 1 walls.model_identity cache / poses fingerprint
def test_model_identity_cache_matches_hash_and_sees_rewrite(tmp_path):
    d = tmp_path / "sparse"
    d.mkdir()
    ib = d / "images.bin"
    ib.write_bytes((3).to_bytes(8, "little") + b"a" * 100)
    want = {"n_images": 3, "images_bin_sha1": hashlib.sha1(ib.read_bytes()).hexdigest()}
    a = walls.model_identity(d)
    assert a == want
    a["n_images"] = 99                                     # callers' dicts never touch the cache
    assert walls.model_identity(d) == want
    st = ib.stat()
    ib.write_bytes((3).to_bytes(8, "little") + b"b" * 100)  # same size, new content
    os.utime(ib, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert walls.model_identity(d)["images_bin_sha1"] == hashlib.sha1(ib.read_bytes()).hexdigest()
    assert walls.model_identity(tmp_path / "none") is None


def test_frames_fp_fast_equals_glob_stat(tmp_path):
    fr = tmp_path / "frames"
    fr.mkdir()
    paths = SimpleNamespace(frames=fr)
    assert poses._frames_fp_fast(paths) is None and poses._frames_fp_fast(SimpleNamespace(frames=tmp_path / "x")) is None
    for i, n in enumerate(["f_000010.jpg", "f_000002.jpg", "f_000100.jpg", "g_000001.jpg", "f_1.png"]):
        (fr / n).write_bytes(b"x" * (i + 1))
    assert poses._frames_fp_fast(paths) == poses._fp(poses._frames(paths))


# ---------------------------------------------------------------- 2 read_cameras
def test_read_cameras_equals_read_model(tmp_path):
    cams = {1: cm.Camera(1, 1, 640, 480, np.array([500.0, 500, 320, 240])),
            4: cm.Camera(4, 2, 960, 540, np.array([700.0, 480, 270, 0.01]))}
    ims = {2: cm.Image(2, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, "a.jpg"),
           5: cm.Image(5, np.array([1.0, 0, 0, 0]), np.ones(3), 4, "b.jpg")}
    cm.write_model(cm.Model(cams, ims, {}), tmp_path / "m")
    got, want = cm.read_cameras(tmp_path / "m"), cm.read_model(tmp_path / "m").cameras
    assert got.keys() == want.keys()
    for k in got:
        assert (got[k].model, got[k].width, got[k].height) == (want[k].model, want[k].width, want[k].height)
        assert np.array_equal(got[k].params, want[k].params)


# ---------------------------------------------------------------- 3 covis_pairs
def _covis_model(rng, n_img=25, n_pts=1500):
    ids = rng.choice(np.arange(1, 8 * n_img), n_img, replace=False)
    ims = {int(i): cm.Image(int(i), np.array([1.0, 0, 0, 0]), np.zeros(3), 1, f"f_{int(i):04d}.jpg") for i in ids}
    pts = {}
    for p in range(n_pts):
        L = int(rng.integers(1, 9))
        c = int(rng.integers(0, n_img))                    # local tracks so counts vary and tie
        tr = ids[np.clip(c + rng.integers(-3, 4, L), 0, n_img - 1)]
        if L > 3 and rng.random() < 0.2:
            tr[1] = tr[0]                                  # an image twice in one track
        track = np.c_[tr, rng.integers(0, 500, L)].astype(np.uint32)
        pts[p + 1] = cm.Point3D(p + 1, np.zeros(3), np.zeros(3, np.uint8), 0.5, track)
    return cm.Model({}, ims, pts)


@pytest.mark.parametrize("seed", [0, 1])
def test_covis_pairs_equals_reference(seed):
    rng = np.random.default_rng(seed)
    m = _covis_model(rng)
    names = {im.name for im in m.images.values()}
    sub = set(sorted(names)[::2])
    for nm in (None, sub):
        for k, ms in ((1, 1), (2, 5), (4, 12), (3, 10_000)):
            assert sfm_link.covis_pairs(m, nm, k, ms) == _ref_covis_pairs(m, nm, k, ms)
    assert sfm_link.covis_pairs(cm.Model({}, m.images, {}), None, 2, 1) == set()


# ---------------------------------------------------------------- 4 merge_files streamed
def test_merge_files_chunked_bytes_identical(tmp_path):
    rng = np.random.default_rng(0)
    a = _rand_ply(rng, 53, plyio.brush_names(2))
    b = _rand_ply(rng, 41, plyio.lichtfeld_names(1))
    c = _rand_ply(rng, 0, plyio.brush_names(0))
    for p, n in ((a, "a.ply"), (b, "b.ply"), (c, "c.ply")):
        plyio.write(tmp_path / n, p)
    items = [(tmp_path / "a.ply", _similarity(rng)), (tmp_path / "b.ply", _similarity(rng, 0.7)),
             (tmp_path / "c.ply", _similarity(rng)), (tmp_path / "a.ply", None)]
    masks = [rng.random(53) < 0.6, None, None, rng.random(53) < 0.3]
    _ref_merge_files(tmp_path / "ref.ply", items, masks)
    for rows in (1, 7, 1 << 20):
        r = plyio.merge_files(tmp_path / f"new{rows}.ply", items, masks=masks, chunk_rows=rows)
        assert (tmp_path / f"new{rows}.ply").read_bytes() == (tmp_path / "ref.ply").read_bytes()
        assert r["parts"] == [int(masks[0].sum()), 41, 0, int(masks[3].sum())]
    with open(tmp_path / "a.ply", "r+b") as f:             # truncated input still fails clearly
        f.truncate(f.seek(0, 2) - 10)
    with pytest.raises(plyio.PlyError, match="not enough data"):
        plyio.merge_files(tmp_path / "bad.ply", items[:1], chunk_rows=7)
    assert not (tmp_path / "bad.ply").exists()


def test_transform_inplace_equals_copy():
    rng = np.random.default_rng(3)
    p = _rand_ply(rng, 30, plyio.lichtfeld_names(3))
    M = _similarity(rng)
    want = plyio.transform(p, M)
    q = plyio.GaussianPly(p.data.copy(), [])
    got = plyio.transform(q, M, inplace=True)
    assert got.data is q.data and got.data.tobytes() == want.data.tobytes()


# ---------------------------------------------------------------- 5-7 merge grids
def test_count_grid_equals_add_at():
    rng = np.random.default_rng(0)
    shape = (17, 23)
    i, j = rng.integers(0, 17, 5000), rng.integers(0, 23, 5000)
    g = np.zeros(shape, np.float32)
    np.add.at(g, (i, j), 1.0)
    got = merge._count_grid(i, j, shape)
    assert got.dtype == np.float32 and np.array_equal(got, g)
    assert np.array_equal(merge._count_grid(i[:0], j[:0], shape), np.zeros(shape, np.float32))


def test_grid_cap_raises():
    with pytest.raises(ValueError, match="cells"):
        merge._grid_shape(np.zeros(2), np.array([1e4, 1e4]), 0.05, "test")


def _floor_scene(rng, tmp_path, n_sec=3):
    names, pts, plys = [], {}, {}
    for s in range(n_sec):
        n = f"s{s}"
        x0 = 3.0 * s
        P = np.vstack([np.c_[rng.uniform(x0, x0 + 4, 3000), rng.uniform(0, 3, 3000), rng.normal(0, 0.03, 3000)],
                       np.c_[rng.uniform(x0 - 1, x0 + 5, 800), rng.uniform(0, 3, 800), rng.uniform(0.3, 2.5, 800)]])
        ply = plyio.make(len(P), ["x", "y", "z", "opacity"] + plyio.REQUIRED[4:])
        ply.data["opacity"] = rng.normal(1, 1.5, len(P))
        plyio.write(tmp_path / f"{n}.ply", ply)
        names.append(n)
        pts[n], plys[n] = P, tmp_path / f"{n}.ply"
    return names, pts, plys


@pytest.mark.parametrize("ratio", [4.0, 1.0, 0.5])
def test_floor_ownership_equals_reference(tmp_path, ratio):
    rng = np.random.default_rng(1)
    names, pts, plys = _floor_scene(rng, tmp_path)
    own0 = {n: rng.integers(0, len(names), len(pts[n])).astype(np.int64) for n in names}
    o_new = {n: v.copy() for n, v in own0.items()}
    o_ref = {n: v.copy() for n, v in own0.items()}
    f_new = merge.floor_ownership(names, pts, plys, None, o_new, 0.1, ratio=ratio)
    f_ref = _ref_floor_ownership(names, pts, plys, None, o_ref, 0.1, ratio=ratio)
    assert f_new.keys() == f_ref.keys()
    for n in names:
        assert np.array_equal(f_new[n], f_ref[n]) and np.array_equal(o_new[n], o_ref[n])
    assert any(f_new[n].any() for n in names)


def _partition_scene(rng):
    def floor(x0, x1, y0, y1, n):
        return np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), rng.normal(0, 0.02, n)]

    def wall(x0, x1, y0, y1, n):
        return np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), rng.uniform(0.4, 1.6, n)]
    A = np.vstack([floor(0, 6, 0, 1.6, 12000), floor(2.5, 3.5, 1.8, 2.6, 400),
                   wall(0, 2.5, 1.65, 1.75, 1500), wall(3.5, 6, 1.65, 1.75, 1500)])
    B = np.vstack([floor(1.5, 4.5, 1.8, 4.0, 10000), floor(2.0, 4.0, 0.8, 1.6, 900),
                   wall(1.5, 2.5, 1.65, 1.75, 600), wall(3.5, 4.5, 1.65, 1.75, 600), wall(1.4, 1.5, 1.8, 4, 800)])
    pts = {"A": A, "B": B}
    ops = {n: np.clip(rng.normal(0.85, 0.2, len(P)), 0, 1) for n, P in pts.items()}
    cams = {"A": np.c_[np.linspace(0.3, 5.7, 40), np.full(40, 0.8)],
            "B": np.vstack([np.c_[np.linspace(2, 4, 30), np.full(30, 3.0)], [[3.0, 1.2], [3.1, 1.0]]])}
    return ["A", "B"], pts, ops, cams


def test_partition_owner_map_equals_reference():
    names, pts, ops, cams = _partition_scene(np.random.default_rng(0))
    o_new, lo_new, r_new = merge.partition_owner_map(names, pts, ops, cams, 0.05)
    o_ref, lo_ref, r_ref = _ref_partition_owner_map(names, pts, ops, cams, 0.05)
    assert np.array_equal(lo_new, lo_ref) and r_new == r_ref
    assert o_new is not None and np.array_equal(o_new, o_ref)
    assert set(np.unique(o_new)) == {0, 1} and r_new["grown_m2"] > 0


# ---------------------------------------------------------------- 8 depth_cues.frame_scale
def test_frame_scale_point_table_equals_dict():
    rng = np.random.default_rng(0)
    pts = {int(i): rng.normal(0, 1, 3) + [0, 0, 5] for i in rng.choice(10_000, 400, replace=False)}
    keys = np.array(list(pts))
    pid = np.where(rng.random(300) < 0.7, rng.choice(keys, 300), rng.integers(-1, 10_000, 300))
    im = cm.Image(1, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, "a.jpg", rng.uniform(0, 640, (300, 2)), pid)
    cam = cm.Camera(1, 1, 640, 480, np.array([500.0, 500, 320, 240]))
    ds = SimpleNamespace(image_wh=(640, 480), input_wh=(320, 240), depth_wh=(160, 120))
    depth = rng.uniform(1, 9, (120, 160)).astype(np.float32)
    conf = rng.uniform(0, 1, (120, 160)).astype(np.float32)
    want = _ref_frame_scale(im, cam, depth, conf, 0.3, pts, ds)
    assert want[0] is not None
    assert dc.frame_scale(im, cam, depth, conf, 0.3, pts, ds) == want
    assert dc.frame_scale(im, cam, depth, conf, 0.3, dc.PointTable(pts), ds) == want
    assert dc.frame_scale(im, cam, depth, conf, 0.3, {}, ds) == _ref_frame_scale(im, cam, depth, conf, 0.3, {}, ds)


# ---------------------------------------------------------------- 9 backdrop.hole_mask
def test_hole_mask_equals_loop():
    rng = np.random.default_rng(0)
    train = plyio.make(4000, ["x", "y", "z", "opacity"])
    train.data["x"], train.data["y"] = rng.uniform(0, 4, 4000), rng.uniform(0, 4, 4000)
    train.data["z"] = rng.normal(0, 0.05, 4000)
    train.data["opacity"] = rng.normal(0, 2, 4000)
    g = np.stack(np.meshgrid(np.arange(-1, 5, 0.1), np.arange(-1, 5, 0.1)), -1).reshape(-1, 2)
    Q = np.c_[g, np.zeros(len(g))]
    kind = rng.integers(0, 3, len(Q))
    from scipy.spatial import cKDTree
    r = float(np.median(cKDTree(Q).query(Q, k=2)[0][:, 1])) * 3.0
    cover = _ref_hole_cover(train, Q, r)
    for thr in (0.5, 1.0, 3.0):
        for kw in (False, True):
            want = cover < thr
            if not kw:
                want &= kind != backdrop.WALL
            got = backdrop.hole_mask(train, Q, kind, thr=thr, keep_walls=kw)
            assert np.array_equal(got, want)
    assert 0 < want.sum() < len(Q)


# ---------------------------------------------------------------- 10 pair_verify lazy keypoints
def test_verify_pairs_lazy_keypoints_cache_size_irrelevant(tmp_path, monkeypatch):
    from test_a_pair_verify import _make_db, _pairs_left
    db = tmp_path / "a.db"
    ref = _make_db(db, np.random.default_rng(0))
    db2 = tmp_path / "b.db"
    shutil.copy2(db, db2)
    st = pv.verify_pairs(db, ref)
    monkeypatch.setattr(pv, "KP_CACHE", 1)
    assert pv.verify_pairs(db2, ref) == st and _pairs_left(db) == _pairs_left(db2)
    assert st["pairs"] == 6 and st["dropped"] == 3


# ---------------------------------------------------------------- 11 qa.ply_health
def test_ply_health_equals_reference(tmp_path):
    rng = np.random.default_rng(0)
    p = _rand_ply(rng, 500, plyio.brush_names(1))
    p.data["x"][[3, 7]] = np.nan
    p.data["f_rest_2"][[7, 9, 11]] = np.inf
    p.data["opacity"][20] = -np.inf
    plyio.write(tmp_path / "a.ply", p)
    dt = np.dtype([(k, "<f8" if k == "x" else "<f4") for k in p.names] + [("flag", "u1")])
    q = np.zeros(len(p.data), dt)
    for k in p.names:
        q[k] = p.data[k]
    plyio.write(tmp_path / "b.ply", plyio.GaussianPly(q, []))
    for f in ("a.ply", "b.ply"):
        for ch in (64, 2_000_000):
            assert qa.ply_health(tmp_path / f, ch) == _ref_ply_health(tmp_path / f, ch)
    assert qa.ply_health(tmp_path / "a.ply")["nan_rows"] == 2 and qa.ply_health(tmp_path / "a.ply")["inf_rows"] == 4
