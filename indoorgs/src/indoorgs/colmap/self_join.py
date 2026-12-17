"""Join the pieces of a neighbor-pairs-only COLMAP pass into one pose set (register.mode self, P14-1).

A mapper run on neighbor pairs only cannot fold on a false loop pair, but it breaks where the walk is hard (a turn
in place at a corridor end, a blank wall), and across such a spot it can carry on from a few matches with a turned
side or a wrong scale. So each model is cut into trusted parts first, from the video's own timing:

- capture gaps: a run of more than max_gap unregistered frames splits a model (split_gaps);
- scale breaks: a lasting jump in the camera step length (median over `win` steps before vs after, both sides
  moving) splits it too (split_scale).

Parts are then joined, largest first:

- parts that share images (the mapper can register the same frames in two models) by a similarity fit on the shared
  cameras (rotation from the camera rotations, then scale and shift: works on a straight corridor);
- parts that share none through 3D points seen in far image pairs (RANSAC similarity). A repeating pattern can
  agree with itself over many pairs, so a hypothesis must also fit the walk: piece ends close in time are close in
  space, and both pieces walk at a similar step length. Rejected hypotheses are dropped and the next one is tried.

Parts that cannot be joined are left out (returned group = the largest). Poses are (R_world_from_cam, center) in the
largest part's model frame (COLMAP units)."""
from __future__ import annotations

import math

import numpy as np

Pose = tuple[np.ndarray, np.ndarray]


def _steps(C: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.diff(C, axis=0), axis=1)


def _finite_median(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def scale_breaks(names: list[str], C: np.ndarray, win: int = 8, ratio: float = 4.0, moving: float = 0.3,
                 depth: np.ndarray | None = None) -> list[dict]:
    """Where the camera step length jumps and stays: the median of the `win` steps before and after differ by more
    than `ratio`, both sides moving (> moving x the run's median step). The break is placed at the step where the
    mean log step changes most; "at" = index of the first frame after it. names in capture order, C their centers.
    depth (optional, per frame, NaN = unknown): median distance to the frame's 3D points. A wrong scale moves the
    points with the cameras, so depth jumps by the same ratio; a real change of walking speed leaves it as it was,
    and such a jump (depth ratio below the 4th root of the step ratio) is not a break (review 12-17)."""
    n = len(names)
    if n < 2 * win + 2:
        return []
    st = _steps(C)
    med = float(np.median(st)) if len(st) else 0.0
    if med <= 0:
        return []
    lg = np.log(np.maximum(st, 1e-6 * med))
    cand = []
    for j in range(win, len(st) - win + 1):
        a, b = float(np.median(st[j - win:j])), float(np.median(st[j:j + win])) if j + win <= len(st) else 0.0
        if min(a, b) < moving * med:
            continue
        if max(a, b) / min(a, b) > ratio:
            cand.append((j, max(a, b) / min(a, b), abs(float(lg[j - win:j].mean() - lg[j:j + win].mean()))))
    out: list[dict] = []
    for j, r, sc in cand:
        if out and j - out[-1]["step"] < win:
            if sc > out[-1]["score"]:
                out[-1] = {"step": j, "at": j + 1, "ratio": r, "score": sc}
            continue
        out.append({"step": j, "at": j + 1, "ratio": r, "score": sc})
    if depth is not None:
        # placed from the steps alone; depth only vetoes a whole break (gating single candidates moved breaks onto
        # worse places: synthetic v4 seed 2, 20 -> 98 images off by > 1 m)
        keep = []
        for br in out:
            j = br["step"]
            a, b = float(np.median(st[max(0, j - win):j])), float(np.median(st[j:j + win]))
            da, db = _finite_median(depth[max(0, j - win):j + 1]), _finite_median(depth[j + 1:j + 1 + win])
            if np.isfinite(da) and np.isfinite(db) and da > 0 and db > 0 and a > 0 and b > 0:
                dr = db / da if b > a else da / db          # depth change in the step's direction
                # a speed change keeps the depth (dr ~ 1); a wrong scale moves it with the steps, though less
                # sharply (the camera nears a wall, points shared across the break): 4th root, not the full ratio
                if dr < (max(a, b) / min(a, b)) ** 0.25:
                    continue
            keep.append(br)
        out = keep
    return out


def split_scale(names: list[str], run: dict[str, Pose], win: int = 8, ratio: float = 4.0,
                depth: dict[str, float] | None = None) -> tuple[list[dict], list]:
    """Split a run at its scale breaks (scale_breaks). Each part has a scale of its own; parts are joined again only
    through shared images or 3D points like any other piece. Returns (parts, breaks)."""
    order = [nm for nm in names if nm in run]
    if len(order) < 3:
        return [dict(run)], []
    dp = None if depth is None else np.array([depth.get(nm, np.nan) for nm in order], float)
    br = scale_breaks(order, np.array([run[nm][1] for nm in order]), win, ratio, depth=dp)
    cuts = [0] + [b["at"] for b in br] + [len(order)]
    return [{nm: run[nm] for nm in order[a:b]} for a, b in zip(cuts, cuts[1:])], br


def image_depths(m) -> dict[str, float]:
    """{image name: median distance from the camera to the 3D points it sees} of a COLMAP model."""
    out = {}
    pts = m.points
    for im in m.images.values():
        ids = [int(q) for q in im.pid if q >= 0 and int(q) in pts]
        if len(ids) >= 5:
            X = np.array([pts[q].xyz for q in ids])
            out[im.name] = float(np.median(np.linalg.norm(X - im.center, axis=1)))
    return out


def mean_rotation(Ms: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.sum(Ms, 0))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def fit_sim3_poses(Rs: np.ndarray, Cs: np.ndarray, Rd: np.ndarray, Cd: np.ndarray, thr_frac: float = 0.05,
                   rot_tol_deg: float = 5.0):
    """Similarity dst ~ (s, R, t) from shared cameras: R from the camera rotations (robust: median-consensus over
    R_dst R_src^T, refined as the mean of those within rot_tol_deg), then s, t from the centers with R fixed (works on
    a straight corridor, where centers alone leave the roll about the corridor free). Returns (s, R, t, inlier mask)
    or None. Inlier = rotation within rot_tol_deg and center within thr_frac x extent of the shared dst centers."""
    n = len(Cs)
    if n < 2:
        return None
    Q = np.einsum("nij,nkj->nik", Rd, Rs)               # R_dst R_src^T per camera
    ang = lambda A, B: np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))
    best = None
    for i in range(n):
        ok = np.array([ang(Q[i], Q[j]) < rot_tol_deg for j in range(n)])
        if best is None or ok.sum() > best.sum():
            best = ok
    R = mean_rotation(Q[best])
    a, b = Cs @ R.T, Cd
    ext = float(np.linalg.norm(Cd.max(0) - Cd.min(0)))
    thr = max(thr_frac * ext, 1e-9)
    inl = best.copy()
    for _ in range(3):
        if inl.sum() < 2:
            return None
        am, bm = a[inl].mean(0), b[inl].mean(0)
        va = float(((a[inl] - am) ** 2).sum())
        if va <= 1e-12:
            return None
        s = float(((a[inl] - am) * (b[inl] - bm)).sum()) / va
        if s <= 0:
            return None
        t = bm - s * am
        res = np.linalg.norm(s * a + t - b, axis=1)
        inl = best & (res < thr)
    rang = np.array([ang(R, Q[j]) for j in range(n)])
    return s, R, t, (rang < rot_tol_deg) & (res < thr)


def split_gaps(names: list[str], piece: dict[str, Pose], max_gap: int) -> list[dict[str, Pose]]:
    """Split a model at capture-order gaps of more than max_gap missing frames: the mapper can carry a model across
    a gap with no neighbor pairs (from a few far matches), and the side it attaches that way is often turned or
    misplaced. Each run is joined again only through images it shares with other pieces."""
    idx = {nm: k for k, nm in enumerate(names)}
    order = sorted((nm for nm in piece if nm in idx), key=idx.get)
    runs, cur = [], []
    for nm in order:
        if cur and idx[nm] - idx[cur[-1]] > max_gap + 1:
            runs.append(cur)
            cur = []
        cur.append(nm)
    if cur:
        runs.append(cur)
    return [{nm: piece[nm] for nm in r} for r in runs]


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Least-squares similarity dst ~ s R src + t. None if src is degenerate."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    var = float((a ** 2).sum()) / len(src)
    if var <= 1e-12:
        return None
    U, D, Vt = np.linalg.svd(b.T @ a / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return float(np.trace(np.diag(D) @ S)) / var, R, mu_d - float(np.trace(np.diag(D) @ S)) / var * R @ mu_s


def ransac_points(src: np.ndarray, dst: np.ndarray, tag: np.ndarray, thr: float, iters: int = 2000, seed: int = 0):
    """Similarity dst ~ s R src + t from 3D-3D correspondences (3-point samples drawn from three different image
    pairs, tag = pair index). Returns (s, R, t, inlier mask) or None."""
    n = len(src)
    if n < 3 or len(set(tag.tolist())) < 3:
        return None
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        if len(set(tag[idx].tolist())) < 3:
            continue
        f = umeyama(src[idx], dst[idx])
        if f is None or f[0] <= 0:
            continue
        s, R, t = f
        inl = np.linalg.norm(s * src @ R.T + t - dst, axis=1) < thr
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    if best is None or best_n < 3:
        return None
    for _ in range(2):
        if best.sum() < 3:
            return None
        f = umeyama(src[best], dst[best])
        if f is None:
            return None
        s, R, t = f
        best = np.linalg.norm(s * src @ R.T + t - dst, axis=1) < thr
    return s, R, t, best


class _Group:
    """Joined poses in one frame + where each image's 3D points come from (model index and model->group
    similarity)."""

    def __init__(self, poses: dict, model: int | None):
        self.poses, self.model = dict(poses), model
        self.xf = {nm: (model, 1.0, np.eye(3), np.zeros(3)) for nm in poses if model is not None}

    def absorb(self, g: "_Group", s: float, R: np.ndarray, t: np.ndarray) -> None:
        """Add g, mapped into this frame by s, R, t. Shared images keep this group's pose."""
        for nm, (Rw, C) in g.poses.items():
            if nm in self.poses:
                continue
            self.poses[nm] = (R @ Rw, s * R @ C + t)
            if nm in g.xf:
                mi, s0, R0, t0 = g.xf[nm]
                self.xf[nm] = (mi, s * s0, R @ R0, s * R @ t0 + t)

    def step(self, idx: dict) -> float:
        """Median camera step between frames next to each other in capture order (per frame of index gap)."""
        ks = sorted((idx[nm], nm) for nm in self.poses if nm in idx)
        if len(ks) < 2:
            return 0.0
        gaps = np.diff([k for k, _ in ks])
        lim = 3 * max(1, int(np.median(gaps)))             # neighbors in a pass that used every Nth image
        d = [np.linalg.norm(self.poses[b][1] - self.poses[a][1]) / (kb - ka)
             for (ka, a), (kb, b) in zip(ks, ks[1:]) if kb - ka <= lim]
        return float(np.median(d)) if d else 0.0


def _point_links(a: _Group, b: _Group, models: list, matches: list, min_pairs: int):
    """3D-3D correspondences between groups a and b through matched keypoints of image pairs (one image in each)
    whose keypoints have 3D points in their models. Returns (pts in b frame, pts in a frame, pair tag)."""
    src, dst, tag = [], [], []
    for k, (na, nb, m) in enumerate(matches):
        if na in b.xf and nb in a.xf:
            na, nb, m = nb, na, m[:, ::-1]
        if not (na in a.xf and nb in b.xf):
            continue
        (ma, sa, Ra, ta), (mb, sb, Rb, tb) = a.xf[na], b.xf[nb]
        ia, ib = models[ma].by_name.get(na), models[mb].by_name.get(nb)
        if ia is None or ib is None:
            continue
        pa, pb = ia.pid[m[:, 0]], ib.pid[m[:, 1]]
        ok = (pa >= 0) & (pb >= 0)
        for x, y in zip(pa[ok], pb[ok]):
            Pa, Pb = models[ma].m.points.get(int(x)), models[mb].m.points.get(int(y))
            if Pa is None or Pb is None:
                continue
            dst.append(sa * Ra @ Pa.xyz + ta)
            src.append(sb * Rb @ Pb.xyz + tb)
            tag.append(k)
    if len(set(tag)) < min_pairs:
        return None
    return np.array(src), np.array(dst), np.array(tag)


def continuity(a: dict, b: dict, s: float, R: np.ndarray, t: np.ndarray, idx: dict, step: float,
               max_gap: int = 30, slack: float = 3.0) -> dict | None:
    """Check a join against the walk: where a frame of b and a frame of a are within max_gap frames of each other in
    capture order (the ends of two pieces of one walk), the mapped b camera must be within slack x (gap + 1) x step
    of the a camera. Returns {"checked", "bad", "worst"} or None when no such frames exist (photo sets)."""
    ia = sorted((idx[nm], nm) for nm in a if nm in idx)
    if not ia:
        return None
    ka = np.array([k for k, _ in ia])
    checked, bad, worst = 0, 0, 0.0
    seen = set()
    for nm, (_, C) in b.items():
        if nm not in idx or nm in a:
            continue
        k = idx[nm]
        j = int(np.argmin(np.abs(ka - k)))
        gap = abs(int(ka[j]) - k)
        if gap > max_gap or ia[j][1] in seen:
            continue
        seen.add(ia[j][1])
        d = float(np.linalg.norm(s * R @ C + t - a[ia[j][1]][1]))
        lim = slack * (gap + 1) * step
        checked += 1
        bad += d > lim
        worst = max(worst, d / max(lim, 1e-12))
    return {"checked": checked, "bad": bad, "worst": round(worst, 2)} if checked else None


class _ModelIndex:
    def __init__(self, m):
        self.m = m
        self.by_name = {im.name: im for im in m.images.values()}


def join_pieces(names: list[str], pieces: list[dict[str, Pose]], min_shared: int = 3, min_inlier_frac: float = 0.6,
                win: int = 8, ratio: float = 4.0, max_gap: int = 3, min_run: int = 3, models: list | None = None,
                matches: list | None = None, min_link_pairs: int = 3, min_link_points: int = 30,
                link_thr_steps: float = 1.0, max_hypotheses: int = 5, max_step_ratio: float = 2.5,
                max_step_ratio_unchecked: float = 1.5,
                continuity_gap: int = 30) -> tuple[dict[str, Pose], dict]:
    """pieces: per model {name: (R_world_from_cam, center)}. Splits each at capture gaps (split_gaps), repairs scale
    breaks in each run, then joins runs sharing >= min_shared images (fit_sim3_poses, >= min_inlier_frac of the shared
    cameras agree), largest first. With models (COLMAP models, same order as pieces) and matches ([(name_a, name_b,
    (k,2) keypoint index pairs)], e.g. the far pairs of the database), groups that share no image are then joined
    through 3D points seen in matched images (ransac_points, threshold link_thr_steps x median camera step, >=
    min_link_points inliers from >= min_link_pairs image pairs): a lookalike place gives few consistent pairs, the
    true overlap many. Returns (poses of the largest group, info)."""
    groups, info_p = [], []
    for mi, pc in enumerate(pieces):
        depth = image_depths(models[mi]) if models is not None else None
        for run in split_gaps(names, pc, max_gap):
            parts, br = split_scale(names, run, win, ratio, depth)
            info_p.append({"model": mi, "images": len(run), "parts": [len(q) for q in parts],
                           "scale_breaks": [{"at": [nm for nm in names if nm in run][b["at"]],
                                             "ratio": round(b["ratio"], 2)} for b in br]})
            for q in parts:
                if len(q) >= min_run:
                    groups.append(_Group(q, mi if models is not None else None))
    if not groups:
        return {}, {"models": len(pieces), "pieces": info_p, "joins": [], "point_hypotheses": [], "base_model": None,
                    "groups_left": [], "group_names": []}
    joins: list[dict] = []
    rejected: list[dict] = []
    idx = {nm: k for k, nm in enumerate(names)}

    def merge_shared() -> bool:
        groups.sort(key=lambda g: -len(g.poses))
        for i, a in enumerate(groups):
            for j in range(i + 1, len(groups)):
                b = groups[j]
                sh = sorted(set(a.poses) & set(b.poses))
                if len(sh) < min_shared:
                    continue
                f = fit_sim3_poses(np.array([b.poses[nm][0] for nm in sh]), np.array([b.poses[nm][1] for nm in sh]),
                                   np.array([a.poses[nm][0] for nm in sh]), np.array([a.poses[nm][1] for nm in sh]))
                frac = 0.0 if f is None else float(f[3].mean())
                if f is None or frac < min_inlier_frac:
                    continue
                a.absorb(b, *f[:3])
                joins.append({"by": "shared images", "images": len(b.poses), "shared": len(sh),
                              "agree": round(frac, 3)})
                del groups[j]
                return True
        return False

    def merge_points() -> bool:
        if models is None or not matches:
            return False
        mx = [_ModelIndex(m) for m in models]
        best = None
        tried = rejected
        for i, a in enumerate(groups):
            for j in range(i + 1, len(groups)):
                b = groups[j]
                if len(set(a.poses) & set(b.poses)) >= min_shared:
                    continue                    # they share images and those disagreed (merge_shared): not one place
                lk = _point_links(a, b, mx, matches, min_link_pairs)
                if lk is None:
                    continue
                src, dst, tag = lk
                keep = np.ones(len(src), bool)
                for h in range(max_hypotheses):              # strongest consensus first; a lookalike place can
                    if keep.sum() < min_link_points:         # agree with itself, the walk's continuity decides
                        break
                    f = ransac_points(src[keep], dst[keep], tag[keep], link_thr_steps * max(a.step(idx), 1e-9), seed=h)
                    if f is None:
                        break
                    inl = np.zeros(len(src), bool)
                    inl[np.flatnonzero(keep)[f[3]]] = True
                    n_in, n_pairs = int(inl.sum()), len(set(tag[inl].tolist()))
                    if n_in < min_link_points or n_pairs < min_link_pairs:
                        break
                    cont = continuity(a.poses, b.poses, *f[:3], idx, max(a.step(idx), 1e-9), max_gap=continuity_gap)
                    sa, sb = a.step(idx), b.step(idx)
                    speed = f[0] * sb / sa if sa > 0 and sb > 0 else None   # same walker: similar step length
                    rec = {"hypothesis": h, "inliers": n_in, "pairs_agreeing": n_pairs, "continuity": cont,
                           "step_ratio": None if speed is None else round(speed, 3)}
                    tried.append(rec)
                    lim = max_step_ratio if cont is not None else max_step_ratio_unchecked
                    if (cont is not None and cont["bad"]) or (speed is not None and not 1 / lim < speed < lim):
                        keep &= ~inl
                        continue
                    if best is None or n_in > best[0]:
                        best = (n_in, n_pairs, i, j, f, len(src), len(set(tag.tolist())), cont)
                    break
        if best is None:
            return False
        n_in, n_pairs, i, j, f, n_all, p_all, cont = best
        a, b = groups[i], groups[j]
        a.absorb(b, *f[:3])
        joins.append({"by": "3D points", "images": len(b.poses), "points": n_all, "inliers": n_in,
                      "pairs": p_all, "pairs_agreeing": n_pairs, "scale": round(float(f[0]), 4),
                      "continuity": cont})
        del groups[j]
        return True

    while merge_shared() or merge_points():
        pass
    groups.sort(key=lambda g: -len(g.poses))
    return groups[0].poses, {"models": len(pieces), "pieces": info_p, "joins": joins,
                             "point_hypotheses": rejected, "base_model": groups[0].model,
                             "groups_left": [len(g.poses) for g in groups[1:]],
                             "group_names": [sorted(g.poses) for g in groups]}


def bridge_pairs(names: list[str], groups: list[list[str]], budget: int = 1500, min_group: int = 3) -> list[tuple]:
    """Image pairs to match between parts that share no image (budget = most pairs returned): images spread evenly
    over every two parts (a part seen again later), then the rest of the budget where the walk passes from one part
    to another in capture order (the last frames before x the first frames after: a broken walk overlaps itself
    there). Returns [(i, j)] indices into names, i < j."""
    idx = {nm: k for k, nm in enumerate(names)}
    gs = [sorted((idx[nm] for nm in g if nm in idx)) for g in groups if len(g) >= min_group]
    if len(gs) < 2 or budget <= 0:
        return []
    seq = sorted((i, g) for g, ix in enumerate(gs) for i in ix)
    pos = [{i: k for k, i in enumerate(ix)} for ix in gs]
    junc = [(g1, pos[g1][i], g2, pos[g2][j]) for (i, g1), (j, g2) in zip(seq, seq[1:]) if g1 != g2]
    out: list[tuple] = []
    seen: set = set()

    def add(i: int, j: int) -> None:
        q = (min(i, j), max(i, j))
        if i != j and q not in seen and len(out) < budget:
            seen.add(q)
            out.append(q)
    # spread first, as many pairs as before: the true overlap of a part is often a loop far away in time, and its
    # agreeing pairs must outnumber lookalikes (synthetic v4 seed 2: halving the spread lost the 126-image join)
    nn = len(gs) * (len(gs) - 1) // 2
    per = int(math.isqrt(budget // nn))
    if per >= 2:                     # fewer than 2 x 2 pairs per two parts cannot reach min_link_pairs anyway
        for a in range(len(gs)):
            for b in range(a + 1, len(gs)):
                sa = [gs[a][q] for q in np.unique(np.linspace(0, len(gs[a]) - 1, min(per, len(gs[a]))).round().astype(int))]
                sb = [gs[b][q] for q in np.unique(np.linspace(0, len(gs[b]) - 1, min(per, len(gs[b]))).round().astype(int))]
                for i in sa:
                    for j in sb:
                        add(i, j)
    if junc:                         # then the rest densely where the walk passes from one part to the next
        k = max(2, int(math.isqrt(max(1, (budget - len(out)) // len(junc)))))
        for g1, p1, g2, p2 in junc:
            for i in gs[g1][max(0, p1 - k + 1):p1 + 1]:
                for j in gs[g2][p2:p2 + k]:
                    add(i, j)
    return out


def keep_neighbor_pairs(db, window: int) -> int:
    """Delete every pair more than `window` frames apart in name order (= capture order) from a COLMAP database
    (two_view_geometries and matches; use on a copy). Returns the number of pairs deleted."""
    import sqlite3
    from contextlib import closing

    from .pair_verify import MAX_ID
    with closing(sqlite3.connect(str(db))) as c, c:
        ims = dict(c.execute("SELECT image_id, name FROM images"))
        rank = {i: k for k, (_, i) in enumerate(sorted((n, i) for i, n in ims.items()))}
        far = set()
        for table in ("two_view_geometries", "matches"):
            for (pid,) in c.execute(f"SELECT pair_id FROM {table}"):  # noqa: S608 - fixed table names
                i2 = pid % MAX_ID
                i1 = (pid - i2) // MAX_ID
                if i1 in rank and i2 in rank and abs(rank[i1] - rank[i2]) > window:
                    far.add(pid)
        for table in ("two_view_geometries", "matches"):
            c.executemany(f"DELETE FROM {table} WHERE pair_id=?", [(p,) for p in far])  # noqa: S608
    return len(far)
