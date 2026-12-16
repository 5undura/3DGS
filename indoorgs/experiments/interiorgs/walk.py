"""Synthetic walkthroughs from an InteriorGS scene (or any 3DGS PLY of one floor, z up, meters) to test IndoorGS
placement without a floor plan against ground truth.

InteriorGS: https://github.com/manycore-research/InteriorGS (data on Hugging Face, spatialverse/InteriorGS).
Terms of use: non-commercial research and education only, no redistribution of the data in whole or in part, cite the
dataset in publications. Download it yourself after accepting the terms; do not commit scene files or rendered frames.

  python walk.py plan   --scene <scene folder or .ply> --out <O> [--sections 3 --overlap 0.3 --step 0.15]
      free space from the splats (floor band and wall band), a walking route that visits the whole floor,
      split into overlapping captures. Writes <O>/walk.json and <O>/route.png (top view). No rendering.
  python walk.py render --out <O> [--size 640x360 --hfov 75 --workers 4]
      renders every route frame (CPU, DC color) to <O>/all/, then links each capture's frames to <O>/photos/<section>/.
      Resumes: frames already on disk are kept.
  python walk.py init   --out <O> --project <P>
      indoorgs init <P> with one images: section per capture (no floor plan).
  (indoorgs run <P>)
  python walk.py score  --out <O> --project <P>
      camera centers after IndoorGS merge (section model x layout.json matrix) vs. the true route: one similarity for
      the whole building (scale error, tilt, median error). Per capture: lined up by the reference capture (the one with
      the most registered frames), how far off it lands (offset, yaw, scale ratio), and own_fit (its own best fit:
      reconstruction error, not placement). If the project has a final PLY (or --ply): geometry of its opaque splats
      against the scene's (Chamfer-L1, F1 at 5 cm) after the same building fit. <O>/score.json

Ground truth in walk.json: frames[i] = {"C": camera center (scene coords), "R": rows right, down, forward}
(COLMAP world-to-camera rotation), camera height above the floor = --cam-height (IndoorGS assumes 1.4 m).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "seethrough"))
sys.path.insert(0, str(HERE))
import sgply

CELL = 0.05
BAND = (0.25, 1.9)          # wall band above the floor (m)
FLOOR_TOL = 0.12
CLEAR = 0.40                # walkable: at least this far from walls and furniture (m)
COVER = 2.0                 # waypoints until every walkable cell is within this of one (m)
MAX_WP = 40
SWAY_DEG = 25.0             # look left and right while walking
SWAY_PERIOD = 4.0           # m of walking per sway cycle
PITCH_DEG = -5.0
MAX_DIST = 15.0             # splats farther than this are not rendered (m)


def scene_ply(scene: Path) -> Path:
    scene = Path(scene)
    if scene.is_file():
        return scene
    for n in ("3dgs_compressed.ply", "3dgs.ply", "point_cloud.ply"):
        if (scene / n).is_file():
            return scene / n
    plys = sorted(scene.glob("*.ply"))
    if not plys:
        raise FileNotFoundError(f"no .ply in {scene}")
    return plys[0]


# ---------------------------------------------------------------- free space
def floor_height(z: np.ndarray) -> float:
    lo, hi = np.percentile(z, [1, 99])
    low = z[z < lo + 0.3 * (hi - lo)]
    h, e = np.histogram(low, bins=np.arange(lo, lo + 0.3 * (hi - lo) + 0.05, 0.05))
    k = int(np.argmax(h))
    return float(0.5 * (e[k] + e[k + 1]))


def free_map(xyz: np.ndarray, opacity: np.ndarray, floor: float, cell: float = CELL):
    """-> (clearance (H, W) m, origin xy). clearance 0 = not walkable (wall, furniture, no floor)."""
    p = xyz[opacity > 0.3]
    o = p[:, :2].min(0) - 1.0
    W, H = (np.ceil((p[:, :2].max(0) + 1.0 - o) / cell).astype(int))
    ij = np.floor((p[:, :2] - o) / cell).astype(int)
    h = p[:, 2] - floor
    occ = np.zeros((H, W), np.int32)
    fl = np.zeros((H, W), np.int32)
    b = (h > BAND[0]) & (h < BAND[1])
    np.add.at(occ, (ij[b, 1], ij[b, 0]), 1)
    f = np.abs(h) < FLOOR_TOL
    np.add.at(fl, (ij[f, 1], ij[f, 0]), 1)
    k = np.ones((3, 3), np.uint8)
    floor_ok = cv2.morphologyEx((fl > 0).astype(np.uint8), cv2.MORPH_CLOSE, k, iterations=2) > 0
    free = (floor_ok & (occ < 2)).astype(np.uint8)
    clear = cv2.distanceTransform(free, cv2.DIST_L2, 5) * cell
    return clear, o


def walkable(clear: np.ndarray, need: float = CLEAR) -> np.ndarray:
    w = (clear >= need).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(w, connectivity=8)
    if n <= 1:
        raise ValueError(f"no free floor with {need} m clearance (floor height or scene units wrong?)")
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return lab == big


def waypoints(mask: np.ndarray, clear: np.ndarray, cell: float = CELL, cover: float = COVER, max_wp: int = MAX_WP):
    """Farthest point sampling over walkable cells, starting at the roomiest cell. -> (K, 2) (row, col)."""
    rc = np.argwhere(mask)
    roomy = clear[mask] >= np.percentile(clear[mask], 30)
    first = int(np.argmax(clear[mask]))
    pts = [rc[first]]
    dmin = np.linalg.norm(rc - rc[first], axis=1) * cell
    while len(pts) < max_wp:
        cand = np.where(roomy, dmin, -1.0)
        k = int(np.argmax(cand))
        if cand[k] < cover:
            break
        pts.append(rc[k])
        dmin = np.minimum(dmin, np.linalg.norm(rc - rc[k], axis=1) * cell)
    return np.array(pts)


def route(mask: np.ndarray, clear: np.ndarray, wps: np.ndarray, cell: float = CELL) -> np.ndarray:
    """Visit every waypoint (greedy order + 2-opt on walking distance), paths through the grid that keep away from
    walls. -> (N, 2) xy in grid units (col, row) of the cells along the route."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    H, W = mask.shape
    idx = -np.ones((H, W), np.int64)
    rc = np.argwhere(mask)
    idx[rc[:, 0], rc[:, 1]] = np.arange(len(rc))
    rows, cols, wts = [], [], []
    cost = 1.0 + 0.6 / np.maximum(clear, cell)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r2, c2 = rc[:, 0] + dr, rc[:, 1] + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        a = idx[rc[ok, 0], rc[ok, 1]]
        b = idx[r2[ok], c2[ok]]
        good = b >= 0
        a, b = a[good], b[good]
        L = np.hypot(dr, dc) * 0.5 * (cost.ravel()[rc[ok][good, 0] * W + rc[ok][good, 1]]
                                     + cost[r2[ok][good], c2[ok][good]])
        rows += [a, b]
        cols += [b, a]
        wts += [L, L]
    G = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(len(rc),) * 2).tocsr()
    src = idx[wps[:, 0], wps[:, 1]]
    D, pred = dijkstra(G, indices=src, return_predecessors=True)
    Dw = D[:, src]
    order = [0]
    left = set(range(1, len(src)))
    while left:
        j = min(left, key=lambda k: Dw[order[-1], k])
        order.append(j)
        left.remove(j)

    def length(o):
        return sum(Dw[o[i], o[i + 1]] for i in range(len(o) - 1))
    better = True
    while better:
        better = False
        for i in range(1, len(order) - 1):
            for j in range(i + 1, len(order)):
                o2 = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                if length(o2) < length(order) - 1e-9:
                    order, better = o2, True
    cells = [rc[src[order[0]]]]
    for a, b in itertools.pairwise(order):
        if not np.isfinite(Dw[a, b]):
            continue
        p, seg = src[b], []
        while p != src[a] and p >= 0:
            seg.append(rc[p])
            p = pred[a, p]
        cells += seg[::-1]
    c = np.array(cells, float)
    return c[:, ::-1]


def resample(xy: np.ndarray, step: float) -> np.ndarray:
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    s = np.arange(0, d[-1] + 1e-9, step)
    return np.c_[np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])]


def smooth(xy: np.ndarray, win: int) -> np.ndarray:
    if len(xy) < 3 or win < 2:
        return xy
    k = np.ones(win) / win
    pad = np.r_[np.repeat(xy[:1], win, 0), xy, np.repeat(xy[-1:], win, 0)]
    out = np.c_[np.convolve(pad[:, 0], k, "same"), np.convolve(pad[:, 1], k, "same")][win:-win]
    return out


def poses(xy: np.ndarray, floor: float, cam_height: float, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    t = np.gradient(smooth(xy, 9), axis=0)
    t = smooth(t, 9)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    yaw = np.unwrap(np.arctan2(t[:, 1], t[:, 0])) + np.radians(SWAY_DEG) * np.sin(2 * np.pi * s / SWAY_PERIOD)
    pitch = np.radians(PITCH_DEG)
    out = []
    for i, (p, a) in enumerate(zip(xy, yaw)):
        f = np.array([np.cos(a) * np.cos(pitch), np.sin(a) * np.cos(pitch), np.sin(pitch)])
        r = np.cross(f, [0, 0, 1.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        C = [float(p[0]), float(p[1]), floor + cam_height + float(rng.normal(0, 0.01))]
        out.append({"i": i, "C": C, "R": [r.tolist(), (-u).tolist(), f.tolist()]})
    return out


def split(n: int, k: int, overlap: float) -> list[tuple[int, int]]:
    L = n / (k - (k - 1) * overlap)
    return [(round(i * L * (1 - overlap)), min(n, round(i * L * (1 - overlap) + L))) for i in range(k)]


def cmd_plan(a) -> int:
    ply_path = scene_ply(Path(a.scene))
    t0 = time.time()
    ply = sgply.load(ply_path)
    xyz = ply.xyz
    floor = floor_height(xyz[:, 2]) if a.floor is None else a.floor
    clear, o = free_map(xyz, ply.opacity(), floor)
    mask = walkable(clear)
    wps = waypoints(mask, clear)
    cells = route(mask, clear, wps)
    xy = resample(cells * CELL + o + CELL / 2, 0.05)
    xy_s = smooth(xy, 15)
    ci = np.floor((xy_s - o) / CELL).astype(int)
    inside = (ci[:, 1] >= 0) & (ci[:, 1] < clear.shape[0]) & (ci[:, 0] >= 0) & (ci[:, 0] < clear.shape[1])
    ok = np.zeros(len(xy_s), bool)
    ok[inside] = clear[ci[inside, 1], ci[inside, 0]] >= 0.2
    xy = np.where(ok[:, None], xy_s, xy)
    xy = resample(xy, a.step)
    frames = poses(xy, floor, a.cam_height, a.seed)
    secs = [{"name": f"s{i + 1}", "first": f, "last": t - 1} for i, (f, t) in enumerate(split(len(frames), a.sections,
                                                                                            a.overlap))]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    walk = {"version": 1, "scene": str(ply_path), "splats": ply.n, "floor_z": floor, "cam_height": a.cam_height,
            "step": a.step, "overlap": a.overlap, "route_m": float(a.step * (len(frames) - 1)),
            "waypoints": len(wps), "walkable_m2": float(mask.sum() * CELL * CELL), "sections": secs, "frames": frames}
    (out / "walk.json").write_text(json.dumps(walk, indent=1), encoding="utf-8")
    draw_route(clear, mask, o, frames, secs, out / "route.png")
    print(f"floor z {floor:.2f}, walkable {walk['walkable_m2']:.0f} m2, {len(wps)} waypoints, route "
          f"{walk['route_m']:.0f} m, {len(frames)} frames, sections "
          + ", ".join(f"{s['name']} {s['first']}-{s['last']}" for s in secs) + f" ({time.time() - t0:.0f} s)")
    return 0


def draw_route(clear, mask, o, frames, secs, path: Path) -> None:
    img = np.full(clear.shape + (3,), 40, np.uint8)
    img[clear > 0] = (120, 120, 120)
    img[mask] = (200, 200, 200)
    pal = [(0, 0, 255), (0, 160, 0), (255, 0, 0), (0, 160, 255), (200, 0, 200), (160, 160, 0)]
    for k, s in enumerate(secs):
        pts = np.array([frames[i]["C"][:2] for i in range(s["first"], s["last"] + 1)])
        pix = np.round((pts - o) / CELL).astype(np.int32)
        cv2.polylines(img, [pix.reshape(-1, 1, 2)], False, pal[k % len(pal)], 1 + (k % 2), cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in pix[0]), 3, pal[k % len(pal)], -1)
    cv2.imwrite(str(path), img[::-1])            # north (+y) up


# ---------------------------------------------------------------- render
_G: dict = {}


def _init(ply_path: str):
    import splat_render  # noqa: F401
    ply = sgply.load(ply_path)
    keep = ply.opacity() > 0.02
    _G["ply"] = ply
    _G["xyz"] = ply.xyz
    _G["keep"] = keep


def _render_one(job):
    import splat_render
    path, fr, w, h, hfov = job
    if Path(path).exists():
        return path, 0.0
    t = time.time()
    C = np.array(fr["C"])
    R = np.array(fr["R"])
    near = np.linalg.norm(_G["xyz"] - C, axis=1) < MAX_DIST
    view = splat_render.view_from_colmap(R, C)
    rgb, _ = splat_render.render(_G["ply"], view, w, h, hfov, bg=(0.5, 0.5, 0.5), keep=_G["keep"] & near, near=0.05)
    img = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)[:, :, ::-1]
    tmp = str(path) + ".tmp.jpg"
    cv2.imwrite(tmp, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    os.replace(tmp, path)
    return path, time.time() - t


def cmd_render(a) -> int:
    out = Path(a.out)
    walk = json.loads((out / "walk.json").read_text(encoding="utf-8"))
    w, h = (int(v) for v in a.size.lower().split("x"))
    alld = out / "all"
    alld.mkdir(exist_ok=True)
    frames = walk["frames"][::a.every]
    jobs = [(str(alld / f"{fr['i']:05d}.jpg"), fr, w, h, a.hfov) for fr in frames]
    todo = sum(not Path(j[0]).exists() for j in jobs)
    print(f"{len(jobs)} frames, {todo} to render at {w}x{h}, {a.workers} workers", flush=True)
    t0 = time.time()
    done = 0
    if a.workers <= 1:
        _init(walk["scene"])
        it = map(_render_one, jobs)
        results = it
    else:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(a.workers, _init, (walk["scene"],))
        results = pool.imap(_render_one, jobs)
    for path, dt in results:
        if dt:
            done += 1
            if done % 10 == 0 or done == todo:
                el = time.time() - t0
                print(f"  {done}/{todo} rendered, {el / done:.1f} s each, about {(todo - done) * el / done / 60:.0f} min "
                      "left", flush=True)
    walk["render"] = {"size": [w, h], "hfov": a.hfov, "every": a.every}
    (out / "walk.json").write_text(json.dumps(walk, indent=1), encoding="utf-8")
    have = {fr["i"] for fr in frames}
    for s in walk["sections"]:
        d = out / "photos" / s["name"]
        d.mkdir(parents=True, exist_ok=True)
        for i in range(s["first"], s["last"] + 1):
            if i in have and not (d / f"{i:05d}.jpg").exists():
                src = alld / f"{i:05d}.jpg"
                try:
                    os.link(src, d / src.name)
                except OSError:
                    shutil.copy2(src, d / src.name)
    print(f"done in {(time.time() - t0) / 60:.1f} min; photos in {out / 'photos'}")
    return 0


# ---------------------------------------------------------------- project
TEMPLATE_SECTION = "  - name: section1           # letters, digits, _ and - (folder name)\n    video: D:/capture/1.MP4\n"


def cmd_init(a) -> int:
    from indoorgs import cli
    out = Path(a.out).resolve()
    walk = json.loads((out / "walk.json").read_text(encoding="utf-8"))
    proj = Path(a.project)
    if not (proj / "project.yaml").exists() and cli.main(["init", str(proj)]) != 0:
        return 1
    y = (proj / "project.yaml").read_text(encoding="utf-8")
    sec = "".join(f"  - name: {s['name']}\n    images: {(out / 'photos' / s['name']).as_posix()}\n"
                  for s in walk["sections"])
    if TEMPLATE_SECTION not in y:
        print("project.yaml has no template section; put these under sections:\n" + sec)
        return 1
    (proj / "project.yaml").write_text(y.replace(TEMPLATE_SECTION, sec), encoding="utf-8")
    print(f"{proj / 'project.yaml'}: {len(walk['sections'])} sections from {out / 'photos'}. Set tools: colmap / brush, "
          f"then: indoorgs run {proj}")
    return 0


# ---------------------------------------------------------------- score
def _umeyama(X, Y):
    from indoorgs.colmap.revisit import umeyama
    return umeyama(X, Y)


def _yaw(R) -> float:
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def collect(proj: Path, walk: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{section: (building-coordinate centers (N, 3), true centers (N, 3))} for registered frames."""
    from indoorgs.colmap import model as cm
    from indoorgs.project import Project
    pr = Project(proj)
    lay = json.loads(pr.layout_json.read_text(encoding="utf-8"))["sections"]
    gt = {fr["i"]: np.array(fr["C"]) for fr in walk["frames"]}
    out = {}
    for s in walk["sections"]:
        n = s["name"]
        if n not in lay:
            continue
        sp = pr.section(n)
        names = json.loads(sp.frames_done.read_text(encoding="utf-8"))["names"]
        mdir = next((d / "sparse" / "0" for d in (sp.data_clean, sp.data) if (d / "sparse" / "0").exists()), None)
        if mdir is None:
            continue
        m = cm.read_model(mdir)
        M = np.array(lay[n]["matrix_4x4"], float)
        X, Y = [], []
        for im in m.images.values():
            k = int(Path(im.name).stem.split("_")[1])
            g = int(Path(names[k]).stem)
            X.append(M[:3, :3] @ im.center + M[:3, 3])
            Y.append(gt[g])
        if len(X) >= 3:
            out[n] = (np.array(X), np.array(Y))
    return out


def score(pairs: dict, walk: dict) -> dict:
    X = np.concatenate([p[0] for p in pairs.values()])
    Y = np.concatenate([p[1] for p in pairs.values()])
    s, R, t = _umeyama(X, Y)
    tilt = float(np.degrees(np.arccos(np.clip((R @ [0, 0, 1.0])[2], -1, 1))))
    res = {"frames_total": len(walk["frames"]), "frames_registered": len(X),
           "building": {"scale_error_pct": round((1 / s - 1) * 100, 2), "tilt_deg": round(tilt, 2),
                        "median_error_m": round(float(np.median(np.linalg.norm(s * X @ R.T + t - Y, axis=1))), 3)},
           "sections": {}}
    ref = max(pairs, key=lambda n: len(pairs[n][0]))           # the other captures are measured against this one
    sr, Rr, tr = _umeyama(*pairs[ref])
    res["reference"] = ref
    for n, (Xi, Yi) in pairs.items():
        e = sr * Xi @ Rr.T + tr - Yi
        si, Ri, ti = _umeyama(Xi, Yi)
        own = np.linalg.norm(si * Xi @ Ri.T + ti - Yi, axis=1)
        sec = next(q for q in walk["sections"] if q["name"] == n)
        res["sections"][n] = {"registered": f"{len(Xi)}/{sec['last'] - sec['first'] + 1}",
                              "offset_m": round(float(np.linalg.norm(e.mean(0))), 3),
                              "median_error_m": round(float(np.median(np.linalg.norm(e, axis=1))), 3),
                              "yaw_deg": round(abs((_yaw(Ri) - _yaw(Rr) + 180) % 360 - 180), 2),
                              "scale_ratio": round(float(si / sr), 4),
                              "own_fit_median_m": round(float(np.median(own)), 3)}
    res["fit"] = {"s": float(s), "R": R.tolist(), "t": t.tolist()}      # building -> scene coordinates
    return res


GEO_THR = 0.05          # F1 distance (m), as in IndoorGS / MonoSDF evaluations
GEO_MAX = 200_000       # points per side (random subsample)
GEO_NEAR = 3.0          # scene splats farther than this (horizontally) from the registered route are not scored (m)


def _opaque_xyz(ply, min_opacity: float = 0.5) -> np.ndarray:
    return ply.xyz[ply.opacity() >= min_opacity]


def geometry(pred: np.ndarray, gt: np.ndarray, route: np.ndarray, thr: float = GEO_THR, near: float = GEO_NEAR,
             max_n: int = GEO_MAX, seed: int = 0) -> dict:
    """Splat centers (scene coordinates) vs. the scene's splat centers, both cut to within `near` m of the route
    (horizontal) and to the scene's height range. Accuracy = mean distance pred -> gt, completeness = gt -> pred,
    Chamfer-L1 = their mean, F1 at thr."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    tree = cKDTree(route[:, :2])
    zlo, zhi = np.percentile(gt[:, 2], [0.5, 99.5])

    def cut(P):
        P = P[(P[:, 2] >= zlo - 0.2) & (P[:, 2] <= zhi + 0.2)]
        P = P[tree.query(P[:, :2])[0] <= near]
        return P[rng.choice(len(P), max_n, replace=False)] if len(P) > max_n else P
    A, B = cut(pred), cut(gt)
    if not len(A) or not len(B):
        return {"pred_points": len(A), "gt_points": len(B)}
    da = cKDTree(B).query(A)[0]
    db = cKDTree(A).query(B)[0]
    prec, rec = float((da < thr).mean()), float((db < thr).mean())
    return {"pred_points": len(A), "gt_points": len(B), "accuracy_m": round(float(da.mean()), 4),
            "completeness_m": round(float(db.mean()), 4), "chamfer_l1_m": round(float((da.mean() + db.mean()) / 2), 4),
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-12), 4), "threshold_m": thr}


def cmd_score(a) -> int:
    out = Path(a.out)
    walk = json.loads((out / "walk.json").read_text(encoding="utf-8"))
    pairs = collect(Path(a.project), walk)
    if not pairs:
        print("no placed section with a camera model (run indoorgs up to merge first)")
        return 1
    res = score(pairs, walk)
    ply_path = Path(a.ply) if a.ply else None
    if ply_path is None and not a.no_geometry:
        from indoorgs.project import Project
        f = Project(Path(a.project)).final_ply()
        ply_path = f if f.exists() else None
    if ply_path is not None and not a.no_geometry:
        f = res["fit"]
        P = _opaque_xyz(sgply.load(ply_path))
        P = f["s"] * P @ np.array(f["R"]).T + np.array(f["t"])
        gt = _opaque_xyz(sgply.load(walk["scene"]))
        route = np.concatenate([p[1] for p in pairs.values()])
        res["geometry"] = {"ply": str(ply_path), **geometry(P, gt, route)}
    (out / "score.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    b = res["building"]
    print(f"registered {res['frames_registered']}/{res['frames_total']} frames; building scale error "
          f"{b['scale_error_pct']:+.1f} %, tilt {b['tilt_deg']:.1f} deg, median error {b['median_error_m']:.2f} m")
    print(f"per capture, lined up by {res['reference']}:")
    print("section  registered  offset_m  median_m  yaw_deg  scale_ratio  own_fit_m")
    for n, r in res["sections"].items():
        print(f"{n:8s} {r['registered']:>10s}  {r['offset_m']:8.2f}  {r['median_error_m']:8.2f}  {r['yaw_deg']:7.1f}"
              f"  {r['scale_ratio']:11.3f}  {r['own_fit_median_m']:9.2f}")
    g = res.get("geometry")
    if g and "f1" in g:
        print(f"geometry (opaque splats, within {GEO_NEAR:g} m of the route): Chamfer-L1 {g['chamfer_l1_m'] * 100:.1f} cm "
              f"(accuracy {g['accuracy_m'] * 100:.1f}, completeness {g['completeness_m'] * 100:.1f}), "
              f"F1@{GEO_THR * 100:.0f}cm {g['f1']:.3f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--scene", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sections", type=int, default=3)
    p.add_argument("--overlap", type=float, default=0.3, help="fraction of a capture shared with the next")
    p.add_argument("--step", type=float, default=0.15, help="m between frames")
    p.add_argument("--cam-height", type=float, default=1.4)
    p.add_argument("--floor", type=float, default=None, help="floor z (default: densest low layer of splats)")
    p.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("render")
    r.add_argument("--out", required=True)
    r.add_argument("--size", default="640x360")
    r.add_argument("--hfov", type=float, default=75.0)
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--every", type=int, default=1, help="render every n-th frame only")
    i = sub.add_parser("init")
    i.add_argument("--out", required=True)
    i.add_argument("--project", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--project", required=True)
    s.add_argument("--ply", default=None, help="PLY to score for geometry (default: the project's final PLY)")
    s.add_argument("--no-geometry", action="store_true", help="placement only")
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "render": cmd_render, "init": cmd_init, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
