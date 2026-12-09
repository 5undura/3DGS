"""Place a room section by the corridor it filmed: match the room video's corridor walls to the corridor section.

Why: seam image alignment attaches 0-5 room images to the corridor (white walls, look-alike doors) and room_hint
only puts the room roughly into its plan box (the plan is weak information). But every room video starts (and
often ends) in the corridor in front of its door, so the room model holds a piece of corridor wall with the door
gap in it. That piece, as a 2D wall slice, is matched to the corridor section's wall slice around it.

  1. both sections in building coordinates (merged/layout.json matrix_4x4, opaque splat centers)
  2. room cameras near the corridor (ref cameras within --near, or inside a plan corridor box) -> start run and
     end run of the video
  3. wall slice (camera height -0.85..+0.35 x cam_h around those cameras) -> 2D occupancy (--cell), blurred
  4. search yaw (+-yaw_range) x scale (+-scale_range) about the run's camera centroid; per pair the shift by FFT
     cross-correlation within +-search. Score = normalized cross-correlation inside the window the room saw
     (so a corridor wall where the room saw its door gap counts against).
     Candidates whose room cameras land on corridor walls are rejected.
  5. start and end runs separately, then both together; they should agree.

Output: <out>.json (per run: yaw, scale, shift, score, second-peak ratio, cameras-in-wall), <out>.png (before/
after). --write-manual writes sections/<room>/manual_offset.json (dx, dy, yaw, pivot; merge applies it before its
own alignment). Scale is reported only (manual_offset has no scale).

  python corridor_match.py --project C:/3DGS/final_v2_infill --room room3 --out room3_match
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from indoorgs import seams  # noqa: E402
from indoorgs.colmap import model as cm  # noqa: E402


def apply(M, P):
    M = np.asarray(M, float)
    return P @ M[:3, :3].T + M[:3, 3]


def cameras(model_dir: Path) -> np.ndarray:
    m = cm.read_model(model_dir)
    ims = sorted(m.images.values(), key=lambda im: im.name)
    return np.array([im.center for im in ims])


def runs_near(Cr, near_mask, min_len=5, max_gap=8):
    """Start run (from frame 0) and end run (to the last frame) of frames flagged near the corridor."""
    idx = np.flatnonzero(near_mask)
    if not len(idx):
        return []
    out = []
    if idx[0] <= max_gap:
        k = 0
        while k + 1 < len(idx) and idx[k + 1] - idx[k] <= max_gap:
            k += 1
        out.append(("start", idx[:k + 1]))
    if idx[-1] >= len(Cr) - 1 - max_gap:
        k = len(idx) - 1
        while k - 1 >= 0 and idx[k] - idx[k - 1] <= max_gap:
            k -= 1
        if not out or idx[k] > out[0][1][-1]:
            out.append(("end", idx[k:]))
    return [(n, r) for n, r in out if len(r) >= min_len]


def raster(P2, lo, cell, shape, blur=1):
    ij = np.floor((P2 - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[1])
    g = np.zeros(shape)
    np.add.at(g, (ij[ok, 0], ij[ok, 1]), 1.0)
    g = np.minimum(g, 3.0) / 3.0
    for _ in range(blur):                       # 3x3 box blur, keeps walls a few pixels wide
        g = (g + np.roll(g, 1, 0) + np.roll(g, -1, 0)) / 3
        g = (g + np.roll(g, 1, 1) + np.roll(g, -1, 1)) / 3
    return g


def wall_crossings(path2, strong, lo, cell, step_frac=0.5, min_run=2):
    """Times the camera path (consecutive frames joined) runs through solid wall cells (>= min_run samples in a row)."""
    if len(path2) < 2:
        return 0
    seg = np.diff(path2, axis=0)
    L = np.linalg.norm(seg, axis=1)
    pts = [path2[:1]]
    for a, d, l in zip(path2[:-1], seg, L):
        if l > 1.0:                        # a jump (dropped frames): do not draw a line through the wall
            pts.append(a[None] + d[None])
            continue
        k = max(1, int(np.ceil(l / (step_frac * cell))))
        pts.append(a + d * (np.arange(1, k + 1)[:, None] / k))
    P = np.concatenate(pts)
    ij = np.floor((P - lo) / cell).astype(int)
    ok = np.all((ij >= 0) & (ij < np.array(strong.shape)), axis=1)
    inw = np.zeros(len(P), bool)
    inw[ok] = strong[ij[ok, 0], ij[ok, 1]]
    edges = np.diff(np.r_[0, inw.astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int(((ends - starts) >= min_run).sum())


def match(ref2, room2, pivot, cams2, *, cell=0.04, search=4.0, yaw_range=20.0, yaw_step=1.0,
          scale_range=0.0, scale_step=0.025, cam_clear=0.15, radius=2.5, scope=None):
    """ref2, room2: 2D wall points (building coords). Room moves: p' = s R (p - pivot) + pivot + t.
    scope: None or (C_in2, dist_fn, margin): candidates that put the centroid of the room's own cameras (C_in2) more
    than margin from its captured plan rooms (dist_fn) are dropped (12-09: without this, look-alike corridor walls
    moved rooms 2~3 m into the next room's place).
    Returns best dict and a list of top candidates."""
    pad = search + radius + 1.0            # the window moved by the largest shift must not wrap around
    lo = np.minimum(room2.min(0), cams2.min(0)) - pad
    hi = np.maximum(room2.max(0), cams2.max(0)) + pad
    shape = tuple(int(v) for v in np.ceil((hi - lo) / cell).astype(int))
    rsel = np.all((ref2 >= lo) & (ref2 < hi), axis=1)
    R = raster(ref2[rsel], lo, cell, shape)
    FR = np.fft.rfft2(R)
    FR2 = np.fft.rfft2(R * R)
    # disc kernel (radius of the room's wall slice): the window the room saw, moved with the room
    rr = int(round(radius / cell))
    yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
    K = np.zeros(shape)
    disc = (xx ** 2 + yy ** 2) <= rr * rr
    K[yy[disc] % shape[0], xx[disc] % shape[1]] = 1.0
    FK = np.fft.rfft2(K)
    wall = R > 0.2
    # walls grown by cam_clear: room cameras must not land there
    k = max(1, int(round(cam_clear / cell)))
    grown = wall.copy()
    for _ in range(k):
        grown = grown | np.roll(grown, 1, 0) | np.roll(grown, -1, 0) | np.roll(grown, 1, 1) | np.roll(grown, -1, 1)
    # solid corridor wall (cells with >= 2 points, closed by one cell): the camera path must not cross it
    strong = raster(ref2[rsel], lo, cell, shape, blur=0) >= 0.6
    strong = strong | np.roll(strong, 1, 0) | np.roll(strong, -1, 0) | np.roll(strong, 1, 1) | np.roll(strong, -1, 1)
    ms = int(round(search / cell))
    cands = []
    zero = {}

    def score(yaw, s):
        th = math.radians(yaw)
        Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) * s
        Q = (room2 - pivot) @ Rm.T + pivot
        A = raster(Q, lo, cell, shape)
        tot = A.sum()
        if tot <= 0:
            return []
        FA = np.fft.rfft2(A)
        C = np.fft.irfft2(FR * np.conj(FA), s=shape)                    # C[d] = sum R[x + d] A[x]
        # normalized cross-correlation inside the window the room saw (cells within radius of its cameras):
        # a wall the corridor has where the room saw a gap (door) lowers the score, so sliding along a straight
        # corridor does not tie with the right place
        cr = np.zeros(shape)
        Pc0 = (cams2 - pivot) @ Rm.T + pivot
        ijc = np.floor((Pc0 - lo) / cell).astype(int)
        okc0 = np.all((ijc >= 0) & (ijc < np.array(shape)), axis=1)
        cr[ijc[okc0, 0], ijc[okc0, 1]] = 1.0
        Mw = np.fft.irfft2(np.fft.rfft2(cr) * FK, s=shape) > 0.5
        E = np.fft.irfft2(FR2 * np.conj(np.fft.rfft2(Mw.astype(float))), s=shape)
        A2 = float((A * A).sum())
        # a window with little corridor wall must not score high by dividing by ~0: floor its energy at the room's
        C = C / np.sqrt(np.maximum(E, A2) * A2)
        C = np.roll(np.roll(C, ms, 0), ms, 1)[:2 * ms + 1, :2 * ms + 1]
        zero[(yaw, s)] = float(C[ms, ms])
        out = []
        Cw = C.copy()
        for _ in range(3):                                              # 3 best separated peaks
            i, j = np.unravel_index(np.argmax(Cw), Cw.shape)
            t = np.array([(i - ms) * cell, (j - ms) * cell])
            Pc = (cams2 - pivot) @ Rm.T + pivot + t
            ij = np.floor((Pc - lo) / cell).astype(int)
            okc = np.all((ij >= 0) & (ij < np.array(shape)), axis=1)
            in_wall = float(grown[ij[okc, 0], ij[okc, 1]].mean()) if okc.any() else 1.0
            sd = None
            if scope is not None:
                sd = float(scope[1](((scope[0] - pivot) @ Rm.T + pivot + t).mean(0)))
            out.append({"yaw": yaw, "scale": s, "t": t, "score": float(Cw[i, j]), "cams_in_wall": in_wall,
                        "crossings": wall_crossings(Pc, strong, lo, cell), "scope_dist": sd,
                        "out_of_scope": sd is not None and sd > scope[2]})
            r = int(round(0.6 / cell))
            Cw[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1] = -1
        return out

    def rank(c):                           # a path through a solid wall loses to any path through open space
        return (-min(c["crossings"], 3), c["score"])

    yaws = np.arange(-yaw_range, yaw_range + 1e-9, yaw_step)
    scales = np.arange(1 - scale_range, 1 + scale_range + 1e-9, scale_step) if scale_range > 0 else np.array([1.0])
    for y in yaws:
        for s in scales:
            cands += score(float(y), float(s))
    ins = [c for c in cands if not c["out_of_scope"]] or cands
    good = [c for c in ins if c["cams_in_wall"] <= 0.1] or ins
    best = max(good, key=rank)
    # refine yaw/scale around the best
    for y in np.arange(best["yaw"] - yaw_step, best["yaw"] + yaw_step + 1e-9, yaw_step / 5):
        for s in (np.arange(best["scale"] - scale_step, best["scale"] + scale_step + 1e-9, scale_step / 2.5)
                  if scale_range > 0 else [1.0]):
            cands += score(float(y), float(s))
    ins = [c for c in cands if not c["out_of_scope"]] or cands
    good = [c for c in ins if c["cams_in_wall"] <= 0.1] or ins
    good.sort(key=rank, reverse=True)
    best = good[0]
    # second-best clearly different place (shift > 0.6). Same place with a slightly different yaw/scale is the same
    # answer, not a rival (it made every real room look ambiguous, 12-09 diagnosis)
    other = next((c for c in good[1:] if c["crossings"] <= best["crossings"]
                  and np.linalg.norm(c["t"] - best["t"]) > 0.6), None)
    pool = good[:400]
    best = dict(best)
    best["pool"] = pool
    best["second_ratio"] = round(other["score"] / best["score"], 3) if other and best["score"] > 0 else None
    best["second"] = None if other is None else {"yaw": other["yaw"], "scale": round(other["scale"], 3),
                                                 "crossings": other["crossings"],
                                                 "t": [round(float(v), 3) for v in other["t"]],
                                                 "score": round(other["score"], 4)}
    # score of the starting placement (no move) for reference
    if (0.0, 1.0) not in zero:
        score(0.0, 1.0)
    best["score_start"] = round(zero[(0.0, 1.0)], 4)
    # on the edge of the search box = nothing found inside it
    edge = []
    if np.max(np.abs(best["t"])) >= search - 2 * cell:
        edge.append("shift")
    if abs(best["yaw"]) >= yaw_range - yaw_step / 2:
        edge.append("yaw")
    if scale_range > 0 and abs(best["scale"] - 1) >= scale_range - scale_step / 2:
        edge.append("scale")
    best["at_edge"] = edge
    return best, lo, shape


def wall_slice(P, C_run, cam_h, radius, lo_h=0.3, hi_h=1.2):
    """Points within radius (horizontal) of the run's cameras, between floor + lo_h and floor + hi_h camera heights.
    The floor is this cloud's own (z peak below the cameras), so a section placed a little high or low still gives
    walls, not floor. Returns (points, floor_z)."""
    d = np.full(len(P), np.inf)
    for c in C_run[:: max(1, len(C_run) // 60)]:
        d = np.minimum(d, np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]))
    Q = P[d < radius]
    if not len(Q):
        return Q, None
    z0 = float(np.median(C_run[:, 2]))
    low = Q[(Q[:, 2] < z0 - 0.5 * cam_h) & (Q[:, 2] > z0 - 1.6 * cam_h), 2]
    if len(low) > 50:
        h, e = np.histogram(low, bins=np.arange(low.min(), low.max() + 0.02, 0.02))
        floor = float(e[np.argmax(h)] + 0.01)
    else:
        floor = z0 - cam_h
    band = (Q[:, 2] > floor + lo_h * cam_h) & (Q[:, 2] < floor + hi_h * cam_h)
    return Q[band], floor


def draw(path, ref2, before2, after2, camsb, camsa, lo, hi, px=0.03):
    from PIL import Image, ImageDraw
    W, H = (np.ceil((hi - lo) / px).astype(int) + 1).tolist()
    img = Image.new("RGB", (W, H), (255, 255, 255))
    a = np.asarray(img).copy()

    def put(P, col):
        ij = np.floor((P - lo) / px).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
        a[H - 1 - ij[ok, 1], ij[ok, 0]] = col
    put(ref2, (150, 150, 150))
    put(before2, (230, 80, 80))
    put(after2, (20, 160, 40))
    img = Image.fromarray(a)
    d = ImageDraw.Draw(img)
    for P, col in ((camsb, (230, 80, 80)), (camsa, (0, 90, 200))):
        for x, y in P[:: max(1, len(P) // 80)]:
            u, v = (x - lo[0]) / px, H - 1 - (y - lo[1]) / px
            d.ellipse([u - 2, v - 2, u + 2, v + 2], outline=col)
    d.text((5, 5), "gray corridor, red room before, green room after, blue = room cameras after", fill=(0, 0, 0))
    img.save(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--room", required=True)
    ap.add_argument("--ref", default="corridor12")
    ap.add_argument("--layout", type=Path, default=None, help="default <project>/merged/layout.json")
    ap.add_argument("--cam-h", type=float, default=None, help="camera height, building units (default: from layout "
                    "room_hint cam_height_used, else 1.2)")
    ap.add_argument("--near", type=float, default=2.5, help="room camera within this of a corridor camera = corridor")
    ap.add_argument("--radius", type=float, default=2.5, help="wall slice radius around the run's cameras")
    ap.add_argument("--search", type=float, default=4.0)
    ap.add_argument("--yaw-range", type=float, default=3.0,
                    help="room_hint already lines walls up with the axes: true yaw corrections are within a few deg")
    ap.add_argument("--yaw-step", type=float, default=0.5)
    ap.add_argument("--scale-range", type=float, default=0.0,
                    help="0 = keep the room scale (camera-height scale); wide ranges made false fits")
    ap.add_argument("--cell", type=float, default=0.04)
    ap.add_argument("--n-cands", type=int, default=3, help="distinct candidates drawn (<out>_cand<k>.png)")
    ap.add_argument("--take", type=int, default=0, help="use candidate K (after looking at the pictures)")
    ap.add_argument("--max-run", type=float, default=0.2, help="longest start/end run, share of the frames")
    ap.add_argument("--use-layout-ply", action="store_true", help="use merged/layout.json ply (fill output)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--write-manual", action="store_true", help="write sections/<room>/manual_offset.json")
    ap.add_argument("--min-score", type=float, default=0.25, help="--write-manual only above this score")
    ap.add_argument("--max-second", type=float, default=0.9, help="--write-manual only if 2nd peak below this ratio")
    ap.add_argument("--scope-margin", type=float, default=1.0,
                    help="keep the room's own cameras' centroid within this of its captured plan rooms "
                         "(sections/<room>/scope.json, floorplan/plan.json boxes); <= 0 = off")
    a = ap.parse_args(argv)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    lay = json.loads((a.layout or a.project / "merged" / "layout.json").read_text(encoding="utf-8-sig"))
    S = lay["sections"]
    Mref, Mroom = np.array(S[a.ref]["matrix_4x4"]), np.array(S[a.room]["matrix_4x4"])
    rs = S[a.room].get("room_scale") or {}
    cam_h = a.cam_h or (float(rs["cam_height"]) * float(rs["k"]) if rs.get("applied") else None)         or float((S[a.room].get("room_hint") or {}).get("cam_height_used") or 1.2)

    def sec_model(n):
        for d in ("data_clean", "data"):
            p = a.project / "sections" / n / d / "sparse" / "0"
            if p.exists():
                return p
        raise FileNotFoundError(f"{n}: no data_clean/data sparse/0")
    Cref = apply(Mref, cameras(sec_model(a.ref)))
    Croom = apply(Mroom, cameras(sec_model(a.room)))
    def splats(n):
        """Latest training splat.ply (fill output adds regular backdrop disc grids that match anything)."""
        tr = sorted((a.project / "sections" / n / "train").glob("*/splat.ply"), key=lambda f: f.stat().st_mtime)
        return tr[-1] if tr and not a.use_layout_ply else Path(S[n]["ply"])
    fr, fm = splats(a.ref), splats(a.room)
    print(f"splats: {fr} / {fm}")
    Pref = apply(Mref, seams.read_cloud(fr))
    Proom = apply(Mroom, seams.read_cloud(fm))
    print(f"{a.room}: {len(Croom)} cameras, {len(Proom):,} pts; {a.ref}: {len(Cref)} cameras, {len(Pref):,} pts; "
          f"cam_h {cam_h:.3f}")

    sub = Cref[:: max(1, len(Cref) // 3000)]
    dmin = np.full(len(Croom), np.inf)
    for c in sub:
        dmin = np.minimum(dmin, np.hypot(Croom[:, 0] - c[0], Croom[:, 1] - c[1]))
    runs = runs_near(Croom, dmin < a.near)
    cap = max(5, int(a.max_run * len(Croom)))       # a small room is near the corridor all along: keep the ends only
    if len(runs) == 1 and len(runs[0][1]) > 2 * cap:   # near all along (small room): its two ends
        r = runs[0][1]
        runs = [("start", r), ("end", r)]
    runs = [(n, r[:cap] if n == "start" else r[-cap:]) for n, r in runs]
    if not runs:
        print("ERROR: no room cameras near the corridor at the start or end of the video")
        return 2
    rec = {"room": a.room, "ref": a.ref, "cam_h": cam_h, "near_frac": round(float((dmin < a.near).mean()), 3),
           "runs": {}}
    scope = None
    sc_f, pl_f = a.project / "sections" / a.room / "scope.json", a.project / "floorplan" / "plan.json"
    if a.scope_margin > 0 and sc_f.exists() and pl_f.exists():
        ids = json.loads(sc_f.read_text(encoding="utf-8-sig")).get("rooms") or []
        boxes = [r["box"] for r in json.loads(pl_f.read_text(encoding="utf-8-sig"))["rooms"] if r["id"] in ids]
        if boxes:
            def box_dist(p, boxes=boxes):
                ds = []
                for b in boxes:
                    th = -math.radians(b.get("yaw_deg", 0.0))
                    q = np.asarray(p, float) - np.asarray(b["center"], float)
                    q = np.array([math.cos(th) * q[0] - math.sin(th) * q[1], math.sin(th) * q[0] + math.cos(th) * q[1]])
                    ds.append(float(np.linalg.norm(np.maximum(np.abs(q) - np.asarray(b["size"], float) / 2, 0))))
                return min(ds)
            Cin = Croom[dmin >= a.near][:, :2]
            if len(Cin) < 10:
                Cin = Croom[:, :2]
            scope = (Cin, box_dist, a.scope_margin)
            d0 = box_dist(Cin.mean(0))
            rec["scope"] = {"rooms": ids, "margin": a.scope_margin, "start_dist": round(d0, 3)}
            print(f"  scope: plan rooms {ids}, room camera centroid {d0:.2f} from them now (keep within {a.scope_margin})")
    sets = [(n, r) for n, r in runs]
    if len(runs) == 2:
        sets.append(("both", np.concatenate([r for _, r in runs])))
    best_all, slices = {}, {}
    for name, idx in sets:
        Cr = Croom[idx]
        W, f_room = wall_slice(Proom, Cr, cam_h, a.radius)
        if len(W) < 200:
            rec["runs"][name] = {"frames": [int(idx[0]), int(idx[-1])], "error": f"only {len(W)} wall points"}
            continue
        Wref, f_ref = wall_slice(Pref, Cr, cam_h, a.radius + a.search)
        piv = Cr[:, :2].mean(0)
        b, lo, shape = match(Wref[:, :2], W[:, :2], piv, Cr[:, :2], cell=a.cell, search=a.search,
                             yaw_range=a.yaw_range, yaw_step=a.yaw_step, scale_range=a.scale_range,
                             radius=a.radius, scope=scope)
        th = math.radians(b["yaw"])
        Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) * b["scale"]
        moved = (W[:, :2] - piv) @ Rm.T + piv + b["t"]
        camsa = (Cr[:, :2] - piv) @ Rm.T + piv + b["t"]
        floor_dz = None if f_room is None or f_ref is None else round(f_room - f_ref, 3)
        r = {"frames": [int(idx[0]), int(idx[-1])], "n_frames": len(idx), "wall_pts": len(W), "ref_pts": len(Wref),
             "pivot": [round(float(v), 3) for v in piv], "yaw_deg": round(b["yaw"], 2),
             "scale": round(b["scale"], 3), "shift": [round(float(v), 3) for v in b["t"]],
             "shift_m": round(float(np.linalg.norm(b["t"])), 3), "score": round(b["score"], 4),
             "score_start": b["score_start"], "second_ratio": b["second_ratio"], "second": b["second"],
             "cams_in_wall": round(b["cams_in_wall"], 3), "crossings": b["crossings"], "floor_dz": floor_dz,
             "at_edge": b["at_edge"], "scope_dist": None if b["scope_dist"] is None else round(b["scope_dist"], 3),
             "out_of_scope": b["out_of_scope"]}
        rec["runs"][name] = r
        best_all[name] = (b, piv)
        slices[name] = (Wref, W, Cr, lo, shape)
        print(f"  {name:5s} frames {idx[0]}-{idx[-1]} ({len(idx)}): yaw {b['yaw']:+.2f} deg, scale {b['scale']:.3f}, "
              f"shift ({b['t'][0]:+.2f}, {b['t'][1]:+.2f}) = {r['shift_m']:.2f}, score {b['score']:.3f} "
              f"(start {b['score_start']:.3f}), 2nd/1st {b['second_ratio']}, cams in wall {b['cams_in_wall']:.0%}, "
              f"path through walls {b['crossings']}"
              + (f", AT SEARCH EDGE {b['at_edge']}" if b["at_edge"] else "")
              + ("" if b["scope_dist"] is None else f", {b['scope_dist']:.2f} from plan rooms"
                 + (" (OUT OF SCOPE: no candidate inside)" if b["out_of_scope"] else "")))
        hi = lo + np.array(shape) * a.cell
        draw(a.out.parent / f"{a.out.name}_{name}.png", Wref[:, :2], W[:, :2], moved, Cr[:, :2], camsa, lo, hi)
    if not best_all:
        print("ERROR: no run with enough wall points")
        a.out.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        return 2

    def moved_cams(c, piv, C2):
        th = math.radians(c["yaw"])
        Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) * c["scale"]
        return (C2 - piv) @ Rm.T + piv + c["t"]

    def clean(c):
        return c["crossings"] == 0 and c["cams_in_wall"] <= 0.1 and not c.get("at_edge") and not c["out_of_scope"]

    # 1) seam image alignment pose (COLMAP, rejected by merge for too few images / small spread) as a cross-check:
    #    the best candidate that puts the run's cameras within 0.3 of where that pose puts them
    seam = S[a.room].get("seam_image_align") or {}
    D = None
    if seam.get("b_to_a_4x4") and seam.get("ref") == a.ref:
        D = Mref @ np.array(seam["b_to_a_4x4"]) @ np.linalg.inv(Mroom)
        rec["seam_pose"] = {"images": seam.get("inliers") or seam.get("registered_b"), "reason": seam.get("reason")}
    seam_hits = {}
    if D is not None:
        for name, (b, piv) in best_all.items():
            idx = dict(sets)[name]
            C2 = Croom[idx][:, :2]
            target = apply(D, Croom[idx])[:, :2]
            errs = [(float(np.linalg.norm(moved_cams(c, piv, C2) - target, axis=1).mean()), c) for c in b["pool"]
                    if c["crossings"] == 0 and not c["out_of_scope"]]
            e_best = float(np.linalg.norm(moved_cams(b, piv, C2) - target, axis=1).mean())
            hit = next(((e, c) for e, c in errs if e < 0.3), None)
            rec["runs"][name]["seam_err_best"] = round(e_best, 3)
            if hit:
                seam_hits[name] = hit
                rec["runs"][name]["seam_pick"] = {"err": round(hit[0], 3), "yaw": hit[1]["yaw"],
                                                  "t": [round(float(v), 3) for v in hit[1]["t"]],
                                                  "score": round(hit[1]["score"], 4)}
            print(f"  {name:5s} vs seam pose: best off by {e_best:.2f}"
                  + (f", candidate within 0.3 (off {hit[0]:.2f}, score {hit[1]['score']:.3f})" if hit else ", none within 0.3"))
    how, pick, choice = None, None, None
    if seam_hits:
        pick = "both" if "both" in seam_hits else max(seam_hits, key=lambda n: seam_hits[n][1]["score"])
        choice = (seam_hits[pick][1], best_all[pick][1])
        how = "seam pose agrees"
    else:
        sure = {n: v for n, v in best_all.items() if clean(v[0]) and v[0]["score"] >= a.min_score
                and (v[0]["second_ratio"] is None or v[0]["second_ratio"] < a.max_second)}
        if "start" in best_all and "end" in best_all:
            (bs, ps), (be, pe) = best_all["start"], best_all["end"]
            Cu = np.concatenate([Croom[dict(sets)["start"]][:, :2], Croom[dict(sets)["end"]][:, :2]])
            d = float(np.linalg.norm(moved_cams(bs, ps, Cu) - moved_cams(be, pe, Cu), axis=1).mean())
            apart = float(np.linalg.norm(ps - pe))
            rec["start_end_agree"] = {"cam_diff": round(d, 3), "pivots_apart": round(apart, 3)}
            if d < 0.3 and apart > 1.0 and clean(bs) and clean(be):      # two different spots, same answer
                pick, how = ("both" if "both" in best_all and clean(best_all["both"][0]) else "start"), \
                    "start and end agree"
            elif d >= 0.3:
                how = None                       # they disagree: do not trust either alone
                sure = {}
        if pick is None and len(sure) == 1 or (pick is None and sure and "start" not in sure and "end" not in sure):
            pick = max(sure, key=lambda n: sure[n][0]["score"])
            how = "single clear peak"
        if pick is not None:
            choice = best_all[pick]
    # distinct candidates of the best-scoring run, drawn so a person can pick one (--take K)
    crun = pick if pick is not None else max(best_all, key=lambda n: best_all[n][0]["score"])
    cands = []
    for c in best_all[crun][0]["pool"]:
        if clean(c) and all(np.linalg.norm(c["t"] - o["t"]) > 0.6 for o in cands):
            cands.append(c)
        if len(cands) >= a.n_cands:
            break
    Wref, W, Cr, lo, shape = slices[crun]
    pv = best_all[crun][1]
    rec["candidates"] = {"run": crun, "list": []}
    for k, c in enumerate(cands, 1):
        draw(a.out.parent / f"{a.out.name}_cand{k}.png", Wref[:, :2], W[:, :2], moved_cams(c, pv, W[:, :2]),
             Cr[:, :2], moved_cams(c, pv, Cr[:, :2]), lo, lo + np.array(shape) * a.cell)
        rec["candidates"]["list"].append({"k": k, "yaw": round(c["yaw"], 2), "t": [round(float(v), 3) for v in c["t"]],
                                          "score": round(c["score"], 4)})
        print(f"  candidate {k}: yaw {c['yaw']:+.2f}, shift ({c['t'][0]:+.2f}, {c['t'][1]:+.2f}), score {c['score']:.3f}"
              f" -> {a.out.name}_cand{k}.png")
    if a.take:
        if not 1 <= a.take <= len(cands):
            print(f"ERROR: --take {a.take}: only {len(cands)} candidates")
            return 2
        choice, pick, how = (cands[a.take - 1], pv), crun, f"picked by hand: candidate {a.take}"
    rec["pick"], rec["how"] = pick, how
    ok = choice is not None
    rec["ok"] = bool(ok)
    if not ok:
        pick = max(best_all, key=lambda n: best_all[n][0]["score"])
        choice = best_all[pick]
    b, piv = choice
    rec["manual_offset"] = {"dx": round(float(b["t"][0]), 4), "dy": round(float(b["t"][1]), 4),
                            "yaw_deg": round(float(b["yaw"]), 3), "pivot": [round(float(v), 4) for v in piv]}
    if abs(b["scale"] - 1) > 0.05:
        rec["scale_note"] = f"scale {b['scale']:.3f}: room scale looks off by {100 * (b['scale'] - 1):+.0f}% " \
                            "(manual_offset has no scale)"
        print("  note:", rec["scale_note"])
    print(f"-> pick {pick}: ok={ok} ({how})  manual_offset {rec['manual_offset']}")
    if a.write_manual and ok:
        f = a.project / "sections" / a.room / "manual_offset.json"
        if f.exists():
            f.rename(f.with_name(f.stem + "_prev.json"))
        f.write_text(json.dumps(rec["manual_offset"] | {"source": "corridor_match.py"}, indent=1), encoding="utf-8")
        print(f"   wrote {f}")
    a.out.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
