"""merge34 (= merge33 with disc radius 1.0 x spacing): fitted wall backdrop for rooms (rooms are not in plan coords, so fill.walls=fitted skips them).

Per room: wall planes at the room's own wall face (merge_bounds.json room_face, building coords), door holes from
camera-path crossings (bounds_masks.door_crossings), transformed into the room's local model coords, then
fillcore.wall_backdrop.wall_backdrop on the room's training splats + data_clean model/images. All lengths scaled by
1/s. Writes <room>/fill/holes_backdrop.ply (= old + wall discs); the fill link (-> final_v2_infill) is moved to fill_m31_skip, the new fill/ is a real folder.

usage: fill_room_walls.py <project dir> [--dry]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from indoorgs import plyio  # noqa: E402
from indoorgs.colmap.model import read_model  # noqa: E402
from indoorgs.fillcore import wall_backdrop as wb  # noqa: E402
from indoorgs.stages import bounds_masks as bm  # noqa: E402
from indoorgs.walls.planes import Plane  # noqa: E402

D = Path(sys.argv[1])
DRY = "--dry" in sys.argv
ROOMS = ["room3", "room4", "room5", "room6"]
DOOR_HALF = 0.5          # doorway half width (m), a bit wider than bounds finetune (0.45)
DOOR_TOP = 2.2
DISC_SIGMA = 1.0         # merge34: disc radius = 1.0 x spacing (wall_backdrop default 0.6 left gaps -> dotted pattern)
MIN_COVER = 1.01         # as corridor12 fill: backdrop behind every wall cell (room walls judged opaque at 0.5)

lay = json.loads((D / "merged" / "layout.json").read_text())["sections"]
mats = {n: np.array(s["matrix_4x4"], float) for n, s in lay.items()}
mb = json.loads((D / "merge_bounds.json").read_text())["sections"]
rects = {n: v["rect"] for n, v in mb.items()}


def sim(M):
    A = M[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    return s, A / s, M[:3, 3]


def cams_building(n):
    sp = D / "sections" / n / "data_clean" / "sparse" / "0"
    ims = sorted(read_model(sp).images.values(), key=lambda i: i.name)
    C = np.array([i.center for i in ims])
    s, R, t = sim(mats[n])
    return s * C @ R.T + t


cams = {n: cams_building(n) for n in mats}
doors = bm.door_crossings({"rects": rects}, cams, door_half=DOOR_HALF)
print("doors:", [(d["room"], d["side"], round(d["s"], 2)) for d in doors])
info_all = {}

for r in ROOMS:
    s, R, t = sim(mats[r])
    fdir = D / "sections" / r / "fill"            # final_v3 link -> final_v2_infill (never written)
    orig = D / "sections" / r / "fill_m31_skip"   # the link, moved aside on first real run
    src_dir = orig if orig.exists() else fdir
    train = plyio.read(src_dir / "holes_backdrop.ply")
    # room splat z range in building coords (opaque ones) for wall height
    P = s * train.xyz @ R.T + t
    op = 1 / (1 + np.exp(-train.data["opacity"]))
    x0, x1, y0, y1 = rects[r]
    m = (op > 0.5) & (P[:, 0] > x0 + 0.4) & (P[:, 0] < x1 - 0.4) & (P[:, 1] > y0 + 0.4) & (P[:, 1] < y1 - 0.4)
    zz = P[m, 2]
    h, e = np.histogram(zz[(zz > 1.2) & (zz < 2.6)], bins=np.arange(1.2, 2.61, 0.02))
    z0, z1 = -0.02, float(e[np.argmax(h)] + 0.03)       # floor ~0, ceiling = densest opaque height above 1.2
    faces = mb[r]["faces"]
    planes_b = []
    for side, f in faces.items():
        ax = 0 if side[0] == "x" else 1
        oth = 1 - ax
        b = f["room_face"]
        lo, hi = (y0, y1) if ax == 0 else (x0, x1)
        n = np.zeros(3)
        n[ax] = 1.0 if side.endswith("0") else -1.0     # into the room
        U = np.zeros(3)
        U[oth] = 1.0
        V = np.array([0.0, 0.0, 1.0])
        origin = np.zeros(3)
        origin[ax] = b
        origin[oth] = lo
        origin[2] = z0
        holes = []
        for d in doors:
            if d["room"] == r and d["side"] == side:
                u = d["s"] - lo
                holes.append((u - DOOR_HALF, u + DOOR_HALF, -1.0, DOOR_TOP - z0))
        planes_b.append(Plane(id=f"{r}:{side}", kind="wall", room=r, n=n, d=float(n @ origin), origin=origin, U=U,
                              V=V, size=(hi - lo, z1 - z0), holes=holes))
    # building -> local: x_l = R^T (x_b - t) / s
    planes = []
    for q in planes_b:
        o = R.T @ (q.origin - t) / s
        nl = R.T @ q.n
        planes.append(Plane(id=q.id, kind=q.kind, room=q.room, n=nl, d=float(nl @ o), origin=o, U=R.T @ q.U,
                            V=R.T @ q.V, size=(q.size[0] / s, q.size[1] / s),
                            holes=[tuple(v / s for v in h) for h in q.holes]))
    print(f"{r}: s {s:.4f} z {z0:.2f}..{z1:.2f}", [(q.id, round(q.size[0] * s, 2), len(q.holes)) for q in planes])
    if DRY:
        continue
    sp = D / "sections" / r / "data_clean"
    model = read_model(sp / "sparse" / "0")
    back, info = wb.wall_backdrop(train, planes, [q.id for q in planes], model, sp / "images",
                                  behind=wb.BEHIND / s, spacing=wb.SPACING / s, cell=wb.CELL / s,
                                  judge_cell=wb.JUDGE_CELL / s, novel_edge=wb.NOVEL_EDGE / s,
                                  max_view_dist=12.0 / s, min_cover=MIN_COVER, log=lambda m_: print("  ", m_))
    for k in ("scale_0", "scale_1"):
        back.data[k] += np.log(DISC_SIGMA / 0.6)
    print(f"{r}: +{back.n:,} wall discs (sigma {DISC_SIGMA} x spacing)")
    info_all[r] = {"added": int(back.n), "z": [float(z0), float(z1)], **info}
    if (fdir / "holes_backdrop.ply").exists() and orig.exists() and not (fdir / "holes_backdrop_m33.ply").exists():
        (fdir / "holes_backdrop.ply").rename(fdir / "holes_backdrop_m33.ply")
    if not orig.exists():
        fdir.rename(orig)                         # moves the link only
        fdir.mkdir()
        (fdir / "fill.json").write_bytes((orig / "fill.json").read_bytes())
    out = plyio.GaussianPly(np.concatenate([train.data, back.data]), list(train.comments))
    plyio.write(fdir / "holes_backdrop.ply", out)
    (fdir / "room_walls_m34.json").write_text(json.dumps(info_all[r], indent=1, default=str))

print(json.dumps({k: v["added"] for k, v in info_all.items()}))
