"""Draft per-room wall boundary rectangles before merging (merge.split_bounds).
Each room: rectangle from its own floor footprint, each side snapped to the wall: the room's own wall face (peak of its
opaque mid-height splats) and the neighbour's face beyond it; boundary = middle of the wall. Writes json + overlay npy.

usage: python draft_bounds.py <merged/layout.json> <project>/sections [out.json] [names,comma]"""
import sys, json, numpy as np
from pathlib import Path
if len(sys.argv) < 3:
    sys.exit(__doc__)
OUT_JSON = sys.argv[3] if len(sys.argv) > 3 else "bounds_draft.json"
sys.argv = ["ownrun.py", sys.argv[1], "unused", sys.argv[2]] + sys.argv[4:5]   # ownrun's argument order
exec(open(Path(__file__).with_name("ownrun.py"), encoding="utf-8").read().split("owner, lo, rec")[0])
owner, lo, rec = merge.partition_owner_map(names, pts, ops, cams, 0.05)
F = merge.partition_owner_map.last["F"]; c = 0.05
rooms = [n for n in names if n != rec["hub"]]
def peak(v, w, a, b, step=0.01):
    m = (v >= a) & (v <= b)
    if m.sum() < 30: return None, 0.0
    h, e = np.histogram(v[m], np.arange(a, b + step, step), weights=w[m])
    h = np.convolve(h, np.ones(3) / 3, "same"); k = int(np.argmax(h))
    return float(e[k] + step / 2), float(h[k])
out = {"version": 1, "hub": rec["hub"], "note": "rect [x0, x1, y0, y1] in placed building coords (m); edit by hand if needed", "sections": {}}
for n in rooms:
    ij = np.argwhere(F[n] & (owner == names.index(n))); xy = lo + (ij + 0.5) * c
    x0, x1 = np.percentile(xy[:, 0], [1, 99]); y0, y1 = np.percentile(xy[:, 1], [1, 99])
    rect = {"x0": x0, "x1": x1, "y0": y0, "y1": y1}
    P, op = pts[n], ops[n]; own = (op > 0.5) & (P[:, 2] > 0.3) & (P[:, 2] < 1.8)
    O = np.concatenate([pts[m][(ops[m] > 0.5) & (pts[m][:, 2] > 0.3) & (pts[m][:, 2] < 1.8)] for m in names if m != n])
    info = {}
    for side, ax, sgn in (("x0", 0, -1), ("x1", 0, 1), ("y0", 1, -1), ("y1", 1, 1)):
        oth = 1 - ax; lo_o, hi_o = (rect["y0"], rect["y1"]) if ax == 0 else (rect["x0"], rect["x1"])
        sel = lambda Q: (Q[:, oth] > lo_o + 0.25) & (Q[:, oth] < hi_o - 0.25)
        e0 = rect[side]
        C = np.concatenate([cams[m] for m in names if m != n and cams[m] is not None])
        Q = O[sel(O)]
        S = P[own & sel(P)]
        # neighbour's wall face first (other sections' splats), then the room's own face strictly on the inner side
        # of it: a room video also has a copy of the corridor's wall (seen through its door) at the corridor's face
        fo, ho = peak(Q[:, ax], np.ones(len(Q)), e0 - 0.4, e0 + 0.4)
        beyond = None if fo is None else ((C[:, ax] - fo) * sgn > 0.05) & ((C[:, ax] - fo) * sgn < 1.5) & (C[:, oth] > lo_o) & (C[:, oth] < hi_o)
        real = fo is not None and int(beyond.sum()) >= 5
        if real:
            a_, b_ = (fo - 0.5, fo - 0.09) if sgn > 0 else (fo + 0.09, fo + 0.5)
            fr, hr = peak(S[:, ax], np.ones(len(S)), a_, b_)
            if fr is None:
                fr = fo - sgn * 0.15
            bnd = (fo + fr) / 2
            if (fo - bnd) * sgn < 0.08:          # keep 8 cm behind the neighbour's face (recessed cabinets, frames)
                bnd = fo - sgn * 0.08
            if (bnd - fr) * sgn < 0:            # never past the room's own face
                bnd = fr
        else:
            fr, hr = peak(S[:, ax], np.ones(len(S)), e0 - 0.35, e0 + 0.35)
            fr = e0 if fr is None else fr
            bnd = fr + sgn * 0.3
        rect[side] = bnd; info[side] = {"room_face": round(fr, 3), "other_face": None if fo is None else round(fo, 3), "neighbour": real, "boundary": round(bnd, 3)}
    out["sections"][n] = {"rect": [round(rect[k], 3) for k in ("x0", "x1", "y0", "y1")], "faces": info}
    print(n, out["sections"][n]["rect"], {k: (v["room_face"], v["other_face"]) for k, v in info.items()})
# two rooms facing each other across one wall share one line: the middle of their two faces
S = out["sections"]; K = {"x0": 0, "x1": 1, "y0": 2, "y1": 3}
for a in S:
    for b in S:
        for sa, sb, o in (("x1", "x0", (2, 3)), ("y1", "y0", (0, 1))):
            fa, fb = S[a]["faces"][sa]["room_face"], S[b]["faces"][sb]["room_face"]
            ra, rb = S[a]["rect"], S[b]["rect"]
            span = min(ra[o[1]], rb[o[1]]) - max(ra[o[0]], rb[o[0]])
            if a != b and 0 < fb - fa < 1.2 and span > 0.5:
                mid = round((fa + fb) / 2, 3); ra[K[sa]] = mid; rb[K[sb]] = mid
                print("shared wall", a, sa, b, sb, mid)
json.dump(out, open(OUT_JSON, "w"), indent=1)
