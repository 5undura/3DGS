"""merged/parts/<section>.ply for a project whose merge predates merge.write_parts (final_v3).

merged/building.ply = merge output (sections concatenated in layout.json order, counts in layout.json) after several
door_clean passes, which only drop rows and keep order. So each section is still one contiguous row range; only the 4 cut
points are unknown, each within [cum_count - dropped_total, cum_count]. A cut is placed where the rows before it fall
outside section i+1's region and the rows after it inside it (rooms: merge_bounds.json rects, hub: everything else).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "src"))   # this repo's src
from indoorgs import plyio  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--pad", type=float, default=0.35, help="room rect grown by this (m) for the labels")
a = ap.parse_args()
P = Path(a.project)
M = P / "merged"
L = json.loads((M / "layout.json").read_text(encoding="utf-8"))
B = json.loads((P / "merge_bounds.json").read_text(encoding="utf-8"))
names = list(L["sections"])
counts = np.array([L["sections"][n]["count"] for n in names])
h = plyio.read_header(M / "building.ply")
mm = np.memmap(M / "building.ply", dtype=h.dtype, mode="r", offset=h.data_offset, shape=(h.count,))
x, y = np.asarray(mm["x"], np.float64), np.asarray(mm["y"], np.float64)
drop = int(counts.sum() - h.count)
print(f"layout {counts.sum():,}  building {h.count:,}  dropped {drop:,}")
lab = np.full(h.count, -1, np.int8)            # -1 = hub region
for i, n in enumerate(names):
    if n in B["sections"]:
        x0, x1, y0, y1 = B["sections"][n]["rect"]
        p = a.pad
        lab[(x >= x0 - p) & (x <= x1 + p) & (y >= y0 - p) & (y <= y1 + p)] = i
hub = names.index(B["hub"])
lab[lab == -1] = hub
cum = np.cumsum(counts)
cuts = [0]
rec = {"dropped": drop, "pad": a.pad, "cuts": []}
for i in range(len(names) - 1):
    lo, hi = max(int(cum[i]) - drop, cuts[-1]), min(int(cum[i]), h.count)
    seg = lab[lo - 1:hi + 1] if lo > 0 else lab[lo:hi + 1]
    off = lo - 1 if lo > 0 else lo
    a_ok = np.concatenate([[0], np.cumsum(seg != i + 1)])       # rows not in section i+1 region before the cut
    b_ok = np.concatenate([[0], np.cumsum(seg == i + 1)])
    score = a_ok + (b_ok[-1] - b_ok)
    c = off + int(np.argmax(score))
    # check on the 20k rows either side
    before = float(np.mean(lab[max(c - 20000, 0):c] == i))
    after = float(np.mean(lab[c:c + 20000] == i + 1))
    rec["cuts"].append({"between": [names[i], names[i + 1]], "cut": c, "window": [lo, hi],
                        "before_in_region": round(before, 4), "after_in_region": round(after, 4)})
    print(rec["cuts"][-1])
    cuts.append(c)
cuts.append(h.count)
parts = M / "parts"
parts.mkdir(exist_ok=True)
rec["sections"] = {}
for i, n in enumerate(names):
    mask = np.zeros(h.count, bool)
    mask[cuts[i]:cuts[i + 1]] = True
    inreg = float(np.mean(lab[mask] == i))
    plyio.merge_files(parts / f"{n}.ply", [(M / "building.ply", None)],
                      comments=[f"comment IndoorGS section {n} (building coords)"], warn_sh=False, masks=[mask])
    rec["sections"][n] = {"layout_count": int(counts[i]), "count": int(mask.sum()), "in_region": round(inreg, 4)}
    print(n, rec["sections"][n])
del mm
(parts / "make_parts.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
