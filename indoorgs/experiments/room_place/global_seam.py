"""Global seam image alignment: attach a room's corridor frames to the WHOLE corridor model (no start placement).

Why (12-09 final_v3): merge's seam image alignment (colmap/seam_register.py) only looks at corridor images within
3 m of where the start placement puts the room. When the start placement is off by more (room3/room4: plan boxes,
repeated doors), it picks the wrong corridor images and fails. RoMa relocalization (learned_reloc.py) fixed room5
but not room3/room4 (repeated doors -> false matches).
Here: B images = the room's corridor frames (start/end runs, from learned_reloc pairs.json), A images = all
corridor images (thinned), pairs = every B x every A (no position or heading limit) + A-A / B-B neighbours.
Then the same COLMAP steps as merge (triangulate A at fixed poses, register B, bundle adjust, fit B -> A sim3).
The start placement is only used for the "vs start" report (max_change off).

  python global_seam.py --project C:/3DGS/final_v3 --room room4 --pairs-json <reloc>/room4/pairs.json --out <dir>
Read-only on the project: writes only --out (COLMAP work + result.json). No manual_offset.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from indoorgs.colmap import seam_register as SR
from indoorgs.project import SectionPaths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--room", required=True)
    ap.add_argument("--ref", default="corridor12")
    ap.add_argument("--pairs-json", required=True, type=Path, help="learned_reloc pairs.json (room corridor frames)")
    ap.add_argument("--layout", type=Path, default=None, help="for the vs-start report (default merged/layout.json)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-a", type=int, default=400, help="corridor images (thinned, 0.5 m x 8 headings)")
    ap.add_argument("--max-b", type=int, default=60, help="room corridor frames")
    ap.add_argument("--colmap", default="C:/tools/colmap/bin/colmap.exe")
    a = ap.parse_args(argv)

    lay = json.loads((a.layout or a.project / "merged" / "layout.json").read_text(encoding="utf-8"))["sections"]
    MA, MB = np.array(lay[a.ref]["matrix_4x4"], float), np.array(lay[a.room]["matrix_4x4"], float)
    src_a = SR.section_source(a.ref, SectionPaths(a.project / "sections" / a.ref))
    src_b = SR.section_source(a.room, SectionPaths(a.project / "sections" / a.room))
    from indoorgs.colmap import model as cmodel
    na = SR.cam_table(cmodel.read_model(src_a.model_dir))[0]
    nb = SR.cam_table(cmodel.read_model(src_b.model_dir))[0]
    want_b = set(json.loads(a.pairs_json.read_text(encoding="utf-8"))["room_images"])
    ib_all = np.array([j for j, n in enumerate(nb) if n in want_b])
    print(f"{a.room}: {len(ib_all)} corridor frames listed, {len(na)} corridor images")

    def pick(CA, FA, CB, FB, opts, doors=None):
        ia = SR.thin(CA, FA, np.zeros(len(CA)), np.arange(len(CA)), a.max_a, cell=0.5)
        ib = ib_all
        if len(ib) > a.max_b:
            ib = ib[np.round(np.linspace(0, len(ib) - 1, a.max_b)).astype(int)]
        return ia, ib, "global"

    base_pairs = SR.make_pairs

    def pairs(CA, FA, CB, FB, dist):
        out = [(i, j, "ab") for j in range(len(CB)) for i in range(len(CA))]
        out += [p for p in base_pairs(CA, FA, CB, FB, dist) if p[2] != "ab"]
        return out

    SR.pick_seam, SR.make_pairs = pick, pairs
    opts = SR.Opts(dist=3.0, max_images=10 ** 6, min_images=6, max_resid=0.05, max_change=1e9)
    a.out.mkdir(parents=True, exist_ok=True)
    S, rec = SR.align_pair(a.colmap, src_a, src_b, MA, MB, a.out / "work", opts, log=print)
    rec["room"], rec["ref"] = a.room, a.ref
    if S is not None or rec.get("S_rejected") is not None:
        pass
    # report even when judged out (e.g. residual): the work dir result.json keeps S when fit succeeded
    res = json.loads((a.out / "work" / "result.json").read_text(encoding="utf-8")) if (a.out / "work" / "result.json").exists() else {}
    S_fit = S if S is not None else (None if res.get("S") is None else np.array(res["S"], float))
    if S_fit is not None:
        M_new = MA @ S_fit
        T = M_new @ np.linalg.inv(MB)            # building-coordinate move from the current placement
        yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
        s = float(np.cbrt(np.linalg.det(T[:3, :3])))
        rec["matrix_new"] = M_new.tolist()
        rec["move_from_current"] = {"yaw_deg": round(yaw, 3), "scale": round(s, 4),
                                    "t": [round(float(v), 4) for v in T[:3, 3]]}
        print(f"-> move from current placement: yaw {yaw:+.2f} deg, scale x{s:.3f}, "
              f"t ({T[0, 3]:+.2f}, {T[1, 3]:+.2f}, {T[2, 3]:+.2f})")
    print(f"-> {'OK' if S is not None else 'NOT APPLIED'}: {rec.get('reason', '')}")
    print(json.dumps({k: rec[k] for k in rec if k in ('images_a', 'images_b', 'pairs', 'registered_rounds',
                                                       'registered_b', 'inliers', 'inlier_frac', 'resid_cm',
                                                       'spread_m', 'vs_start', 'seconds')}, indent=1))
    (a.out / f"{a.room}_global_seam.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    return 0 if S is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
