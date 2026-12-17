"""Seam A/B test (Fable review 2): do the verified matches between name-neighbours across each block boundary agree
better with the moved-back poses than with the mapper's poses?

usage: python p85_seam.py RUN [RUN ...]   (runs under C:/3DGS/exp_map; uses colmap/sparse/<largest> and colmap/db.db)
For every boundary of find_paired_jumps' levels, pairs (a, b) with a on one level, b on the other, |index diff| <= 5,
that have verified matches in db.db: triangulate each match with both pose sets; inlier = both reprojections < 4 px
and positive depth. Prints the inlier rate per boundary for original and corrected poses.
"""
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np

from indoorgs.colmap import model as cm
from indoorgs.stages.diagnose import find_paired_jumps

MAXD, PX = 5, 4.0


def db_open(p: Path):
    return sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)


def keypoints(con, iid):
    r = con.execute("SELECT rows, cols, data FROM keypoints WHERE image_id = ?", (iid,)).fetchone()
    return np.frombuffer(r[2], np.float32).reshape(r[0], r[1])[:, :2].astype(float)


def inlier_rate(cam, Ra, Ca, Rb, Cb, xa, xb):
    fx, fy, cx, cy, *dist = cam.params
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    d = np.array(dist + [0.0] * (4 - len(dist)))[:8] if dist else np.zeros(4)
    na = cv2.undistortPoints(xa.reshape(-1, 1, 2), K, d).reshape(-1, 2)
    nb = cv2.undistortPoints(xb.reshape(-1, 1, 2), K, d).reshape(-1, 2)
    Pa = np.hstack([Ra, (-Ra @ Ca)[:, None]])
    Pb = np.hstack([Rb, (-Rb @ Cb)[:, None]])
    X = cv2.triangulatePoints(Pa, Pb, na.T, nb.T)
    X = (X[:3] / X[3]).T
    ok = np.ones(len(X), bool)
    for P, n in ((Pa, na), (Pb, nb)):
        x = (P[:, :3] @ X.T).T + P[:, 3]
        ok &= x[:, 2] > 0
        e = np.linalg.norm(x[:, :2] / x[:, 2:3] - n, axis=1) * fx
        ok &= e < PX
    return float(ok.mean()) if len(ok) else float("nan"), len(ok)


for run in sys.argv[1:]:
    col = Path("C:/3DGS/exp_map") / run / "sections/c1_images/colmap"
    raw = max((d for d in (col / "sparse").iterdir() if (d / "images.bin").exists()), key=cm.count_images)
    m = cm.read_model(raw)
    ims = sorted(m.images.values(), key=lambda im: im.name)
    names = [im.name for im in ims]
    C = np.array([im.center for im in ims])
    pj = find_paired_jumps(names, C)
    if pj["reject"]:
        print(run, "reject", pj["reject"])
        continue
    sh = np.array(pj["shift"])
    lev = {n: int(round(float((C[i] - pj["corrected"][n]) @ sh) / (sh @ sh))) for i, n in enumerate(names)}
    unsure = set(pj["unsure"])
    con = db_open(col / "db.db")
    id_of = dict(con.execute("SELECT name, image_id FROM images"))
    by = {im.name: im for im in ims}
    idx = {n: i for i, n in enumerate(names)}
    seams = [i for i in range(len(names) - 1) if lev[names[i]] != lev[names[i + 1]]]
    print(f"{run}: {len(seams)} level changes, shift {np.linalg.norm(sh):.2f}")
    tot = {"orig": [0, 0], "fix": [0, 0]}
    for s in seams:
        res = {"orig": [], "fix": []}
        for a in names[max(0, s - MAXD + 1): s + 1]:
            for b in names[s + 1: s + 1 + MAXD]:
                if lev[a] == lev[b] or a in unsure or b in unsure or idx[b] - idx[a] > MAXD:
                    continue
                i1, i2 = sorted((id_of[a], id_of[b]))
                r = con.execute("SELECT rows, data FROM two_view_geometries WHERE pair_id = ?",
                                (i1 * 2147483647 + i2,)).fetchone()
                if not r or not r[0]:
                    continue
                mt = np.frombuffer(r[1], np.uint32).reshape(-1, 2)
                ka, kb = keypoints(con, i1), keypoints(con, i2)
                n1 = a if id_of[a] == i1 else b
                n2 = b if n1 == a else a
                x1, x2 = ka[mt[:, 0]], kb[mt[:, 1]]
                cam = m.cameras[by[n1].camera_id]
                for tag, c1, c2 in (("orig", by[n1].center, by[n2].center),
                                    ("fix", pj["corrected"][n1], pj["corrected"][n2])):
                    rate, k = inlier_rate(cam, by[n1].R, c1, by[n2].R, c2, x1, x2)
                    res[tag].append((rate, k))
        for tag in res:
            k = sum(x[1] for x in res[tag])
            good = sum(x[0] * x[1] for x in res[tag])
            tot[tag][0] += good
            tot[tag][1] += k
        o = sum(x[0] * x[1] for x in res["orig"]) / max(1, sum(x[1] for x in res["orig"]))
        f = sum(x[0] * x[1] for x in res["fix"]) / max(1, sum(x[1] for x in res["fix"]))
        print(f"  seam {names[s]} -> {names[s + 1]}: {len(res['orig'])} pairs, "
              f"{sum(x[1] for x in res['orig'])} matches, inlier orig {o:.2f} fix {f:.2f}")
    print(f"  all seams: orig {tot['orig'][0] / max(1, tot['orig'][1]):.2f} fix {tot['fix'][0] / max(1, tot['fix'][1]):.2f}")
