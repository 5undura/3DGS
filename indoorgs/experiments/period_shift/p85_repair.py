"""Repair prototype (Fable design 12-18): move the shifted block back and rebuild the 3D points.

usage: python p85_repair.py RUN [OUT] [--no-ba]   (--no-ba: one point_triangulator only; base2: BA 20 min, 0.087 -> 0.085 m)   (RUN folder under C:/3DGS/exp_map, OUT default C:/3DGS/exp_map/<RUN>_repair)
Nothing in RUN is changed. Steps:
 1 diagnose.find_paired_jumps on the registered model (reject -> stop)
 2 copy db.db; delete two_view_geometries rows between images at different levels that the moved-back poses put
   more than half a shift apart (the false look-alike matches; matches table untouched)
 3 write the model with moved-back camera centres (same rotations, frames.bin poses too), no 3D points, unsure
   images left out
 4 point_triangulator (clear_points 1, intrinsics fixed) -> bundle_adjuster (intrinsics fixed) -> point_triangulator
 5 report: jumps left, reprojection, points, registered; compare with the final model when it is there
"""
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from indoorgs.colmap import model as cm
from indoorgs.colmap.pair_verify import pair_id
from indoorgs.stages.diagnose import find_paired_jumps

COLMAP = "C:/tools/colmap/bin/colmap.exe"
run = sys.argv[1]
src = Path("C:/3DGS/exp_map") / run / "sections/c1_images"
NO_BA = "--no-ba" in sys.argv
sys.argv = [a for a in sys.argv if a != "--no-ba"]
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("C:/3DGS/exp_map") / f"{run}_repair"
out.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def colmap(*args):
    t = time.time()
    log("colmap " + " ".join(args[:1]))
    r = subprocess.run([COLMAP, *args], capture_output=True, text=True)
    (out / f"log_{args[0]}_{int(t)}.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        sys.exit(f"{args[0]} failed rc={r.returncode}: {(r.stderr or r.stdout)[-800:]}")
    log(f"  done {time.time() - t:.0f} s")


# the mapper's own model (OPENCV camera, distorted keypoints like db.db), not data/sparse/0 (undistorted PINHOLE)
raw = max((d for d in (src / "colmap/sparse").iterdir() if (d / "images.bin").exists()), key=cm.count_images)
log(f"model {raw}")
m = cm.read_model(raw)
ims = list(m.images.values())
names = [im.name for im in ims]
C = np.array([im.center for im in ims])
pj = find_paired_jumps(names, C)
log(f"paired jumps: {pj['jumps']} jumps, reject {pj['reject']}, blocks "
    f"{[(b['first'], b['last'], b['state']) for b in pj['blocks']]}, unsure {len(pj['unsure'])}")
if pj["reject"] or not pj["blocks"]:
    sys.exit("nothing to repair")
shift = np.array(pj["shift"])
sl = float(np.linalg.norm(shift))
fixed = pj["corrected"]
unsure = set(pj["unsure"])
moved = {n: int(round(float((C[i] - fixed[n]) @ shift) / sl ** 2)) for i, n in enumerate(names)}   # level per image

# 2 database copy without the false cross-level pairs
db = out / "db.db"
if db.exists():
    db.unlink()
with sqlite3.connect(src / "colmap/db.db") as a, sqlite3.connect(db) as b:   # backup API: includes the -wal part
    a.backup(b)
con = sqlite3.connect(db)
id_of = {n: i for i, n in con.execute("SELECT name, image_id FROM images")}
pairs = con.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0").fetchall()
inv = {v: k for k, v in id_of.items()}
drop = []
for pid, rows in pairs:
    i2 = pid % 2147483647
    i1 = (pid - i2) // 2147483647
    a, b = inv.get(i1), inv.get(i2)
    if a is None or b is None or a not in fixed or b not in fixed:
        continue
    if moved[a] != moved[b] and np.linalg.norm(fixed[a] - fixed[b]) > 0.5 * sl:
        drop.append(pid)
log(f"verified pairs {len(pairs)}, cross-level and far apart after the fix: {len(drop)} -> deleted in the copy")
con.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", [(p,) for p in drop])
con.commit()
con.close()
assert all(pair_id(*divmod(p, 2147483647)) == p for p in drop[:5])

# 3 model with moved-back centres, no points, unsure images out
images = {}
for im in m.images.values():                # like seam_register: no keypoints, frames or rigs (COLMAP rebuilds them)
    if im.name in unsure:
        continue
    images[im.id] = cm.Image(im.id, np.asarray(im.q, float), -im.R @ fixed[im.name], im.camera_id, im.name)
init = out / "init"
cm.write_model(cm.Model(m.cameras, images, {}), init)
m2 = cm.Model(m.cameras, images, {})
log(f"init model: {len(m2.images)} images (unsure out {len(unsure)})")

# 4 triangulate, adjust, triangulate again
img = src / "data/images"
if not img.exists():   # deleted to save disk: hard-link the source photos under extract's names (f_k_i = i-th by name)
    img = out / "images"
    img.mkdir(exist_ok=True)
    photos = sorted(Path("C:/3DGS/exp_map/c1_images").glob("*.jpg"), key=lambda x: x.name)
    for i, f in enumerate(photos):
        dst = img / f"f_{i + 1:05d}_{i:06d}.jpg"
        if not dst.exists():
            dst.hardlink_to(f)
tri1, ba, tri2 = out / "tri1", out / "ba", out / "final"
for d in (tri1, ba, tri2):
    d.mkdir(exist_ok=True)
fixed_k = ["--BundleAdjustment.refine_focal_length", "0", "--BundleAdjustment.refine_principal_point", "0",
           "--BundleAdjustment.refine_extra_params", "0"]
colmap("point_triangulator", "--database_path", str(db), "--image_path", str(img), "--input_path", str(init),
       "--output_path", str(tri1), "--clear_points", "1", "--refine_intrinsics", "0")
if NO_BA:
    tri2 = tri1
else:
    colmap("bundle_adjuster", "--input_path", str(tri1), "--output_path", str(ba), *fixed_k)
    colmap("point_triangulator", "--database_path", str(db), "--image_path", str(img), "--input_path", str(ba),
           "--output_path", str(tri2), "--clear_points", "1", "--refine_intrinsics", "0")

# 5 report
for tag, d in (("original", raw), ("repaired", tri2)):
    mm = cm.read_model(d)
    ii = list(mm.images.values())
    r = find_paired_jumps([i.name for i in ii], np.array([i.center for i in ii]))
    log(f"{tag}: {len(ii)} images, {mm.num_points:,} points, reproj {mm.mean_reproj_error():.3f} px, "
        f"jumps {r['jumps']}, blocks {len(r['blocks'])}")
