"""build_joint.py <final_v3 dir> <out data dir>: all sections' images + COLMAP poses moved into building coords
(layout matrix X_b = s R X + t  ->  R_c' = R_c R^T, t_c' = s t_c - R_c' t), images hard-linked as <sec>__<name>,
init.ply = merged/building.ply (hard link)."""
import sys, os, json
from pathlib import Path
import numpy as np
from indoorgs import plyio
from indoorgs.colmap.model import read_model, write_model, Model, Camera, Image
root, out = Path(sys.argv[1]), Path(sys.argv[2])
L = json.load(open(root / "merged/layout.json", encoding="utf-8"))["sections"]
(out / "images").mkdir(parents=True, exist_ok=True)
cams, ims = {}, {}
cid = iid = 0
for n, s in L.items():
    src = root / "sections" / n / "data_clean"
    m = read_model(src / "sparse" / "0")
    sc, R, t = plyio.similarity_parts(np.array(s["matrix_4x4"]))
    cmap = {}
    for c in m.cameras.values():
        cid += 1; cmap[c.id] = cid
        cams[cid] = Camera(cid, c.model, c.width, c.height, c.params)
    for im in m.images.values():
        iid += 1
        Rc = im.R @ R.T
        tc = sc * im.t - Rc @ t
        name = f"{n}__{im.name}"
        dst = out / "images" / name
        if not dst.exists():
            os.link(src / "images" / im.name, dst)
        ims[iid] = Image(iid, plyio.mat_to_quat(Rc[None])[0], tc, cmap[im.camera_id], name)
    print(n, len(m.images), "images, scale", round(sc, 4))
write_model(Model(cams, ims, {}), out / "sparse" / "0")
if not (out / "init.ply").exists():
    os.link(root / "merged/building.ply", out / "init.ply")
# sanity: camera centres in building coords vs layout-transformed originals
print("total", len(ims), "images,", len(cams), "cameras")
