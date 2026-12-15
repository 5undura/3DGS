"""run merge.partition_owner_map on a merged layout (as split_partition does) and print wall strings + save npz

usage: python ownrun.py <merged/layout.json> <out prefix> <project>/sections [corridor12,room3,room4,room5,room6]"""
import sys, json, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))   # this repo's src
from indoorgs import plyio, seams
from indoorgs.fillcore import align
from indoorgs.stages import merge
from pathlib import Path
if len(sys.argv) < 4:
    sys.exit(__doc__)
lay = json.load(open(sys.argv[1], encoding="utf-8"))["sections"]; root = Path(sys.argv[3])
names = sys.argv[4].split(",") if len(sys.argv) > 4 else ["corridor12", "room3", "room4", "room5", "room6"]
pts, ops, cams = {}, {}, {}
for n in names:
    ply = root / n / "fill" / "holes_backdrop.ply"; M = np.array(lay[n]["matrix_4x4"] if "matrix_4x4" in lay[n] else lay[n]["matrix"])
    P = align.apply(M, plyio.read_xyz(ply)); op = 1/(1+np.exp(-plyio.read_fields(ply, ["opacity"])["opacity"]))
    t = merge.trained_count(ply) or len(P); pts[n], ops[n] = P[:t], op[:t]
    class _P: data_clean = root/n/"data_clean"; data = root/n/"data"
    c = seams.section_cameras(_P); cams[n] = None if c is None else seams.place_cameras(c, M)[0][:, :2]
owner, lo, rec = merge.partition_owner_map(names, pts, ops, cams, 0.05, log=print)
print(rec)
c = 0.05
for x in [15.6,16.0,16.4,16.8,17.6,18.4,22.5,25.5,26.5]:
    i=int((x-lo[0])/c); ys=np.arange(12.6,13.8,0.05) if x<20 else np.arange(14.9,16.1,0.05)
    print(x, ''.join(str(owner[i,int((y-lo[1])/c)]) for y in ys))
pal = np.array([[150,150,150],[230,60,60],[60,190,60],[60,120,230],[230,180,40]], np.float32)
img = pal[owner] * 0.55
dens = np.zeros(owner.shape, np.float32)
for n in names:
    P = pts[n][(ops[n] > 0.5) & (pts[n][:, 2] > 0.3) & (pts[n][:, 2] < 1.8)]
    ij = np.floor((P[:, :2] - lo) / c).astype(int); ok = (ij >= 0).all(1) & (ij[:, 0] < owner.shape[0]) & (ij[:, 1] < owner.shape[1])
    np.add.at(dens, (ij[ok, 0], ij[ok, 1]), 1)
w = np.clip(dens / 6.0, 0, 1)[..., None]
img = img * (1 - w) + 255 * w
np.savez(sys.argv[2].replace(".npz", "") + ".npz", owner=owner, lo=lo, cell=c, names=np.array(names))
np.save(sys.argv[2].replace(".npz", "") + ".img.npy", img.transpose(1, 0, 2)[::-1].astype(np.uint8))
