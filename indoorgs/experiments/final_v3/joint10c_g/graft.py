"""joint10c_g: merge50 의 이식 방식 그대로, 바탕만 joint9 -> joint10c (SfM 배치).
merge50 = joint9 + merge41 상자 이식 (r4 문짝, r6 y0 벽 띠, r6 종이 6장). 상자·merge41 은 손 배치(merge16) 좌표라
상자마다 해당 구간의 D_s = M_sfm_s @ inv(M_ref_s) (joint10b/make_init.py 와 같은 값) 만큼 옮김:
  - merge41 쪽: 손 배치 상자 안 스플랫을 골라 D_s 로 옮겨 넣음 (위치 sRx+t, 회전 q_R*q, 스케일 +ln s; SH 회전 무시, <0.8°)
  - joint10c 쪽: 위치를 D_s^-1 로 되돌렸을 때 손 배치 상자 안에 드는 스플랫을 뺌 (= 옮긴 상자 안)
상자 -> 구간: r4_* = room4, r6_* = room6.
  python graft.py
"""
import os as _os, sys as _sys
PROJ = _os.environ.get("INDOORGS_PROJECT") or _sys.exit("set INDOORGS_PROJECT to the final_v3 project folder")   # was a lab-PC path
import json, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from indoorgs import plyio

P = Path(PROJ)
BASE = P / "joint10c/out/export_30000.ply"
DONOR = P / "merged/building.ply"
OUT = P / "joint10c_g/building.ply"


def box(n, x0, x1, y0, y1, z0, z1):
    return dict(name=n, x=[x0, x1], y=[y0, y1], z=[z0, z1])


# merge50/graft.py 상자 그대로
BOXES = [box('r4_door_leaf', 21.95, 22.45, 12.95, 13.84, 0.05, 1.78),
         box('r6_streak_ywall0', 30.40, 34.35, 15.55, 16.10, 0.10, 1.85)]
PAPERS = [('y0', 28.111, 28.212, 15.782, 15.835, 0.68, 1.10), ('y1', 26.223, 26.542, 18.186, 18.299, 0.85, 1.17),
          ('y1', 27.851, 27.993, 18.177, 18.206, 0.85, 1.17), ('y1', 29.319, 29.63, 18.165, 18.311, 0.85, 1.17),
          ('y1', 32.109, 32.247, 18.136, 18.158, 0.85, 1.17), ('y1', 33.304, 33.453, 18.114, 18.207, 0.85, 1.17)]
for w, x0, x1, y0, y1, z0, z1 in PAPERS:
    ya, yb = (y0 - .06, y1 + .20) if w == 'y0' else (y0 - .20, y1 + .06)
    BOXES.append(box(f'r6_paper_{w}_{x0:.2f}', x0 - .12, x1 + .12, ya, yb, z0, z1))
SEC = {'r4': 'room4', 'r6': 'room6'}


def load(p):
    H = plyio.read_header(p)
    with open(p, "rb") as f:
        head = f.read(H.data_offset)
    return head, H, np.memmap(p, dtype=H.dtype, mode="r", offset=H.data_offset, shape=(H.count,))


def inbox(xyz, b):
    return ((xyz[:, 0] >= b['x'][0]) & (xyz[:, 0] < b['x'][1]) & (xyz[:, 1] >= b['y'][0]) & (xyz[:, 1] < b['y'][1])
            & (xyz[:, 2] >= b['z'][0]) & (xyz[:, 2] < b['z'][1]))


L = json.load(open(P / "merged/layout.json", encoding="utf-8"))["sections"]
R = json.load(open(P / "sfmjoint/step2/result.json"))["rooms"]
D = {s: np.array(R[s]["M_final"]) @ np.linalg.inv(np.array(L[s]["matrix_4x4"])) for s in set(SEC.values())}

hb, Hb, a = load(BASE)
hd, Hd, d = load(DONOR)
assert Hb.dtype.names == Hd.dtype.names
xa = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
xd = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
drop = np.zeros(len(a), bool)
takes, rep = [], []
for b in BOXES:
    s = SEC[b['name'][:2]]
    sc, Rm, t = plyio.similarity_parts(D[s])
    back = ((xa - t) @ Rm) / sc                       # joint10c 위치 -> 손 배치 좌표
    ma = inbox(back, b)
    md = inbox(xd, b) & ~np.any([inbox(xd, o) for o in BOXES[:BOXES.index(b)]], axis=0) if BOXES.index(b) else inbox(xd, b)
    drop |= ma
    T = np.array(d[md])
    x = np.stack([T["x"], T["y"], T["z"]], 1).astype(np.float64)
    x = sc * x @ Rm.T + t
    T["x"], T["y"], T["z"] = x[:, 0], x[:, 1], x[:, 2]
    q = np.stack([T[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
    qn = plyio.quat_mul(np.broadcast_to(plyio.mat_to_quat(Rm[None])[0], q.shape), q)
    for i in range(4):
        T[f"rot_{i}"] = qn[:, i]
    for i in range(3):
        T[f"scale_{i}"] += np.float32(np.log(sc))
    takes.append(T)
    rep.append(dict(box=b['name'], section=s, base_dropped=int(ma.sum()), donor_taken=int(md.sum())))
keep = np.array(a[~drop])
take = np.concatenate(takes)
for X in (keep, take):
    for nm in X.dtype.names:
        assert np.isfinite(X[nm]).all(), nm
n = len(keep) + len(take)
hdr = hb.decode("ascii")
hdr = hdr.replace("comment Exported from Brush\n",
                  "comment Exported from Brush\ncomment joint10c_g: joint10c + merge41 graft boxes (merge50 boxes moved by SfM D_s)\n")
hdr = re.sub(r"element vertex \d+", f"element vertex {n}", hdr)
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "wb") as f:
    f.write(hdr.encode("ascii")); keep.tofile(f); take.tofile(f)
info = dict(base=str(BASE), donor=str(DONOR), out=str(OUT), boxes=BOXES, per_box=rep,
            dropped_base=int(drop.sum()), taken_donor=int(len(take)), total=n)
(HERE.parent / "graft.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in info.items() if k != "boxes"}, indent=1))
