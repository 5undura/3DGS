"""pipe5 (run4 link, ref room5) -> pipe3 (run3 link, ref corridor12) 좌표: 같은 사진 카메라 중심으로 닮음 변환 맞추고 PLY 옮김."""
import sys, json
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / "src"))   # this repo's src
from indoorgs.colmap.model import read_model
from indoorgs import plyio

a5, a3, ply_in, ply_out, js = sys.argv[1:6]


def centers(p):
    m = read_model(p)
    out = {}
    for im in m.images.values():
        R = im.R if hasattr(im, "R") else None
        if R is None:
            q = np.asarray(im.qvec, float); w, x, y, z = q
            R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                          [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                          [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        out[im.name] = im.center
    return out


c5, c3 = centers(a5), centers(a3)
names = sorted(set(c5) & set(c3))
X = np.array([c5[n] for n in names]); Y = np.array([c3[n] for n in names])
mx, my = X.mean(0), Y.mean(0)
U, S, Vt = np.linalg.svd((Y - my).T @ (X - mx))
D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
R = U @ D @ Vt
s = (S * np.diag(D)).sum() / ((X - mx) ** 2).sum()
t = my - s * R @ mx
M = np.eye(4); M[:3, :3] = s * R; M[:3, 3] = t
res = np.linalg.norm((s * (R @ X.T)).T + t - Y, axis=1)
sec = {}
for n, r in zip(names, res):
    sec.setdefault(n.split("__")[0], []).append(r)
info = {"n": len(names), "scale": float(s), "yaw_deg": float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))),
        "t": t.round(4).tolist(), "resid_cm_med": float(np.median(res) * 100), "resid_cm_p90": float(np.percentile(res, 90) * 100),
        "resid_cm_med_by_section": {k: round(float(np.median(v) * 100), 2) for k, v in sec.items()}, "M": M.tolist()}
print(json.dumps({k: v for k, v in info.items() if k != "M"}, ensure_ascii=False))
json.dump(info, open(js, "w"), indent=1)
if ply_in != "-":
    h = plyio.read_header(ply_in)
    r = plyio.merge_files(ply_out, [(ply_in, M)], comments=h.comments, warn_sh=False)
    print("wrote", r["count"])
