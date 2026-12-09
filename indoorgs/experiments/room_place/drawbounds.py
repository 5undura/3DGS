import sys, json, numpy as np
from PIL import Image, ImageDraw
base, bj, outp = sys.argv[1:4]; x0, x1, y0, y1 = map(float, sys.argv[4:8]); s = int(sys.argv[8]) if len(sys.argv) > 8 else 3
z = np.load(base + ".npz"); a = np.load(base + ".img.npy"); lo = z["lo"]; cell = float(z["cell"]); H = a.shape[0]
i0, i1 = int((x0 - lo[0]) / cell), int((x1 - lo[0]) / cell); r0, r1 = H - int((y1 - lo[1]) / cell), H - int((y0 - lo[1]) / cell)
c = a[r0:r1, i0:i1]; im = Image.fromarray(c).resize((c.shape[1] * s, c.shape[0] * s), Image.NEAREST); d = ImageDraw.Draw(im)
P = lambda x, y: ((x - x0) / cell * s, (y1 - y) / cell * s)
for gx in range(int(np.ceil(x0)), int(x1) + 1):
    u = P(gx, y1)[0]; d.line([(u, 0), (u, 8)], fill=(255, 255, 255)); d.text((u + 2, 8), str(gx), fill=(255, 255, 255))
for gy in range(int(np.ceil(y0)), int(y1) + 1):
    v = P(x0, gy)[1]; d.line([(0, v), (8, v)], fill=(255, 255, 255)); d.text((10, v - 5), str(gy), fill=(255, 255, 255))
col = {"room3": (255, 60, 60), "room4": (60, 255, 60), "room5": (80, 160, 255), "room6": (255, 220, 40)}
for n, r in json.load(open(bj, encoding="utf-8"))["sections"].items():
    if "rect" in r:
        a0, a1, b0, b1 = r["rect"]; pts = [P(a0, b0), P(a1, b0), P(a1, b1), P(a0, b1), P(a0, b0)]
    else:
        pts = [P(*q) for q in r["polygon"]] + [P(*r["polygon"][0])]
    d.line(pts, fill=col.get(n, (255, 0, 255)), width=3); d.text((pts[0][0] + 5, pts[0][1] - 15), n, fill=col.get(n, (255, 0, 255)))
im.save(outp); print(im.size)
