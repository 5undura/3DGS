"""Brush --eval-save-to-disk 렌더 (eval_<iter>/<구간>__<이름>.png) 와 원본 사진 (data/images) 의 구간별 PSNR.
예: python eval_psnr.py C:/3DGS/final_v3/joint/ev_j1/out/eval_30001 C:/3DGS/final_v3/joint/data/images"""
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image
ev, gt = Path(sys.argv[1]), Path(sys.argv[2])
acc = {}
for p in sorted(ev.glob("*.png")):
    sec = p.name.split("__")[0]
    g = next((gt / (p.stem + e) for e in (".jpg", ".png", ".JPG") if (gt / (p.stem + e)).exists()), None)
    if g is None:
        continue
    r = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255
    t = np.asarray(Image.open(g).convert("RGB").resize((r.shape[1], r.shape[0]), Image.BILINEAR), np.float32) / 255
    mse = float(((r - t) ** 2).mean())
    acc.setdefault(sec, []).append(10 * np.log10(1 / max(mse, 1e-10)))
out = {s: [round(float(np.mean(v)), 2), len(v)] for s, v in acc.items()}
out["all"] = [round(float(np.mean([x for v in acc.values() for x in v])), 2), sum(len(v) for v in acc.values())]
print(json.dumps(out))
