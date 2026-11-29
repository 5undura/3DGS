"""대피도 사진 축척 자동 추정 정확도: 합성 대피도(plan_synth) 4 배치 x 2 그림 x 그림 축척 3 (12·25·40 px/m),
위에서 본 그림(네 점 없이)과 비스듬한 사진(네 점만, 실제 크기 없음) 둘 다. 실제 학생회관 사진은 있으면 값만 출력 (정답 없음).

  python import_eval.py [--real <사진>]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from indoorgs.space import import_image, plan_scale  # noqa: E402
from indoorgs.space.plan_synth import LAYOUTS, photograph, render  # noqa: E402

REAL_CORNERS = [[615, 506], [1490, 516], [1521, 1039], [588, 1060]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=HERE / "import_results.json")
    a = ap.parse_args()
    rows = []
    for lay in LAYOUTS:
        for style in ("thin", "thick"):
            for ppm in (12, 25, 40):
                p = render(lay, style, ppm=ppm, seed=0)
                c = p.corners.astype(int)
                flat = p.image[c[0][1]:c[2][1], c[0][0]:c[2][0]]
                t = time.time()
                est, rec = plan_scale.estimate_ppm(flat)
                rows.append({"layout": lay, "style": style, "ppm": ppm, "mode": "flat", "err": est / ppm - 1,
                             "rel_sigma": rec["rel_sigma"], "basis": rec["basis"], "n_doors": rec["n_doors"],
                             "s": time.time() - t})
                if ppm == 25:
                    ph, cc = photograph(p, seed=0)
                    t = time.time()
                    res = import_image(ph, corners=cc)
                    w, h = res.model.source["size_m"]
                    sc = res.model.source["scale"]
                    rows.append({"layout": lay, "style": style, "ppm": ppm, "mode": "photo",
                                 "err": p.size_m[0] / w - 1,      # 추정 px/m 오차 = 실제 가로 / 추정 가로 - 1
                                 "aspect_err": (w / h) / (p.size_m[0] / p.size_m[1]) - 1, "aspect": sc.get("aspect"),
                                 "rel_sigma": sc["rel_sigma"], "basis": sc["basis"], "n_doors": sc["n_doors"],
                                 "n_rooms": sum(1 for x in res.extra["items"] if x["kind"] == "room"),
                                 "n_rooms_true": sum(1 for it in p.layout.items if it.kind == "room"),
                                 "s": time.time() - t})
                print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    for mode in ("flat", "photo"):
        e = np.array([r["err"] for r in rows if r["mode"] == mode])
        print(f"{mode}: n {len(e)}, |오차| 중앙 {np.median(np.abs(e)) * 100:.1f}%, 최대 {np.abs(e).max() * 100:.1f}%, "
              f"평균 {e.mean() * 100:+.1f}%, ±25% 안 {np.mean(np.abs(e) <= 0.25) * 100:.0f}%")
    out = {"rows": rows}
    if a.real and a.real.exists():
        res = import_image(a.real, corners=REAL_CORNERS)
        src = res.model.source
        out["real"] = {"size_m": src["size_m"], "px_per_m": src["px_per_m"], "scale": src["scale"],
                       "n_rooms": sum(1 for x in res.extra["items"] if x["kind"] == "room"), "n_doors": len(res.model.doors)}
        print("real:", json.dumps(out["real"], ensure_ascii=False))
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
