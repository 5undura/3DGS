"""단계 0: 동선 구간 단위 held-out 평가셋 (8장마다 1장은 이웃 프레임과 거의 같아 과대평가 -> 연속 덩어리로 바꿈).

구간마다 영상(c1_, c2_, 방은 하나)별 시간순(프레임 번호) 이미지에서 연속 덩어리 3개를 뗌 (구간의 약 10%).
  - 덩어리 1 = 문 덩어리: 그 구간의 문 중심(merge 로그 doorways + merge_bounds.json)에 가장 가까운 카메라를 가운데로
    (복도는 7개 문 중 복도 카메라에 가장 가까운 문)
  - 덩어리 2, 3 = 남은 시간 축의 1/3, 2/3 지점 (문 덩어리와 겹치지 않게)
카메라 위치는 기준 배치(merged/layout.json = merge16 = merge41) 건물 좌표.
출력: eval_split.json {"sections": {구간: [원래 이미지 이름...]}, "chunks": [...], ...}

  python make_eval_split.py C:/3DGS/final_v3 out.json --bounds C:/3DGS/final_v3/merge_bounds.json
         --log experiments/final_v3/merge34/merge34.log
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
sys.path.insert(0, str(HERE.parents[2] / "merge_diag"))
from indoorgs import plyio  # noqa: E402
from indoorgs.colmap.model import read_model  # noqa: E402


def doors_xy(bounds: Path, log: Path) -> list[dict]:
    from door_floaters import read_doors
    from indoorgs.stages.merge import read_bounds
    rects = read_bounds(bounds)["rects"]
    out = []
    for d in read_doors(log):
        x0, x1, y0, y1 = rects[d["room"]]
        b = {"x0": x0, "x1": x1, "y0": y0, "y1": y1}[d["side"]]
        xy = (b, d["s"]) if d["side"] in ("x0", "x1") else (d["s"], b)
        out.append({"room": d["room"], "side": d["side"], "xy": [float(xy[0]), float(xy[1])]})
    return out


def frame_no(name: str) -> int:
    m = re.search(r"f_(\d+)_", name)
    return int(m.group(1)) if m else 0


def video_of(name: str) -> str:
    m = re.match(r"(.*?)f_\d+_", name)
    return m.group(1) if m else ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--bounds", type=Path)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--doors-json", type=Path, help="문 목록 대신 접점 목록 (sfm_link_v4 contacts.json: a, b, xy) — 4차처럼 문 기록이 없을 때")
    ap.add_argument("--frac", type=float, default=0.10)
    ap.add_argument("--chunks", type=int, default=3)
    a = ap.parse_args()
    L = json.load(open(a.root / "merged/layout.json", encoding="utf-8"))["sections"]
    if a.doors_json:
        D = [{"room": c[k], "side": "contact", "xy": c["xy"]}
             for c in json.loads(a.doors_json.read_text(encoding="utf-8")) for k in ("a", "b")]
    else:
        D = doors_xy(a.bounds, a.log)
    res = {"sections": {}, "chunks": [], "doors": D, "layout": str(a.root / "merged/layout.json"),
           "frac": a.frac, "note": "연속 덩어리 held-out. 이 사진들은 이후 모든 학습에서 뺌"}
    for sec in L:
        m = read_model(a.root / "sections" / sec / "data_clean" / "sparse" / "0")
        sc, R, t = plyio.similarity_parts(np.array(L[sec]["matrix_4x4"], float))
        rows = []
        for im in m.images.values():
            Rc = im.R @ R.T
            tc = sc * im.t - Rc @ t
            C = -Rc.T @ tc
            rows.append((video_of(im.name), frame_no(im.name), im.name, C))
        rows.sort(key=lambda r: (r[0], r[1]))
        names = [r[2] for r in rows]
        vids = [r[0] for r in rows]
        C = np.array([r[3] for r in rows])
        n = len(rows)
        clen = max(5, int(round(a.frac * n / a.chunks)))
        mydoors = [d for d in D if d["room"] == sec] or D
        dd = np.min([np.hypot(C[:, 0] - d["xy"][0], C[:, 1] - d["xy"][1]) for d in mydoors], axis=0)
        taken = np.zeros(n, bool)

        def take(center, kind):
            # 같은 영상 안에서만 연속 (영상 경계에서 자름)
            v = vids[center]
            lo = max(0, center - clen // 2)
            while lo > 0 and vids[lo] != v:
                lo += 1
            hi = min(n, lo + clen)
            while hi > lo and vids[hi - 1] != v:
                hi -= 1
            lo = max(0, hi - clen) if vids[max(0, hi - clen)] == v else lo
            idx = np.arange(lo, hi)
            if taken[max(0, lo - clen):min(n, hi + clen)].any():
                return False
            taken[idx] = True
            res["chunks"].append({"section": sec, "kind": kind, "video": v, "first": names[lo], "last": names[hi - 1],
                                  "images": int(len(idx)), "door_dist_min_m": round(float(dd[idx].min()), 2)})
            return True

        take(int(np.argmin(dd)), "door")
        for q in np.linspace(0, 1, a.chunks + 1)[1:-1]:
            c0 = int(q * (n - 1))
            for off in range(0, n):          # 가장 가까운 빈 자리
                ok = False
                for c in (c0 + off, c0 - off):
                    if 0 <= c < n and take(c, "path"):
                        ok = True
                        break
                if ok:
                    break
        res["sections"][sec] = [names[i] for i in np.where(taken)[0]]
        print(f"{sec}: {int(taken.sum())}/{n} held out ({100 * taken.mean():.1f}%), chunk {clen}")
    res["total"] = sum(len(v) for v in res["sections"].values())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for c in res["chunks"]:
        print(c)
    print("total", res["total"], "->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
