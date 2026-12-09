"""공유벽 진단 (merge12: 방 안에서 복도 벽 비침, room5 청록 안개, room6 칠판 회색 덩어리).

merged/parts/<구간>.ply (split 뒤 남은 것, 건물 좌표) 를 위에서 내려다본 격자로 셈.
방마다:
  - 바닥 발자국 F = 방 자신의 불투명 바닥 스플랫 칸 (닫기 연산으로 구멍 메움)
  - 안쪽 (F 를 inner_m 깎은 곳): 높이 z_lo..z_hi 의 다른 구간 스플랫 수 (불투명 / 반투명=안개)
  - 벽 띠: 발자국 경계 칸마다 ring_m 안에 불투명 벽(z_lo..z_hi)이 누구 것인지
    방 벽 있음 / 복도만 (= 방 쪽 벽면을 복도가 가져감, 방 안에서 복도 벽 비침 후보) / 다른 방만 / 없음 (문 또는 구멍)
그림: <out>/<방>.png  (왼쪽: 중간 높이 단면 구간별 색, 오른쪽: 벽 띠 주인)
     색: 방=파랑, 복도=주황, 다른 방=초록, 빈칸=빨강(벽 띠만)
요약: <out>/shared_wall_diag.json

학습 없음, CPU. 예: python shared_wall_diag.py --merged C:/3DGS/final_v3/merged --rooms room3,room4,room5,room6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from indoorgs import plyio  # noqa: E402

COL = {"room": (220, 120, 40), "corr": (40, 150, 255), "other": (60, 200, 60), "empty": (40, 40, 230),
       "dropped": (230, 60, 230)}  # BGR


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def load(path: Path):
    f = plyio.read_fields(path, ["x", "y", "z", "opacity"])
    return np.stack([f["x"], f["y"], f["z"]], 1), sig(f["opacity"])


def grid_index(P, x0, y0, cell, W, H):
    ix = np.floor((P[:, 0] - x0) / cell).astype(int)
    iy = np.floor((P[:, 1] - y0) / cell).astype(int)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    return ix, iy, ok


def counts(P, sel, x0, y0, cell, W, H):
    ix, iy, ok = grid_index(P, x0, y0, cell, W, H)
    m = ok & sel
    g = np.zeros((H, W), np.int32)
    np.add.at(g, (iy[m], ix[m]), 1)
    return g


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", required=True, type=Path, help="merged 폴더 (parts/<구간>.ply 가 있는 곳)")
    ap.add_argument("--rooms", default="room3,room4,room5,room6")
    ap.add_argument("--corridor", default="corridor12")
    ap.add_argument("--out", type=Path, default=None, help="기본 <merged>/diag_shared_wall")
    ap.add_argument("--cell", type=float, default=0.05)
    ap.add_argument("--floor-z", type=float, default=0.12, help="|z| 이하 = 바닥")
    ap.add_argument("--z-lo", type=float, default=0.3)
    ap.add_argument("--z-hi", type=float, default=2.0)
    ap.add_argument("--solid", type=float, default=0.5, help="불투명 기준 (sigmoid opacity)")
    ap.add_argument("--fog", type=float, default=0.05, help="안개 하한 (fog..solid = 반투명)")
    ap.add_argument("--inner-m", type=float, default=0.3)
    ap.add_argument("--ring-m", type=float, default=0.25, help="경계 칸에서 이 거리 안의 높은 벽을 봄")
    ap.add_argument("--tall-frac", type=float, default=0.6, help="높은 벽 = 0.2 m 층 중 이 비율 이상 채움 (책상 등 낮은 가구 제외)")
    ap.add_argument("--project", type=Path, default=None,
                    help="프로젝트 폴더: 주면 split 전 구간 PLY 도 봐서 '벽 없음' 을 split 이 지움 / 원래 없음 으로 나눔")
    ap.add_argument("--margin", type=float, default=1.5, help="그림 범위 = 발자국 + margin")
    a = ap.parse_args()
    import cv2
    from scipy import ndimage

    parts = a.merged / "parts"
    out = a.out or (a.merged / "diag_shared_wall")
    out.mkdir(parents=True, exist_ok=True)
    secs = sorted(p.stem for p in parts.glob("*.ply"))
    print("sections:", secs)
    data = {s: load(parts / f"{s}.ply") for s in secs}
    rooms = [r for r in a.rooms.split(",") if r in data]
    pre = {}                       # split 전 방 PLY (건물 좌표; merged/layout.json 행렬)
    if a.project is not None:
        from indoorgs.project import Project
        from indoorgs.colmap import joint
        from indoorgs.stages.merge import section_ply
        pr = Project(a.project)
        mats = joint.read_layout_matrices(a.merged / "layout.json")
        for sec, paths in pr.sections():
            if sec.name in rooms and sec.name in mats:
                src = section_ply(pr, sec, paths)
                Q, oq = load(src)
                sc, R, t = plyio.similarity_parts(mats[sec.name])
                pre[sec.name] = (sc * Q @ R.T + t, oq)
                print(f"{sec.name}: pre-split {src} ({len(Q):,})")
    summary = {}
    for r in rooms:
        P, o = data[r]
        fl = (np.abs(P[:, 2]) <= a.floor_z) & (o >= a.solid)
        if fl.sum() < 100:
            print(f"{r}: floor splats {int(fl.sum())}, skipped")
            continue
        lo, hi = np.percentile(P[fl, :2], 0.5, 0), np.percentile(P[fl, :2], 99.5, 0)
        x0, y0 = lo - a.margin
        W, H = (np.ceil((hi - lo + 2 * a.margin) / a.cell)).astype(int)
        floor = counts(P, fl, x0, y0, a.cell, W, H) > 0
        midr = (P[:, 2] >= a.z_lo) & (P[:, 2] <= a.z_hi) & (o >= a.solid)
        floor |= counts(P, midr, x0, y0, a.cell, W, H) >= 3    # 바닥이 가구에 가려도 방 넓이에 넣음
        k = max(1, int(round(0.25 / a.cell)))
        F = ndimage.binary_fill_holes(ndimage.binary_closing(floor, iterations=k))
        lab, nl = ndimage.label(F)
        if nl > 1:                                   # 가장 큰 덩어리만
            F = lab == (1 + int(np.argmax(ndimage.sum(F, lab, range(1, nl + 1)))))
        ki, kr = max(1, int(round(a.inner_m / a.cell))), max(1, int(round(a.ring_m / a.cell)))
        inner = ndimage.binary_erosion(F, iterations=ki)

        def kind(s):
            return "room" if s == r else ("corr" if s == a.corridor else "other")
        wall = {}          # 종류별 '높은 벽' 칸: z_lo..z_hi 를 0.2 m 층으로 나눠 tall_frac 이상 층에 불투명 스플랫
        nb = max(1, int(round((a.z_hi - a.z_lo) / 0.2)))
        rec = {"inside_solid": {}, "inside_fog": {}, "footprint_m2": float(F.sum() * a.cell ** 2)}
        img_mid = np.zeros((H, W, 3), np.float32)
        for s in secs:
            Q, oq = data[s]
            band = (Q[:, 2] >= a.z_lo) & (Q[:, 2] <= a.z_hi)
            g_sol = counts(Q, band & (oq >= a.solid), x0, y0, a.cell, W, H)
            g_fog = counts(Q, band & (oq >= a.fog) & (oq < a.solid), x0, y0, a.cell, W, H)
            kd = kind(s)
            layers = np.zeros((H, W), np.int32)
            for b in range(nb):
                zb = (Q[:, 2] >= a.z_lo + b * 0.2) & (Q[:, 2] < a.z_lo + (b + 1) * 0.2) & (oq >= a.solid)
                layers += counts(Q, zb, x0, y0, a.cell, W, H) > 0
            wall[kd] = wall.get(kd, 0) + layers
            if s != r:
                rec["inside_solid"][s] = int(g_sol[inner].sum())
                rec["inside_fog"][s] = int(g_fog[inner].sum())
            img_mid += (np.minimum(g_sol, 20) / 20.0)[..., None] * np.array(COL[kd], np.float32)
        # 벽 띠: 발자국 경계 칸마다 ring_m 안에 종류별 불투명 벽이 있나
        edge = F ^ ndimage.binary_erosion(F)
        tall = {kd: wall.get(kd, np.zeros((H, W), np.int32)) >= a.tall_frac * nb for kd in ("room", "corr", "other")}
        near = {kd: ndimage.binary_dilation(tall[kd], iterations=kr)
                for kd in ("room", "corr", "other")}
        ne = int(edge.sum())
        cls = np.zeros((H, W), np.int8)               # 1 방 벽 있음, 2 복도만, 3 다른 방만, 4 아무것도 없음
        cls[edge & near["room"]] = 1
        cls[edge & ~near["room"] & near["corr"]] = 2
        cls[edge & ~near["room"] & ~near["corr"] & near["other"]] = 3
        cls[edge & ~near["room"] & ~near["corr"] & ~near["other"]] = 4
        if r in pre:              # '벽 없음' 칸: split 전 방에는 높은 벽이 있었나
            Q, oq = pre[r]
            layers = np.zeros((H, W), np.int32)
            for b in range(nb):
                zb = (Q[:, 2] >= a.z_lo + b * 0.2) & (Q[:, 2] < a.z_lo + (b + 1) * 0.2) & (oq >= a.solid)
                layers += counts(Q, zb, x0, y0, a.cell, W, H) > 0
            had = ndimage.binary_dilation(layers >= a.tall_frac * nb, iterations=kr)
            cls[(cls == 4) & had] = 5                 # 5 split 이 지움 (원래 방 벽 있었음)
            cls[(cls == 2) & had] = 6                 # 6 방 벽을 지우고 복도 벽만 남김
        rec["edge_cells"] = ne
        rec["edge_share"] = {k: round(float((cls == v).sum() / max(ne, 1)), 3)
                             for k, v in (("room_wall", 1), ("corridor_only", 2), ("other_room_only", 3), ("nothing", 4),
                                         ("nothing_split_dropped", 5), ("corridor_only_split_dropped", 6))}
        summary[r] = rec
        print(r, json.dumps(rec, ensure_ascii=False))
        # 그림
        mid = np.clip(img_mid, 0, 255).astype(np.uint8)
        rimg = np.zeros((H, W, 3), np.uint8)
        rimg[F] = (50, 50, 50)
        for v, kd in ((1, "room"), (2, "corr"), (3, "other"), (4, "empty"), (5, "dropped"), (6, "dropped")):
            m = ndimage.binary_dilation(cls == v, iterations=1)
            rimg[m] = COL[kd]
        mid[edge & (mid.sum(-1) == 0)] = (90, 90, 90)
        timg = np.zeros((H, W, 3), np.uint8)
        timg[F] = (50, 50, 50)
        for kd in ("other", "corr", "room"):
            timg[tall[kd]] = COL[kd]
        sep = np.full((H, 6, 3), 128, np.uint8)
        pane = np.concatenate([mid, sep, timg, sep, rimg], 1)[::-1]   # y 위로
        sc = max(1, int(1400 / max(pane.shape[:2])))
        pane = cv2.resize(pane, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
        cv2.putText(pane, f"{r}  L: z {a.z_lo}-{a.z_hi} solid (blue=room orange=corr green=other)  "
                    f"M: tall walls  R: room edge: blue=room wall orange=corr only red=none (pink=split dropped)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imwrite(str(out / f"{r}.png"), pane)
    (out / "shared_wall_diag.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
