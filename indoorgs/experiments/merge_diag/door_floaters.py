"""문 입구 떠다니는 스플랫 진단 (merge34 이후, 학습 없음, CPU).

문 = merge 로그의 'bounds finetune doorways: room3 y0 at 16.16, ...' (카메라 경로가 방 경계를 지난 곳).
문마다 문 구멍 상자 (경계를 따라 s±open_half, 경계에서 앞뒤 ±depth, 높이 z_lo..z_hi) 안을 셈:
  - 구간별 (복도/방) × 경계의 어느 쪽 (방 안 / 복도 쪽) × 불투명도 (안개 <solid, 불투명 >=solid)
  - 외톨이: 모든 스플랫 중 k 번째 이웃이 iso_m 보다 먼 것 (떠다니는 조각 후보)
  - 큰 덩어리: 가장 긴 축 > big_m
  - 카메라 길: 카메라 중심(문 지난 영상들) 에서 cam_m 안 = 사람이 걸어간 빈 공기, 여기 있으면 확실한 부유물
그림: <out>/<문>.png  왼쪽 정면(경계를 따라 u, 높이 z), 오른쪽 위에서(u, 경계 앞뒤 v). 색 = 구간, 밝기 = 불투명도.
     노란 선 = 문 구멍 상자, 흰 점 = 카메라 길
요약: <out>/door_floaters.json

예: python door_floaters.py --merged C:/3DGS/final_v3/merged --project C:/3DGS/final_v3 --bounds C:/3DGS/final_v3/merge_bounds.json --log experiments/final_v3/merge34/merge34.log
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from indoorgs import plyio  # noqa: E402

PAL = [(40, 150, 255), (220, 120, 40), (60, 200, 60), (200, 60, 200), (60, 220, 220), (180, 180, 180)]  # BGR


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def read_doors(log: Path) -> list[dict]:
    b = log.read_bytes()
    t = b.decode("utf-16") if b[:2] in (b"\xff\xfe", b"\xfe\xff") else b.decode("utf-8-sig", "replace")
    m = re.findall(r"doorways: (.*)", t)
    if not m:
        raise SystemExit(f"{log}: no 'doorways:' line")
    out = []
    for room, side, s in re.findall(r"(\w+) (x0|x1|y0|y1) at (-?[\d.]+)", m[-1]):
        out.append({"room": room, "side": side, "s": float(s)})
    return out


def load_section(path: Path):
    f = plyio.read_fields(path, ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2"])
    P = np.stack([f["x"], f["y"], f["z"]], 1)
    big = np.exp(np.max(np.stack([f["scale_0"], f["scale_1"], f["scale_2"]], 1), 1))
    return P, sig(f["opacity"]), big


def cameras(project: Path, layout: Path, secs: list[str]) -> np.ndarray:
    from indoorgs.colmap import joint, model as cm
    mats = joint.read_layout_matrices(layout)
    C = []
    for s in secs:
        root = next((project / "sections" / s / d for d in ("data_clean", "data")
                     if (project / "sections" / s / d / "sparse" / "0").exists()), None)
        if root is None or s not in mats:
            continue
        m = cm.read_model(cm.find_model(root / "sparse" / "0")[0])
        sc, R, t = plyio.similarity_parts(mats[s])
        for im in m.images.values():
            C.append(sc * R @ (-cm.qvec2rot(im.q).T @ im.t) + t)
    return np.array(C).reshape(-1, 3)


def zoom_panels(near, secs, color, d, b, ax, inward, faces, rect, a, path, px=0.005, U=0.8, V=0.45):
    """문 근처 확대 위에서 보기 두 장: 벽 높이(z 0.3~1.9) / 바닥(|z|<0.06). 색 = 구간, 밝기 = 불투명도.
    노란 세로선 = 문 구멍 반폭, 회색 가로선 = 경계, 하늘색 = 방 벽면(room_face), 분홍 = 이웃 벽면(other_face),
    흰 선 = 방 사각형의 다른 변(문 옆 모서리)."""
    import cv2
    W, H = int(2 * U / px), int(2 * V / px)
    imgs = []
    for zl, zh, title in ((0.3, 1.9, "wall z0.3-1.9"), (-0.06, 0.06, "floor |z|<0.06")):
        img = np.zeros((H, W, 3), np.float32)
        for s in secs:
            P, o, _, u, v = near[s]
            m = (P[:, 2] > zl) & (P[:, 2] < zh) & (np.abs(u) < U) & (np.abs(v) < V)
            iu = ((u[m] + U) / px).astype(int)
            iv = ((v[m] + V) / px).astype(int)
            acc = np.zeros((H, W), np.float32)
            np.add.at(acc, (np.clip(iv, 0, H - 1), np.clip(iu, 0, W - 1)), o[m])
            img += np.minimum(acc, 1.0)[..., None] * np.array(color[s], np.float32)
        im = np.clip(img, 0, 255).astype(np.uint8)

        def hline(vv, col):
            y = int((vv + V) / px)
            if 0 <= y < H:
                cv2.line(im, (0, y), (W - 1, y), col, 1)

        def vline(uu, col):
            x = int((uu + U) / px)
            if 0 <= x < W:
                cv2.line(im, (x, 0), (x, H - 1), col, 1)
        hline(0.0, (128, 128, 128))
        f = faces.get(d["side"], {})
        if "room_face" in f:
            hline((f["room_face"] - b) * inward, (255, 200, 0))
        if "other_face" in f:
            hline((f["other_face"] - b) * inward, (200, 80, 255))
        vline(-a.open_half, (0, 230, 255))
        vline(a.open_half, (0, 230, 255))
        x0, x1, y0, y1 = rect
        for e in ((x0, x1) if ax == 1 else (y0, y1)):
            vline(e - d["s"], (255, 255, 255))
        im = im[::-1]
        im = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.putText(im, title + "  (up = into room)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        imgs.append(im)
    pane = np.concatenate([imgs[0], np.full((imgs[0].shape[0], 6, 3), 128, np.uint8), imgs[1]], 1)
    cv2.imwrite(str(path), pane)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", required=True, type=Path, help="merged 폴더 (parts/<구간>.ply, layout.json)")
    ap.add_argument("--bounds", required=True, type=Path, help="merge_bounds.json")
    ap.add_argument("--log", required=True, type=Path, help="doorways 줄이 있는 merge 로그")
    ap.add_argument("--project", type=Path, default=None, help="주면 카메라 길도 봄")
    ap.add_argument("--hub", default="corridor12")
    ap.add_argument("--out", type=Path, default=None, help="기본 <merged>/diag_doors")
    ap.add_argument("--open-half", type=float, default=0.38, help="문 구멍 반폭 (문설주 빼고)")
    ap.add_argument("--depth", type=float, default=0.6, help="경계 앞뒤로 볼 거리")
    ap.add_argument("--z-lo", type=float, default=0.12)
    ap.add_argument("--z-hi", type=float, default=1.95)
    ap.add_argument("--solid", type=float, default=0.5)
    ap.add_argument("--iso-k", type=int, default=8)
    ap.add_argument("--iso-m", type=float, default=0.04)
    ap.add_argument("--big-m", type=float, default=0.10)
    ap.add_argument("--cam-m", type=float, default=0.3)
    ap.add_argument("--px", type=float, default=0.01, help="그림 칸 (m)")
    a = ap.parse_args()
    import cv2
    from scipy.spatial import cKDTree
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from indoorgs.stages.merge import read_bounds

    out = a.out or (a.merged / "diag_doors")
    out.mkdir(parents=True, exist_ok=True)
    bounds = read_bounds(a.bounds)
    raw = json.loads(a.bounds.read_text(encoding="utf-8"))
    faces = {n: v.get("faces", {}) for n, v in (raw.get("sections") or {}).items()}
    rects_all = bounds["rects"]
    doors = read_doors(a.log)
    print(f"{len(doors)} doors:", ", ".join(f"{d['room']} {d['side']} {d['s']:.2f}" for d in doors))
    secs = sorted(p.stem for p in (a.merged / "parts").glob("*.ply"))
    data = {s: load_section(a.merged / "parts" / f"{s}.ply") for s in secs}
    color = {s: PAL[i % len(PAL)] for i, s in enumerate(secs)}
    C = cameras(a.project, a.merged / "layout.json", secs) if a.project else np.zeros((0, 3))
    ctree = cKDTree(C) if len(C) else None
    summary = []
    for d in doors:
        x0, x1, y0, y1 = bounds["rects"][d["room"]]
        ax = 0 if d["side"] in ("x0", "x1") else 1
        oth = 1 - ax
        b = {"x0": x0, "x1": x1, "y0": y0, "y1": y1}[d["side"]]
        inward = 1.0 if d["side"] in ("x0", "y0") else -1.0      # +v = 방 안쪽
        name = f"{d['room']}_{d['side']}_{d['s']:.2f}"
        W = 1.2                                                    # 그림 반폭 (u)
        rec = {"door": name, "sections": {}}
        # 근처 스플랫 모으기 (외톨이 판정은 모든 구간 합쳐서)
        near = {}
        for s in secs:
            P, o, big = data[s]
            u = P[:, oth] - d["s"]
            v = (P[:, ax] - b) * inward
            m = (np.abs(u) < W + 0.2) & (np.abs(v) < a.depth + 0.6) & (P[:, 2] > -0.2) & (P[:, 2] < 2.6)
            near[s] = (P[m], o[m], big[m], u[m], v[m])
        allP = np.concatenate([near[s][0] for s in secs])
        tree = cKDTree(allP) if len(allP) > a.iso_k else None
        hw = int(2 * W / a.px)
        hz = int(2.6 / a.px)
        hv = int(2 * (a.depth + 0.6) / a.px)
        front = np.zeros((hz, hw, 3), np.float32)
        top = np.zeros((hv, hw, 3), np.float32)
        for s in secs:
            P, o, big, u, v = near[s]
            box = (np.abs(u) < a.open_half) & (np.abs(v) < a.depth) & (P[:, 2] > a.z_lo) & (P[:, 2] < a.z_hi)
            iso = np.zeros(len(P), bool)
            if tree is not None and box.any():
                dk = tree.query(P[box], k=a.iso_k + 1)[0][:, -1]
                iso[np.flatnonzero(box)] = dk > a.iso_m
            oncam = np.zeros(len(P), bool)
            if ctree is not None and box.any():
                oncam[np.flatnonzero(box)] = ctree.query(P[box])[0] < a.cam_m
            r = {}
            for side_name, sm in (("room_side", v > 0), ("hub_side", v <= 0)):
                bb = box & sm
                r[side_name] = {"n": int(bb.sum()), "fog": int((bb & (o < a.solid)).sum()),
                                "solid": int((bb & (o >= a.solid)).sum()), "isolated": int((bb & iso).sum()),
                                "big": int((bb & (big > a.big_m)).sum()), "on_camera_path": int((bb & oncam).sum())}
            rec["sections"][s] = r
            # 그림: 밝기 = 불투명도 누적
            for img, (cu, cv_) in ((front, (u, P[:, 2])), (top, (u, v))):
                iu = ((cu + W) / a.px).astype(int)
                if img is front:
                    iv = ((cv_ + 0.0) / a.px).astype(int)
                else:
                    iv = ((cv_ + a.depth + 0.6) / a.px).astype(int)
                ok = (iu >= 0) & (iu < img.shape[1]) & (iv >= 0) & (iv < img.shape[0])
                if img is front:
                    ok &= np.abs(v) < a.depth                          # 정면은 문 앞뒤 depth 만
                acc = np.zeros(img.shape[:2], np.float32)
                np.add.at(acc, (iv[ok], iu[ok]), o[ok])
                img += np.minimum(acc, 1.0)[..., None] * np.array(color[s], np.float32)
        summary.append(rec)
        print(name, json.dumps(rec["sections"], ensure_ascii=False))
        # 상자·카메라 길 표시
        f8 = np.clip(front, 0, 255).astype(np.uint8)
        t8 = np.clip(top, 0, 255).astype(np.uint8)
        ul, ur = int((W - a.open_half) / a.px), int((W + a.open_half) / a.px)
        cv2.rectangle(f8, (ul, int(a.z_lo / a.px)), (ur, int(a.z_hi / a.px)), (0, 230, 255), 1)
        vb0, vb1 = int(0.6 / a.px), int((2 * a.depth + 0.6) / a.px)
        cv2.rectangle(t8, (ul, vb0), (ur, vb1), (0, 230, 255), 1)
        vb = int((a.depth + 0.6) / a.px)
        cv2.line(t8, (0, vb), (hw - 1, vb), (120, 120, 120), 1)          # 경계선
        if len(C):
            cu = C[:, oth] - d["s"]
            cvv = (C[:, ax] - b) * inward
            m = (np.abs(cu) < W) & (np.abs(cvv) < a.depth + 0.6)
            for x_, y_ in zip(((cu[m] + W) / a.px).astype(int), ((cvv[m] + a.depth + 0.6) / a.px).astype(int)):
                cv2.circle(t8, (x_, y_), 2, (255, 255, 255), -1)
        f8, t8 = f8[::-1], t8[::-1]                                     # 위 = 높음 / 방 안쪽
        pane = np.concatenate([f8, np.full((hz, 6, 3), 128, np.uint8),
                               np.concatenate([t8, np.zeros((hz - hv, hw, 3), np.uint8)], 0)
                               if hz >= hv else t8[:hz]], 1)
        y = 18
        for s in secs:
            cv2.putText(pane, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color[s], 1)
            y += 16
        cv2.putText(pane, f"{name}  L: front (u, z)  R: top (u, v; up = into room)", (8, hz - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imwrite(str(out / f"{name}.png"), pane)
        zoom_panels(near, secs, color, d, b, ax, inward, faces.get(d["room"], {}), rects_all[d["room"]], a,
                    out / f"{name}_zoom.png")
    (out / "door_floaters.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
