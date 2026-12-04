"""12-04 이음부 사진 맞춤 검증 (합성 두 구간, 실제 COLMAP = pycolmap 4.2.1 shim). RESULTS_seam_image.md 의 숫자를 만듦.

  python experiments/real_fixes/seam_image_eval.py --venv <pycolmap venv> --work <임시 폴더> [--only align|blend]

장면: merge_fixes_eval.py 와 같은 ㄱ자 (A x 0~20 y 0~2, 이음부 x 20~22 y 0~2, B x 20~22 y 2~12, 천장 2.6 m).
벽·바닥·천장에 무늬 (synth_corridor/scene.py 의 포스터·문·벽 바탕 + 바닥 타일·천장 판), numpy 광선 추적 640x360, 수평 시야 80도.
카메라: A 는 x 13 -> 21 (+x 를 보며 좌우 ±25도 흔들림) -> 이음부에서 돌아섬(+y 쪽을 거침) -> x 13 (-x).
        B 는 이음부에서 -x 를 보다 +y 로 돌아 y 1 -> 9 -> 돌아서 y 9 -> 1 (-y) -> 다시 -x 쪽으로. 20 cm 마다, 높이 1.4 m.
구간 모델: A = 정답 자세 + 잡음 (위치 σ 5 mm, 회전 σ 0.05도). B = 정답을 B 자기 좌표(축척 0.85, 수평 37도, 기울기 2도, 이동)로
          옮긴 것 + 같은 잡음. 시작 배치 M_A = 단위, M_B = D · E_B^-1 (D = 도면 거칠기 흉내: 축척·수평 회전·이동).
이음부 오차 = 이음부 네모 + 2 m 안 실제 면 점을 B 최종 배치로 옮긴 거리 (A 기준, 중앙·95%).
  벽 선 = merge 기본(12-03 한도: 수평 회전 2도, 이동 0.5 m) 바닥 수평 -> 벽 방향 -> 이음부 벽 이동 -> 문 ICP(수평만),
         merge_fixes_eval 의 스플랫 모형(본 면, 거리 따라 흐림, 반투명 두 겹)에 D 를 곱해 돌림.
  사진 = colmap/seam_register.align_pair (실제 feature_extractor·matches_importer·point_triangulator·image_registrator).
blend: 정답 배치에서 B 에 남은 어긋남 r 을 주고 이음부 처리 (나누기 그대로 / 겹침 띠 불투명도 교차 / 겹침 띠 둘 다 남김) 비교.
"""
from __future__ import annotations

import argparse
import json
import math
import stat
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synth_corridor"))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import merge_fixes_eval as mfe  # noqa: E402
import scene as sc  # noqa: E402
from indoorgs import config, plyio, seams  # noqa: E402
from indoorgs.colmap import model as cm, seam_register as sr  # noqa: E402
from indoorgs.fillcore import align  # noqa: E402
from indoorgs.stages.merge import door_points, refine_at_doors  # noqa: E402

H = mfe.H
PPM = 160
IMG_W, IMG_H = 640, 360
FX = IMG_W / 2 / math.tan(math.radians(40))
OUT = HERE / "out"


# ---------------------------------------------------------------- 장면
def wall_tex(i, L, rng):
    base = sc._wall_base(rng, L, H)
    base = cv2.resize(base, (int(L * PPM), int(H * PPM)))
    x = 0.4 + rng.uniform(0, 0.6)
    k = 0
    while x < L - 0.8:
        if rng.random() < 0.25 and x < L - 1.2:
            d = cv2.resize(sc._door(1000 * i + k), (int(0.95 * PPM), int(2.1 * PPM)))
            _paste(base, d, x, 0.0)
            x += 0.95 + rng.uniform(0.6, 1.4)
        else:
            w, h = rng.uniform(0.4, 0.8), rng.uniform(0.5, 0.9)
            p = cv2.resize(sc._poster(1000 * i + k, w, h), (int(w * PPM), int(h * PPM)))
            _paste(base, p, x, rng.uniform(0.9, 1.5))
            x += w + rng.uniform(0.4, 1.2)
        k += 1
    return base


def _paste(canvas, img, x_m, z_m):
    h, w = img.shape[:2]
    x0, y1 = int(x_m * PPM), canvas.shape[0] - int(z_m * PPM)
    canvas[max(0, y1 - h):y1, x0:x0 + w] = img[max(0, h - y1):, :canvas.shape[1] - x0]


def floor_tex(w_m, h_m, rng, ceiling=False):
    h, w = int(h_m * PPM), int(w_m * PPM)
    img = np.ones((h, w, 3), np.float32) * (np.array([0.8, 0.8, 0.78]) if ceiling else np.array([0.55, 0.52, 0.48]))
    img *= (1 + sc._lowfreq(rng, h, w, 40, 0.05) + sc._lowfreq(rng, h, w, 3, 0.04))[..., None]
    step = int((0.6 if ceiling else 0.3) * PPM)
    img[::step] *= 0.6
    img[:, ::step] *= 0.6
    for _ in range(int(w_m * h_m * (1.5 if ceiling else 4))):            # 얼룩·조명
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        col = tuple(float(v) for v in (rng.uniform(0.9, 1.0, 3) if ceiling else rng.uniform(0.2, 0.7, 3)))
        cv2.circle(img, c, int(rng.integers(3, 18)), col, -1)
    return np.clip(img, 0, 1)


def build_scene(seed=0):
    rng = np.random.default_rng(seed)
    quads = []
    for i, (a, b, n) in enumerate(mfe.WALLS):
        a, b, n = np.array(a, float), np.array(b, float), np.array(n, float)
        L = float(np.linalg.norm(b - a))
        quads.append({"kind": "wall", "a": np.r_[a, 0.0], "u": np.r_[(b - a) / L, 0.0], "L": L, "n": np.r_[n, 0.0],
                      "tex": wall_tex(i, L, rng)})
    for z, nz, ceil in ((0.0, 1.0, False), (H, -1.0, True)):
        for x0, x1, y0, y1 in ((0, 22, 0, 2), (20, 22, 2, 12)):
            quads.append({"kind": "flat", "z": z, "n": np.array([0, 0, nz]), "box": (x0, x1, y0, y1),
                          "tex": floor_tex(x1 - x0, y1 - y0, rng, ceil)})
    return quads


def render(quads, Rwc, C, rng):
    u, v = np.meshgrid(np.arange(IMG_W) + 0.5, np.arange(IMG_H) + 0.5)
    d = np.stack([(u - IMG_W / 2) / FX, (v - IMG_H / 2) / FX, np.ones_like(u)], -1).reshape(-1, 3) @ Rwc.T
    best = np.full(len(d), np.inf)
    col = np.zeros((len(d), 3), np.float32)
    for q in quads:
        n = q["n"]
        den = d @ n
        p0 = q["a"] if q["kind"] == "wall" else np.array([0, 0, q["z"]])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (p0 - C) @ n / den
        ok = (den < -1e-9) & (t > 0) & (t < best)
        P = C + d[ok] * t[ok, None]
        tex = q["tex"]
        if q["kind"] == "wall":
            s = (P - q["a"]) @ q["u"]
            inb = (s >= 0) & (s <= q["L"]) & (P[:, 2] >= 0) & (P[:, 2] <= H)
            uu, vv = s * PPM, (H - P[:, 2]) * PPM
        else:
            x0, x1, y0, y1 = q["box"]
            inb = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
            uu, vv = (P[:, 0] - x0) * PPM, (P[:, 1] - y0) * PPM
        idx = np.flatnonzero(ok)[inb]
        best[idx] = t[idx]
        col[idx] = sc._bilinear(tex, uu[inb], vv[inb])
    shade = 0.9 - 0.01 * np.minimum(best, 15)
    img = (col * shade[:, None]).reshape(IMG_H, IMG_W, 3)
    img = img + rng.normal(0, 1.5 / 255, img.shape)
    return np.clip(img * 255, 0, 255).astype(np.uint8)[..., ::-1].copy()


def trajectories(step=0.2):
    """(구간, 이름, R_wc, C). yaw 0 = +x."""
    out = {"A": [], "B": []}

    def add(sec, x, y, yaw, k):
        ph = 0.7 * k
        yaw2 = yaw + math.radians(25) * math.sin(ph * 0.6) if not sec.endswith("t") else yaw
        pitch = math.radians(6) * math.sin(ph * 0.9)
        C = np.array([x, y + 0.15 * math.sin(ph * 0.4), 1.4 + 0.03 * math.sin(ph * 1.7)])
        out[sec[0]].append((f"{sec[0].lower()}_{len(out[sec[0]]) + 1:05d}.jpg", sc.rot_from_ypr(yaw2, pitch, 0.0), C))
    k = 0
    for x in np.arange(13, 21.001, step):
        add("A", x, 1.0, 0.0, k); k += 1
    for yaw in np.linspace(0, math.pi, 9)[1:-1]:
        add("At", 21.0, 1.0, yaw, k); k += 1
    for x in np.arange(21, 12.999, -step):
        add("A", x, 1.0, math.pi, k); k += 1
    for yaw in np.linspace(math.pi, math.pi / 2, 6)[:-1]:
        add("Bt", 21.0, 1.0, yaw, k); k += 1
    for y in np.arange(1, 9.001, step):
        add("B", 21.0, y, math.pi / 2, k); k += 1
    for yaw in np.linspace(math.pi / 2, 1.5 * math.pi, 9)[1:-1]:
        add("Bt", 21.0, 9.0, yaw, k); k += 1
    for y in np.arange(9, 0.999, -step):
        add("B", 21.0, y, 1.5 * math.pi, k); k += 1
    for yaw in np.linspace(1.5 * math.pi, math.pi, 6)[1:]:
        add("Bt", 21.0, 1.0, yaw, k); k += 1
    return out


def sim3(s=1.0, yaw=0.0, tilt=0.0, t=(0, 0, 0), pivot=(0, 0, 0)):
    a, b = math.radians(yaw), math.radians(tilt)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    M = np.eye(4)
    M[:3, :3] = s * Rz @ Rx
    p = np.asarray(pivot, float)
    M[:3, 3] = p - M[:3, :3] @ p + np.asarray(t, float)
    return M


E_B = sim3(0.85, 37.0, 2.0, (4.0, -7.0, 1.3))           # B 자기 모델 좌표 (정답 -> B 모델)


def write_section(folder: Path, cams, M, rng, quads, render_images=True, noise=(0.005, 0.05)):
    """정답 카메라 -> M 좌표 모델 (+잡음) + 사진."""
    img = folder / "images"
    img.mkdir(parents=True, exist_ok=True)
    s = float(np.cbrt(np.linalg.det(M[:3, :3])))
    R0 = M[:3, :3] / s
    images = {}
    for k, (name, Rwc, C) in enumerate(cams, 1):
        if render_images and not (img / name).exists():
            cv2.imwrite(str(img / name), render(quads, Rwc, C, rng), [cv2.IMWRITE_JPEG_QUALITY, 92])
        w = rng.normal(0, math.radians(noise[1]), 3)
        th = np.linalg.norm(w)
        Kx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / max(th, 1e-12)
        dR = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx
        Rw = R0 @ dR @ Rwc
        Cm = align.apply(M, (C + rng.normal(0, noise[0], 3))[None])[0]
        Rcw = Rw.T
        images[k] = cm.Image(k, plyio.mat_to_quat(Rcw[None])[0], -Rcw @ Cm, 1, name)
    cams_ = {1: cm.Camera(1, cm.CAM_IDS["PINHOLE"], IMG_W, IMG_H, np.array([FX, FX, IMG_W / 2, IMG_H / 2]))}
    cm.write_model(cm.Model(cams_, images, {}), folder / "sparse" / "0")
    return sr.Source(folder.name, folder / "sparse" / "0", img)


def seam_points():
    P, _, K = mfe.surfaces()
    m = (P[:, 0] > 18) & (P[:, 1] < 4)
    return P[m]


def errs(M, G):
    e = np.linalg.norm(align.apply(M, G) - G, axis=1)
    return {"median_cm": round(100 * float(np.median(e)), 2), "p95_cm": round(100 * float(np.percentile(e, 95)), 2)}


def wall_line(PA, PB, mc):
    """merge.align_sections + 문 ICP(수평만) 와 같은 규칙, 지금 기본 한도. 돌려줌 (B 보정, A 보정)."""
    placed, Ts = [], []
    for P in (PA, PB):
        T = np.eye(4)
        L, rec = seams.level_floor(P, mfe.PLAN)
        if rec.get("applied"):
            T = L @ T
        P2 = align.apply(T, P)
        Q = seams.wall_band(P2, mfe.PLAN)
        yaw, yrec = seams.yaw_to_plan(Q, mfe.PLAN, mc.seam_max_yaw)
        if yaw:
            ref = np.concatenate(placed) if placed else None
            near = Q[seams._dilated_mask(Q, ref, mc.seam_max_shift + 0.5)] if ref is not None else Q[:0]
            R = seams.rot_z(yaw, (near if len(near) >= 500 else Q).mean(0))
            T = R @ T
            Q = align.apply(R, np.c_[Q, np.zeros(len(Q))])[:, :2]
        if placed and "한도" not in str(yrec.get("reason", "")):
            axis = yrec["wall_deg"] + yaw if "wall_deg" in yrec else 0.0
            d, srec = seams.seam_shift(Q, np.concatenate(placed), axis, mc.seam_max_shift)
            if srec.get("applied"):
                S = np.eye(4)
                S[:2, 3] = d
                T = S @ T
                Q = Q + d
        placed.append(Q)
        Ts.append(T)
    TA, TB = Ts
    door = mfe.PLAN.doors[0]

    class _P:
        def __init__(s, X):
            s.xyz = X

        def opacity(s):
            return np.ones(len(s.xyz))
    pa = door_points(_P(align.apply(TA, PA)), door, mfe.PLAN)
    pb = door_points(_P(align.apply(TB, PB)), door, mfe.PLAN)
    Ti, rec = refine_at_doors(["A", "B"], {"A": {"AB": pa}, "B": {"AB": pb}})["B"]
    if not np.allclose(Ti, np.eye(4)):
        Ti = seams.planar(Ti, (21.0, 2.0, 1.2))
    return Ti @ TB, TA


CASES = [
    ("도면 거칠기 (축척 1.1·1.5도·15 cm, 중심 = B 가운데)", dict(s=1.1, yaw=1.5, t=(0.15, 0.0, 0.0), pivot=(21, 7, 0))),
    ("도면 거칠기 (축척 1.1·1.5도·15 cm, 중심 = 이음부)", dict(s=1.1, yaw=1.5, t=(0.15, 0.0, 0.0), pivot=(21, 1, 0))),
    ("축척만 1.1 (중심 = B 가운데)", dict(s=1.1, pivot=(21, 7, 0))),
    ("손 배치 (layout_v4 식, 3 cm·0.3도)", dict(yaw=0.3, t=(0.03, -0.02, 0.01), pivot=(21, 1, 0))),
    ("크게 어긋남 (5도·1.2 m)", dict(yaw=5.0, t=(0.3, 1.2, 0.0), pivot=(21, 1, 0))),
    ("어긋남 없음", dict()),
]


def shim(work: Path, venv: Path) -> Path:
    f = work / "colmap"
    f.write_text(f"#!/bin/sh\nSHIM_SEED=0 exec {venv}/bin/python {HERE.parent / 'e2e_v4' / 'colmap_shim.py'} \"$@\"\n")
    f.chmod(f.stat().st_mode | stat.S_IXUSR)
    return f


def align_eval(work: Path, venv: Path) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(0)
    quads = build_scene(0)
    tr = trajectories()
    a = write_section(work / "A", tr["A"], np.eye(4), rng, quads)
    b = write_section(work / "B", tr["B"], E_B, rng, quads)
    print(f"장면·사진 {len(tr['A'])} + {len(tr['B'])}장 {time.time() - t0:.0f}s", flush=True)
    exe = shim(work, venv)
    G = seam_points()
    mc = config.MergeCfg()
    # 벽 선 쪽 스플랫 모형 (merge_fixes_eval 과 같음)
    P, N, K = mfe.surfaces()
    srng = np.random.default_rng(1)
    sa, sb = mfe.section_splats("A", P, N, K, srng), mfe.section_splats("B", P, N, K, srng)
    PA, PBt = sa[0][sa[1] > 0.5], sb[0][sb[1] > 0.5]
    rows = []
    for name, kw in CASES:
        D = sim3(**kw)
        MB0 = D @ np.linalg.inv(E_B)
        logs = []
        t1 = time.time()
        S, rec = sr.align_pair(str(exe), a, b, np.eye(4), MB0, work / "seam" / name.split(" (")[0].replace(" ", "_"),
                               sr.Opts(), logs.append)
        dt = time.time() - t1
        TB, TA = wall_line(PA, align.apply(D, PBt), mc)
        row = {"case": name, "before": errs(D, G), "wall_line": errs(np.linalg.inv(TA) @ TB @ D, G),
               "image": errs(S @ E_B, G) if S is not None else None,
               "image_rec": {k: rec.get(k) for k in ("applied", "reason", "how", "images_a", "images_b", "pairs",
                                                      "points_a", "registered_b", "inliers", "resid_cm", "resid_deg",
                                                      "spread_m", "vs_start", "a_moved_max", "cached")},
               "seconds": round(dt, 1)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return {"cases": rows, "images": [len(tr["A"]), len(tr["B"])], "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- blend
def blend_eval() -> dict:
    """정답 배치 + B 에 남은 어긋남 r. 이음부 근처(x 17~22, y 0~5) 벽 5 cm 칸."""
    rng = np.random.default_rng(3)
    P, N, K = mfe.surfaces()
    sa, sb = mfe.section_splats("A", P, N, K, rng), mfe.section_splats("B", P, N, K, rng)
    cams = [mfe.cameras("A"), mfe.cameras("B")]
    from scipy.spatial import cKDTree
    trees = [cKDTree(c[0][:, :2]) for c in cams]
    base = mfe.alpha_maps(np.r_[sa[0], sb[0]], np.r_[sa[1], sb[1]], P, N, K)
    keys = [k for k, v in base.items() if v >= 0.5]
    cc = mfe.cell_centers(keys)
    near = [k for k, c in zip(keys, cc) if c[0] > 17 and c[1] < 5]
    out = []
    for r in (0.0, 0.01, 0.03, 0.05, 0.15):
        Xb = sb[0] + np.array([r / math.sqrt(2), r / math.sqrt(2), 0.0])
        dA = [trees[0].query(X[:, :2])[0] for X in (sa[0], Xb)]
        dB = [trees[1].query(X[:, :2])[0] for X in (sa[0], Xb)]
        oa, _ = seams.split_owner(sa[0], cams, 0.5)
        ob, _ = seams.split_owner(Xb, cams, 0.5)
        meth = {"나누기 (지금)": (oa == 0, ob == 1, sa[1], sb[1])}
        for w in (0.5, 1.0):
            ka = dA[0] - dB[0] < w
            kb = dB[1] - dA[1] < w
            wa = np.clip(0.5 + (dB[0] - dA[0]) / (2 * w), 0, 1)
            wb = np.clip(0.5 + (dA[1] - dB[1]) / (2 * w), 0, 1)
            meth[f"교차 띠 {w} m (α x 가중)"] = (ka, kb, sa[1] * wa, sb[1] * wb)
            meth[f"띠 {w} m 둘 다 남김"] = (ka, kb, sa[1], sb[1])
        row = {"r_cm": r * 100}
        for name, (ka, kb, opa, opb) in meth.items():
            al = mfe.alpha_maps(np.r_[sa[0][ka], Xb[kb]], np.r_[opa[ka], opb[kb]], P, N, K)
            aa = mfe.alpha_maps(sa[0][ka], opa[ka], P, N, K)
            ab = mfe.alpha_maps(Xb[kb], opb[kb], P, N, K)
            v = np.array([al.get(k, 0.0) for k in near])
            both = np.array([aa.get(k, 0.0) >= 0.3 and ab.get(k, 0.0) >= 0.3 for k in near])
            row[name] = {"hole_pct": round(100 * float(np.mean(v < 0.5)), 2),
                         "translucent_pct": round(100 * float(np.mean(v < 0.8)), 2),
                         "alpha_mean": round(float(v.mean()), 3),
                         "double_pct": round(100 * float(both.mean()), 2)}
        out.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    base_v = np.array([base[k] for k in near])
    return {"cells": len(near), "keep_all_alpha_mean": round(float(base_v.mean()), 3), "rows": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--venv", type=Path, required=False)
    ap.add_argument("--work", type=Path, required=False)
    ap.add_argument("--only", choices=["align", "blend"], default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    f = OUT / "seam_image.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if a.only in (None, "blend"):
        res["blend"] = blend_eval()
        f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.only in (None, "align"):
        a.work.mkdir(parents=True, exist_ok=True)
        res["align"] = align_eval(a.work, a.venv)
        f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", f)


if __name__ == "__main__":
    main()
