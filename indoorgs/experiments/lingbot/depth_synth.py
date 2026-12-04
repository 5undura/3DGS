"""LingBot 깊이 합성 검증 (N2 바닥·천장, N3 덮임 지도, N4 깊이 초기 점). 12-05, 클라우드 (GPU·실제 깊이 없음).

장면: experiments/prior_matching/scene_v4.py 복도 (24 x 2.4 x 2.7 m, 천장 배관 2줄·보·벽 기둥·소화전함·상자들)
      + synth_corridor gt_trajectory (261장, 천장·바닥 보기 포함).
가짜 LingBot (실제 출력 형식, infer.py 와 같은 npz: poses_c2w·intrinsics·raw_indices·depth [g,h,w,1]·depth_conf [g,h,w]):
  - 처리 크기 512x288 (원래 1920x1080, 16:9 라 자르기 없음), 제멋대로 닮음 좌표 (축척 0.37) + 축척 흐름 (사인 ±3% + 걸음 잡음)
  - 깊이 = 진짜 z 깊이 x 그 프레임 축척 x (1 + 화소 잡음 1% + 저주파 편향 ±2% + 흰 면 잡음 2%)
  - 신뢰도 = 1 + exp(x): 무늬 있는 면 높음, 흰 벽·천장 낮음, 경계·이상치 낮음
  - 이상치: 화소 3% 에 ±20% 덩이, **반사 바닥** (x 12~16 m 바닥 덩어리 무늬 자리를 천장 거울상 깊이(z −2.7)로, 신뢰도 높음)
정합 모델: 진짜 자세 + 잡음 (5 mm, 0.1°), SfM 점 = 바닥 테라조 많이·흰 벽 적게·게시물 조각·상자 (보이는 사진에 관측)

  python experiments/lingbot/depth_synth.py --out <새 폴더> [--stride 4]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "prior_matching"))
sys.path.insert(0, str(ROOT / "experiments" / "synth_corridor"))

from indoorgs import coverage as cv  # noqa: E402
from indoorgs import depth_cues as dc  # noqa: E402
from indoorgs.colmap import external_poses as xp  # noqa: E402
from indoorgs.colmap import model as cm  # noqa: E402
from indoorgs.colmap.pair_verify import rot2qvec  # noqa: E402
from indoorgs.walls.planes import CEILING, FLOOR, WALL, Plane  # noqa: E402

IMG_WH = (1920, 1080)
IN_WH = (512, 288)
HFOV = 80.0
FX = IMG_WH[0] / 2 / math.tan(math.radians(HFOV / 2))
K_IMG = np.array([[FX, 0, IMG_WH[0] / 2], [0, FX, IMG_WH[1] / 2], [0, 0, 1.0]])
S_PROC = IN_WH[0] / IMG_WH[0]
K_PROC = np.array([[FX * S_PROC, 0, IN_WH[0] / 2], [0, FX * S_PROC, IN_WH[1] / 2], [0, 0, 1.0]])
MIRROR_X = (12.0, 16.0)


def scene():
    import scene_v4 as v4
    boxes = [{"lo": b["lo"].astype(float), "hi": b["hi"].astype(float)} for b in v4.make_boxes(0)]
    return v4.L, v4.W, v4.H, boxes


def trajectory():
    import scene as v3
    tr = v3.gt_trajectory()
    return [t[0] for t in tr], np.array([t[2] for t in tr]), np.array([t[3] for t in tr])


def corridor_planes(L, W, H) -> list[Plane]:
    """복도 6면 (walls.planes.Plane, 법선 안쪽)."""
    z, x, y = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    P = [Plane("c:wA", WALL, "c", y.copy(), -W / 2, np.array([0, -W / 2, 0]), x, z, (L, H)),
         Plane("c:wB", WALL, "c", -y, -W / 2, np.array([L, W / 2, 0]), -x, z, (L, H)),
         Plane("c:w0", WALL, "c", x.copy(), 0.0, np.array([0, W / 2, 0]), -y, z, (W, H)),
         Plane("c:wL", WALL, "c", -x, -L, np.array([L, -W / 2, 0]), y, z, (W, H)),
         Plane("c:floor", FLOOR, "c", z.copy(), 0.0, np.array([0, -W / 2, 0]), x, y, (L, W)),
         Plane("c:ceiling", CEILING, "c", -z, -H, np.array([0, -W / 2, H]), x, y, (L, W))]
    return P


# ---------------------------------------------------------------- 깊이 그리기 (처리 크기, 화소 가운데)
def render_depth(R_wc, C, L, W, H, boxes, K=K_PROC, wh=IN_WH):
    """z 깊이 (h,w) + 맞은 면 종류 (0 벽, 1 바닥, 2 천장, 3 상자) + 맞은 점 (h,w,3). 화소 가운데 u + 0.5 (depth_to_image_px 와 같은 약속)."""
    w, h = wh
    u, v = np.meshgrid(np.arange(w, dtype=float) + 0.5, np.arange(h, dtype=float) + 0.5)
    dcam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    d = dcam @ R_wc.T
    d[np.abs(d) < 1e-9] = 1e-9
    inv = 1.0 / d
    lo, hi = np.array([0, -W / 2, 0]), np.array([L, W / 2, H])
    tb = np.where(d > 0, (hi - C) * inv, (lo - C) * inv)
    ax = np.argmin(tb, 1)
    t = tb[np.arange(len(d)), ax]
    cls = np.where(ax == 2, np.where(d[:, 2] < 0, 1, 2), 0)
    for b in boxes:
        t1, t2 = (b["lo"] - C) * inv, (b["hi"] - C) * inv
        tn, tf = np.minimum(t1, t2), np.maximum(t1, t2)
        tmin = tn.max(1)
        hit = (tf.min(1) >= tmin) & (tmin > 1e-4) & (tmin < t)
        t[hit] = tmin[hit]
        cls[hit] = 3
    P = C + d * t[:, None]
    return t.reshape(h, w), cls.reshape(h, w), P.reshape(h, w, 3)


def lowfreq(rng, h, w, amp):
    g = rng.normal(0, 1, (4, 6))
    import cv2
    f = cv2.resize(g.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return amp * f / max(np.abs(f).max(), 1e-6)


def make_lingbot(names, R, C, L, W, H, boxes, rng, s0=0.37, drift=0.03, mirror=True):
    """가짜 LingBot: (c2w (n,4,4), depth (n,h,w) float32, conf (n,h,w), 프레임 축척 s_i, 진짜 깊이)."""
    n = len(names)
    i = np.arange(n)
    s = s0 * (1 + drift * np.sin(2 * np.pi * i / n) + 0.004 * np.cumsum(rng.normal(0, 1, n)) / math.sqrt(n))
    a = 0.8
    Q = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]) @ np.array([[math.cos(a), -math.sin(a), 0],
                                                                  [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    CL = np.zeros((n, 3))
    CL[0] = s[0] * Q @ C[0] + np.array([2.0, -1.0, 0.5])
    for k in range(1, n):
        CL[k] = CL[k - 1] + s[k] * Q @ (C[k] - C[k - 1])
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = np.einsum("ij,njk->nik", Q, R)
    T[:, :3, 3] = CL
    h, w = IN_WH[1], IN_WH[0]
    D = np.zeros((n, h, w), np.float32)
    Cf = np.zeros((n, h, w), np.float32)
    Dtrue = np.zeros((n, h, w), np.float32)
    import cv2
    for k in range(n):
        z, cls, P = render_depth(R[k], C[k], L, W, H, boxes)
        Dtrue[k] = z
        # 무늬: 바닥(테라조) 높음, 상자 중간, 흰 벽·천장 낮음 (벽 게시물 조각은 높음)
        tex = np.select([cls == 1, cls == 3, cls == 2], [2.5, 1.8, 0.6], 0.8).astype(np.float32)
        poster = (cls == 0) & (np.sin(P[..., 0] * 1.3) > 0.85) & (P[..., 2] > 1.0) & (P[..., 2] < 1.8)
        tex[poster] = 2.2
        noise = rng.normal(0, 0.01, (h, w)) + lowfreq(rng, h, w, 0.02) + \
            np.where(tex < 1.0, rng.normal(0, 0.02, (h, w)), 0)
        dz = z * (1 + noise)
        x = tex + rng.normal(0, 0.4, (h, w))
        gy, gx = np.gradient(z)
        edge = (np.abs(gx) + np.abs(gy)) > 0.05 * z
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        x[edge] = -1.0 + rng.normal(0, 0.3, edge.sum())
        dz[edge] *= 1 + rng.normal(0, 0.05, edge.sum())
        # 이상치 덩이 (화소 약 3%)
        for _ in range(3):
            cx, cy, r = rng.integers(0, w), rng.integers(0, h), rng.integers(6, 14)
            yy, xx = np.ogrid[:h, :w]
            m = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
            dz[m] *= 1 + rng.choice([-0.2, 0.2])
            x[m] = rng.normal(0.5, 0.5)
        if mirror:                                   # 반사 바닥: 천장 거울상 (바닥 아래로 깊게), 신뢰도 중간~높음
            # 덩어리진 반사 (바닥 위 자리로 정해진 무늬: 프레임이 바뀌어도 같은 곳이 비침)
            patch = np.sin(P[..., 0] * 2.1) * np.cos(P[..., 1] * 2.7) > -0.2
            m = (cls == 1) & (P[..., 0] > MIRROR_X[0]) & (P[..., 0] < MIRROR_X[1]) & patch
            if m.any():
                # 바닥 점 대신 거울상 (바닥에 비친 천장 = z -H): 같은 광선으로 바닥 아래 z -H 까지 더 감
                dr = (P[m] - C[k])
                tt = np.linalg.norm(dr, axis=1)
                extra = H / np.maximum(np.abs(dr[:, 2]) / tt, 0.05)
                dz[m] = z[m] * (1 + extra / tt)
                x[m] = 2.0 + rng.normal(0, 0.3, m.sum())
        D[k] = dz * s[k]
        Cf[k] = 1.0 + np.exp(x)
    return T, D, Cf, s, Dtrue


def write_lingbot(out: Path, names, T, D, Cf, in_wh=IN_WH, K=K_PROC, first=8):
    out.mkdir(parents=True, exist_ok=False)
    n = len(names)
    files, start = [], 0
    for g in [min(first, n)] + [1] * max(0, n - first):
        fn = f"{start:06d}_{start + g:06d}.npz"
        np.savez(out / fn, poses_c2w=T[start:start + g].astype(np.float32), intrinsics=np.tile(K, (g, 1, 1)),
                 raw_indices=np.arange(start, start + g), depth=D[start:start + g, ..., None].astype(np.float32),
                 depth_conf=Cf[start:start + g].astype(np.float32))
        files.append(fn)
        start += g
    man = {"status": "complete", "image_paths": [f"/frames/{nm}" for nm in names], "input_wh": list(in_wh),
           "pose_convention": "C2W", "scene_scale": "arbitrary", "completed_outputs": files}
    (out / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return out


# ---------------------------------------------------------------- SfM 모델
def sample_surface_points(L, W, H, boxes, rng):
    """SfM 점처럼: 바닥 테라조 40/m², 흰 벽 1.5/m², 게시물 조각 30/m², 천장 1/m², 상자 겉 25/m²."""
    pts = []

    def rect(o, U, V, su, sv, dens):
        n = rng.poisson(dens * su * sv)
        a, b = rng.random(n) * su, rng.random(n) * sv
        pts.append(o + a[:, None] * U + b[:, None] * V)
    x, y, z = np.eye(3)
    rect(np.array([0, -W / 2, 0]), x, y, L, W, 40)
    rect(np.array([0, -W / 2, H]), x, y, L, W, 1.0)
    for yy in (-W / 2, W / 2):
        rect(np.array([0, yy, 0]), x, z, L, H, 1.5)
        for x0 in np.arange(0.4, L, 3.1):                         # 게시물·문 조각
            rect(np.array([x0, yy, 1.0]), x, z, 0.6, 0.8, 30)
    for xx in (0, L):
        rect(np.array([xx, -W / 2, 0]), y, z, W, H, 1.5)
    for b in boxes:
        lo, hi = b["lo"], b["hi"]
        d = hi - lo
        for ax in range(3):
            i1, i2 = (ax + 1) % 3, (ax + 2) % 3
            for side in (lo, hi):
                o = lo.copy()
                o[ax] = side[ax]
                rect(o, np.eye(3)[i1], np.eye(3)[i2], d[i1], d[i2], 25)
    X = np.concatenate(pts)
    keep = (X[:, 1] >= -W / 2 - 1e-6) & (X[:, 1] <= W / 2 + 1e-6)
    return X[keep]


def build_model(names, R, C, X, Dtrue, rng, pos_noise=0.005, rot_noise_deg=0.1):
    cam = cm.Camera(1, 1, IMG_WH[0], IMG_WH[1], np.array([FX, FX, IMG_WH[0] / 2, IMG_WH[1] / 2]))
    ims = {}
    obs = {i: [] for i in range(len(X))}
    for k, nm in enumerate(names):
        a = rng.normal(0, math.radians(rot_noise_deg), 3)
        th = np.linalg.norm(a)
        Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]) / max(th, 1e-12)
        dR = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx
        Rwc = dR @ R[k]
        Cn = C[k] + rng.normal(0, pos_noise, 3)
        Rcw = Rwc.T
        t = -Rcw @ Cn
        # 관측: 진짜 자세로 투영 + 가림 (진짜 깊이)
        Xc = (X - C[k]) @ R[k]
        z = Xc[:, 2]
        ok = z > 0.2
        px = np.full(len(X), -1.0)
        py = np.full(len(X), -1.0)
        px[ok] = K_IMG[0, 0] * Xc[ok, 0] / z[ok] + K_IMG[0, 2]
        py[ok] = K_IMG[1, 1] * Xc[ok, 1] / z[ok] + K_IMG[1, 2]
        ok &= (px >= 0) & (px < IMG_WH[0]) & (py >= 0) & (py < IMG_WH[1])
        u = np.clip((px * S_PROC).astype(int), 0, IN_WH[0] - 1)
        v = np.clip((py * S_PROC).astype(int), 0, IN_WH[1] - 1)
        ok &= z <= Dtrue[k][v, u] * 1.02 + 0.02
        ok &= rng.random(len(X)) < 0.7                        # 특징점 놓침
        idx = np.flatnonzero(ok)
        xy = np.stack([px[idx], py[idx]], 1) + rng.normal(0, 0.5, (len(idx), 2))
        ims[k + 1] = cm.Image(k + 1, rot2qvec(Rcw), t, 1, nm, xy, np.zeros(len(idx), np.int64) - 1)
        for j, i in enumerate(idx):
            obs[int(i)].append((k + 1, j))
    pts = {}
    pid = 1
    for i, o in obs.items():
        if len(o) < 2:
            continue
        for (iid, j) in o:
            ims[iid].pid[j] = pid
        pts[pid] = cm.Point3D(pid, X[i] + rng.normal(0, 0.003, 3), np.array([128, 128, 128], np.uint8), 0.5,
                              np.array(o, np.uint32))
        pid += 1
    return cm.Model({1: cam}, ims, pts)


def dist_to_surfaces(P, L, W, H, boxes):
    """점 -> 가장 가까운 장면 면 거리 (복도 6면 + 상자 겉)."""
    d = np.stack([np.abs(P[:, 1] + W / 2), np.abs(P[:, 1] - W / 2), np.abs(P[:, 0]), np.abs(P[:, 0] - L),
                  np.abs(P[:, 2]), np.abs(P[:, 2] - H)], 1).min(1)
    for b in boxes:
        q = np.maximum(np.maximum(b["lo"] - P, P - b["hi"]), 0)
        outside = np.linalg.norm(q, axis=1)
        inside = np.minimum(P - b["lo"], b["hi"] - P).min(1)
        db = np.where(outside > 0, outside, np.abs(inside))
        d = np.minimum(d, db)
    return d


# ---------------------------------------------------------------- 실행
def run(out: Path, stride: int = 4, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    t0 = time.time()
    L, W, H, boxes = scene()
    names, R, C = trajectory()
    T, D, Cf, s, Dtrue = make_lingbot(names, R, C, L, W, H, boxes, rng)
    lb_dir = write_lingbot(out / "lingbot", names, T, D, Cf)
    X = sample_surface_points(L, W, H, boxes, rng)
    model = build_model(names, R, C, X, Dtrue, rng)
    res: dict = {"frames": len(names), "sfm_points": len(model.points), "scale_true_drift":
                 round(float((s.max() - s.min()) / np.median(s)), 4), "gen_seconds": round(time.time() - t0, 1)}
    ep = xp.read_lingbot(lb_dir, image_wh=IMG_WH)
    ds = xp.read_lingbot_depth(lb_dir, stride=stride, image_wh=IMG_WH)
    res["depth_frames"] = len(ds)
    true_h = float(np.median(C[:, 2]))
    # N2: 프레임 축척 vs 전체 축척
    n2 = {}
    for mode in ("frame", "global"):
        cfg = dc.DepthCfg(scale_mode=mode)
        rec, dp = dc.section_depth_cues(model, ds, ep=ep, cfg=cfg, log=lambda *_: None)
        err = {"floor_z": rec["floor_z_model"], "ceiling_z": rec["ceiling_z_model"],
               "ceiling_height": rec["ceiling_height_model"], "camera_height": rec["camera_height_model"],
               "err_floor_cm": round(100 * abs(rec["floor_z_model"] - 0.0), 2),
               "err_ceiling_cm": round(100 * abs(rec["ceiling_z_model"] - H), 2),
               "err_height_cm": round(100 * abs(rec["ceiling_height_model"] - H), 2),
               "err_cam_height_cm": round(100 * abs(rec["camera_height_model"] - true_h), 2),
               "ceiling_candidates": rec["section"]["ceiling"].get("candidates"),
               "floor_candidates": rec["section"]["floor"].get("candidates"),
               "scale": rec["scale"], "points": rec["points"], "seconds": rec["seconds"]}
        # 프레임 축척이 진짜 s_i 를 따라가는지
        si = {n: s[i] for i, n in enumerate(names)}
        prod = dp["scale"] * np.array([si[n] for n in dp["names"]])          # 진짜 모델/LingBot = 1/s_i -> 곱 = 1
        err["scale_vs_true_rel_median"] = round(float(np.median(np.abs(prod - 1))), 4)
        dsurf = dist_to_surfaces(dp["xyz"].astype(float), L, W, H, boxes)
        err["points_surface_dist_cm"] = {"median": round(100 * float(np.median(dsurf)), 2),
                                         "p90": round(100 * float(np.percentile(dsurf, 90)), 2)}
        n2[mode] = err
        if mode == "frame":
            dp_frame = dp
            dc.save_points(out / "depth_points.npz", dp, {"synthetic": True})
            (out / "depth_planes.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    res["n2"] = n2
    res["n2"]["camera_height_true"] = round(true_h, 4)
    # 거울 바닥 없는 경우, 깊이 축척 흐름이 큰 경우 (프레임 축척이 막아야)
    planes = corridor_planes(L, W, H)
    # N3: 덮임 지도. base = 2장마다 (130장, "정합한 1,100장" 흉내), extra = 나머지 (LingBot 전부 = "2,499장")
    allcams = cv.cameras_from_model(model)
    base = allcams.subset(range(0, len(allcams), 2))
    lb_cams, ast = cv.cameras_from_external(ep, model)
    have = set(base.names)
    extra = lb_cams.subset([i for i, n in enumerate(lb_cams.names) if n not in have])
    cfg = cv.CovCfg(cell=0.25, k_holes=3)
    n3 = {"align": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ast.items()}}
    n3["base2_plus_extra"] = cv.run(planes, base, extra, cfg, out / "coverage_base2", "base 2장마다 + LingBot 나머지")
    for st in (4, 8, 16):
        sub = allcams.subset(range(0, len(allcams), st))
        r = cv.run(planes, sub, None, cfg, out / f"coverage_base{st}" if st == 8 else None, f"{st}장마다")
        n3[f"base{st}"] = {"cameras": len(sub), **{k: r["base"][k] for k in ("seen", "holes", "views_median", "bins_median")},
                           "by_kind": r["base"]["by_kind"]}
    n3["base2"] = {"cameras": len(base), **{k: n3["base2_plus_extra"]["base"][k]
                                             for k in ("seen", "holes", "views_median", "bins_median")}}
    res["n3"] = {k: (v if k != "base2_plus_extra" else {kk: v[kk] for kk in ("base", "union", "gain", "extra_cameras")})
                 for k, v in n3.items()}
    # N4: 깊이 초기 점 (맞춘 면 = 진짜 면, 면 초기 점 없음 / 있음)
    sfm = np.array([p.xyz for p in model.points.values()])
    n4 = {}
    from indoorgs.walls import seed as wseed
    plane_seed, _ = wseed.sample_faces([p for p in planes if p.kind == WALL], 0.08, 0)
    for tag, extra_xyz in (("no_plane_seed", None), ("with_wall_plane_seed", plane_seed)):
        xyz, rgb, info = dc.seed_from_depth(dp_frame, planes, sfm, extra_xyz)
        dsurf = dist_to_surfaces(xyz, L, W, H, boxes) if len(xyz) else np.zeros(0)
        # 칸마다 SfM 점 수 (심은 점 칸)
        cell = info["cell"]
        ks = {tuple(k) for k in np.floor(sfm / cell).astype(int)}
        from collections import Counter
        cnt = Counter(map(tuple, np.floor(sfm / cell).astype(int)))
        occ = np.array([cnt.get(tuple(k), 0) for k in np.floor(xyz / cell).astype(int)]) if len(xyz) else np.zeros(0)
        kinds = {"floor": int((np.abs(xyz[:, 2]) < 0.05).sum()), "ceiling": int((np.abs(xyz[:, 2] - H) < 0.05).sum()),
                 "walls": int(((np.abs(np.abs(xyz[:, 1]) - W / 2) < 0.05)).sum())} if len(xyz) else {}
        n4[tag] = {**{k: v for k, v in info.items() if not isinstance(v, (list, dict))}, "sfm_points": len(sfm),
                   "added_frac_of_sfm": round(len(xyz) / len(sfm), 4),
                   "surface_dist_cm": {"median": round(100 * float(np.median(dsurf)), 2) if len(dsurf) else None,
                                       "p95": round(100 * float(np.percentile(dsurf, 95)), 2) if len(dsurf) else None,
                                       "max": round(100 * float(dsurf.max()), 2) if len(dsurf) else None},
                   "max_sfm_in_seeded_cell": int(occ.max()) if len(occ) else 0,
                   "in_mirror_below_floor": int((xyz[:, 2] < -0.05).sum()) if len(xyz) else 0,
                   "by_surface": kinds}
        del ks
        if tag == "no_plane_seed":
            np.save(out / "depth_seed_xyz.npy", xyz)
    # 거울 깊이 점 자체 (깊이 점 중 바닥 아래 5 cm 넘는 것) — 받아들인 초기 점에는 없어야 함
    n4["depth_points_below_floor"] = int((dp_frame["xyz"][:, 2] < -0.05).sum())
    res["n4"] = n4
    res["seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"--out 은 새 폴더로: {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)
    res = run(a.out, a.stride, a.seed)
    print(json.dumps({k: res[k] for k in ("frames", "depth_frames", "sfm_points", "seconds")}, ensure_ascii=False))
    for m, e in res["n2"].items():
        if isinstance(e, dict):
            print(f"N2 {m}: 바닥 {e['err_floor_cm']} cm, 천장 {e['err_ceiling_cm']} cm, 높이 {e['err_height_cm']} cm, "
                  f"카메라 높이 {e['err_cam_height_cm']} cm | {e['scale'].get('message')}")
    for k in ("base2", "base4", "base8", "base16"):
        b = res["n3"][k]
        print(f"N3 {k} ({b['cameras']}장): 본 {b['seen'] * 100:.1f}%, 구멍 {b['holes'] * 100:.1f}%, 시점 칸 중앙 {b['bins_median']}")
    g = res["n3"]["base2_plus_extra"]["gain"]
    print(f"N3 +extra: 처음 보임 {g['new_seen'] * 100:.2f}%, 새 각도 {g['new_angle'] * 100:.2f}%, 구멍 메움 {g['holes_fixed'] * 100:.2f}%")
    for k in ("no_plane_seed", "with_wall_plane_seed"):
        e = res["n4"][k]
        print(f"N4 {k}: {e['n_added']}개 (SfM 의 {e['added_frac_of_sfm'] * 100:.1f}%), 면 거리 {e['surface_dist_cm']}, "
              f"심은 칸 SfM 최대 {e['max_sfm_in_seeded_cell']}, 바닥 아래 {e['in_mirror_below_floor']}, {e['by_surface']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
