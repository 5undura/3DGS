"""LingBot 깊이 -> 모델 좌표 점, 바닥·천장 면 (N2), 흰 면 초기 점 (N4). numpy + cv2 (scipy 있으면 빠름).

흐름 (register.lingbot_depth, register 끝에서 depth_step):
1) 깊이 읽기 (external_poses.read_lingbot_depth, k 장마다 float16). 처리 크기 화소 -> 원래 사진 좌표 (덮기·자르기 되돌림)
   -> 모델 카메라(왜곡 포함)로 광선. LingBot 깊이는 z 깊이(광학축), 축척은 그 실행의 제멋대로 단위.
2) 프레임마다 축척: 그 사진이 본 정합 점(삼각측량)의 모델 z 깊이 / 그 화소 LingBot 깊이 의 중앙값 = s_f.
   점이 min_pts 미만이면 둘레(앞뒤 8장) 바깥 자세 -> 모델 축척 x (점 축척 / 자세 축척 중앙 비), 그것도 없으면
   앞뒤 프레임 s_f 중앙값, 전체 중앙값. 바깥 자세 -> 모델 닮음 변환 축척(s_sim3)과 비교:
   depth_pose_ratio = 중앙 s_f / s_sim3 (1 이면 깊이와 자세 이동의 축척이 같음), 프레임 흩어짐, 묶음별 흐름을 기록.
3) 점 = R^T (s_f · z · 광선) + C (모델 좌표). 법선 = 깊이 격자 이웃 차의 외적 (카메라 쪽으로). 깊이 경계·먼 점·낮은 신뢰도 뺌.
   신뢰도는 프레임 안 백분위(conf_q)로 자름 (LingBot conf = 1 + exp(x), 절대 크기를 몰라서).
4) 바닥·천장: 법선이 수직(normal_vert_deg 안)인 점에서 RANSAC 평면 (기울기 max_tilt_deg 안). 위를 보는 법선 = 바닥 후보,
   아래를 보는 법선 = 천장 후보. 가장 많이 받친 평면을 고름 (scale_cue 의 "가장 낮은 봉우리" 와 달리 반사 바닥 거울상에 덜 속음).
   천장은 배관·보 아랫면도 후보로 같이 기록 (ceiling candidates). 방(도면 다각형)마다 + 구간 전체.
5) 초기 점 (seed_from_depth): 맞춘 면(planes.json fit·infer·fit_scaled)·깊이 바닥·천장마다 면 근처(±0.5 m) 깊이 점을
   면 위 cell 칸으로 묶어, 칸 부호 거리 중앙값이 plane_tol 안이고 서로 다른 프레임 min_frames 장 이상인 칸만 후보
   (칸 중앙 위치·색) -> 그 3D 칸에 SfM·면 초기 점이 min_sfm 개 미만일 때만. 개수 상한 = SfM 점 x max_frac.

좌표는 register 최종 모델 좌표 (도면 좌표 단위, z 위). 실제 m 가 아님: 도면 크기가 추정이면 merge 축척 고침 전 단위.
ceiling_height_model 은 사람 손 높이 가정과 무관한 크기 단서 (merge 축척은 아직 안 씀, 기록만).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .colmap import external_poses as xp
from .colmap import model as cmodel

DEPTH_POINTS = "depth_points.npz"     # colmap/ 안: 모델 좌표 깊이 점 (walls depth_seed, coverage 가 씀)
DEPTH_PLANES = "depth_planes.json"    # colmap/ 안: register.json depth_planes 와 같은 내용


@dataclass
class DepthCfg:
    conf_q: float = 0.5           # 프레임 안 신뢰도 이 분위수 이상만 (0.5 = 위 절반)
    px_step: int = 4              # 깊이 화소 몇 칸마다 점 하나 (512x288 / 4 = 9,216 점/장)
    max_dist: float = 8.0         # 카메라에서 이 거리(모델 단위) 넘는 점은 버림 (먼 깊이 오차가 큼)
    min_pts: int = 20             # 프레임 축척에 쓸 정합 점 최소 수
    max_points: int = 2_000_000   # 전체 점 상한 (프레임마다 고르게)
    normal_k: int = 3             # 법선 계산 이웃 간격 (깊이 화소)
    edge_rel: float = 0.08        # 이웃 깊이 차 / 깊이 가 이보다 크면 경계로 보고 버림
    normal_vert_deg: float = 20.0 # 바닥·천장 후보: 법선이 수직에서 이 각 안
    plane_tol: float = 0.03       # RANSAC 평면 inlier 거리 (모델 단위)
    max_tilt_deg: float = 5.0     # 바닥·천장 평면 기울기 한도
    ransac_iters: int = 300
    ransac_points: int = 200_000  # RANSAC 에 쓰는 점 상한 (무작위)
    scale_mode: str = "frame"     # frame (프레임마다 정합 점으로) | global (모두 같은 축척 = 프레임 축척 중앙값, 비교용)


# ---------------------------------------------------------------- 광선
def cam_normalized(cam: cmodel.Camera, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """원래 사진 좌표 (COLMAP 화소 모서리 기준) -> 정규 좌표 (왜곡 풂). PINHOLE·SIMPLE_RADIAL·RADIAL·OPENCV."""
    from .colmap.pair_verify import camera_to_cv
    K, dist = camera_to_cv(cam)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if not np.any(dist):
        return (x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1]
    k1, k2, p1, p2 = (float(v) for v in dist[:4])
    xd, yd = (x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1]
    xn, yn = xd.copy(), yd.copy()
    for _ in range(30):                                   # 고정점 반복 (COLMAP·OpenCV 왜곡 식, 4K 넓은 화각도 수렴)
        r2 = xn * xn + yn * yn
        rad = 1 + k1 * r2 + k2 * r2 * r2
        dx = 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
        dy = p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
        xn, yn = (xd - dx) / rad, (yd - dy) / rad
    return xn, yn


def _sample_nearest(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    out = np.zeros(len(ui), np.float32)
    out[ok] = img[vi[ok], ui[ok]]
    return out, ok


def _image_size(cam: cmodel.Camera, ds: xp.DepthSet) -> tuple[int, int]:
    return (int(cam.width), int(cam.height)) if cam.width else tuple(ds.image_wh)


# ---------------------------------------------------------------- 축척
def frame_scale(im: cmodel.Image, cam: cmodel.Camera, depth: np.ndarray, conf: np.ndarray, conf_thr: float,
                pts: dict, ds: xp.DepthSet) -> tuple[float | None, int, float | None]:
    """한 프레임: 정합 점 모델 z 깊이 / LingBot 깊이 의 중앙값. 돌려줌 (s_f, 점 수, 상대 흩어짐 MAD)."""
    sel = np.flatnonzero(im.pid >= 0) if len(im.pid) else np.zeros(0, int)
    sel = [k for k in sel if int(im.pid[k]) in pts]
    if len(sel) < 3:
        return None, len(sel), None
    X = np.array([pts[int(im.pid[k])] for k in sel], float)
    xy = np.asarray(im.xy, float)[sel]
    z = (X @ im.R.T + np.asarray(im.t, float))[:, 2]
    u, v = xp.image_to_depth_px(xy[:, 0], xy[:, 1], _image_size(cam, ds), ds.input_wh, ds.depth_wh)
    d, ok = _sample_nearest(depth, u, v)
    c, _ = _sample_nearest(conf, u, v)
    ok &= (d > 1e-6) & (c >= conf_thr) & (z > 0.05)
    if ok.sum() < 3:
        return None, int(ok.sum()), None
    r = z[ok] / d[ok]
    med = float(np.median(r))
    mad = float(1.4826 * np.median(np.abs(r / med - 1.0)))
    return med, int(ok.sum()), mad


def _fill_scales(order: list[str], s: dict[str, float | None], win: int = 5) -> tuple[dict[str, float], int]:
    """점이 모자라 축척이 없는 프레임: 앞뒤 win 장 안 있는 값 중앙값, 없으면 전체 중앙값. 돌려줌 (채운 dict, 채운 수)."""
    have = [s[n] for n in order if s.get(n)]
    glob = float(np.median(have)) if have else 1.0
    out, filled = {}, 0
    for i, n in enumerate(order):
        if s.get(n):
            out[n] = float(s[n])
            continue
        near = [s[m] for m in order[max(0, i - win):i + win + 1] if s.get(m)]
        out[n] = float(np.median(near)) if near else glob
        filled += 1
    return out, filled


def local_pose_scales(ep, model: cmodel.Model, names: list[str], win: int = 8, min_span: float = 0.3) -> dict[str, float]:
    """바깥 자세 -> 모델 축척을 프레임 둘레(앞뒤 win 장, 모든 사진)만으로: 두 출처 카메라 중심 Umeyama 축척.
    LingBot 깊이 축척은 그때의 자세 이동 축척과 같다고 보고, 정합 점이 적은 프레임 축척에 씀. 둘레 움직임이
    min_span(모델 단위) 보다 작으면 (제자리) 없음."""
    from .colmap.revisit import umeyama
    cen = {im.name: im.center for im in model.images.values()}
    order = [n for n in ep.names if n in ep.c2w and n in cen]
    pos = {n: i for i, n in enumerate(order)}
    A = np.array([ep.c2w[n][:3, 3] for n in order], float).reshape(-1, 3)
    B = np.array([cen[n] for n in order], float).reshape(-1, 3)
    out = {}
    for n in names:
        i = pos.get(n)
        if i is None:
            continue
        a, b = max(0, i - win), min(len(order), i + win + 1)
        if b - a < 4:
            continue
        Bw = B[a:b]
        if np.sqrt(((Bw - Bw.mean(0)) ** 2).sum(1).mean()) < min_span:
            continue
        sc, _, _ = umeyama(A[a:b], Bw)
        if np.isfinite(sc) and sc > 0:
            out[n] = float(sc)
    return out


def scale_report(order: list[str], s_f: dict, n_f: dict, mad_f: dict, s_sim3: float | None, chunks: int = 8) -> dict:
    vals = np.array([s_f[n] for n in order if s_f.get(n)], float)
    rep: dict = {"frames": len(order), "frames_with_scale": int(len(vals)), "sim3": _r(s_sim3, 6)}
    if not len(vals):
        rep["message"] = "정합 점이 있는 깊이 프레임이 없음 -> 축척을 못 잼"
        return rep
    med = float(np.median(vals))
    dev = vals / med - 1.0
    rep.update({"median": _r(med, 6), "frame_rel_mad": _r(float(1.4826 * np.median(np.abs(dev))), 4),
                "frames_off_5pct": int((np.abs(dev) > 0.05).sum()),
                "within_frame_mad_median": _r(float(np.median([mad_f[n] for n in order if mad_f.get(n) is not None])), 4),
                "points_median": int(np.median([n_f[n] for n in order if s_f.get(n)]))})
    if s_sim3:
        rep["depth_pose_ratio"] = _r(med / s_sim3, 4)
    seq = [s_f[n] for n in order if s_f.get(n)]
    parts = np.array_split(np.asarray(seq), min(chunks, max(1, len(seq) // 5)))
    ch = [float(np.median(p)) / med for p in parts if len(p)]
    rep["chunks_rel"] = [round(c, 4) for c in ch]
    rep["drift_rel"] = _r(max(ch) - min(ch), 4) if ch else None
    msg = f"프레임 축척 흩어짐 {rep['frame_rel_mad'] * 100:.1f}%, 5% 넘게 다른 프레임 {rep['frames_off_5pct']}/{len(vals)}"
    if s_sim3:
        msg += f", 깊이/자세 축척 비 {rep['depth_pose_ratio']:.3f}"
    msg += f", 묶음 흐름 {rep['drift_rel'] * 100:.1f}%"
    rep["message"] = msg
    return rep


def _r(v, nd=4):
    return None if v is None else round(float(v), nd)


# ---------------------------------------------------------------- 점
def _normals(P: np.ndarray, D: np.ndarray, k: int, edge_rel: float) -> tuple[np.ndarray, np.ndarray]:
    """카메라 좌표 점 격자 P (h,w,3) -> 법선 (h,w,3, 카메라 쪽), 쓸 수 있는지 (h,w). 가장자리 k 칸·깊이 경계는 못 씀."""
    h, w = D.shape
    n = np.zeros_like(P)
    ok = np.zeros((h, w), bool)
    if h <= 2 * k or w <= 2 * k:
        return n, ok
    dx = P[k:-k, 2 * k:] - P[k:-k, :-2 * k]
    dy = P[2 * k:, k:-k] - P[:-2 * k, k:-k]
    c = np.cross(dx, dy)
    nn = np.linalg.norm(c, axis=2)
    dc = D[k:-k, k:-k]
    edge = (np.abs(D[k:-k, 2 * k:] - D[k:-k, :-2 * k]) > edge_rel * dc) | \
           (np.abs(D[2 * k:, k:-k] - D[:-2 * k, k:-k]) > edge_rel * dc)
    good = (nn > 1e-12) & ~edge & (D[k:-k, 2 * k:] > 0) & (D[k:-k, :-2 * k] > 0) & (D[2 * k:, k:-k] > 0) & \
        (D[:-2 * k, k:-k] > 0) & (dc > 0)
    c = c / np.maximum(nn, 1e-12)[..., None]
    flip = np.einsum("ijk,ijk->ij", c, P[k:-k, k:-k]) > 0         # 카메라 쪽 (n · P < 0)
    c[flip] *= -1
    n[k:-k, k:-k] = c
    ok[k:-k, k:-k] = good
    return n, ok


def _smooth(D: np.ndarray, valid: np.ndarray, r: int = 2) -> np.ndarray:
    """유효 화소만 상자 평균 (법선 잡음 줄이기)."""
    import cv2
    Dv = np.where(valid, D, 0).astype(np.float32)
    num = cv2.boxFilter(Dv, -1, (2 * r + 1, 2 * r + 1), normalize=False)
    den = cv2.boxFilter(valid.astype(np.float32), -1, (2 * r + 1, 2 * r + 1), normalize=False)
    return np.where(den > 0.5, num / np.maximum(den, 1e-6), 0).astype(np.float32)


def _read_rgb(path: Path, wh: tuple[int, int]):
    """사진 (RGB) 과 원래 크기 대비 비율. 4K 는 1/2 로 읽음 (색만 씀). 못 읽으면 (None, 1)."""
    import cv2
    if not path.is_file():
        return None, 1.0
    flag = cv2.IMREAD_REDUCED_COLOR_2 if wh[0] >= 2000 else cv2.IMREAD_COLOR
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), flag)
    if img is None:
        return None, 1.0
    return img[..., ::-1], img.shape[1] / float(wh[0])


def build_depth_points(model: cmodel.Model, ds: xp.DepthSet, cfg: DepthCfg | None = None, ep=None,
                       frames_dir: Path | None = None, log=print, rng=0) -> tuple[dict, dict]:
    """깊이 -> 모델 좌표 점. 돌려줌 (points {xyz f32, nrm f16, conf f16, frame i32, rgb u8, names, cam_C, scale},
    scale_report). ep (ExternalPoses) 를 주면 바깥 자세 -> 모델 닮음 변환 축척과 비교."""
    cfg = cfg or DepthCfg()
    gen = np.random.default_rng(rng)
    by_name = {im.name: im for im in model.images.values()}
    order = [n for n in ds.names if n in by_name]
    if not order:
        raise ValueError("깊이 프레임 중 모델에 정합된 사진이 없음 (사진 이름 확인)")
    pts = {pid: p.xyz for pid, p in model.points.items()}
    # 1) 프레임 축척
    thr, s_raw, n_f, mad_f = {}, {}, {}, {}
    di = {n: i for i, n in enumerate(ds.names)}
    for n in order:
        i = di[n]
        D = ds.depth[i].astype(np.float32)
        Cf = ds.conf[i].astype(np.float32)
        pos = Cf[D > 0]
        thr[n] = float(np.quantile(pos, cfg.conf_q)) if len(pos) else np.inf
        im = by_name[n]
        s, k, mad = frame_scale(im, model.cameras[im.camera_id], D, Cf, thr[n], pts, ds)
        s_raw[n] = s if (s and k >= cfg.min_pts) else None
        n_f[n], mad_f[n] = k, mad
    s_sim3 = None
    if ep is not None:
        try:
            from .colmap import pose_compare as pc
            s_sim3, _, _, _ = pc.align_sim3(pc.from_external(ep), pc.from_model(model))
        except Exception as e:  # noqa: BLE001
            log(f"참고: 바깥 자세 -> 모델 닮음 변환 못 구함 ({e})")
    rep = scale_report(order, s_raw, n_f, mad_f, s_sim3)
    # 정합 점이 모자란 프레임: 둘레 자세 축척 x (점 축척 / 자세 축척 중앙 비) -> 그것도 없으면 앞뒤 프레임 값
    s_fill = dict(s_raw)
    if ep is not None:
        sp = local_pose_scales(ep, model, order)
        both = [s_raw[n] / sp[n] for n in order if s_raw.get(n) and sp.get(n)]
        if sp:
            r = float(np.median(both)) if len(both) >= 3 else (rep.get("median", 0) / s_sim3 if s_sim3 else None)
            if r:
                for n in order:
                    if not s_raw.get(n) and sp.get(n):
                        s_fill[n] = r * sp[n]
            if len(both) >= 3:
                b = np.asarray(both)
                rep["pose_local_vs_points_rel_mad"] = _r(float(1.4826 * np.median(np.abs(b / np.median(b) - 1))), 4)
            rep["from_pose_local"] = int(sum(1 for n in order if not s_raw.get(n) and s_fill.get(n)))
    s_use, filled = _fill_scales(order, s_fill)
    if cfg.scale_mode == "global" and rep.get("median"):
        s_use = {n: float(rep["median"]) for n in order}
    if not any(s_raw.values()) and s_sim3:
        s_use = {n: float(s_sim3) for n in order}
        rep["fallback"] = "sim3"
    rep["filled_frames"] = filled
    # 2) 점
    cam0 = model.cameras[by_name[order[0]].camera_id]
    wh = _image_size(cam0, ds)
    dw, dh = ds.depth_wh
    U, V = np.meshgrid(np.arange(dw, dtype=float), np.arange(dh, dtype=float))
    rays_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    per_frame = max(1000, cfg.max_points // max(1, len(order)))
    XS, NS, CS, FS, RGB, resid = [], [], [], [], [], []
    k = int(cfg.normal_k)
    st = int(max(1, cfg.px_step))
    sub = (slice(st // 2, None, st), slice(st // 2, None, st))
    cams = np.zeros((len(order), 3))
    for fi, n in enumerate(order):
        im = by_name[n]
        cam = model.cameras[im.camera_id]
        if im.camera_id not in rays_cache:
            x, y = xp.depth_to_image_px(U, V, _image_size(cam, ds), ds.input_wh, ds.depth_wh)
            rays_cache[im.camera_id] = cam_normalized(cam, x, y)
        xn, yn = rays_cache[im.camera_id]
        i = di[n]
        D = ds.depth[i].astype(np.float32)
        Cf = ds.conf[i].astype(np.float32)
        valid = (D > 0) & np.isfinite(D) & (Cf >= thr[n])
        s = s_use[n]
        Ds = _smooth(D, D > 0) * s
        P = np.stack([xn * Ds, yn * Ds, Ds], -1)
        nrm, nok = _normals(P, Ds, k, cfg.edge_rel)
        Dm = D * s
        m = valid & nok & (Dm > 0.05) & (Dm * np.sqrt(1 + xn ** 2 + yn ** 2) <= cfg.max_dist)
        msub = np.zeros_like(m)
        msub[sub] = m[sub]
        idx = np.flatnonzero(msub.ravel())
        if len(idx) > per_frame:
            idx = np.sort(gen.choice(idx, per_frame, replace=False))
        if not len(idx):
            cams[fi] = im.center
            continue
        Pc = np.stack([xn.ravel()[idx] * Dm.ravel()[idx], yn.ravel()[idx] * Dm.ravel()[idx], Dm.ravel()[idx]], 1)
        R = im.R
        C = im.center
        cams[fi] = C
        XS.append((Pc @ R + C).astype(np.float32))                 # R^T Pc + C
        NS.append((nrm.reshape(-1, 3)[idx] @ R).astype(np.float16))
        CS.append((Cf.ravel()[idx] / max(thr[n], 1e-6)).astype(np.float16))
        FS.append(np.full(len(idx), fi, np.int32))
        rgb = np.full((len(idx), 3), 128, np.uint8)
        if frames_dir is not None:
            img, f = _read_rgb(Path(frames_dir) / n, wh)
            if img is not None:
                x, y = xp.depth_to_image_px(U.ravel()[idx], V.ravel()[idx], wh, ds.input_wh, ds.depth_wh)
                xi = np.clip((x * f).astype(int), 0, img.shape[1] - 1)
                yi = np.clip((y * f).astype(int), 0, img.shape[0] - 1)
                rgb = img[yi, xi].astype(np.uint8)
        RGB.append(rgb)
    if not XS:
        raise ValueError("쓸 수 있는 깊이 점이 없음 (신뢰도·거리 기준을 확인)")
    out = {"xyz": np.concatenate(XS), "nrm": np.concatenate(NS), "conf": np.concatenate(CS),
           "frame": np.concatenate(FS), "rgb": np.concatenate(RGB), "names": order, "cam_C": cams,
           "scale": np.array([s_use[n] for n in order])}
    rep["points"] = int(len(out["xyz"]))
    return out, rep


def save_points(path: Path, dp: dict, meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "_tmp.npz")
    np.savez(tmp, xyz=dp["xyz"].astype(np.float32), nrm=dp["nrm"].astype(np.float16),
             conf=dp["conf"].astype(np.float16), frame=dp["frame"].astype(np.int32), rgb=dp["rgb"].astype(np.uint8),
             names=np.array(dp["names"]), cam_C=np.asarray(dp["cam_C"], float), scale=np.asarray(dp["scale"], float),
             meta=np.array(json.dumps(meta or {}, ensure_ascii=False)))
    tmp.replace(path)
    return path


def load_points(path: Path) -> dict:
    with np.load(Path(path), allow_pickle=False) as z:
        d = {k: np.asarray(z[k]) for k in ("xyz", "nrm", "conf", "frame", "rgb", "cam_C", "scale")}
        d["names"] = [str(v) for v in z["names"]]
        d["meta"] = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return d


# ---------------------------------------------------------------- 바닥·천장
def ransac_plane(P: np.ndarray, tol: float, max_tilt_deg: float, iters: int, rng,
                 up=np.array([0.0, 0.0, 1.0])) -> tuple[np.ndarray, float, np.ndarray] | None:
    """수평에 가까운 평면 RANSAC + 최소제곱 다듬기. 돌려줌 (n (위쪽), d (n·x = d), inlier 마스크) 또는 None."""
    if len(P) < 30:
        return None
    cmax = math.cos(math.radians(max_tilt_deg))
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if n @ up < 0:
            n = -n
        if n @ up < cmax:
            continue
        inl = np.abs(P @ n - n @ a) <= tol
        cnt = int(inl.sum())
        if cnt > best_n:
            best, best_n = (n, float(n @ a)), cnt
    if best is None:
        return None
    n, d = best
    for _ in range(3):                                   # 최소제곱 다듬기 (inlier 다시 고름)
        inl = np.abs(P @ n - d) <= tol
        if inl.sum() < 3:
            break
        Q = P[inl]
        mu = Q.mean(0)
        _, _, Vt = np.linalg.svd(Q - mu, full_matrices=False)
        n2 = Vt[-1]
        if n2 @ up < 0:
            n2 = -n2
        if n2 @ up < cmax:
            break
        n, d = n2, float(n2 @ mu)
    inl = np.abs(P @ n - d) <= tol
    return n, d, inl


def plane_z(n: np.ndarray, d: float, xy: np.ndarray) -> np.ndarray:
    """평면 n·x = d 위 z (xy 에서)."""
    xy = np.atleast_2d(xy)
    return (d - n[0] * xy[:, 0] - n[1] * xy[:, 1]) / n[2]


def fit_horizontal(xyz: np.ndarray, nrm: np.ndarray, ref_xy: np.ndarray, cfg: DepthCfg, kind: str, rng,
                   n_cand: int = 3) -> dict:
    """kind floor: 위를 보는 법선, ceiling: 아래를 보는 법선. 가장 많이 받친 평면 + 후보 (먼저 찾은 것의 inlier 를 빼고 다시)."""
    c = math.cos(math.radians(cfg.normal_vert_deg))
    nz = nrm[:, 2].astype(np.float32)
    m = nz >= c if kind == "floor" else nz <= -c
    P = xyz[m].astype(float)
    out: dict = {"ok": False, "n_candidates_points": int(len(P))}
    if len(P) > cfg.ransac_points:
        P = P[rng.choice(len(P), cfg.ransac_points, replace=False)]
    cands = []
    rest = P
    for _ in range(n_cand):
        r = ransac_plane(rest, cfg.plane_tol, cfg.max_tilt_deg, cfg.ransac_iters, rng)
        if r is None:
            break
        n, d, inl = r
        cnt = int(inl.sum())
        if cands and cnt < 0.1 * cands[0]["n"]:
            break
        z_ref = float(np.median(plane_z(n, d, ref_xy)))
        rms = float(np.sqrt(np.mean((rest[inl] @ n - d) ** 2)))
        cands.append({"z": z_ref, "n": cnt, "frac": cnt / max(len(P), 1), "tilt_deg": math.degrees(math.acos(min(1.0, n[2]))),
                      "rms": rms, "normal": n, "d": d})
        rest = rest[~inl]
        if len(rest) < 30:
            break
    if not cands:
        out["reason"] = "수직 법선 점에서 평면을 못 찾음"
        return out
    best = max(cands, key=lambda q: q["n"])
    out.update({"ok": True, "z": round(best["z"], 4), "n_inliers": best["n"], "frac": round(best["frac"], 3),
                "tilt_deg": round(best["tilt_deg"], 2), "rms": round(best["rms"], 4),
                "normal": [round(float(v), 5) for v in best["normal"]], "d": round(best["d"], 5),
                "candidates": [{"z": round(q["z"], 4), "frac": round(q["frac"], 3), "tilt_deg": round(q["tilt_deg"], 2)}
                               for q in sorted(cands, key=lambda q: q["z"])]})
    return out


def _group_planes(xyz, nrm, cams, frame, cfg: DepthCfg, rng) -> dict:
    ref = cams[:, :2] if len(cams) else xyz[:1, :2]
    fl = fit_horizontal(xyz, nrm, ref, cfg, "floor", rng)
    ce = fit_horizontal(xyz, nrm, ref, cfg, "ceiling", rng)
    g: dict = {"points": int(len(xyz)), "cameras": int(len(cams)), "floor": fl, "ceiling": ce}
    if fl.get("ok"):
        n, d = np.asarray(fl["normal"]), fl["d"]
        h = cams[:, 2] - plane_z(n, d, cams[:, :2]) if len(cams) else np.zeros(0)
        g["floor_z"] = fl["z"]
        if len(h):
            parts = [p for p in np.array_split(h, min(6, max(1, len(h) // 10))) if len(p)]
            g["camera_height"] = round(float(np.median(h)), 4)
            g["camera_height_p10_p90"] = [round(float(np.percentile(h, 10)), 4), round(float(np.percentile(h, 90)), 4)]
            g["camera_height_chunks"] = [round(float(np.median(p)), 4) for p in parts]
    if ce.get("ok"):
        g["ceiling_z"] = ce["z"]
    if fl.get("ok") and ce.get("ok"):
        g["ceiling_height"] = round(ce["z"] - fl["z"], 4)
    return g


def depth_planes(dp: dict, cfg: DepthCfg | None = None, plan=None, rooms: list[str] | None = None, rng=0) -> dict:
    """깊이 점 -> 바닥·천장 (구간 전체 + 방마다). plan(schemas.Plan) 과 rooms 를 주면 방 다각형 안 점·카메라로 따로."""
    cfg = cfg or DepthCfg()
    gen = np.random.default_rng(rng)
    xyz, nrm, frame = dp["xyz"], dp["nrm"], dp["frame"]
    cams = np.asarray(dp["cam_C"], float)
    rec: dict = {"section": _group_planes(xyz, nrm, cams, frame, cfg, gen), "rooms": {}}
    if plan is not None:
        from .walls.planes import in_polygon
        for r in plan.rooms:
            if rooms is not None and r.id not in rooms:
                continue
            pm = in_polygon(xyz[:, 0], xyz[:, 1], r.floor)
            cm_ = in_polygon(cams[:, 0], cams[:, 1], r.floor) if len(cams) else np.zeros(0, bool)
            if pm.sum() < 200 or cm_.sum() < 3:
                continue
            rec["rooms"][r.id] = _group_planes(xyz[pm], nrm[pm], cams[cm_], frame[pm], cfg, gen)
    s = rec["section"]
    rec.update({"floor_z_model": s.get("floor_z"), "ceiling_z_model": s.get("ceiling_z"),
                "ceiling_height_model": s.get("ceiling_height"), "camera_height_model": s.get("camera_height")})
    return rec


# ---------------------------------------------------------------- 초기 점 (N4)
def _key1(k: np.ndarray, base: np.ndarray) -> np.ndarray:
    return (k[:, 0] * base[1] + k[:, 1]) * base[2] + k[:, 2]


def _horizontal_planes(horizontal: list[dict], xyz: np.ndarray) -> list:
    """{"kind", "z", "polygon"} -> walls.planes.Plane (다각형 없으면 점 범위를 덮는 사각형)."""
    from .walls.planes import CEILING, FLOOR, Plane
    out = []
    lo = xyz[:, :2].min(0) - 1 if len(xyz) else np.zeros(2)
    hi = xyz[:, :2].max(0) + 1 if len(xyz) else np.ones(2)
    for k, h in enumerate(horizontal or []):
        z = float(h["z"])
        poly = [tuple(map(float, q)) for q in h["polygon"]] if h.get("polygon") else None
        a, b = (np.min(poly, 0), np.max(poly, 0)) if poly else (lo, hi)
        fl = h["kind"] == "floor"
        n = np.array([0.0, 0.0, 1.0 if fl else -1.0])
        out.append(Plane(f"depth:{h['kind']}{k}", FLOOR if fl else CEILING, "depth", n, float(n[2] * z),
                         np.array([a[0], a[1], z]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                         (float(b[0] - a[0]), float(b[1] - a[1])), [], poly))
    return out


def seed_from_depth(dp: dict, planes: list, sfm_xyz: np.ndarray, extra_xyz: np.ndarray | None = None, *,
                    horizontal: list[dict] | None = None, cell: float = 0.10, min_sfm: int = 2,
                    max_frac: float = 0.2, plane_tol: float = 0.04, min_frames: int = 2, normal_deg: float = 30.0,
                    zone: float = 0.5, min_cell_points: int = 5, max_dist: float = 4.0, names: set[str] | None = None,
                    rng=0) -> tuple[np.ndarray, np.ndarray, dict]:
    """깊이 점 -> 초기 점. 면(planes: walls.planes.Plane, horizontal: [{"kind", "z", "polygon"}] = 깊이 바닥·천장)마다:
      면 zone 안 (|부호 거리| < zone, 면 범위 안, 법선이 normal_deg 안) 깊이 점을 면 위 cell 칸으로 묶음 ->
      칸 깊이 점이 min_cell_points 개 이상, 부호 거리 중앙값이 plane_tol 안, 서로 다른 프레임 min_frames 장 이상이면 후보
      (칸 깊이 점 중앙 위치·색).
      (가려 뽑기 전 zone 전체의 중앙값이라 면이 틀리면(예: 15 cm) 잡음으로 tol 안에 든 점만 남는 일이 없음)
    -> 후보가 든 3D cell 칸에 SfM(+extra = 면 초기 점)이 min_sfm 개 미만일 때만 -> 상한 SfM 점 x max_frac
    (프레임 수·신뢰도 높은 칸 먼저). 카메라에서 max_dist 넘는 깊이 점은 안 씀 (깊이 오차는 거리에 비례: 1~3% x 5 m = 5~15 cm).
    names 를 주면 그 프레임 깊이만 (data_clean 에 남은 사진). 돌려줌 (xyz, rgb, info)."""
    gen = np.random.default_rng(rng)
    xyz = np.asarray(dp["xyz"], float)
    nrm = np.asarray(dp["nrm"], np.float32)
    frame = np.asarray(dp["frame"])
    rgb_all = np.asarray(dp["rgb"])
    conf_all = np.asarray(dp["conf"], np.float32)
    info: dict = {"depth_points": int(len(xyz)), "cell": cell, "min_sfm": min_sfm, "plane_tol": plane_tol,
                  "min_frames": min_frames, "max_frac": max_frac}
    keep = np.ones(len(xyz), bool)
    if names is not None:
        okf = np.array([n in names for n in dp["names"]], bool)
        if len(okf):
            keep &= okf[frame]
    camc = np.asarray(dp.get("cam_C", np.zeros((0, 3))), float)
    if max_dist and len(camc) and len(camc) > int(frame.max(initial=-1)):
        far = np.linalg.norm(xyz - camc[frame], axis=1) > max_dist
        info["too_far"] = int((keep & far).sum())
        keep &= ~far
    cosn = math.cos(math.radians(normal_deg))
    allp = list(planes) + _horizontal_planes(horizontal, xyz)
    cand_x, cand_c, cand_s = [], [], []
    used = np.zeros(len(xyz), bool)
    cells_ok = cells_off = cells_few = 0
    for p in allp:
        sd = p.signed_dist(xyz)
        j = np.flatnonzero(keep & (np.abs(sd) < zone))
        if not len(j):
            continue
        uv = p.uv(xyz[j])
        ins = p.contains_uv(uv, margin=0.05) & (np.abs(nrm[j] @ p.n) >= cosn)
        j, uv = j[ins], uv[ins]
        if not len(j):
            continue
        used[j] = True
        key = np.floor(uv / cell).astype(np.int64)
        key1 = (key[:, 0] - key[:, 0].min()) * (key[:, 1].max() - key[:, 1].min() + 1) + (key[:, 1] - key[:, 1].min())
        order = np.argsort(key1, kind="stable")
        ks = key1[order]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        ends = np.r_[starts[1:], len(ks)]
        for a, b in zip(starts, ends):
            ii = j[order[a:b]]
            if len(ii) < min_cell_points:
                cells_few += 1
                continue
            msd = float(np.median(sd[ii]))
            if abs(msd) > plane_tol:
                cells_off += 1
                continue
            good = ii[np.abs(sd[ii]) <= plane_tol]
            nf = len(np.unique(frame[good])) if len(good) else 0
            if nf < min_frames:
                cells_few += 1
                continue
            cells_ok += 1
            cand_x.append(np.median(xyz[good], axis=0))
            cand_c.append(np.median(rgb_all[good].astype(float), axis=0))
            cand_s.append(nf + float(np.median(conf_all[good])))
    info.update(planes_checked=len(allp), near_plane_points=int(used.sum()),
                not_near_any_plane=int((keep & ~used).sum()), cells_on_plane=cells_ok, cells_off_plane=cells_off,
                cells_few_frames=cells_few)
    if not cand_x:
        info.update(n_added=0, cap=int(max_frac * len(sfm_xyz)), reason="면과 맞는 깊이 칸 없음")
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8), info
    X = np.array(cand_x, float)
    Cc = np.array(cand_c, float)
    S = np.array(cand_s, float)
    # 3D 칸: SfM·면 초기 점 수, 같은 칸 후보는 하나만 (모서리에서 두 면이 겹칠 때)
    occ = [np.asarray(sfm_xyz, float).reshape(-1, 3)]
    if extra_xyz is not None and len(extra_xyz):
        occ.append(np.asarray(extra_xyz, float).reshape(-1, 3))
    O = np.concatenate(occ)
    lo = np.floor(np.minimum(X.min(0), O.min(0)) / cell) - 1 if len(O) else np.floor(X.min(0) / cell) - 1
    kx = (np.floor(X / cell) - lo).astype(np.int64)
    ko = (np.floor(O / cell) - lo).astype(np.int64) if len(O) else np.zeros((0, 3), np.int64)
    base = np.maximum(kx.max(0), ko.max(0) if len(ko) else 0) + 2
    kx1 = _key1(kx, base)
    uo, co = np.unique(_key1(ko, base), return_counts=True) if len(ko) else (np.zeros(0, np.int64), np.zeros(0, int))
    pos = np.searchsorted(uo, kx1)
    hit = (pos < len(uo)) & (uo[np.minimum(pos, max(len(uo) - 1, 0))] == kx1) if len(uo) else np.zeros(len(kx1), bool)
    occ_n = np.zeros(len(kx1), np.int64)
    occ_n[hit] = co[pos[hit]]
    sparse = occ_n < min_sfm
    info["cells_dense_skipped"] = int((~sparse).sum())
    X, Cc, S, kx1 = X[sparse], Cc[sparse], S[sparse], kx1[sparse]
    _, first = np.unique(kx1, return_index=True)
    first.sort()
    X, Cc, S = X[first], Cc[first], S[first]
    cap = int(max_frac * len(sfm_xyz))
    if len(X) > cap:
        idx = np.argsort(-S + gen.uniform(0, 1e-3, len(S)))[:cap]
        idx.sort()
        info["capped_away"] = int(len(X) - cap)
        X, Cc = X[idx], Cc[idx]
    info["cap"] = cap
    info["n_added"] = int(len(X))
    return X, np.clip(np.round(Cc), 0, 255).astype(np.uint8), info


# ---------------------------------------------------------------- 구간 한 번에 (register depth_step, 스크립트)
def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def scale_cue_compare(rec: dict, scale_cue: dict | None) -> dict | None:
    """SfM 바닥 봉우리(register.json scale_cue)와 깊이 바닥·천장 비교 (같은 모델 좌표일 때만 뜻이 있음)."""
    if not scale_cue or not scale_cue.get("ok"):
        return None
    out = {}
    if rec.get("floor_z_model") is not None and scale_cue.get("floor_z") is not None:
        fz = float(scale_cue["floor_z"]) + float(scale_cue.get("z_shift_m") or 0.0)
        out["floor_z_diff"] = round(rec["floor_z_model"] - fz, 4)
    if rec.get("camera_height_model") and scale_cue.get("cam_height"):
        out["camera_height_ratio"] = round(rec["camera_height_model"] / float(scale_cue["cam_height"]), 4)
    if rec.get("ceiling_height_model") and scale_cue.get("room_height"):
        out["ceiling_height_ratio"] = round(rec["ceiling_height_model"] / float(scale_cue["room_height"]), 4)
    return out or None


def section_depth_cues(model: cmodel.Model, ds: xp.DepthSet, *, ep=None, frames_dir: Path | None = None,
                       cfg: DepthCfg | None = None, plan=None, log=print) -> tuple[dict, dict]:
    """깊이 -> (depth_planes 기록, 깊이 점). plan 이 있으면 카메라가 든 방마다 따로."""
    import time
    t0 = time.time()
    cfg = cfg or DepthCfg()
    dp, srep = build_depth_points(model, ds, cfg, ep=ep, frames_dir=frames_dir, log=log)
    rooms = None
    if plan is not None:
        from .walls.planes import rooms_for_cameras
        rooms = rooms_for_cameras(plan, dp["cam_C"])
    rec = depth_planes(dp, cfg, plan=plan, rooms=rooms)
    rec = {"ok": rec.get("floor_z_model") is not None, **rec, "scale": srep,
           "frames": len(dp["names"]), "stride": int(ds.info.get("stride", 1)), "points": int(len(dp["xyz"])),
           "settings": {k: getattr(cfg, k) for k in ("conf_q", "px_step", "max_dist", "plane_tol", "max_tilt_deg",
                                                    "normal_vert_deg")},
           "units": "model", "seconds": round(time.time() - t0, 1),
           "note": "모델 좌표 단위 (도면 좌표). ceiling_height_model 은 손 높이 가정과 무관한 크기 단서, merge 축척에는 아직 안 씀"}
    return _jsonable(rec), dp
