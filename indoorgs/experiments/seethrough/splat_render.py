"""작은 CPU 스플랫 렌더러 (numpy 만, 그림 확인용). 3DGS 식: 화면 2D 공분산 J W Σ Wᵀ Jᵀ + 0.3 px², 앞에서부터 알파 합성.

- 색 = DC 만 (0.5 + SH_C0 · f_dc), 알파 = min(0.99, sigmoid(opacity) · exp(-½ dᵀ Σ2⁻¹ d)), 1/255 아래는 버림.
- 깊이로 정렬한 뒤 덩어리로 나눠, 덩어리 안 (픽셀, 깊이) 정렬 + 누적 곱으로 정확히 합성 (덩어리끼리는 깊이가 안 겹침).
- 반경은 MAX_R 픽셀로 자름 (카메라 바로 앞 큰 스플랫만 영향). 해상도는 작게 (320x200 정도) 쓸 것.

  view = {"pos": (3,), "fwd": (3,), "right": (3,), "up": (3,)} (단위, 오른손: right = fwd x up)
  render(ply, view, width, height, hfov_deg, bg=(1, 0, 1), keep=None) -> (rgb (H,W,3) 0..1, alpha (H,W))
"""
from __future__ import annotations

import numpy as np

SH_C0 = 0.28209479177387814
MAX_R = 48
PAIR_BATCH = 4_000_000


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _quat_to_mat(q):
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def view_from_colmap(R: np.ndarray, center: np.ndarray) -> dict:
    """COLMAP R (cam_from_world) + 중심 -> view (카메라 x 오른쪽, y 아래, z 앞)."""
    R = np.asarray(R, float)
    return {"pos": np.asarray(center, float), "fwd": R[2], "right": R[0], "up": -R[1]}


def render(ply, view: dict, width: int = 320, height: int = 200, hfov_deg: float = 80.0, bg=(1.0, 0.0, 1.0),
           keep: np.ndarray | None = None, near: float = 0.1):
    d = ply.data
    idx = np.arange(len(d)) if keep is None else np.flatnonzero(keep)
    P = np.stack([d["x"][idx], d["y"][idx], d["z"][idx]], 1).astype(np.float64) - view["pos"]
    Wm = np.stack([view["right"], -np.asarray(view["up"]), view["fwd"]], 0)        # 월드 -> 카메라 (x 오른쪽, y 아래)
    Pc = P @ Wm.T
    z = Pc[:, 2]
    fx = 0.5 * width / np.tan(np.radians(hfov_deg) / 2)
    fy = fx
    cx, cy = width / 2.0, height / 2.0
    ok = z > near
    u = fx * Pc[:, 0] / np.maximum(z, 1e-9) + cx
    v = fy * Pc[:, 1] / np.maximum(z, 1e-9) + cy
    ok &= (u > -MAX_R) & (u < width + MAX_R) & (v > -MAX_R) & (v < height + MAX_R)
    sel = np.flatnonzero(ok)
    rgb_out = np.zeros((height, width, 3))
    T = np.ones(height * width)
    if len(sel):
        g = idx[sel]
        q = np.stack([d[f"rot_{i}"][g] for i in range(4)], 1).astype(np.float64)
        S = np.exp(np.stack([d[f"scale_{i}"][g] for i in range(3)], 1).astype(np.float64))
        R = _quat_to_mat(q)
        M = np.einsum("ij,njk->nik", Wm, R) * S[:, None, :]                       # 카메라 좌표 축 x 크기
        Sc = np.einsum("nij,nkj->nik", M, M)
        zz, xx, yy = z[sel], Pc[sel, 0], Pc[sel, 1]
        J = np.zeros((len(sel), 2, 3))
        J[:, 0, 0] = fx / zz
        J[:, 0, 2] = -fx * xx / zz ** 2
        J[:, 1, 1] = fy / zz
        J[:, 1, 2] = -fy * yy / zz ** 2
        S2 = np.einsum("nij,njk,nlk->nil", J, Sc, J)
        a, b, c = S2[:, 0, 0] + 0.3, S2[:, 0, 1], S2[:, 1, 1] + 0.3
        det = np.maximum(a * c - b * b, 1e-12)
        ia, ib, ic = c / det, -b / det, a / det
        lam = 0.5 * (a + c) + np.sqrt(np.maximum(0.25 * (a - c) ** 2 + b * b, 0))
        r = np.clip(np.ceil(3.0 * np.sqrt(lam)), 1, MAX_R).astype(np.int64)
        op = _sigmoid(d["opacity"][g].astype(np.float64))
        col = np.clip(0.5 + SH_C0 * np.stack([d[f"f_dc_{i}"][g] for i in range(3)], 1).astype(np.float64), 0, 1)
        uu, vv = u[sel], v[sel]
        order = np.argsort(zz, kind="stable")
        # 덩어리: 쌍 수가 PAIR_BATCH 를 넘지 않게 깊이 순서대로
        cost = (2 * r[order] + 1) ** 2
        cut = np.searchsorted(np.cumsum(cost), np.arange(PAIR_BATCH, cost.sum() + PAIR_BATCH, PAIR_BATCH))
        starts = np.concatenate([[0], np.unique(np.minimum(cut, len(order)))])
        for s0, s1 in zip(starts[:-1], starts[1:]):
            if s1 <= s0:
                continue
            h = order[s0:s1]
            pix_l, z_l, al_l, gi_l = [], [], [], []
            for rr in np.unique(r[h]):
                hh = h[r[h] == rr]
                o = np.arange(-rr, rr + 1)
                ox, oy = [m.ravel() for m in np.meshgrid(o, o)]
                px = np.floor(uu[hh])[:, None].astype(np.int64) + ox[None]
                py = np.floor(vv[hh])[:, None].astype(np.int64) + oy[None]
                inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
                du = px + 0.5 - uu[hh, None]
                dv = py + 0.5 - vv[hh, None]
                qf = ia[hh, None] * du * du + 2 * ib[hh, None] * du * dv + ic[hh, None] * dv * dv
                al = np.minimum(op[hh, None] * np.exp(-0.5 * qf), 0.99)
                m = inside & (al > 1.0 / 255)
                pix_l.append((py * width + px)[m])
                al_l.append(al[m])
                gi_l.append(np.broadcast_to(hh[:, None], m.shape)[m])
                z_l.append(np.broadcast_to(zz[hh, None], m.shape)[m])
            if not pix_l:
                continue
            pix = np.concatenate(pix_l)
            if len(pix) == 0:
                continue
            al = np.concatenate(al_l)
            gi = np.concatenate(gi_l)
            zq = np.concatenate(z_l)
            live = T[pix] > 1e-4
            pix, al, gi, zq = pix[live], al[live], gi[live], zq[live]
            o2 = np.lexsort((zq, pix))
            pix, al, gi = pix[o2], al[o2], gi[o2]
            lt = np.log1p(-al)
            cs = np.cumsum(lt)
            first = np.searchsorted(pix, pix, side="left")
            base = np.where(first > 0, cs[np.maximum(first - 1, 0)], 0.0)
            excl = cs - lt - base                                                 # 같은 픽셀 앞 것들의 log 투과
            w = T[pix] * np.exp(excl) * al
            flat = rgb_out.reshape(-1, 3)
            for ch in range(3):
                flat[:, ch] += np.bincount(pix, weights=w * col[gi, ch], minlength=height * width)
            T *= np.exp(np.bincount(pix, weights=lt, minlength=height * width))
    alpha = 1.0 - T.reshape(height, width)
    rgb = rgb_out + T.reshape(height, width, 1) * np.asarray(bg, float)
    return np.clip(rgb, 0, 1), alpha
