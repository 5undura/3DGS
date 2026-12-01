"""합치기 뒤에도 남는 복도 1 의 어긋남을 보정: 바닥 수평·높이 + 수평 회전 + 이음부 벽 선에 맞춘 이동.
ICP 는 겹치는 부분이 적어 높이가 틀어져 쓰지 않음. 기존 PLY 는 읽기만.

  python 4_align_corridor1.py

결과 (--out, 기본 <merge>/upload_final): align_c1.json (모델 -> 건물 좌표 4x4, 5 에서 씀) 와 보정한 PLY.
이 PLY 는 정리·자르기가 들어 있어 **최종에는 안 쓰고 변환값만 씀**.

주의: YAW, SHIFT, 벽을 찾는 창(SOUTH·END)은 이 건물·이 촬영에서 위에서 본 벽 선을 재서 정한 값.
다른 장소에서는 다시 재야 함.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import paths
from indoorgs import plyio, schemas
from indoorgs.fillcore import align
from indoorgs.stages.merge import crop_mask

YAW = 4.9                       # 도. 복도 1 긴 벽이 도면 x 축과 이루는 각
PIVOT = (25.2, 13.5, 0.0)       # 회전 중심 (건물 좌표 m)
SHIFT = (0.0, 1.80)             # 대략 이동 (m), 이어서 벽 선으로 정밀하게 맞춤
# (축, 다른 축, 다른 축 범위, 찾는 범위, 높이 범위)
SOUTH = (1, 0, (23.0, 24.7), (13.4, 14.4), (0.4, 1.9))      # 이음부 남쪽 벽 (y)
END = (0, 1, (14.0, 15.2), (25.0, 25.9), (0.4, 1.9))        # 복도 1 끝 벽 (x)


def floor_plane(X):
    """1 m 칸마다 가장 많은 높이를 모아 바닥 평면 z = a x + b y + c."""
    X = X[np.abs(X[:, 2]) < 0.45]
    _, inv, cnt = np.unique(np.floor(X[:, :2]).astype(int), axis=0, return_inverse=True, return_counts=True)
    C, Z = [], []
    for k in np.where(cnt > 600)[0]:
        q = X[inv == k]
        h, e = np.histogram(q[:, 2], bins=np.arange(-0.45, 0.451, 0.01))
        m = np.abs(q[:, 2] - (e[np.argmax(h)] + 0.005)) < 0.03
        if m.sum() > 300:
            C.append(q[m, :2].mean(0))
            Z.append(np.median(q[m, 2]))
    C, Z = np.array(C), np.array(Z)
    A = np.c_[C, np.ones(len(C))]
    w = np.ones(len(C), bool)
    for _ in range(8):
        coef = np.linalg.lstsq(A[w], Z[w], rcond=None)[0]
        r = np.abs(A @ coef - Z)
        w = r < max(2.5 * np.median(r), 0.015)
    return coef


def peak(X, ax, other, rng, val, z):
    """창 안에서 가장 많은 위치 (벽 선·바닥)."""
    s = (X[:, other] >= rng[0]) & (X[:, other] < rng[1]) & (X[:, ax] >= val[0]) & (X[:, ax] < val[1]) \
        & (X[:, 2] > z[0]) & (X[:, 2] < z[1])
    h, e = np.histogram(X[s, ax], bins=np.arange(val[0], val[1] + 0.01, 0.01))
    h = np.convolve(h, np.ones(3), "same")
    return float(e[np.argmax(h)] + 0.005), int(s.sum())


def main(new: Path, up: Path):
    if up.exists():
        raise SystemExit(f"{up} 가 이미 있음")
    layout = json.loads((new / "merged" / "layout.json").read_text(encoding="utf-8"))
    plan = schemas.load_plan(new / "floorplan" / "plan.json")
    factor = layout["scale"]["factor"]
    M1 = np.array(layout["sections"]["corridor1"]["matrix_4x4"])
    src1 = Path(layout["sections"]["corridor1"]["ply"])
    c1 = plyio.read(src1)
    c2 = plyio.read(new / "upload" / "corridor2.ply")
    op1, op2 = c1.opacity(), c2.opacity()

    # 1) 수평 회전 + 대략 이동
    piv = np.array(PIVOT)
    th = np.radians(YAW)
    R = np.eye(4)
    R[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    R[:3, 3] = piv - R[:3, :3] @ piv
    Tr = np.eye(4)
    Tr[:2, 3] = SHIFT
    T = Tr @ R
    # 2) 바닥을 z = 0 평면으로
    X = align.apply(T @ M1, c1.xyz)
    a, b, c = floor_plane(X[op1 > 0.7])
    n = np.array([-a, -b, 1.0])
    n /= np.linalg.norm(n)
    v = np.cross(n, [0.0, 0.0, 1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    RL = np.eye(3) + K + K @ K / (1 + n[2])
    p0 = np.array([23.5, 14.8, a * 23.5 + b * 14.8 + c])
    L = np.eye(4)
    L[:3, :3] = RL
    L[:3, 3] = np.array([p0[0], p0[1], 0.0]) - RL @ p0
    T = L @ T
    print("바닥 평면(보정 전) a b c", np.round([a, b, c], 4))
    # 3) 이음부 벽 선에 맞춘 이동
    X = align.apply(T @ M1, c1.xyz)[op1 > 0.7]
    Y = c2.xyz[op2 > 0.7]
    S = np.eye(4)
    S[1, 3] = peak(Y, *SOUTH)[0] - peak(X, *SOUTH)[0]
    S[0, 3] = peak(Y, *END)[0] - peak(X, *END)[0]
    print("벽 맞춤 이동 x y", np.round(S[:2, 3], 3))
    T = S @ T

    full = T @ M1
    X = align.apply(full, c1.xyz)
    keep, _ = crop_mask(X / factor, plan, ["corr1_1", "stair_w"], 0.3, 1.0)
    X = X[keep & (op1 > 0.7)]
    for lab, spec in (("남쪽 벽(y)", SOUTH), ("끝 벽(x)", END), ("바닥(z)", (2, 0, (22.5, 24.8), (-0.2, 0.2), (-0.2, 0.2)))):
        u, w = peak(X, *spec), peak(Y, *spec)
        print(f"  {lab}: 복도1 {u[0]:.3f}  복도2 {w[0]:.3f}  차이 {abs(u[0] - w[0]):.3f} m")

    up.mkdir(parents=True)
    plyio.merge_files(up / "corridor1.ply", [(src1, full)], comments=["comment IndoorGS merged building (c1 aligned)"],
                      masks=[keep])
    (up / "corridor2.ply").write_bytes((new / "upload" / "corridor2.ply").read_bytes())
    res = plyio.merge_files(up / "building.ply", [(up / "corridor1.ply", None), (up / "corridor2.ply", None)],
                            comments=["comment IndoorGS merged building (c1 aligned)"])
    (up / "align_c1.json").write_text(json.dumps({
        "note": f"merged/layout.json 의 복도 1 배치에 추가로 곱한 보정 (건물 좌표, z 위): 회전 {YAW}도, 바닥 수평, 이음부 벽 맞춤",
        "correction_4x4": T.tolist(), "model_to_building_4x4": full.tolist(), "count": res["count"]},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print("저장:", up)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merge", type=Path, default=paths.P_MERGE)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    main(a.merge, a.out or a.merge / "upload_final")
