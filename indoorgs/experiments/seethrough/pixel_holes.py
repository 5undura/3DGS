"""눈과 맞는 지표: 화면 화소 분홍 % (PLAN_FIX_ALL 8번 C2). 면(planes.json)을 안 씀.

SuperSplat 분홍 배경에서 보이는 것 그대로 잼: 걸어간 길 위 눈 자리에서 여러 방향을 분홍 배경으로 그려
  ① 분홍 면적 % (화소 알파 < 0.5)  ② 평균 비침 % (1 - 알파 평균)  ③ 눈앞 가림 % (눈에서 near_m 안 스플랫만 그렸을 때 알파 > 0.1 화소)
를 방향(숙임)별·전체로 냄. VR 지표(measure.py --vr)는 면 ±5 cm 만 봐서 SuperSplat 바닥 분홍을 놓쳤음 (12-05).

  python pixel_holes.py <ply> --layout <merged/layout.json> --cams corridor1=<data_clean> --cams corridor2=<data_clean>
      [--ply-section corridor2]   # PLY 가 구간 좌표(합치기 전 구간 학습 PLY)면 그 구간 이름. 없으면 건물 좌표(building.ply)
      [--sections corridor2]      # 눈 자리를 이 구간 카메라에서만 (기본: --cams 전부)
눈 자리: 건물 좌표(z 위)로 옮긴 카메라 중심을 --spacing m 간격으로 솎아 최대 --eyes 곳, 높이는 카메라 높이 + --eye-dz.
방향: 수평 --yaws 방향 x 숙임 --pitches (도, + 위). 화면 --res 가로, 시야 90도.
모든 PLY 를 같은 명령·같은 --cams·--layout 으로 재야 비교 가능 (눈 자리가 같음). 결과 <out>/<ply 이름>_pixel.json (+ 최악 그림).
합격 시험 (테스트 PC, 학습 0회): 기록된 SuperSplat 순서 v3 > v5 > v6 > v4 (바닥·흰 벽), 구간 PLY ≈ 0 을 재현하는지.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from indoorgs import plyio  # noqa: E402
from indoorgs.colmap import joint, model as cm  # noqa: E402
import splat_render as sr  # noqa: E402


def eye_points(C: np.ndarray, spacing: float, max_eyes: int, seed: int = 0) -> np.ndarray:
    """카메라 중심 (N,3) 을 수평 spacing 간격으로 솎음 (앞에서부터 욕심쟁이), 많으면 고르게 max_eyes 곳."""
    keep = []
    for i, c in enumerate(C):
        if all(np.hypot(*(c[:2] - C[j][:2])) >= spacing for j in keep[-200:]):
            keep.append(i)
    E = C[keep]
    if len(E) > max_eyes:
        E = E[np.linspace(0, len(E) - 1, max_eyes).round().astype(int)]
    return E


def make_view(pos, yaw_deg: float, pitch_deg: float) -> dict:
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    fwd = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    right = np.array([np.sin(y), -np.cos(y), 0.0])
    up = np.cross(right, fwd)
    return {"pos": np.asarray(pos, float), "fwd": fwd, "right": right, "up": up}


def to_section(view: dict, M: np.ndarray) -> dict:
    """건물 좌표 시점 -> 구간 좌표 (M = 구간 -> 건물 닮음 변환의 역)."""
    s, R, t = plyio.similarity_parts(M)
    return {"pos": R.T @ (view["pos"] - t) / s, "fwd": R.T @ view["fwd"], "right": R.T @ view["right"],
            "up": R.T @ view["up"]}


def cameras_building(model_dir: Path, M: np.ndarray) -> np.ndarray:
    mdir, _ = cm.find_model(Path(model_dir))
    m = cm.read_model(mdir)
    C = np.array([-cm.qvec2rot(im.q).T @ im.t for im in sorted(m.images.values(), key=lambda i: i.name)])
    s, R, t = plyio.similarity_parts(M)
    return s * C @ R.T + t


def measure(ply, eyes: np.ndarray, yaws, pitches, res: int, near_m: float, radius: float, M_ply=None,
            log=print) -> dict:
    from scipy.spatial import cKDTree
    d = ply.data
    xyz = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    tree = cKDTree(xyz)
    w, h = res, int(res * 0.625)
    rows = []
    t0 = time.time()
    for k, e in enumerate(eyes):
        for pitch in pitches:
            for yaw in yaws:
                v = make_view(e, yaw, pitch)
                if M_ply is not None:
                    v = to_section(v, M_ply)
                s = 1.0 if M_ply is None else plyio.similarity_parts(M_ply)[0]
                near_idx = tree.query_ball_point(v["pos"], radius / s)
                keep = np.zeros(len(xyz), bool)
                keep[near_idx] = True
                _, a = sr.render(ply, v, w, h, 90.0, keep=keep)
                close = tree.query_ball_point(v["pos"], near_m / s)
                occ = 0.0
                if close:
                    kc = np.zeros(len(xyz), bool)
                    kc[close] = True
                    _, ac = sr.render(ply, v, w, h, 90.0, keep=kc)
                    occ = float((ac > 0.1).mean())
                rows.append({"eye": k, "yaw": yaw, "pitch": pitch, "pink": float((a < 0.5).mean()),
                             "see": float(1 - a.mean()), "near_occ": occ})
        if k % 5 == 0:
            log(f"  눈 {k + 1}/{len(eyes)} ({time.time() - t0:.0f}초)")
    return summarize(rows)


def summarize(rows: list[dict]) -> dict:
    def agg(rs):
        return {"pink_pct": round(100 * float(np.mean([r["pink"] for r in rs])), 2),
                "see_pct": round(100 * float(np.mean([r["see"] for r in rs])), 2),
                "near_occ_pct": round(100 * float(np.mean([r["near_occ"] for r in rs])), 2),
                "worst_pink_pct": round(100 * float(np.max([r["pink"] for r in rs])), 2), "views": len(rs)}
    out = {"all": agg(rows), "by_pitch": {}}
    for p in sorted({r["pitch"] for r in rows}):
        out["by_pitch"][str(p)] = agg([r for r in rows if r["pitch"] == p])
    out["worst"] = sorted(rows, key=lambda r: -r["pink"])[:8]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    ap.add_argument("--layout", required=True, type=Path, help="merged/layout.json (구간 -> 건물 행렬)")
    ap.add_argument("--cams", action="append", required=True, help="구간=COLMAP 모델 폴더 (data_clean 등)")
    ap.add_argument("--sections", default=None, help="눈 자리 구간 (쉼표, 기본 --cams 전부)")
    ap.add_argument("--ply-section", default=None, help="PLY 가 구간 좌표면 그 구간 이름")
    ap.add_argument("--spacing", type=float, default=1.5)
    ap.add_argument("--eyes", type=int, default=30)
    ap.add_argument("--eye-dz", default="0", help="카메라 높이에 더할 값 (m, 쉼표 여러 개)")
    ap.add_argument("--yaws", default="0,60,120,180,240,300")
    ap.add_argument("--pitches", default="20,-20,-60")
    ap.add_argument("--res", type=int, default=160)
    ap.add_argument("--near", type=float, default=1.0, help="눈앞 가림 거리 (m)")
    ap.add_argument("--radius", type=float, default=15.0, help="이 거리(m) 안 스플랫만 그림 (속도)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    mats = joint.read_layout_matrices(a.layout)
    want = set(a.sections.split(",")) if a.sections else None
    Cs = []
    for spec in a.cams:
        sec, path = spec.split("=", 1)
        if want and sec not in want:
            continue
        Cs.append(cameras_building(Path(path), mats[sec]))
    C = np.concatenate(Cs)
    base = eye_points(C, a.spacing, a.eyes)
    eyes = np.concatenate([base + [0, 0, float(dz)] for dz in a.eye_dz.split(",")])
    print(f"눈 자리 {len(eyes)}곳 (카메라 {len(C)}대에서)")
    ply = plyio.read(a.ply)
    M_ply = mats[a.ply_section] if a.ply_section else None
    res = measure(ply, eyes, [float(x) for x in a.yaws.split(",")], [float(x) for x in a.pitches.split(",")],
                  a.res, a.near, a.radius, M_ply)
    res.update(ply=str(a.ply), eyes=len(eyes), ply_section=a.ply_section)
    out = Path(a.out) if a.out else Path(a.ply).parent / "pixel_holes"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{Path(a.ply).stem}_pixel.json"
    f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    al = res["all"]
    print(f"분홍 {al['pink_pct']}% / 비침 {al['see_pct']}% / 눈앞 가림 {al['near_occ_pct']}% (최악 분홍 {al['worst_pink_pct']}%)")
    for p, v in res["by_pitch"].items():
        print(f"  숙임 {p}도: 분홍 {v['pink_pct']}%, 비침 {v['see_pct']}%")
    print(f"-> {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
