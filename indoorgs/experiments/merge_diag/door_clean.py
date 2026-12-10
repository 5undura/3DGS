"""문 입구 부유물 지우기 (merge35 실험, 학습 없음, CPU). 원본 PLY 는 안 건드리고 --out 에 새로 씀.

door_floaters.py 진단 (merge34): 문 구멍 상자 안 방 쪽 스플랫의 80~85% 가 반투명, 상당수가 카메라 길 위.
사람이 카메라 들고 지나간 문 구멍 = 확실한 빈 공기 -> 거기 있는 반투명 스플랫만 지움 (한 가지만 바꿈).
조건 (모두): 문 구멍 상자 안 (경계 따라 |u| < open_half, 경계 앞뒤 |v| < depth, z_lo < z < z_hi)
           + 불투명도 < max_opacity + 가장 가까운 카메라 중심까지 < cam_m
문설주·문짝·바닥은 상자 밖(open_half, z_lo)이거나 카메라에서 멀어서 남음.

예: python door_clean.py --ply C:/3DGS/final_v3/merged/building.ply --out C:/3DGS/final_v3/merged_m35/building.ply
      --bounds C:/3DGS/final_v3/merge_bounds.json --log experiments/final_v3/merge34/merge34.log
      --project C:/3DGS/final_v3 --layout C:/3DGS/final_v3/merged/layout.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from indoorgs import plyio  # noqa: E402
from door_floaters import read_doors, cameras, sig  # noqa: E402


def slab_mask(P, doors, rects, faces, a, log=print):
    """--slab (merge37): 문 구멍의 벽 두께 판 (이웃 벽면 ~ 방 벽면, ±slab_pad) 안 스플랫 전부.
    merge36 확대 진단: 7곳 모두 이 판에 복도·방 스플랫 띠가 문 구멍을 가로질러 있음 (문 너머 어두운 곳을
    문 평면에 그린 '막') -> 문설주 옆 검은 줄·호. 문설주(jamb_margin 안쪽까지)·상인방(z_hi 위)·문턱 바닥(z_lo 아래) 은 남김."""
    drop = np.zeros(len(P), bool)
    rep = []
    for d in doors:
        x0, x1, y0, y1 = rects[d["room"]]
        ax = 0 if d["side"] in ("x0", "x1") else 1
        b = {"x0": x0, "x1": x1, "y0": y0, "y1": y1}[d["side"]]
        inward = 1.0 if d["side"] in ("x0", "y0") else -1.0
        f = faces.get(d["room"], {}).get(d["side"], {})
        vr = (f.get("room_face", b + 0.06 * inward) - b) * inward
        vo = (f.get("other_face", b - 0.08 * inward) - b) * inward
        lo, hi = min(vr, vo) - a.slab_pad, max(vr, vo) + a.slab_pad
        u = P[:, 1 - ax] - d["s"]
        v = (P[:, ax] - b) * inward
        oh = half_for(a, d["room"])
        m = (np.abs(u) < oh - a.jamb_margin) & (v > lo) & (v < hi) & (P[:, 2] > a.z_lo) & (P[:, 2] < a.z_hi)
        drop |= m
        r = {"door": f"{d['room']} {d['side']} {d['s']:.2f}", "open_half": oh, "slab_v": [round(lo, 3), round(hi, 3)],
             "dropped": int(m.sum())}
        rep.append(r)
        log(f"  {r['door']}: open_half {oh:.2f}, slab v {lo:+.3f}..{hi:+.3f} m, dropped {r['dropped']:,}")
    return drop, rep


def half_for(a, room: str) -> float:
    """문 구멍 반폭: --open-half-by 에 방이 있으면 그 값, 없으면 --open-half."""
    by = dict(kv.split("=") for kv in a.open_half_by.split(",") if kv.strip()) if a.open_half_by else {}
    return float(by.get(room, a.open_half))


def door_mask(P, o, doors, rects, C, a, log=print):
    """-> (drop mask, per-door counts)."""
    from scipy.spatial import cKDTree
    ctree = cKDTree(C)
    drop = np.zeros(len(P), bool)
    rep = []
    for d in doors:
        x0, x1, y0, y1 = rects[d["room"]]
        ax = 0 if d["side"] in ("x0", "x1") else 1
        b = {"x0": x0, "x1": x1, "y0": y0, "y1": y1}[d["side"]]
        u = P[:, 1 - ax] - d["s"]
        v = P[:, ax] - b
        box = (np.abs(u) < half_for(a, d["room"])) & (np.abs(v) < a.depth) & (P[:, 2] > a.z_lo) & (P[:, 2] < a.z_hi)
        idx = np.flatnonzero(box & (o < a.max_opacity))
        near = ctree.query(P[idx])[0] < a.cam_m if len(idx) else np.zeros(0, bool)
        drop[idx[near]] = True
        r = {"door": f"{d['room']} {d['side']} {d['s']:.2f}", "in_box": int(box.sum()),
             "dropped": int(near.sum()), "kept_in_box": int(box.sum() - near.sum())}
        rep.append(r)
        log(f"  {r['door']}: box {r['in_box']:,}, dropped {r['dropped']:,}, kept {r['kept_in_box']:,}")
    return drop, rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True, type=Path, help="building.ply (읽기만)")
    ap.add_argument("--out", required=True, type=Path, help="새 PLY (있으면 거부)")
    ap.add_argument("--bounds", required=True, type=Path)
    ap.add_argument("--log", required=True, type=Path, help="doorways 줄이 있는 merge 로그")
    ap.add_argument("--project", type=Path, default=None, help="카메라 길 방식에 필요")
    ap.add_argument("--layout", type=Path, default=None, help="merged/layout.json (카메라 길 방식)")
    ap.add_argument("--slab", action="store_true",
                    help="카메라 길 방식 대신: 문 구멍의 벽 두께 판 안 스플랫 전부 지움 (merge37)")
    ap.add_argument("--slab-pad", type=float, default=0.02, help="벽면 바깥으로 더 볼 거리")
    ap.add_argument("--jamb-margin", type=float, default=0.04, help="문설주 쪽 남길 폭")
    ap.add_argument("--sections", default="corridor12,room3,room4,room5,room6")
    ap.add_argument("--open-half", type=float, default=0.38)
    ap.add_argument("--open-half-by", default="", help='방별 반폭, 예: "room4=0.34,room5=0.34" (merge41)')
    ap.add_argument("--depth", type=float, default=0.6)
    ap.add_argument("--z-lo", type=float, default=0.12)
    ap.add_argument("--z-hi", type=float, default=1.95)
    ap.add_argument("--max-opacity", type=float, default=0.5)
    ap.add_argument("--cam-m", type=float, default=0.3)
    a = ap.parse_args()
    from indoorgs.stages.merge import read_bounds
    if a.out.exists():
        raise SystemExit(f"{a.out} exists (no overwrite)")
    if a.out.resolve() == a.ply.resolve():
        raise SystemExit("--out must differ from --ply")
    doors = read_doors(a.log)
    rects = read_bounds(a.bounds)["rects"]
    ply = plyio.read(a.ply)
    d = ply.data
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    if a.slab:
        raw = json.loads(a.bounds.read_text(encoding="utf-8"))
        faces = {n: v.get("faces", {}) for n, v in (raw.get("sections") or {}).items()}
        print(f"{len(doors)} doors (slab mode)")
        drop, rep = slab_mask(P, doors, rects, faces, a)
    else:
        if a.project is None or a.layout is None:
            raise SystemExit("--project and --layout needed (camera-path mode)")
        C = cameras(a.project, a.layout, a.sections.split(","))
        print(f"{len(doors)} doors, {len(C):,} cameras")
        drop, rep = door_mask(P, sig(d["opacity"].astype(np.float64)), doors, rects, C, a)
    print(f"dropped {int(drop.sum()):,} of {len(P):,}")
    plyio.write(a.out, plyio.GaussianPly(d[~drop], ply.comments + [f"door_clean dropped {int(drop.sum())}"]))
    a.out.with_suffix(".door_clean.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(a).items()}, "doors": rep, "dropped": int(drop.sum()),
         "total": len(P)}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
