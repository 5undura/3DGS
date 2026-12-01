"""재방문 합성 복도: v4 장면(scene_v4)을 같은 방향으로 두 번 지나가는 경로로 렌더.

경로 (정답): x 1 -> 18.6 (앞으로, 0~19.5초) -> 돌기 -> x 6.6 까지 되돌아옴 -> 다시 돌기 -> x 6.6 -> 18.5 (앞으로, 41.5~55초).
x 6.6~18.5 를 같은 방향으로 두 번 지남 = 복도 1 소화전처럼 "같은 곳을 다시 찍은" 재방문 (#1~#100 과 #210~#276).
동선 (priors/): good = 손으로 그린 정도 (0.2~0.4 m), rough = 대충 그린 동선 (0.5~1 m 오차: 선 위치·축척·고정점 시간이 틀림).

  python scene_revisit.py <out>      (pycolmap 필요 없음. 4 프로세스 약 20분)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "prior_matching"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import render_v4  # noqa: E402
import scene_v4  # noqa: E402

v3 = scene_v4.v3
KEYS = [(0, 1.0, -0.30), (4, 4.6, -0.35), (8, 8.4, -0.20), (12, 12.0, -0.30), (16, 15.6, -0.35), (19.5, 18.6, -0.25),
        (21.5, 19.2, 0.00), (23.5, 18.6, 0.35), (27, 15.5, 0.40), (31, 12.0, 0.30), (35, 8.5, 0.40), (37.5, 6.6, 0.30),
        (39.5, 6.0, 0.00), (41.5, 6.6, -0.30), (45, 9.6, -0.35), (49, 13.2, -0.25), (53, 16.8, -0.30), (55, 18.5, -0.30)]
DURATION = 55.0


def trajectory():
    tk = np.array([k[0] for k in KEYS])
    src = np.arange(0, int(DURATION * v3.SRC_FPS) + 1, v3.STEP)
    t = src / v3.SRC_FPS
    x = v3._smooth_interp(tk, [k[1] for k in KEYS], t)
    y = v3._smooth_interp(tk, [k[2] for k in KEYS], t)
    z = 1.45 + 0.03 * np.sin(2 * np.pi * t / 0.53) + 0.04 * np.sin(2 * np.pi * t / 9.0)
    base = v3._smooth_interp([0, 19.5, 23.5, 37.5, 41.5, DURATION], [0, 0, math.pi, math.pi, 2 * math.pi, 2 * math.pi], t)
    yaw = base + math.radians(30) * np.sin(2 * np.pi * t / 7.0) + math.radians(8) * np.sin(2 * np.pi * t / 2.3)
    pitch = math.radians(12) * np.sin(2 * np.pi * t / 5.3)
    for tc, amp, wdt in [(14.5, 45, 1.2), (33.0, -40, 1.2), (47.0, 35, 1.0)]:
        pitch += math.radians(amp) * np.exp(-((t - tc) / wdt) ** 2)
    roll = math.radians(3) * np.sin(2 * np.pi * t / 3.1)
    return [(f"f_{i + 1:05d}_{src[i]:06d}.jpg", float(t[i]), v3.rot_from_ypr(yaw[i], pitch[i], roll[i]),
             np.array([x[i], y[i], z[i]])) for i in range(len(t))]


STROKE = [[1.0, -0.1], [19.0, -0.3], [19.5, 0.1], [19.0, 0.5], [6.0, 0.3], [5.7, 0.0], [6.0, -0.3], [18.5, -0.2]]
ANCHORS = [(0.0, [1.0, -0.1]), (21.5, [19.5, 0.1]), (39.5, [5.7, 0.0]), (55.0, [18.5, -0.2])]


def drawn_path(time_shift: float = 0.0, offset_m: float = 0.0) -> dict:
    """good: 손으로 그린 정도. render_v4 가 t2s·x1m 도 만듦 (time_shift·offset_m)."""
    st = [[x + offset_m, y] for x, y in STROKE]
    an = [{"t": t + (time_shift if 0 < k < len(ANCHORS) - 1 else 0.0), "point": [p[0] + offset_m, p[1]]}
          for k, (t, p) in enumerate(ANCHORS)]
    return {"version": 1, "camera_height": 1.4, "sigma_xy": 0.5, "sigma_z": 0.3, "stroke": st, "anchors": an}


def rough_path() -> dict:
    """대충 그린 동선: 선이 옆으로 0.35~0.45 m 틀리고 x 축척 5% 크고(끝에서 ~1 m) 가운데 고정점 시간이 1 초 틀림."""
    st = [[1.0 + (x - 1.0) * 1.05, y + (0.45 if k % 2 else -0.35)] for k, (x, y) in enumerate(STROKE)]
    an = [{"t": t + (1.0 if k == 1 else -1.0 if k == 2 else 0.0), "point": None} for k, (t, _) in enumerate(ANCHORS)]
    idx = [0, 2, 5, 7]
    for a, i in zip(an, idx):
        a["point"] = st[i]
    return {"version": 1, "camera_height": 1.4, "sigma_xy": 0.5, "sigma_z": 0.3, "stroke": st, "anchors": an}


def main(out: Path):
    from indoorgs import pathing, schemas
    scene_v4.gt_trajectory = trajectory
    scene_v4.drawn_path = drawn_path
    render_v4.main(out)
    names = [n for n, *_ in trajectory()]
    pj = rough_path()
    pri, _ = pathing.build_priors(schemas.parse_path(pj), names, scene_v4.SRC_FPS)
    schemas.write_json(out / "priors" / "path_rough.json", pj)
    schemas.write_json(out / "priors" / "priors_rough.json", pri)
    gt = {n: C for n, _, _, C in trajectory()}
    for kind in ("good", "rough"):
        p = schemas.read_json(out / "priors" / f"priors_{kind}.json")
        d = np.array([np.linalg.norm(np.asarray(f["xyz"][:2]) - gt[f["image"]][:2]) for f in p["frames"]])
        print(f"동선 {kind}: 정답과 수평 거리 중앙 {np.median(d):.2f} m, 90% {np.percentile(d, 90):.2f} m, 최대 {d.max():.2f} m")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
