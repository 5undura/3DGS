"""확인용: LichtFeld 의 화면 없는 렌더(--render-camera-path)로 PLY 를 지정한 시점에서 그림. PLY 는 읽기만.

  python render_views.py <ply> <views.json> <out.png>

views.json (PLY 좌표, z 가 위): [{"name": "...", "eye": [x, y, z], "yaw": 도(x 축에서 반시계), "pitch": 도(위 +)}, ...]
합친 파일(building.ply)과 구간 하나만 있는 파일을 같은 시점에서 그려 비교하면 어느 처리에서 상했는지 보임.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

import paths
from indoorgs.colmap.pair_verify import rot2qvec

F = np.diag([1.0, -1.0, -1.0])          # 데이터 좌표 <-> LichtFeld 화면 좌표 (y, z 뒤집기)


def look(eye, yaw_deg, pitch_deg=0.0):
    """z 위 좌표의 카메라 (중심, 카메라->세계 회전: 열 = 오른쪽, 아래, 앞)."""
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    f = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    return np.asarray(eye, float), np.stack([r, np.cross(f, r), f], 1)


def render(ply, cams, workdir, w=960, h=540, focal_mm=20.0):
    """cams: [(중심, 회전)] -> BGR 이미지 목록."""
    kf = []
    for k, (C, R) in enumerate(cams):
        kf.append({"time": float(k), "position": (F @ C).tolist(), "rotation": [float(v) for v in rot2qvec(F @ R @ F)],
                   "focal_length_mm": focal_mm, "easing": 0})
    kf.append(dict(kf[-1], time=float(len(kf))))        # 프레임 수 = 길이(초) x fps 라서 끝을 한 장 늘림
    path, video = Path(workdir) / "views_path.json", Path(workdir) / "views.mp4"
    path.write_text(json.dumps({"version": 1, "clip_duration": float(len(kf) - 1), "keyframes": kf}), encoding="utf-8")
    r = subprocess.run([paths.LICHTFELD, "--render-camera-path", str(path), "--render-load", str(ply),
                        "--render-output", str(video), "--render-width", str(w), "--render-height", str(h),
                        "--render-fps", "1", "--render-crf", "12"],
                       capture_output=True, text=True, errors="replace", timeout=900)
    if r.returncode or not video.exists():
        raise SystemExit("렌더 실패\n" + (r.stdout + r.stderr)[-3000:])
    cap = cv2.VideoCapture(str(video))
    ims = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        ims.append(im)
    cap.release()
    assert len(ims) >= len(cams), (len(ims), len(cams))
    return ims[:len(cams)]


def main(ply, views, out):
    V = json.loads(Path(views).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as d:
        ims = render(ply, [look(v["eye"], v["yaw"], v.get("pitch", 0.0)) for v in V], d)
    for v, im in zip(V, ims):
        cv2.putText(im, v.get("name", ""), (8, 24), 0, 0.7, (0, 255, 255), 2)
    cv2.imencode(Path(out).suffix, np.vstack(ims))[1].tofile(out)
    print("저장:", out)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
